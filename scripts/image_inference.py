#!/usr/bin/env python3
"""Send image inference requests to TensorFlow Serving via REST API.

Supports sending images as either base64-encoded JPEG or as normalized
pixel tensors, matching the patterns used in TensorFlow Serving's
resnet_client.py example.

Usage:
    python scripts/image_inference.py --model resnet --image cat.jpg
    python scripts/image_inference.py --model resnet --image-url https://example.com/cat.jpg
    python scripts/image_inference.py --help
"""

import argparse
import io
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.serving_client import TFServingRESTClient
from src.payload.formatter import PayloadFormatter
from src.parsing.response_parser import ResponseParser

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_IMAGE_URL = "https://tensorflow.org/images/blogs/serving/cat.jpg"


def load_image_bytes(
    image_path: Optional[str] = None,
    image_url: Optional[str] = None,
) -> bytes:
    """Load image bytes from a local file or URL.

    Args:
        image_path: Local path to an image file.
        image_url: URL to download an image from.

    Returns:
        Raw image bytes.

    Raises:
        ValueError: If neither path nor URL is provided.
    """
    if image_path:
        logger.info("Loading image from: %s", image_path)
        return Path(image_path).read_bytes()
    elif image_url:
        logger.info("Downloading image from: %s", image_url)
        resp = requests.get(image_url, stream=True, timeout=30)
        resp.raise_for_status()
        return resp.content
    else:
        raise ValueError("Provide either --image or --image-url")


def image_bytes_to_tensor(image_bytes: bytes) -> np.ndarray:
    """Decode image bytes to a normalized float32 NumPy array.

    Args:
        image_bytes: Raw JPEG/PNG bytes.

    Returns:
        Array with shape (H, W, C) and values in [0, 1].
    """
    img = Image.open(io.BytesIO(image_bytes))
    img = img.convert("RGB")
    return np.array(img, dtype=np.float32) / 255.0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--host", type=str, default="localhost", help="TF Serving host")
    parser.add_argument("--port", type=int, default=8501, help="TF Serving REST port")
    parser.add_argument("--model", type=str, required=True, help="Model name")
    parser.add_argument("--version", type=int, default=None, help="Model version")
    parser.add_argument("--label", type=str, default=None, help="Version label")
    parser.add_argument("--signature", type=str, default=None, help="Signature name")
    parser.add_argument("--image", type=str, default=None, help="Local image file path")
    parser.add_argument(
        "--image-url",
        type=str,
        default=None,
        help=f"Image URL (default: {DEFAULT_IMAGE_URL})",
    )
    parser.add_argument(
        "--encoding",
        type=str,
        choices=["base64", "tensor"],
        default="tensor",
        help="Image encoding: base64 (raw JPEG) or tensor (normalized pixels)",
    )
    parser.add_argument(
        "--timeout", type=float, default=10.0, help="Request timeout in seconds"
    )
    args = parser.parse_args()

    # Determine image source
    image_path = args.image
    image_url = args.image_url
    if not image_path and not image_url:
        image_url = DEFAULT_IMAGE_URL
        logger.info("No image specified. Using default: %s", image_url)

    # Load image
    image_bytes = load_image_bytes(image_path, image_url)
    logger.info("Image loaded: %d bytes", len(image_bytes))

    # Build payload
    formatter = PayloadFormatter()
    if args.encoding == "base64":
        payload = formatter.image_to_row_payload([image_bytes], args.signature)
        logger.info("Using base64 encoding (raw JPEG bytes)")
    else:
        tensor = image_bytes_to_tensor(image_bytes)
        logger.info("Image tensor shape: %s", tensor.shape)
        payload = formatter.image_to_tensor_payload([tensor], args.signature)
        logger.info("Using tensor encoding (normalized pixels)")

    # Send request
    response_parser = ResponseParser()
    with TFServingRESTClient(args.host, args.port, args.timeout) as client:
        logger.info("Sending predict request to model '%s'...", args.model)
        response = client.predict(args.model, payload, args.version, args.label)

    # Parse response
    predictions = response_parser.parse_predict(response)
    if isinstance(predictions, list) and len(predictions) > 0:
        top_class, top_score = response_parser.get_top_prediction(predictions[0])
        logger.info("Prediction class: %d, score: %.6f", top_class, top_score)
    else:
        logger.info("Response: %s", predictions)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Check the status and metadata of a model served by TensorFlow Serving.

A quick diagnostic tool to verify that a model is loaded and available before
sending inference requests.

Usage:
    python scripts/check_model.py --model half_plus_three
    python scripts/check_model.py --host 192.168.1.10 --port 8501 --model resnet
    python scripts/check_model.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.serving_client import TFServingRESTClient
from src.parsing.response_parser import ResponseParser

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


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
    parser.add_argument(
        "--timeout", type=float, default=10.0, help="Request timeout in seconds"
    )
    args = parser.parse_args()

    response_parser = ResponseParser()

    with TFServingRESTClient(args.host, args.port, args.timeout) as client:
        # Check status
        logger.info("Checking status of model '%s'...", args.model)
        try:
            status = client.get_model_status(args.model, args.version, args.label)
            versions = response_parser.parse_model_status(status)
            for v in versions:
                state = v.get("state", "UNKNOWN")
                ver = v.get("version", "?")
                err = v.get("status", {}).get("error_code", "OK")
                logger.info("  Version %s: %s (status: %s)", ver, state, err)

            if response_parser.is_model_available(status):
                logger.info("Model is AVAILABLE.")
            else:
                logger.warning("No version is currently AVAILABLE.")
        except Exception as e:
            logger.error("Failed to get model status: %s", e)
            sys.exit(1)

        # Get metadata
        logger.info("Fetching metadata for model '%s'...", args.model)
        try:
            metadata = client.get_model_metadata(args.model, args.version, args.label)
            model_spec = metadata.get("model_spec", {})
            logger.info("  Name: %s", model_spec.get("name", "?"))
            logger.info("  Version: %s", model_spec.get("version", "?"))

            sig_defs = (
                metadata.get("metadata", {})
                .get("signature_def", {})
                .get("signature_def", {})
            )
            if sig_defs:
                for sig_name, sig_def in sig_defs.items():
                    inputs = sig_def.get("inputs", {})
                    outputs = sig_def.get("outputs", {})
                    logger.info("  Signature: '%s'", sig_name)
                    for inp_name, inp_info in inputs.items():
                        dtype = inp_info.get("dtype", "?")
                        shape = inp_info.get("tensor_shape", {})
                        logger.info("    Input  '%s': dtype=%s, shape=%s", inp_name, dtype, shape)
                    for out_name, out_info in outputs.items():
                        dtype = out_info.get("dtype", "?")
                        shape = out_info.get("tensor_shape", {})
                        logger.info("    Output '%s': dtype=%s, shape=%s", out_name, dtype, shape)
        except Exception as e:
            logger.warning("Failed to get metadata: %s", e)


if __name__ == "__main__":
    main()

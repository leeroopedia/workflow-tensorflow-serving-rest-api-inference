#!/usr/bin/env python3
"""Run an end-to-end REST API inference workflow against TensorFlow Serving.

Walks through the complete workflow:
  1. Check model status to verify the server is ready
  2. Retrieve model metadata to inspect signatures
  3. Format the request payload
  4. Send an inference (predict) request
  5. Parse and display the response

Usage:
    python scripts/run_inference.py --config config/serving_config.yaml
    python scripts/run_inference.py --host localhost --port 8501 --model half_plus_three
    python scripts/run_inference.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

# Add project root to path so we can import src modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.serving_client import TFServingRESTClient
from src.payload.formatter import PayloadFormatter
from src.parsing.response_parser import ResponseParser

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Parsed config dict.
    """
    path = Path(config_path)
    if not path.exists():
        logger.warning("Config file not found: %s. Using defaults.", config_path)
        return {}
    with open(path) as f:
        return yaml.safe_load(f)


def run_workflow(
    host: str,
    port: int,
    model_name: str,
    input_data: Any,
    version: Optional[int] = None,
    label: Optional[str] = None,
    signature_name: Optional[str] = None,
    request_format: str = "row",
    timeout: float = 10.0,
) -> None:
    """Execute the full REST API inference workflow.

    Args:
        host: TF Serving host.
        port: TF Serving REST API port.
        model_name: Name of the model to query.
        input_data: Input data for inference (Python object, will be JSON-serialized).
        version: Optional model version.
        label: Optional version label.
        signature_name: Optional signature name.
        request_format: "row" for instances format, "columnar" for inputs format.
        timeout: HTTP request timeout in seconds.
    """
    formatter = PayloadFormatter()
    parser = ResponseParser()

    with TFServingRESTClient(host, port, timeout) as client:
        # Step 1: Check model status
        logger.info("Step 1: Checking model status...")
        try:
            status = client.get_model_status(model_name, version, label)
            status_entries = parser.parse_model_status(status)
            for entry in status_entries:
                logger.info(
                    "  Version %s: state=%s, status=%s",
                    entry.get("version", "?"),
                    entry.get("state", "?"),
                    entry.get("status", {}).get("error_code", "?"),
                )
            if not parser.is_model_available(status):
                logger.error("No model version is AVAILABLE. Aborting.")
                sys.exit(1)
        except Exception as e:
            logger.error("Failed to get model status: %s", e)
            logger.info("Continuing anyway (server may not support status endpoint)...")

        # Step 2: Retrieve model metadata
        logger.info("Step 2: Retrieving model metadata...")
        try:
            metadata = client.get_model_metadata(model_name, version, label)
            model_spec = metadata.get("model_spec", {})
            logger.info(
                "  Model: %s, version: %s",
                model_spec.get("name", "?"),
                model_spec.get("version", "?"),
            )
            sig_defs = metadata.get("metadata", {}).get("signature_def", {})
            if sig_defs:
                sig_map = sig_defs.get("signature_def", {})
                logger.info("  Available signatures: %s", list(sig_map.keys()))
        except Exception as e:
            logger.warning("Failed to get model metadata: %s", e)

        # Step 3: Format request payload
        logger.info("Step 3: Formatting request payload (%s format)...", request_format)
        if request_format == "columnar":
            payload = formatter.columnar_format(input_data, signature_name)
        else:
            payload = formatter.row_format(input_data, signature_name)
        logger.info("  Payload keys: %s", list(payload.keys()))

        # Step 4: Send inference request
        logger.info("Step 4: Sending predict request...")
        response = client.predict(model_name, payload, version, label)

        # Step 5: Parse the response
        logger.info("Step 5: Parsing response...")
        predictions = parser.parse_predict(response)

        if isinstance(predictions, list):
            logger.info("  Received %d prediction(s)", len(predictions))
            for i, pred in enumerate(predictions):
                if isinstance(pred, (int, float)):
                    logger.info("  [%d] = %s", i, pred)
                elif isinstance(pred, list) and len(pred) > 10:
                    logger.info(
                        "  [%d] = tensor with %d values (showing first 5: %s)",
                        i,
                        len(pred),
                        pred[:5],
                    )
                else:
                    logger.info("  [%d] = %s", i, pred)
        else:
            logger.info("  Response (columnar): %s", json.dumps(predictions)[:200])

    logger.info("Workflow completed successfully.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: config/serving_config.yaml)",
    )
    parser.add_argument("--host", type=str, default=None, help="TF Serving host")
    parser.add_argument("--port", type=int, default=None, help="TF Serving REST port")
    parser.add_argument("--model", type=str, default=None, help="Model name")
    parser.add_argument(
        "--version", type=int, default=None, help="Model version (optional)"
    )
    parser.add_argument(
        "--label", type=str, default=None, help="Version label (optional)"
    )
    parser.add_argument(
        "--signature", type=str, default=None, help="Signature name (optional)"
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["row", "columnar"],
        default=None,
        help="Request format: row (instances) or columnar (inputs)",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help='JSON string with input data (e.g., \'[1.0, 2.0, 5.0]\')',
    )
    parser.add_argument(
        "--timeout", type=float, default=None, help="Request timeout in seconds"
    )
    args = parser.parse_args()

    # Load config file if provided or use default
    config_path = args.config or "config/serving_config.yaml"
    config = load_config(config_path)

    # CLI args override config file values
    server_cfg = config.get("server", {})
    model_cfg = config.get("model", {})
    infer_cfg = config.get("inference", {})

    host = args.host or server_cfg.get("host", "localhost")
    port = args.port or server_cfg.get("port", 8501)
    model_name = args.model or model_cfg.get("name", "half_plus_three")
    version = args.version or model_cfg.get("version")
    label = args.label or model_cfg.get("label")
    signature_name = args.signature or model_cfg.get("signature_name")
    request_format = args.format or infer_cfg.get("format", "row")
    timeout = args.timeout or server_cfg.get("timeout", 10.0)

    # Parse input data
    if args.input:
        input_data = json.loads(args.input)
    else:
        # Default example input for the half_plus_three model
        input_data = [1.0, 2.0, 5.0]
        logger.info(
            "No --input provided. Using default: %s (for half_plus_three model)",
            input_data,
        )

    run_workflow(
        host=host,
        port=port,
        model_name=model_name,
        input_data=input_data,
        version=version,
        label=label,
        signature_name=signature_name,
        request_format=request_format,
        timeout=timeout,
    )


if __name__ == "__main__":
    main()

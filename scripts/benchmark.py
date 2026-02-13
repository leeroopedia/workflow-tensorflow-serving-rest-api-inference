#!/usr/bin/env python3
"""Benchmark inference latency against a TensorFlow Serving REST endpoint.

Sends a configurable number of warmup and benchmark requests, then reports
average and percentile latency statistics.

Usage:
    python scripts/benchmark.py --model half_plus_three --input '[1.0, 2.0, 5.0]'
    python scripts/benchmark.py --config config/serving_config.yaml
    python scripts/benchmark.py --help
"""

import argparse
import json
import logging
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.serving_client import TFServingRESTClient
from src.payload.formatter import PayloadFormatter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_benchmark(
    host: str,
    port: int,
    model_name: str,
    payload: Dict[str, Any],
    version: Optional[int] = None,
    label: Optional[str] = None,
    warmup_requests: int = 3,
    benchmark_requests: int = 10,
    timeout: float = 10.0,
) -> None:
    """Run benchmark against TF Serving predict endpoint.

    Args:
        host: Server host.
        port: Server REST port.
        model_name: Name of the model.
        payload: Formatted request payload.
        version: Optional model version.
        label: Optional version label.
        warmup_requests: Number of warmup requests to discard.
        benchmark_requests: Number of timed requests.
        timeout: HTTP timeout in seconds.
    """
    with TFServingRESTClient(host, port, timeout) as client:
        # Warmup phase
        logger.info("Warmup: sending %d requests...", warmup_requests)
        for i in range(warmup_requests):
            try:
                client.predict(model_name, payload, version, label)
            except Exception as e:
                logger.error("Warmup request %d failed: %s", i + 1, e)
                sys.exit(1)

        # Benchmark phase
        logger.info("Benchmark: sending %d requests...", benchmark_requests)
        latencies_ms: List[float] = []

        for i in range(benchmark_requests):
            start = time.perf_counter()
            try:
                client.predict(model_name, payload, version, label)
            except Exception as e:
                logger.error("Benchmark request %d failed: %s", i + 1, e)
                continue
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies_ms.append(elapsed_ms)

        if not latencies_ms:
            logger.error("All benchmark requests failed.")
            sys.exit(1)

        # Report results
        latencies_ms.sort()
        avg = statistics.mean(latencies_ms)
        median = statistics.median(latencies_ms)
        p90 = latencies_ms[int(len(latencies_ms) * 0.9)]
        p99 = latencies_ms[min(int(len(latencies_ms) * 0.99), len(latencies_ms) - 1)]
        min_lat = latencies_ms[0]
        max_lat = latencies_ms[-1]

        logger.info("=== Benchmark Results ===")
        logger.info("  Requests:  %d successful / %d total", len(latencies_ms), benchmark_requests)
        logger.info("  Average:   %.2f ms", avg)
        logger.info("  Median:    %.2f ms", median)
        logger.info("  p90:       %.2f ms", p90)
        logger.info("  p99:       %.2f ms", p99)
        logger.info("  Min:       %.2f ms", min_lat)
        logger.info("  Max:       %.2f ms", max_lat)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None, help="YAML config path")
    parser.add_argument("--host", type=str, default=None, help="TF Serving host")
    parser.add_argument("--port", type=int, default=None, help="TF Serving REST port")
    parser.add_argument("--model", type=str, default=None, help="Model name")
    parser.add_argument("--version", type=int, default=None, help="Model version")
    parser.add_argument("--label", type=str, default=None, help="Version label")
    parser.add_argument("--signature", type=str, default=None, help="Signature name")
    parser.add_argument(
        "--format",
        type=str,
        choices=["row", "columnar"],
        default=None,
        help="Request format",
    )
    parser.add_argument("--input", type=str, default=None, help="JSON input data")
    parser.add_argument("--warmup", type=int, default=None, help="Warmup request count")
    parser.add_argument(
        "--requests", type=int, default=None, help="Benchmark request count"
    )
    parser.add_argument("--timeout", type=float, default=None, help="Timeout seconds")
    args = parser.parse_args()

    # Load config
    config_path = args.config or "config/serving_config.yaml"
    config: Dict[str, Any] = {}
    path = Path(config_path)
    if path.exists():
        with open(path) as f:
            config = yaml.safe_load(f) or {}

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
    warmup = args.warmup if args.warmup is not None else infer_cfg.get("warmup_requests", 3)
    num_requests = args.requests if args.requests is not None else infer_cfg.get("benchmark_requests", 10)
    timeout = args.timeout or server_cfg.get("timeout", 10.0)

    # Build payload
    if args.input:
        input_data = json.loads(args.input)
    else:
        input_data = [1.0, 2.0, 5.0]
        logger.info("No --input provided. Using default: %s", input_data)

    formatter = PayloadFormatter()
    if request_format == "columnar":
        payload = formatter.columnar_format(input_data, signature_name)
    else:
        payload = formatter.row_format(input_data, signature_name)

    run_benchmark(
        host=host,
        port=port,
        model_name=model_name,
        payload=payload,
        version=version,
        label=label,
        warmup_requests=warmup,
        benchmark_requests=num_requests,
        timeout=timeout,
    )


if __name__ == "__main__":
    main()

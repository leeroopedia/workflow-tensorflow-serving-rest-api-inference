# TensorFlow Serving REST API Inference

> Make inference requests to TensorFlow Serving models using the HTTP/REST API with JSON payloads.

## Overview

### What is this?

A Python client workflow for sending inference requests to [TensorFlow Serving](https://www.tensorflow.org/tfx/guide/serving) via its REST API. It covers the complete interaction lifecycle: verifying the model is loaded, formatting request payloads, sending predictions, and parsing responses.

### Why use this?

TensorFlow Serving exposes both gRPC and REST endpoints. While gRPC offers lower latency, the REST API provides broader compatibility -- any HTTP client (Python, JavaScript, curl) can interact with it without protobuf tooling. This workflow provides a structured Python client that handles payload formatting, base64 encoding for images, and response parsing so you can focus on your application logic rather than API plumbing.

### When to use this?

Use this workflow when you have a TensorFlow model deployed via TensorFlow Serving and need to:

- Send inference requests from a web application or microservice
- Work in environments where protobuf/gRPC tooling is unavailable
- Quickly test and benchmark a deployed model
- Build client-side integrations against the TF Serving REST API

**Example use cases:**
- Sending image classification requests to a ResNet model from a web backend
- Querying a text model from a service that only supports HTTP
- Benchmarking inference latency for capacity planning
- Verifying model deployment by checking status and metadata endpoints

---

## Quick Start

### Prerequisites

- Python 3.10+
- A running TensorFlow Serving instance with a loaded model
- Docker (optional, for running TF Serving locally)

### Start a local TensorFlow Serving instance (optional)

```bash
# Pull the TF Serving image
docker pull tensorflow/serving:latest

# Clone the TF Serving repo for the example model
mkdir -p /tmp/tfserving && cd /tmp/tfserving
git clone --depth=1 https://github.com/tensorflow/serving

# Start serving the half_plus_three toy model
docker run --rm -p 8501:8501 \
  --mount type=bind,source=$(pwd),target=$(pwd) \
  -e MODEL_BASE_PATH=$(pwd)/serving/tensorflow_serving/servables/tensorflow/testdata \
  -e MODEL_NAME=saved_model_half_plus_three \
  -t tensorflow/serving:latest
```

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-tensorflow-serving-rest-api-inference.git
cd workflow-tensorflow-serving-rest-api-inference
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full inference workflow (uses half_plus_three defaults)
python scripts/run_inference.py

# Check if a model is loaded and inspect its signatures
python scripts/check_model.py --model saved_model_half_plus_three

# Send a predict request with custom input
python scripts/run_inference.py --model saved_model_half_plus_three --input '[1.0, 2.0, 5.0]'

# Benchmark inference latency
python scripts/benchmark.py --model saved_model_half_plus_three --requests 100
```

---

## Project Structure

```
workflow-tensorflow-serving-rest-api-inference/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── serving_config.yaml        # Server, model, and inference settings
├── src/
│   ├── __init__.py
│   ├── client/
│   │   ├── __init__.py
│   │   └── serving_client.py      # HTTP client for TF Serving REST API
│   ├── payload/
│   │   ├── __init__.py
│   │   └── formatter.py           # Request payload construction
│   └── parsing/
│       ├── __init__.py
│       └── response_parser.py     # Response extraction and interpretation
├── scripts/
│   ├── run_inference.py           # End-to-end inference workflow
│   ├── check_model.py            # Model status and metadata inspector
│   ├── benchmark.py              # Latency benchmarking tool
│   └── image_inference.py        # Image-based inference (ResNet, etc.)
├── examples/
│   └── predict_half_plus_three.sh # curl-based example using the toy model
└── tests/
    ├── __init__.py
    ├── test_payload_formatter.py
    └── test_response_parser.py
```

**Why this structure?** The code is organized around the three core responsibilities of a REST API client workflow: **client** (HTTP communication), **payload** (request formatting), and **parsing** (response interpretation). This mirrors the workflow steps and keeps each concern independently testable. Scripts in `scripts/` serve as entry points for different use cases.

---

## Configuration

All settings can be provided via the YAML config file, CLI arguments, or both (CLI overrides config).

### Config File

Edit `config/serving_config.yaml`:

```yaml
server:
  host: "localhost"
  port: 8501
  timeout: 10.0

model:
  name: "half_plus_three"
  version: null        # null = latest
  label: null          # e.g., "stable", "canary"
  signature_name: null # null = default signature

inference:
  format: "row"        # "row" or "columnar"
  warmup_requests: 3
  benchmark_requests: 10
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `server.host` | TF Serving hostname | `localhost` |
| `server.port` | REST API port | `8501` |
| `server.timeout` | HTTP timeout (seconds) | `10.0` |
| `model.name` | Model name in TF Serving | `half_plus_three` |
| `model.version` | Specific version number | `null` (latest) |
| `model.label` | Version label | `null` |
| `inference.format` | `row` (instances) or `columnar` (inputs) | `row` |

---

## Detailed Usage

### Step-by-Step Workflow

The REST API inference workflow follows five steps, matching TensorFlow Serving's request lifecycle:

**Step 1 -- Start Server with REST Endpoint**
TensorFlow Serving exposes REST on port 8501 by default in Docker. When running the binary directly, pass `--rest_api_port=8501`.

**Step 2 -- Query Model Status and Metadata**
```bash
python scripts/check_model.py --model my_model
```
This calls `GET /v1/models/{name}` and `GET /v1/models/{name}/metadata` to verify the model is loaded and discover available signatures.

**Step 3 -- Format the Request Payload**
Two formats are supported:
- **Row format** (`instances`): Each element in the list is one input example. All inputs must share the same batch dimension.
  ```json
  {"instances": [1.0, 2.0, 5.0]}
  ```
- **Columnar format** (`inputs`): Inputs are specified as named tensors. Inputs may have different batch sizes.
  ```json
  {"inputs": {"tag": ["foo", "bar"], "signal": [[1,2,3], [4,5,6]]}}
  ```

For binary data (e.g., images), use base64 encoding:
```json
{"instances": [{"b64": "aW1hZ2UgYnl0ZXM="}]}
```

**Step 4 -- Send Inference Request**
```bash
python scripts/run_inference.py --model my_model --input '[1.0, 2.0, 5.0]'
```
This POSTs to `POST /v1/models/{name}:predict`. Classify (`:classify`) and regress (`:regress`) endpoints are also supported via the Python API.

**Step 5 -- Parse the Response**
- Row-format requests produce `{"predictions": [...]}`.
- Columnar-format requests produce `{"outputs": {...}}`.
- Errors produce `{"error": "message"}`.

### Image Inference

```bash
# Using normalized tensor encoding (default)
python scripts/image_inference.py --model resnet --image cat.jpg

# Using base64-encoded JPEG
python scripts/image_inference.py --model resnet --image cat.jpg --encoding base64

# Using a URL
python scripts/image_inference.py --model resnet \
  --image-url https://tensorflow.org/images/blogs/serving/cat.jpg
```

### Programmatic Usage

```python
from src.client import TFServingRESTClient
from src.payload import PayloadFormatter
from src.parsing import ResponseParser

formatter = PayloadFormatter()
parser = ResponseParser()

with TFServingRESTClient("localhost", 8501) as client:
    # Check status
    status = client.get_model_status("my_model")
    assert parser.is_model_available(status)

    # Predict
    payload = formatter.row_format([1.0, 2.0, 5.0])
    response = client.predict("my_model", payload)
    predictions = parser.parse_predict(response)
    print(predictions)  # [3.5, 4.0, 5.5]
```

### REST API Endpoints Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/v1/models/{name}` | Model status (all versions) |
| `GET` | `/v1/models/{name}/versions/{ver}` | Status of specific version |
| `GET` | `/v1/models/{name}/labels/{label}` | Status by version label |
| `GET` | `/v1/models/{name}/metadata` | Model metadata and signatures |
| `POST` | `/v1/models/{name}:predict` | Predict inference |
| `POST` | `/v1/models/{name}:classify` | Classification inference |
| `POST` | `/v1/models/{name}:regress` | Regression inference |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. Format with:

```bash
pip install black
black src/ scripts/ tests/
```

---

## References

- [TensorFlow Serving REST API Documentation](https://www.tensorflow.org/tfx/serving/api_rest)
- [TensorFlow Serving GitHub Repository](https://github.com/tensorflow/serving)
- [TF Serving Docker Guide](https://www.tensorflow.org/tfx/serving/docker)
- [SignatureDef Reference](https://www.tensorflow.org/tfx/serving/signature_defs)

---

## License

Apache License 2.0

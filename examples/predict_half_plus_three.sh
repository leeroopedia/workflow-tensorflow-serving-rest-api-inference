#!/usr/bin/env bash
# Quick-start example: predict using the half_plus_three toy model.
#
# Prerequisites:
#   docker pull tensorflow/serving:latest
#   docker run --rm -p 8501:8501 \
#     --mount type=bind,source=/path/to/serving,target=/models/serving \
#     -e MODEL_BASE_PATH=/models/serving/tensorflow_serving/servables/tensorflow/testdata \
#     -e MODEL_NAME=saved_model_half_plus_three \
#     -t tensorflow/serving:latest
#
# This script uses curl to demonstrate the raw REST API calls.

set -euo pipefail

SERVER="http://localhost:8501"
MODEL="saved_model_half_plus_three"

echo "=== Step 1: Check model status ==="
curl -s "${SERVER}/v1/models/${MODEL}" | python3 -m json.tool

echo ""
echo "=== Step 2: Get model metadata ==="
curl -s "${SERVER}/v1/models/${MODEL}/metadata" | python3 -m json.tool

echo ""
echo "=== Step 3: Predict (row format) ==="
curl -s -d '{"instances": [1.0, 2.0, 5.0]}' \
  -X POST "${SERVER}/v1/models/${MODEL}:predict" | python3 -m json.tool

echo ""
echo "=== Step 4: Predict (columnar format) ==="
curl -s -d '{"inputs": [1.0, 2.0, 5.0]}' \
  -X POST "${SERVER}/v1/models/${MODEL}:predict" | python3 -m json.tool

echo ""
echo "=== Step 5: Regress ==="
curl -s -d '{"signature_name": "tensorflow/serving/regress", "examples": [{"x": 1.0}, {"x": 2.0}]}' \
  -X POST "${SERVER}/v1/models/${MODEL}:regress" | python3 -m json.tool

echo ""
echo "Done."

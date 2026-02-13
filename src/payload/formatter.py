"""Request payload formatting for TensorFlow Serving REST API.

Constructs JSON payloads in the formats accepted by TensorFlow Serving:
- Row format (``instances`` key) for predict requests
- Columnar format (``inputs`` key) for predict requests
- Examples format for classify/regress requests
- Base64 encoding for binary data

Reference:
    https://www.tensorflow.org/tfx/serving/api_rest#predict_api
"""

import base64
import logging
from typing import Any, Dict, List, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)


class PayloadFormatter:
    """Builds JSON request payloads for TensorFlow Serving REST API.

    Example::

        formatter = PayloadFormatter()

        # Single-input row format
        payload = formatter.row_format([1.0, 2.0, 5.0])

        # Multi-input row format
        payload = formatter.row_format([
            {"tag": "foo", "signal": [1, 2, 3]},
            {"tag": "bar", "signal": [4, 5, 6]},
        ])

        # Columnar format
        payload = formatter.columnar_format({
            "tag": ["foo", "bar"],
            "signal": [[1, 2, 3], [4, 5, 6]],
        })
    """

    @staticmethod
    def row_format(
        instances: Union[List[Any], Any],
        signature_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a predict payload in row format (``instances`` key).

        All named inputs must share the same 0th dimension (batch size).

        Args:
            instances: A list of input instances. Each element can be a scalar,
                a nested list (single-input models), or a dict mapping input
                names to values (multi-input models).
            signature_name: Optional serving signature name.

        Returns:
            JSON-serializable dict ready to send to the predict endpoint.
        """
        payload: Dict[str, Any] = {"instances": instances}
        if signature_name:
            payload["signature_name"] = signature_name
        return payload

    @staticmethod
    def columnar_format(
        inputs: Union[Dict[str, Any], List[Any], Any],
        signature_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a predict payload in columnar format (``inputs`` key).

        Named inputs may have different 0th dimensions.

        Args:
            inputs: A single tensor value, or a dict mapping input names to
                tensor values. Tensors are expressed in natural nested form.
            signature_name: Optional serving signature name.

        Returns:
            JSON-serializable dict ready to send to the predict endpoint.
        """
        payload: Dict[str, Any] = {"inputs": inputs}
        if signature_name:
            payload["signature_name"] = signature_name
        return payload

    @staticmethod
    def classify_format(
        examples: List[Dict[str, Any]],
        signature_name: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build a classify request payload.

        Args:
            examples: List of example dicts, each mapping feature names to values.
            signature_name: Optional serving signature name.
            context: Optional shared context features (must not overlap with
                features in individual examples).

        Returns:
            JSON-serializable dict ready to send to the classify endpoint.
        """
        payload: Dict[str, Any] = {"examples": examples}
        if signature_name:
            payload["signature_name"] = signature_name
        if context:
            payload["context"] = context
        return payload

    @staticmethod
    def regress_format(
        examples: List[Dict[str, Any]],
        signature_name: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Build a regress request payload.

        Args:
            examples: List of example dicts, each mapping feature names to values.
            signature_name: Optional serving signature name.
            context: Optional shared context features.

        Returns:
            JSON-serializable dict ready to send to the regress endpoint.
        """
        payload: Dict[str, Any] = {"examples": examples}
        if signature_name:
            payload["signature_name"] = signature_name
        if context:
            payload["context"] = context
        return payload

    @staticmethod
    def encode_base64(data: bytes) -> Dict[str, str]:
        """Encode binary data as a base64 JSON object.

        TensorFlow Serving expects binary values (e.g., image bytes) to be
        wrapped in ``{"b64": "<base64_string>"}``.

        Args:
            data: Raw bytes to encode.

        Returns:
            Dict with ``b64`` key containing the base64-encoded string.
        """
        return {"b64": base64.b64encode(data).decode("utf-8")}

    @staticmethod
    def numpy_to_list(arr: np.ndarray) -> Any:
        """Convert a NumPy array to a nested Python list for JSON serialization.

        Args:
            arr: NumPy array of any shape.

        Returns:
            Nested Python list with native Python scalar types.
        """
        return arr.tolist()

    @classmethod
    def image_to_row_payload(
        cls,
        image_bytes_list: List[bytes],
        signature_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a row-format payload from a list of raw image byte strings.

        Each image is base64-encoded per TensorFlow Serving conventions.

        Args:
            image_bytes_list: List of raw image bytes (e.g., JPEG content).
            signature_name: Optional serving signature name.

        Returns:
            JSON-serializable predict payload with base64-encoded images.
        """
        instances = [cls.encode_base64(img) for img in image_bytes_list]
        return cls.row_format(instances, signature_name)

    @classmethod
    def image_to_tensor_payload(
        cls,
        images: List[np.ndarray],
        signature_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a row-format payload from preprocessed image arrays.

        Args:
            images: List of NumPy arrays, each with shape (H, W, C) and
                values typically normalized to [0, 1].
            signature_name: Optional serving signature name.

        Returns:
            JSON-serializable predict payload with tensor data.
        """
        instances = [cls.numpy_to_list(img) for img in images]
        return cls.row_format(instances, signature_name)

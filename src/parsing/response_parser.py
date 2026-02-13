"""Response parsing for TensorFlow Serving REST API.

Extracts and interprets results from TensorFlow Serving JSON responses,
handling predict, classify, and regress response formats, as well as
error responses.

Reference:
    https://www.tensorflow.org/tfx/serving/api_rest
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)


class ResponseParser:
    """Parses JSON responses from TensorFlow Serving REST API.

    Example::

        parser = ResponseParser()

        # Parse a predict response
        predictions = parser.parse_predict(response_json)

        # Get the top prediction class
        top_class = parser.get_top_prediction(predictions[0])
    """

    @staticmethod
    def parse_predict(response: Dict[str, Any]) -> Any:
        """Extract predictions from a predict response.

        Handles both row-format (``predictions`` key) and columnar-format
        (``outputs`` key) responses.

        Args:
            response: Parsed JSON response dict from the predict endpoint.

        Returns:
            The predictions value -- either a list (row format) or a dict/value
            (columnar format).

        Raises:
            ValueError: If the response contains an error or unrecognized format.
        """
        if "error" in response:
            raise ValueError(f"Server returned error: {response['error']}")

        if "predictions" in response:
            return response["predictions"]
        elif "outputs" in response:
            return response["outputs"]
        else:
            raise ValueError(
                f"Unrecognized predict response format. Keys: {list(response.keys())}"
            )

    @staticmethod
    def parse_classify(response: Dict[str, Any]) -> List[List[Tuple[str, float]]]:
        """Extract classification results from a classify response.

        Args:
            response: Parsed JSON response dict from the classify endpoint.

        Returns:
            List of results per example, where each result is a list of
            ``(label, score)`` tuples.

        Raises:
            ValueError: If the response contains an error or unrecognized format.
        """
        if "error" in response:
            raise ValueError(f"Server returned error: {response['error']}")

        if "result" not in response:
            raise ValueError(
                f"Unrecognized classify response format. Keys: {list(response.keys())}"
            )

        results = []
        for example_result in response["result"]:
            pairs = [(label, score) for label, score in example_result]
            results.append(pairs)
        return results

    @staticmethod
    def parse_regress(response: Dict[str, Any]) -> List[float]:
        """Extract regression values from a regress response.

        Args:
            response: Parsed JSON response dict from the regress endpoint.

        Returns:
            List of regression values, one per example.

        Raises:
            ValueError: If the response contains an error or unrecognized format.
        """
        if "error" in response:
            raise ValueError(f"Server returned error: {response['error']}")

        if "result" not in response:
            raise ValueError(
                f"Unrecognized regress response format. Keys: {list(response.keys())}"
            )

        return response["result"]

    @staticmethod
    def parse_model_status(response: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract version status entries from a model status response.

        Args:
            response: Parsed JSON response dict from the model status endpoint.

        Returns:
            List of version status dicts, each with ``version``, ``state``,
            and ``status`` fields.

        Raises:
            ValueError: If the response contains an error or unrecognized format.
        """
        if "error" in response:
            raise ValueError(f"Server returned error: {response['error']}")

        if "model_version_status" not in response:
            raise ValueError(
                f"Unrecognized status response format. Keys: {list(response.keys())}"
            )

        return response["model_version_status"]

    @staticmethod
    def is_model_available(status_response: Dict[str, Any]) -> bool:
        """Check whether at least one model version is in AVAILABLE state.

        Args:
            status_response: Parsed JSON from the model status endpoint.

        Returns:
            True if any version has state ``AVAILABLE``.
        """
        try:
            versions = status_response.get("model_version_status", [])
            return any(v.get("state") == "AVAILABLE" for v in versions)
        except (TypeError, KeyError):
            return False

    @staticmethod
    def get_top_prediction(
        prediction: Union[List[float], Dict[str, List[float]]],
        output_key: Optional[str] = None,
    ) -> Tuple[int, float]:
        """Find the top predicted class index and its score.

        Args:
            prediction: A single prediction — either a flat list of scores
                or a dict mapping output names to score lists.
            output_key: If prediction is a dict, the key to extract scores from.

        Returns:
            Tuple of ``(class_index, score)`` for the highest-scoring class.
        """
        if isinstance(prediction, dict):
            if output_key is None:
                # Use the first (or only) output key
                output_key = next(iter(prediction))
            scores = prediction[output_key]
        else:
            scores = prediction

        arr = np.array(scores)
        idx = int(np.argmax(arr))
        return idx, float(arr[idx])

    @staticmethod
    def predictions_to_numpy(predictions: List[Any]) -> np.ndarray:
        """Convert a list of predictions to a NumPy array.

        Args:
            predictions: List of prediction values from a row-format response.

        Returns:
            NumPy array with shape ``(batch_size, ...)``.
        """
        return np.array(predictions)

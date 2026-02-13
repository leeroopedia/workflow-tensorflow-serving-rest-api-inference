"""HTTP client for TensorFlow Serving REST API.

Handles communication with TensorFlow Serving's REST endpoints, including
model status queries, metadata retrieval, and inference requests (predict,
classify, regress).

Reference:
    TensorFlow Serving REST API docs:
    https://www.tensorflow.org/tfx/serving/api_rest
"""

import logging
from typing import Any, Dict, List, Optional, Union

import requests

logger = logging.getLogger(__name__)


class TFServingRESTClient:
    """Client for interacting with TensorFlow Serving via REST API.

    Args:
        host: Server hostname or IP address.
        port: REST API port (default 8501 for Docker deployments).
        timeout: Request timeout in seconds.

    Example::

        client = TFServingRESTClient("localhost", 8501)
        status = client.get_model_status("my_model")
        result = client.predict("my_model", {"instances": [[1.0, 2.0]]})
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 8501,
        timeout: float = 10.0,
    ) -> None:
        self.base_url = f"http://{host}:{port}"
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update({"Content-Type": "application/json"})

    def _build_model_url(
        self,
        model_name: str,
        version: Optional[int] = None,
        label: Optional[str] = None,
    ) -> str:
        """Build the base URL path for a model endpoint.

        Args:
            model_name: Name of the model in TensorFlow Serving.
            version: Specific model version number.
            label: Version label (e.g., "stable", "canary").

        Returns:
            URL path string like ``/v1/models/my_model/versions/1``.
        """
        url = f"{self.base_url}/v1/models/{model_name}"
        if version is not None:
            url += f"/versions/{version}"
        elif label is not None:
            url += f"/labels/{label}"
        return url

    def get_model_status(
        self,
        model_name: str,
        version: Optional[int] = None,
        label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Query the status of a model.

        Calls ``GET /v1/models/{model_name}[/versions/{version}|/labels/{label}]``.

        Args:
            model_name: Name of the model.
            version: Optional specific version to query.
            label: Optional version label to query.

        Returns:
            Parsed JSON response with ``model_version_status`` list.

        Raises:
            requests.HTTPError: If the server returns an error status code.
        """
        url = self._build_model_url(model_name, version, label)
        logger.info("Querying model status: GET %s", url)

        response = self._session.get(url, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def get_model_metadata(
        self,
        model_name: str,
        version: Optional[int] = None,
        label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Retrieve metadata for a model, including signature definitions.

        Calls ``GET /v1/models/{model_name}[/versions/{version}|/labels/{label}]/metadata``.

        Args:
            model_name: Name of the model.
            version: Optional specific version.
            label: Optional version label.

        Returns:
            Parsed JSON response with model metadata and signatures.

        Raises:
            requests.HTTPError: If the server returns an error status code.
        """
        url = self._build_model_url(model_name, version, label) + "/metadata"
        logger.info("Querying model metadata: GET %s", url)

        response = self._session.get(url, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def predict(
        self,
        model_name: str,
        payload: Dict[str, Any],
        version: Optional[int] = None,
        label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Send a predict inference request.

        Calls ``POST /v1/models/{model_name}:predict``.

        Args:
            model_name: Name of the model.
            payload: JSON-serializable dict with ``instances`` or ``inputs`` key.
            version: Optional specific version.
            label: Optional version label.

        Returns:
            Parsed JSON response with ``predictions`` or ``outputs``.

        Raises:
            requests.HTTPError: If the server returns an error status code.
        """
        url = self._build_model_url(model_name, version, label) + ":predict"
        logger.info("Sending predict request: POST %s", url)

        response = self._session.post(url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def classify(
        self,
        model_name: str,
        payload: Dict[str, Any],
        version: Optional[int] = None,
        label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Send a classify inference request.

        Calls ``POST /v1/models/{model_name}:classify``.

        Args:
            model_name: Name of the model.
            payload: JSON-serializable dict with ``examples`` key.
            version: Optional specific version.
            label: Optional version label.

        Returns:
            Parsed JSON response with classification ``result``.

        Raises:
            requests.HTTPError: If the server returns an error status code.
        """
        url = self._build_model_url(model_name, version, label) + ":classify"
        logger.info("Sending classify request: POST %s", url)

        response = self._session.post(url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def regress(
        self,
        model_name: str,
        payload: Dict[str, Any],
        version: Optional[int] = None,
        label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Send a regress inference request.

        Calls ``POST /v1/models/{model_name}:regress``.

        Args:
            model_name: Name of the model.
            payload: JSON-serializable dict with ``examples`` key.
            version: Optional specific version.
            label: Optional version label.

        Returns:
            Parsed JSON response with regression ``result``.

        Raises:
            requests.HTTPError: If the server returns an error status code.
        """
        url = self._build_model_url(model_name, version, label) + ":regress"
        logger.info("Sending regress request: POST %s", url)

        response = self._session.post(url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self._session.close()

    def __enter__(self) -> "TFServingRESTClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

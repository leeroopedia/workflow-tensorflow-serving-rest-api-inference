"""Tests for the PayloadFormatter class."""

import base64

import numpy as np

from src.payload.formatter import PayloadFormatter


class TestRowFormat:
    def test_scalar_instances(self) -> None:
        payload = PayloadFormatter.row_format([1.0, 2.0, 5.0])
        assert payload == {"instances": [1.0, 2.0, 5.0]}

    def test_with_signature_name(self) -> None:
        payload = PayloadFormatter.row_format([1.0], signature_name="predict_images")
        assert payload == {"instances": [1.0], "signature_name": "predict_images"}

    def test_multi_input_instances(self) -> None:
        instances = [
            {"tag": "foo", "signal": [1, 2, 3]},
            {"tag": "bar", "signal": [4, 5, 6]},
        ]
        payload = PayloadFormatter.row_format(instances)
        assert payload["instances"] == instances


class TestColumnarFormat:
    def test_dict_inputs(self) -> None:
        inputs = {"tag": ["foo", "bar"], "signal": [[1, 2, 3], [4, 5, 6]]}
        payload = PayloadFormatter.columnar_format(inputs)
        assert payload == {"inputs": inputs}

    def test_single_tensor_input(self) -> None:
        payload = PayloadFormatter.columnar_format([[1, 2], [3, 4]])
        assert payload == {"inputs": [[1, 2], [3, 4]]}


class TestClassifyFormat:
    def test_basic_examples(self) -> None:
        examples = [{"x": 1.0}, {"x": 2.0}]
        payload = PayloadFormatter.classify_format(examples)
        assert payload == {"examples": examples}

    def test_with_context(self) -> None:
        examples = [{"feature": 1.0}]
        context = {"shared_feature": "value"}
        payload = PayloadFormatter.classify_format(
            examples, context=context, signature_name="my_sig"
        )
        assert payload["context"] == context
        assert payload["signature_name"] == "my_sig"


class TestBase64Encoding:
    def test_encode_bytes(self) -> None:
        data = b"hello world"
        result = PayloadFormatter.encode_base64(data)
        assert "b64" in result
        assert base64.b64decode(result["b64"]) == data


class TestNumpyConversion:
    def test_1d_array(self) -> None:
        arr = np.array([1.0, 2.0, 3.0])
        result = PayloadFormatter.numpy_to_list(arr)
        assert result == [1.0, 2.0, 3.0]

    def test_2d_array(self) -> None:
        arr = np.array([[1, 2], [3, 4]])
        result = PayloadFormatter.numpy_to_list(arr)
        assert result == [[1, 2], [3, 4]]

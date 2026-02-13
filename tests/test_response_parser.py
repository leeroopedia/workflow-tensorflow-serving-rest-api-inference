"""Tests for the ResponseParser class."""

import numpy as np
import pytest

from src.parsing.response_parser import ResponseParser


class TestParsePredictRowFormat:
    def test_predictions_key(self) -> None:
        response = {"predictions": [3.5, 4.0, 5.5]}
        result = ResponseParser.parse_predict(response)
        assert result == [3.5, 4.0, 5.5]

    def test_outputs_key(self) -> None:
        response = {"outputs": {"class": [1, 2], "score": [0.9, 0.8]}}
        result = ResponseParser.parse_predict(response)
        assert result == {"class": [1, 2], "score": [0.9, 0.8]}

    def test_error_response(self) -> None:
        response = {"error": "Model not found"}
        with pytest.raises(ValueError, match="Model not found"):
            ResponseParser.parse_predict(response)

    def test_unrecognized_format(self) -> None:
        with pytest.raises(ValueError, match="Unrecognized"):
            ResponseParser.parse_predict({"unexpected": "data"})


class TestParseClassify:
    def test_basic_result(self) -> None:
        response = {"result": [[["cat", 0.9], ["dog", 0.1]]]}
        result = ResponseParser.parse_classify(response)
        assert result == [[("cat", 0.9), ("dog", 0.1)]]


class TestParseRegress:
    def test_basic_result(self) -> None:
        response = {"result": [3.5, 4.0]}
        result = ResponseParser.parse_regress(response)
        assert result == [3.5, 4.0]


class TestModelStatus:
    def test_available_model(self) -> None:
        response = {
            "model_version_status": [
                {"version": "1", "state": "AVAILABLE", "status": {"error_code": "OK"}}
            ]
        }
        assert ResponseParser.is_model_available(response) is True

    def test_loading_model(self) -> None:
        response = {
            "model_version_status": [
                {"version": "1", "state": "LOADING", "status": {"error_code": "OK"}}
            ]
        }
        assert ResponseParser.is_model_available(response) is False

    def test_parse_entries(self) -> None:
        response = {
            "model_version_status": [
                {"version": "1", "state": "AVAILABLE", "status": {"error_code": "OK"}},
                {"version": "2", "state": "LOADING", "status": {"error_code": "OK"}},
            ]
        }
        entries = ResponseParser.parse_model_status(response)
        assert len(entries) == 2


class TestTopPrediction:
    def test_flat_scores(self) -> None:
        idx, score = ResponseParser.get_top_prediction([0.1, 0.7, 0.2])
        assert idx == 1
        assert abs(score - 0.7) < 1e-6

    def test_dict_scores(self) -> None:
        pred = {"classes": [0.1, 0.2, 0.8, 0.05]}
        idx, score = ResponseParser.get_top_prediction(pred, output_key="classes")
        assert idx == 2

    def test_predictions_to_numpy(self) -> None:
        preds = [[1.0, 2.0], [3.0, 4.0]]
        arr = ResponseParser.predictions_to_numpy(preds)
        assert isinstance(arr, np.ndarray)
        assert arr.shape == (2, 2)

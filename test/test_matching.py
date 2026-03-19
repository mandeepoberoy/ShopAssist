"""
tests/test_matching.py
Unit tests for matching.py (LLM calls and CSV reads are mocked).
"""

import json
from unittest.mock import patch, MagicMock
import pandas as pd
import pytest

from shopassist.matching import (
    product_map_layer,
    recommendation_validation,
    initialize_conv_reco,
    compare_laptops_with_user,
)


# ── product_map_layer ────────────────────────────────────────────────────────

@patch("shopassist.matching.get_chat_completions")
def test_product_map_layer_returns_dict(mock_llm):
    mock_llm.return_value = {
        "GPU intensity": "high",
        "Display quality": "medium",
        "Portability": "low",
        "Multitasking": "high",
        "Processing speed": "high",
    }
    result = product_map_layer("Some laptop description")
    assert result["GPU intensity"] == "high"
    assert result["Multitasking"] == "high"


@patch("shopassist.matching.get_chat_completions")
def test_product_map_layer_unwraps_output_key(mock_llm):
    inner = {"GPU intensity": "low", "Display quality": "low",
             "Portability": "high", "Multitasking": "low", "Processing speed": "medium"}
    mock_llm.return_value = {"output": inner}
    result = product_map_layer("Lightweight ultrabook")
    assert result["Portability"] == "high"


# ── recommendation_validation ────────────────────────────────────────────────

def test_recommendation_validation_filters_low_scores():
    data = [
        {"Brand": "A", "Score": 5},
        {"Brand": "B", "Score": 2},
        {"Brand": "C", "Score": 1},
    ]
    result = recommendation_validation(json.dumps(data))
    assert len(result) == 1
    assert result[0]["Brand"] == "A"


def test_recommendation_validation_empty_input():
    result = recommendation_validation(json.dumps([]))
    assert result == []


# ── initialize_conv_reco ────────────────────────────────────────────────────

def test_initialize_conv_reco_structure():
    products = [{"Brand": "Dell", "Model Name": "XPS 15", "Price": 120000, "Score": 4}]
    messages = initialize_conv_reco(products)
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert "Dell" in messages[1]["content"]


# ── compare_laptops_with_user ────────────────────────────────────────────────

@patch("shopassist.matching.dictionary_present")
@patch("shopassist.matching.product_map_layer")
@patch("shopassist.matching.pd.read_csv")
def test_compare_laptops_returns_top3(mock_csv, mock_map, mock_dict):
    mock_csv.return_value = pd.DataFrame({
        "Brand": ["Dell", "Asus", "HP"],
        "Model Name": ["XPS", "ROG", "Pavilion"],
        "Description": ["desc1", "desc2", "desc3"],
        "Price": ["80,000", "90,000", "70,000"],
        "Core": ["i7", "i9", "i5"],
        "Display Size": ["15.6", "15.6", "14"],
    })
    mock_map.return_value = {
        "GPU intensity": "high",
        "Display quality": "high",
        "Portability": "low",
        "Multitasking": "high",
        "Processing speed": "high",
    }
    mock_dict.return_value = mock_map.return_value

    user_req = {
        "GPU intensity": "high",
        "Display quality": "high",
        "Portability": "low",
        "Multitasking": "high",
        "Processing speed": "high",
        "Budget": "100000",
    }

    result_json = compare_laptops_with_user(user_req)
    result = json.loads(result_json)
    assert isinstance(result, list)
    assert len(result) <= 3

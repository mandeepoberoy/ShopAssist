"""Catalog classification and scoring tests (no LLM)."""

from shopassist.catalog import classify_features, recommend, score_laptop
from shopassist.models import Intensity, UserProfile


def test_classify_gaming_laptop():
    features = classify_features(
        "Gaming laptop with Intel Core i9, 32 GB RAM, 16 inch 1920x1080, 2.5 kg, Nvidia GeForce RTX 4070",
        "i9",
    )
    assert features.gpu_intensity is Intensity.high
    assert features.display_quality is Intensity.medium
    assert features.portability is Intensity.medium
    assert features.multitasking is Intensity.high
    assert features.processing_speed is Intensity.high


def test_classify_ultrabook():
    features = classify_features(
        "Ultrabook with Intel Core i7, 16 GB RAM, 13.4 inch 2560x1600 OLED HDR, 1.2 kg, Intel Iris Xe"
    )
    assert features.gpu_intensity is Intensity.medium
    assert features.display_quality is Intensity.high
    assert features.portability is Intensity.high
    assert features.multitasking is Intensity.medium
    assert features.processing_speed is Intensity.high


def test_score_meets_or_exceeds_user_needs():
    profile = UserProfile.model_validate(
        {
            "gpu_intensity": "high",
            "display_quality": "medium",
            "portability": "low",
            "multitasking": "high",
            "processing_speed": "high",
            "budget": 200000,
        }
    )
    features = classify_features(
        "Gaming laptop with Intel Core i9, 32 GB RAM, 16 inch 1920x1080, 2.5 kg, Nvidia GeForce RTX 4070",
        "i9",
    )
    assert score_laptop(features, profile) == 5


def test_recommend_filters_budget_and_returns_top(tmp_path):
    csv_path = tmp_path / "laptops.csv"
    csv_path.write_text(
        "Brand,Model Name,Description,Price,Core,Display Size\n"
        'Cheap,A,"Intel Core i3, 8 GB RAM, 15.6 inch 1366x768, 1.7 kg, Intel UHD",30000,i3,15.6\n'
        'Game,B,"Intel Core i7, 16 GB RAM, 15.6 inch 1920x1080, 2.6 kg, Nvidia GeForce RTX 4050",90000,i7,15.6\n'
        'Ultra,C,"Intel Core i7, 16 GB RAM, 13.4 inch OLED HDR 2560x1600, 1.2 kg, Intel Iris Xe",140000,i7,13.4\n'
    )
    profile = UserProfile.model_validate(
        {
            "gpu_intensity": "high",
            "display_quality": "medium",
            "portability": "low",
            "multitasking": "medium",
            "processing_speed": "high",
            "budget": 100000,
        }
    )
    matches = recommend(profile, path=str(csv_path), limit=3)
    names = [item.display_name() for item in matches]
    assert "Game B" in names
    assert "Ultra C" not in names
    assert all(item.price <= 100000 for item in matches)

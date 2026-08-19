"""Deterministic catalog loading, feature mapping, and scoring."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from .config import settings
from .models import Intensity, LaptopFeatures, LaptopMatch, UserProfile

_SCORE = {Intensity.low: 0, Intensity.medium: 1, Intensity.high: 2}

_REQUIRED_COLUMNS = (
    "Brand",
    "Model Name",
    "Description",
    "Price",
    "Core",
    "Display Size",
)


def _parse_price(value) -> int:
    digits = re.sub(r"[^\d]", "", str(value))
    return int(digits) if digits else 0


def _parse_kg(text: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*kg", text, re.I)
    return float(match.group(1)) if match else None


def _parse_ram_gb(text: str) -> int | None:
    match = re.search(r"(\d+)\s*GB\s*RAM", text, re.I)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)\s*GB", text, re.I)
    return int(match.group(1)) if match else None


def classify_features(description: str, core: str = "") -> LaptopFeatures:
    """Map a laptop description to low/medium/high feature bands without an LLM."""
    text = f"{description} {core}".lower()

    if re.search(r"rtx|geforce|nvidia.*[34567]\d{2}|dedicated gpu", text):
        gpu = Intensity.high
    elif re.search(r"m[123]|radeon|iris|arc", text):
        gpu = Intensity.medium
    else:
        gpu = Intensity.low

    if re.search(r"4k|uhd|retina|oled|hdr|2560|2880|3200", text):
        display = Intensity.high
    elif re.search(r"1920|1080|fhd|full hd", text):
        display = Intensity.medium
    else:
        display = Intensity.low

    weight = _parse_kg(text)
    if weight is None:
        portability = Intensity.medium
    elif weight < 1.51:
        portability = Intensity.high
    elif weight <= 2.51:
        portability = Intensity.medium
    else:
        portability = Intensity.low

    ram = _parse_ram_gb(description)
    if ram is None:
        multitasking = Intensity.medium
    elif ram >= 32:
        multitasking = Intensity.high
    elif ram >= 16:
        multitasking = Intensity.medium
    else:
        multitasking = Intensity.low

    if re.search(r"i[79]|ryzen\s*[79]|ultra\s*[79]|m[23]\s*(pro|max)?", text):
        processing = Intensity.high
    elif re.search(r"i5|ryzen\s*5|ultra\s*5", text):
        processing = Intensity.medium
    else:
        processing = Intensity.low

    return LaptopFeatures(
        gpu_intensity=gpu,
        display_quality=display,
        portability=portability,
        multitasking=multitasking,
        processing_speed=processing,
    )


def score_laptop(features: LaptopFeatures, profile: UserProfile) -> int:
    pairs = (
        (features.gpu_intensity, profile.gpu_intensity),
        (features.display_quality, profile.display_quality),
        (features.portability, profile.portability),
        (features.multitasking, profile.multitasking),
        (features.processing_speed, profile.processing_speed),
    )
    return sum(1 for laptop_val, user_val in pairs if _SCORE[laptop_val] >= _SCORE[user_val])


@lru_cache(maxsize=4)
def load_catalog(path: str | None = None) -> pd.DataFrame:
    csv_path = Path(path or settings.laptop_data_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Laptop catalog not found at {csv_path}. "
            "Place laptop_data.csv in data/ or set LAPTOP_DATA_PATH."
        )
    frame = pd.read_csv(csv_path)
    missing = [col for col in _REQUIRED_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"Catalog is missing columns: {missing}")
    frame = frame.copy()
    frame["Price"] = frame["Price"].map(_parse_price)
    return frame


def recommend(profile: UserProfile, path: str | None = None, limit: int = 3) -> list[LaptopMatch]:
    frame = load_catalog(path)
    in_budget = frame[frame["Price"] <= profile.budget]
    matches: list[LaptopMatch] = []
    for _, row in in_budget.iterrows():
        features = classify_features(str(row["Description"]), str(row["Core"]))
        score = score_laptop(features, profile)
        if score <= settings.min_recommendation_score:
            continue
        brand = str(row["Brand"])
        model_name = str(row["Model Name"])
        display_size = str(row["Display Size"])
        core = str(row["Core"])
        matches.append(
            LaptopMatch(
                brand=brand,
                model_name=model_name,
                description=str(row["Description"]),
                price=int(row["Price"]),
                core=core,
                display_size=display_size,
                score=score,
                search_query=f"{brand} {model_name} {core} {display_size} buy India",
                features=features,
            )
        )
    matches.sort(key=lambda item: (item.score, -item.price), reverse=True)
    return matches[:limit]

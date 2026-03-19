"""
matching.py
Phase 2 – Laptop matching & scoring.

Responsibilities:
  - product_map_layer(): classify a laptop description into the 5 feature dimensions.
  - compare_laptops_with_user(): filter by budget, score each laptop, return top 3 as JSON.
  - recommendation_validation(): filter top 3 by minimum score threshold.
  - initialize_conv_reco(): build the system prompt that presents recommendations to the user.
"""

import json
import pandas as pd
from .llm import get_chat_completions
from .conversation import dictionary_present
from .config import settings

_SCORE_MAP = {"low": 0, "medium": 1, "high": 2}

_LAP_SPEC = {
    "GPU intensity": "(Type of the Graphics Processor)",
    "Display quality": "(Display Type, Screen Resolution, Display Size)",
    "Portability": "(Laptop Weight)",
    "Multitasking": "(RAM Size)",
    "Processing speed": "(CPU Type, Core, Clock Speed)",
}

_ALLOWED = {"low", "medium", "high"}


def product_map_layer(laptop_description: str) -> dict:
    """
    Use GPT to classify a laptop's description into the 5 feature dimensions.

    Args:
        laptop_description: Free-text description from the dataset.

    Returns:
        Dict with keys matching _LAP_SPEC, values in {"low", "medium", "high"}.
    """
    prompt = f"""
    You are a Laptop Specifications Classifier. Extract features from the description and
    classify each into {_ALLOWED} using these rules:

    GPU Intensity:
    - low: integrated or entry-level GPU (Intel UHD, etc.)
    - medium: mid-range dedicated GPU (M1, AMD Radeon, Intel Iris)
    - high: high-end dedicated GPU (Nvidia RTX, etc.)

    Display Quality:
    - low: resolution below Full HD (e.g. 1366×768)
    - medium: Full HD (1920×1080)
    - high: 4K / Retina / HDR

    Portability:
    - high: weight < 1.51 kg
    - medium: weight 1.51–2.51 kg
    - low: weight > 2.51 kg

    Multitasking:
    - low: 8 GB or 12 GB RAM
    - medium: 16 GB RAM
    - high: 32 GB or 64 GB RAM

    Processing Speed:
    - low: Intel Core i3, AMD Ryzen 3
    - medium: Intel Core i5, AMD Ryzen 5
    - high: Intel Core i7, AMD Ryzen 7 or higher

    Example:
    Input: "Dell Inspiron with Intel Core i5 2.4 GHz, 8 GB RAM, 15.6\" 1920×1080, 2.5 kg, Intel UHD"
    Output: {{"GPU intensity":"medium","Display quality":"medium","Portability":"medium",
              "Multitasking":"high","Processing speed":"medium"}}

    ### Values must be ONLY 'low', 'medium', or 'high' — no other text. ###
    """
    input_msg = (
        f"Classify this laptop and return ONLY the JSON dict {list(_LAP_SPEC.keys())}: "
        f"{laptop_description}"
    )
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": input_msg},
    ]
    result = get_chat_completions(messages, json_format=True)
    if "output" in result and isinstance(result["output"], dict):
        return result["output"]
    return result


def compare_laptops_with_user(user_requirements: dict) -> str:
    """
    Filter laptops by budget, score each against user requirements, return top 3 as JSON.

    Args:
        user_requirements: Cleaned profile dict from dictionary_present().

    Returns:
        JSON string of top-3 laptop records (including a 'Score' column).
    """
    laptop_df = pd.read_csv(settings.laptop_data_path)

    # Normalise budget
    budget_raw = user_requirements.get("Budget", "0")
    if isinstance(budget_raw, str):
        budget = int(budget_raw.replace(",", "").split()[0])
    else:
        budget = int(budget_raw)

    # Filter by price
    filtered = laptop_df.copy()
    filtered["Price"] = filtered["Price"].astype(str).str.replace(",", "").astype(int)
    filtered = filtered[filtered["Price"] <= budget].copy()

    if filtered.empty:
        return json.dumps([])

    # Map each laptop description to feature dimensions
    filtered["laptop_feature"] = filtered["Description"].apply(product_map_layer)

    # Build a search-query column for Phase 3 scraping
    filtered["Search Query"] = filtered.apply(
        lambda r: f"{r['Brand']} {r['Model Name']} {r['Core']} {r['Display Size']} price",
        axis=1,
    )

    # Score each laptop
    filtered["Score"] = 0
    for idx, row in filtered.iterrows():
        raw_features = row["laptop_feature"]
        laptop_values = dictionary_present(raw_features)
        score = 0
        for key, user_value in user_requirements.items():
            if key == "Budget":
                continue
            laptop_val = laptop_values.get(key)
            if _SCORE_MAP.get(laptop_val, -1) >= _SCORE_MAP.get(user_value, -1):
                score += 1
        filtered.at[idx, "Score"] = score

    top_laptops = (
        filtered.drop(columns=["laptop_feature"])
        .sort_values("Score", ascending=False)
        .head(3)
    )
    return top_laptops.to_json(orient="records")


def recommendation_validation(top_laptops_json: str) -> list[dict]:
    """
    Keep only laptops whose score exceeds the configured minimum.

    Args:
        top_laptops_json: JSON string returned by compare_laptops_with_user().

    Returns:
        Filtered list of laptop dicts.
    """
    data = json.loads(top_laptops_json)
    return [item for item in data if item.get("Score", 0) > settings.min_recommendation_score]


def initialize_conv_reco(products: list[dict]) -> list[dict]:
    """
    Build the conversation that presents validated recommendations to the user.

    Args:
        products: List of laptop dicts from recommendation_validation().

    Returns:
        Messages list ready for get_chat_completions().
    """
    system_message = """
    You are an intelligent laptop gadget expert presenting recommendations to the user.
    Start with a brief summary of each laptop in decreasing order of price:
    1. <Laptop Name>: <Major specs>, <Price in Rs>
    2. <Laptop Name>: <Major specs>, <Price in Rs>
    Keep each summary to 1–2 sentences. Be friendly and concise.
    """
    user_message = f"These are the recommended laptops: {products}"
    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]

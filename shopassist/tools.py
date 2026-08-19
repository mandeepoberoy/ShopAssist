"""LangChain tools that the ShopAssist agent can call."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

from langchain.tools import tool

from .catalog import recommend
from .models import Intensity, LaptopMatch, UserProfile
from .vendors import search_vendor_offers

_FEATURE_FIELDS = (
    "gpu_intensity",
    "display_quality",
    "portability",
    "multitasking",
    "processing_speed",
)


@dataclass
class ShopSession:
    profile: dict = field(default_factory=dict)
    last_matches: list[LaptopMatch] = field(default_factory=list)

    def reset(self) -> None:
        self.profile.clear()
        self.last_matches.clear()


session = ShopSession()


def _normalize_intensity(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip().lower()
    Intensity(cleaned)
    return cleaned


def _profile_status() -> dict:
    missing = [name for name in (*_FEATURE_FIELDS, "budget") if name not in session.profile]
    return {"profile": session.profile, "missing": missing, "complete": not missing}


@tool
def update_user_profile(
    gpu_intensity: Optional[str] = None,
    display_quality: Optional[str] = None,
    portability: Optional[str] = None,
    multitasking: Optional[str] = None,
    processing_speed: Optional[str] = None,
    budget: Optional[int] = None,
) -> str:
    """Save inferred laptop needs. Feature values must be low, medium, or high. Budget is INR."""
    updates = {
        "gpu_intensity": gpu_intensity,
        "display_quality": display_quality,
        "portability": portability,
        "multitasking": multitasking,
        "processing_speed": processing_speed,
    }
    try:
        for key, value in updates.items():
            if value is not None:
                session.profile[key] = _normalize_intensity(value)
        if budget is not None:
            session.profile["budget"] = int(budget)
    except ValueError as exc:
        return json.dumps({"ok": False, "error": str(exc)})
    return json.dumps({"ok": True, **_profile_status()})


@tool
def get_user_profile() -> str:
    """Return the current requirement profile and which fields are still missing."""
    return json.dumps(_profile_status())


@tool
def recommend_laptops() -> str:
    """Score the catalog against the saved profile and return the top matching laptops."""
    status = _profile_status()
    if not status["complete"]:
        return json.dumps(
            {
                "ok": False,
                "error": "Profile is incomplete. Ask the user for the missing fields.",
                "missing": status["missing"],
            }
        )
    try:
        profile = UserProfile.model_validate(session.profile)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc)})

    matches = recommend(profile)
    session.last_matches = matches
    payload = [
        {
            "name": item.display_name(),
            "price_inr": item.price,
            "score": item.score,
            "core": item.core,
            "display_size": item.display_size,
            "description": item.description,
            "search_query": item.search_query,
            "features": item.features.model_dump(by_alias=True),
        }
        for item in matches
    ]
    if not payload:
        return json.dumps(
            {
                "ok": True,
                "matches": [],
                "message": "No laptops met the score threshold within budget. Offer to relax budget or needs.",
            }
        )
    return json.dumps({"ok": True, "matches": payload})


@tool
def find_vendor_offers(laptop_name: str) -> str:
    """Look up current buy links for a recommended laptop name."""
    query = laptop_name.strip()
    if session.last_matches:
        lowered = query.lower()
        for item in session.last_matches:
            if lowered in item.display_name().lower() or lowered in item.model_name.lower():
                query = item.search_query
                break
    try:
        offers = search_vendor_offers(query)
    except Exception as exc:
        return json.dumps({"ok": False, "error": str(exc), "query": query})
    return json.dumps(
        {
            "ok": True,
            "query": query,
            "offers": [offer.model_dump() for offer in offers],
        }
    )


TOOLS = [update_user_profile, get_user_profile, recommend_laptops, find_vendor_offers]

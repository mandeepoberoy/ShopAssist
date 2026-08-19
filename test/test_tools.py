"""Agent tool tests with the catalog mocked."""

import json

from shopassist.models import Intensity, LaptopFeatures, LaptopMatch
from shopassist.tools import session, update_user_profile, recommend_laptops, find_vendor_offers


def setup_function():
    session.reset()


def test_update_user_profile_merges_fields():
    payload = json.loads(
        update_user_profile.invoke(
            {"gpu_intensity": "high", "budget": 120000}
        )
    )
    assert payload["ok"] is True
    assert payload["profile"]["gpu_intensity"] == "high"
    assert payload["profile"]["budget"] == 120000
    assert "display_quality" in payload["missing"]


def test_recommend_requires_complete_profile():
    payload = json.loads(recommend_laptops.invoke({}))
    assert payload["ok"] is False
    assert "missing" in payload


def test_recommend_laptops_uses_catalog(monkeypatch):
    match = LaptopMatch(
        brand="Asus",
        model_name="ROG",
        description="RTX gaming laptop",
        price=189990,
        core="i9",
        display_size="16",
        score=5,
        search_query="Asus ROG i9 16 buy India",
        features=LaptopFeatures(
            gpu_intensity=Intensity.high,
            display_quality=Intensity.medium,
            portability=Intensity.medium,
            multitasking=Intensity.high,
            processing_speed=Intensity.high,
        ),
    )
    monkeypatch.setattr("shopassist.tools.recommend", lambda profile: [match])
    update_user_profile.invoke(
        {
            "gpu_intensity": "high",
            "display_quality": "medium",
            "portability": "low",
            "multitasking": "high",
            "processing_speed": "high",
            "budget": 200000,
        }
    )
    payload = json.loads(recommend_laptops.invoke({}))
    assert payload["ok"] is True
    assert payload["matches"][0]["name"] == "Asus ROG"


def test_find_vendor_offers_uses_last_match_query(monkeypatch):
    session.last_matches = [
        LaptopMatch(
            brand="Asus",
            model_name="ROG Strix G16",
            description="desc",
            price=189990,
            core="i9",
            display_size="16",
            score=5,
            search_query="Asus ROG Strix G16 i9 16 buy India",
            features=LaptopFeatures(
                gpu_intensity=Intensity.high,
                display_quality=Intensity.medium,
                portability=Intensity.medium,
                multitasking=Intensity.high,
                processing_speed=Intensity.high,
            ),
        )
    ]

    def fake_search(query, limit=None):
        from shopassist.models import VendorOffer

        assert "ROG Strix" in query
        return [VendorOffer(title="Buy ROG", url="https://example.com/rog", snippet="offer")]

    monkeypatch.setattr("shopassist.tools.search_vendor_offers", fake_search)
    payload = json.loads(find_vendor_offers.invoke({"laptop_name": "ROG"}))
    assert payload["ok"] is True
    assert payload["offers"][0]["url"] == "https://example.com/rog"

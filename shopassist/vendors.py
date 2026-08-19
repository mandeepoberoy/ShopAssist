"""Vendor lookup via DuckDuckGo — no Selenium or Google Shopping scrape."""

from __future__ import annotations

from .config import settings
from .models import VendorOffer


def search_vendor_offers(query: str, limit: int | None = None) -> list[VendorOffer]:
    """Return shopping-oriented web results for a laptop query."""
    count = limit or settings.vendor_result_count
    try:
        from ddgs import DDGS
    except ImportError as exc:
        raise RuntimeError("Install ddgs to look up vendor links: pip install ddgs") from exc

    offers: list[VendorOffer] = []
    with DDGS() as client:
        rows = client.text(query, max_results=count, region="in-en") or []
    for row in rows:
        url = (row.get("href") or row.get("url") or "").strip()
        title = (row.get("title") or "").strip()
        if not url or not title:
            continue
        offers.append(
            VendorOffer(
                title=title,
                url=url,
                snippet=(row.get("body") or row.get("snippet") or "").strip(),
                source=row.get("source"),
            )
        )
    return offers

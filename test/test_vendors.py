"""Vendor search tests (DuckDuckGo client mocked)."""

import sys
import types

from shopassist.vendors import search_vendor_offers


class FakeDDGS:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def text(self, query, max_results=5, region="in-en"):
        assert "Helios" in query
        return [
            {
                "title": "Acer Predator Helios",
                "href": "https://shop.example/helios",
                "body": "INR 124990",
            }
        ]


def test_search_vendor_offers(monkeypatch):
    fake_mod = types.ModuleType("ddgs")
    fake_mod.DDGS = FakeDDGS
    monkeypatch.setitem(sys.modules, "ddgs", fake_mod)
    offers = search_vendor_offers("Acer Predator Helios buy India")
    assert len(offers) == 1
    assert offers[0].url.endswith("/helios")

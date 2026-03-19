"""
moderation.py
Wraps OpenAI's moderation endpoint.
Returns True if the text is flagged, False otherwise.
"""

from openai import OpenAI
from .config import settings

_client = OpenAI(api_key=settings.openai_api_key)


def is_flagged(text: str) -> bool:
    """
    Run OpenAI moderation on `text`.

    Returns:
        True  – content was flagged (unsafe).
        False – content passed moderation.
    """
    response = _client.moderations.create(input=text)
    return response.results[0].flagged

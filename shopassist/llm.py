"""
llm.py
Thin wrapper around the OpenAI chat completions API.
All other modules call get_chat_completions() — never the OpenAI client directly.
"""

import json
from openai import OpenAI
from .config import settings

_client = OpenAI(api_key=settings.openai_api_key)

_JSON_SUFFIX = " Return output in JSON format to the key output."


def get_chat_completions(messages: list[dict], json_format: bool = False) -> str | dict:
    """
    Call the OpenAI chat completions endpoint.

    Args:
        messages:    List of {"role": ..., "content": ...} dicts.
        json_format: If True, ask the model for a JSON object response
                     and return a parsed dict.  Otherwise return a string.

    Returns:
        Parsed dict when json_format=True, plain string otherwise.
    """
    if json_format:
        # Append the JSON instruction to the system message content
        patched = list(messages)
        patched[0] = {
            **patched[0],
            "content": patched[0]["content"] + _JSON_SUFFIX,
        }
        response = _client.chat.completions.create(
            model=settings.openai_model,
            messages=patched,
            response_format={"type": "json_object"},
            seed=1234,
        )
        return json.loads(response.choices[0].message.content)

    response = _client.chat.completions.create(
        model=settings.openai_model,
        messages=messages,
        seed=2345,
    )
    return response.choices[0].message.content

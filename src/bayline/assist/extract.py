"""Request a first extraction from the model."""

import json
from dataclasses import dataclass

from bayline.llm import ChatMessage, ChatRequest
from bayline.models import Topic
from bayline.tracking_numbers import is_valid, normalise

PROMPT = (
    'Return one JSON object only, with no code fences, with "primary_topic", "topics" '
    'and "tracking_numbers". '
    'Topics: status_question, delay, return, damage, address_change, claim_followup, '
    'billing, other. Return tracking numbers as a plain list of strings exactly as '
    'written in the message.'
)


def build_request(message) -> ChatRequest:
    """Build a request for one customer message."""
    return ChatRequest((ChatMessage("system", PROMPT), ChatMessage("user", message.body)))


def extract_raw(client, message) -> str:
    """Return the model's reply without interpreting it."""
    return client.complete(build_request(message)).text


class ParseError(ValueError):
    """The model reply cannot be trusted."""


@dataclass(frozen=True)
class Extraction:
    primary_topic: str
    topics: tuple[str, ...]
    tracking_numbers: tuple[str, ...]
    invalid_tracking_mentions: tuple[str, ...]


def parse_extraction(raw: str) -> Extraction:
    """Read the JSON object out of a reply. Numbers are check-digit tested, not looked up."""
    try:
        data, _ = json.JSONDecoder().raw_decode(raw, raw.index("{"))
        primary = Topic(data["primary_topic"]).value
        topics, mentions = data["topics"], data["tracking_numbers"]
        if not isinstance(topics, list) or not isinstance(mentions, list):
            raise TypeError("topics and tracking_numbers must be lists")
        topics = {Topic(topic).value for topic in topics} | {primary}
        valid, invalid = set(), set()
        for mention in mentions:
            number = normalise(mention)
            if is_valid(number):
                valid.add(number)
            # RET- numbers are our return cases, not tracking references.
            elif number and not number.startswith("RET"):
                invalid.add(mention.strip())
    except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as exc:
        raise ParseError(f"Unusable model reply: {exc!r}") from exc
    return Extraction(primary, tuple(sorted(topics)), tuple(sorted(valid)), tuple(sorted(invalid)))


def extract(client, message) -> Extraction:
    """Ask the model about one message and check what comes back."""
    return parse_extraction(extract_raw(client, message))

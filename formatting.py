"""Render a summary as Discord markdown that is safe to post."""

from __future__ import annotations

import re

from summarizer import Summary, Topic
from text_cleaning import CODE_BLOCK, DISCORD_MARKUP, SPOILER, URL

DISCORD_MESSAGE_LIMIT = 2000
QUOTE_LIMIT = 180
MAX_NAMES = 3  # participants named per topic; the rest are shown as "+2"

# "[" is included so a quote can't hide a link's address behind other text.
_MARKDOWN = re.compile(r"([\\*_~`|\[])")
_LINK_OR_MENTION = re.compile(f"({URL.pattern}|{DISCORD_MARKUP.pattern})")


def format_summary(summary: Summary, title: str, limit: int = DISCORD_MESSAGE_LIMIT) -> str:
    """Render a summary, leaving out the smallest topics if it would exceed `limit`."""
    text = (
        f"**Topics in {title}**\n"
        f"-# {summary.message_count} messages · {summary.participant_count} people "
        f"· {summary.conversation_count} conversation(s)\n"
    )
    if not summary.topics:
        return text + "\nNot enough conversation to find clear topics."

    for number, topic in enumerate(summary.topics, start=1):
        block = _format_topic(number, topic)
        if len(text) + len(block) > limit:
            break
        text += block
    return text


def _format_topic(number: int, topic: Topic) -> str:
    keywords = " · ".join(topic.keywords)
    people = _format_names(topic.participants)
    quote = render_quote(topic.quote.content)
    author = escape_markdown(topic.quote.author)
    link = f" ([jump]({topic.quote.url}))" if topic.quote.url else ""
    return (
        f"\n**{number}. {keywords}**  ({topic.message_count} msgs · {people})\n"
        f"> {quote} — *{author}*{link}\n"
    )


def _format_names(names: list[str]) -> str:
    text = ", ".join(escape_markdown(name) for name in names[:MAX_NAMES])
    hidden = len(names) - MAX_NAMES
    return f"{text} +{hidden}" if hidden > 0 else text


def render_quote(text: str, limit: int = QUOTE_LIMIT) -> str:
    """Make a message safe to show on one quoted line.

    Spoilers are replaced before shortening: cutting one in half would drop its closing
    bars and reveal it.
    """
    text = CODE_BLOCK.sub(" [code] ", text)
    text = SPOILER.sub(" [spoiler] ", text)
    return escape_markdown(_shorten(text, limit))


def escape_markdown(text: str) -> str:
    """Escape Discord formatting, leaving links and mentions intact."""
    # Splitting on a pattern with one group puts the matches at the odd positions.
    parts = _LINK_OR_MENTION.split(text)
    parts[::2] = [_MARKDOWN.sub(r"\\\1", plain_text) for plain_text in parts[::2]]
    return "".join(parts)


def _shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"

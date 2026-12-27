from demo import DEFAULT_SAMPLE, load_chat
from formatting import format_summary, render_quote
from summarizer import summarize
from tests.helpers import msg


def test_format_summary_fits_discord_limit():
    summary = summarize(load_chat(DEFAULT_SAMPLE))
    text = format_summary(summary, "#general")
    assert text.startswith("**Topics in #general**")
    assert len(text) <= 2000
    assert len(format_summary(summary, "#general", limit=300)) <= 300


def test_format_links_to_the_quoted_message():
    messages = [msg("docker build broke", i) for i in range(4)]
    for m in messages:
        m.url = "https://discord.com/channels/1/2/3"
    assert "([jump](https://discord.com/channels/1/2/3))" in format_summary(
        summarize(messages), "#general"
    )


def test_quote_hides_spoilers_even_when_truncated():
    text = render_quote("the ending is ||" + "everyone dies " * 30 + "|| wow")
    assert "dies" not in text
    assert "[spoiler]" in text


def test_quote_escapes_markdown_but_keeps_links_and_mentions():
    text = render_quote("**hi** <@123> https://example.com/a_b_c")
    assert text == r"\*\*hi\*\* <@123> https://example.com/a_b_c"


def test_quote_cannot_disguise_a_link():
    assert render_quote("[docs](https://evil.example)") == r"\[docs](https://evil.example)"


def test_only_the_first_names_are_listed():
    messages = [msg("docker build broke", i, author=f"user{i}") for i in range(5)]
    assert "user0, user1, user2 +2" in format_summary(summarize(messages), "#general")

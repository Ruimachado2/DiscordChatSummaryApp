from datetime import datetime, timedelta

import pytest

from demo import DEFAULT_SAMPLE, load_chat
from summarizer import (
    ChatMessage,
    clean_text,
    format_summary,
    render_quote,
    split_conversations,
    stem,
    summarize,
)


def msg(text, minute=0, author="alice"):
    return ChatMessage(author, text, datetime(2026, 1, 1, 12, 0) + timedelta(minutes=minute))


def test_clean_text_strips_discord_noise():
    raw = "Hey <@123456> check https://example.com and `code` ```block``` <:pog:987> Don't!"
    assert clean_text(raw) == "hey check and dont"


def test_split_conversations_on_silence():
    messages = [msg("a", 0), msg("b", 10), msg("c", 100), msg("d", 105)]
    convos = split_conversations(messages, gap=timedelta(minutes=30))
    assert [len(c) for c in convos] == [2, 2]


def test_empty_and_tiny_input_has_no_topics():
    assert summarize([]).topics == []
    assert summarize([msg("lol"), msg("haha", 1)]).topics == []


def test_sample_chat_finds_expected_topics():
    summary = summarize(load_chat(DEFAULT_SAMPLE))
    keyword_sets = [set(t.keywords) for t in summary.topics]

    def found(*words):
        return any(ks & set(words) for ks in keyword_sets)

    assert found("docker", "build", "image", "deploy", "staging")
    assert found("trail", "hike", "ridge", "saturday", "lake")
    assert found("pizza", "lunch", "table")
    assert summary.conversation_count == 3


def test_format_summary_fits_discord_limit():
    summary = summarize(load_chat(DEFAULT_SAMPLE))
    text = format_summary(summary, "#general")
    assert text.startswith("**Topics in #general**")
    assert len(text) <= 2000
    assert len(format_summary(summary, "#general", limit=300)) <= 300


@pytest.mark.parametrize(
    "words",
    [
        ("hike", "hikes", "hiking", "hiked"),
        ("plan", "plans", "planning", "planned"),
        ("deploy", "deploys", "deploying", "deployed"),
        ("party", "parties"),
        ("match", "matches"),
        ("install", "installing"),
    ],
)
def test_stem_groups_word_forms(words):
    assert len({stem(w) for w in words}) == 1


@pytest.mark.parametrize("word", ["bring", "class", "bus", "need", "red"])
def test_stem_leaves_short_or_irregular_words(word):
    assert stem(word) == word


def test_word_forms_count_as_one_topic_and_show_a_real_word():
    texts = ["hiking tomorrow", "that hike was long", "hiking boots", "we hiked far", "hiking club"]
    summary = summarize([msg(t, i) for i, t in enumerate(texts)])
    assert summary.topics[0].message_count == 5
    assert summary.topics[0].keywords[0] == "hiking"


def test_quote_hides_spoilers_even_when_truncated():
    text = render_quote("the ending is ||" + "everyone dies " * 30 + "|| wow")
    assert "dies" not in text
    assert "[spoiler]" in text


def test_spoilers_never_become_keywords():
    assert "vader" not in clean_text("his father is ||Vader||")


def test_quote_escapes_markdown_but_keeps_links_and_mentions():
    text = render_quote("**hi** <@123> https://example.com/a_b_c")
    assert text == r"\*\*hi\*\* <@123> https://example.com/a_b_c"


def test_format_links_to_the_quoted_message():
    messages = [msg("docker build broke", i) for i in range(4)]
    for m in messages:
        m.url = "https://discord.com/channels/1/2/3"
    assert "([jump](https://discord.com/channels/1/2/3))" in format_summary(
        summarize(messages), "#general"
    )

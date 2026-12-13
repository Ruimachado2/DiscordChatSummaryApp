from datetime import datetime, timedelta

from demo import DEFAULT_SAMPLE, load_chat
from summarizer import ChatMessage, clean_text, format_summary, split_conversations, summarize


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

from datetime import timedelta

from demo import DEFAULT_SAMPLE, load_chat
from summarizer import split_conversations, summarize
from tests.helpers import msg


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


def test_word_forms_count_as_one_topic_and_show_a_real_word():
    texts = ["hiking tomorrow", "that hike was long", "hiking boots", "we hiked far", "hiking club"]
    summary = summarize([msg(t, i) for i, t in enumerate(texts)])
    assert summary.topics[0].message_count == 5
    assert summary.topics[0].keywords[0] == "hiking"


def test_message_order_does_not_matter():
    messages = load_chat(DEFAULT_SAMPLE)
    assert summarize(messages[::-1]) == summarize(messages)


def test_messages_without_shared_words_have_no_topics():
    texts = ["docker build", "ridge trail", "pizza lunch", "tennis match"]
    summary = summarize([msg(text, i) for i, text in enumerate(texts)])
    assert summary.topics == []
    assert summary.message_count == 4

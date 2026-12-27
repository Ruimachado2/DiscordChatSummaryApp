"""Find the topics of a chat using classic NLP (no LLM).

How `summarize` works:
    1. Split each message into meaningful words and reduce them to stems.
    2. Score the words of each message with TF-IDF: words that are frequent in a message
       but rare overall score high.
    3. Group messages into topics with NMF (non-negative matrix factorization), which
       finds sets of words that tend to appear together.
    4. Quote the most representative message of each topic, chosen with TextRank.

docs/CODE_GUIDE.md explains each step in more detail.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from text_cleaning import stem, tokenize

MESSAGES_PER_TOPIC = 8  # rough guess, used to decide how many topics to look for
FULL_QUOTE_WORDS = 6  # shorter messages make less informative quotes


@dataclass
class ChatMessage:
    author: str
    content: str
    timestamp: datetime
    url: str | None = None  # link back to the original message


@dataclass
class Topic:
    keywords: list[str]
    quote: ChatMessage
    message_count: int
    participants: list[str]  # most active first


@dataclass
class Summary:
    topics: list[Topic]  # largest first
    message_count: int
    participant_count: int
    conversation_count: int


def summarize(
    messages: list[ChatMessage],
    max_topics: int = 5,
    min_topic_messages: int = 3,
    keywords_per_topic: int = 4,
    gap: timedelta = timedelta(minutes=30),
) -> Summary:
    """Find the main topics in a list of chat messages, given in any order."""
    messages = sorted((m for m in messages if m.content.strip()), key=lambda m: m.timestamp)
    topics = _find_topics(messages, max_topics, min_topic_messages, keywords_per_topic)
    return Summary(
        topics=sorted(topics, key=lambda topic: topic.message_count, reverse=True),
        message_count=len(messages),
        participant_count=len({m.author for m in messages}),
        conversation_count=len(split_conversations(messages, gap)),
    )


def split_conversations(
    messages: list[ChatMessage], gap: timedelta = timedelta(minutes=30)
) -> list[list[ChatMessage]]:
    """Split time-ordered messages into conversations separated by silences."""
    conversations: list[list[ChatMessage]] = []
    for message in messages:
        if conversations and message.timestamp - conversations[-1][-1].timestamp <= gap:
            conversations[-1].append(message)
        else:
            conversations.append([message])
    return conversations


def _find_topics(
    messages: list[ChatMessage],
    max_topics: int,
    min_topic_messages: int,
    keywords_per_topic: int,
) -> list[Topic]:
    words_per_message = [tokenize(m.content) for m in messages]
    scored = _score_words(words_per_message)
    if scored is None:
        return []
    word_scores, stems = scored

    # Messages without any scored word ("lol", emoji, links) can't belong to a topic.
    has_words = word_scores.getnnz(axis=1) > 0
    messages = [m for m, keep in zip(messages, has_words, strict=True) if keep]
    word_scores = word_scores[has_words]
    if len(messages) < min_topic_messages:
        return []

    topic_count = min(max_topics, len(messages) // MESSAGES_PER_TOPIC, len(stems))
    message_weights, stem_weights = _group_into_topics(word_scores, max(1, topic_count))
    strongest_topic = message_weights.argmax(axis=1)
    fits_a_topic = message_weights.max(axis=1) > 0
    display_words = _most_used_forms(words_per_message)

    topics = []
    for topic_index, weights in enumerate(stem_weights):
        members = np.flatnonzero((strongest_topic == topic_index) & fits_a_topic)
        if len(members) < min_topic_messages:
            continue
        top_stems = weights.argsort()[::-1][:keywords_per_topic]
        topic_messages = [messages[i] for i in members]
        authors = Counter(m.author for m in topic_messages)
        topics.append(
            Topic(
                keywords=[display_words[stems[i]] for i in top_stems if weights[i] > 0],
                quote=_pick_quote(topic_messages, word_scores[members]),
                message_count=len(topic_messages),
                participants=[name for name, _ in authors.most_common()],
            )
        )
    return topics


def _score_words(words_per_message: list[list[str]]) -> tuple[csr_matrix, np.ndarray] | None:
    """Score every message's words with TF-IDF.

    Returns a matrix with one row per message and one column per stem, plus the stem of
    each column. Returns None if no word is shared by two messages.
    """
    vectorizer = TfidfVectorizer(
        analyzer=lambda words: [stem(word) for word in words],
        min_df=2,  # a word used in only one message can't connect messages
        sublinear_tf=True,  # repeating a word in one message has less and less effect
    )
    try:
        scores = vectorizer.fit_transform(words_per_message)
    except ValueError:  # how scikit-learn reports that no words are left
        return None
    return scores, vectorizer.get_feature_names_out()


def _group_into_topics(word_scores: csr_matrix, topic_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return how strongly each message, and each stem, belongs to each topic.

    The shapes are (messages, topics) and (topics, stems).
    """
    nmf = NMF(n_components=topic_count, init="nndsvda", random_state=0, max_iter=500)
    message_weights = nmf.fit_transform(word_scores)
    return message_weights, nmf.components_


def _most_used_forms(words_per_message: list[list[str]]) -> dict[str, str]:
    """Map each stem to the real word people used most, e.g. "hik" -> "hiking"."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for words in words_per_message:
        for word in words:
            counts[stem(word)][word] += 1
    return {key: forms.most_common(1)[0][0] for key, forms in counts.items()}


def _pick_quote(messages: list[ChatMessage], word_scores: csr_matrix) -> ChatMessage:
    """Choose the most representative message, preferring ones long enough to be useful."""
    word_counts = np.array([len(m.content.split()) for m in messages])
    length_factor = np.minimum(1.0, word_counts / FULL_QUOTE_WORDS)
    best = (_textrank(word_scores) * length_factor).argmax()
    return messages[best]


def _textrank(word_scores: csr_matrix, damping: float = 0.85, iterations: int = 50) -> np.ndarray:
    """Rank messages the way PageRank ranks web pages, with similarity as the links.

    Each message shares its score among the messages it resembles, so a message similar
    to other well-connected messages ends up with a high score.
    """
    similarity = (word_scores @ word_scores.T).toarray()
    np.fill_diagonal(similarity, 0.0)  # a message must not vote for itself

    # Scale each row to sum to 1: the share of its score a message gives to each other one.
    totals = similarity.sum(axis=1, keepdims=True)
    shares = np.divide(similarity, totals, out=np.zeros_like(similarity), where=totals > 0)

    count = len(similarity)
    ranks = np.full(count, 1.0 / count)
    for _ in range(iterations):
        ranks = (1 - damping) / count + damping * shares.T @ ranks
    return ranks

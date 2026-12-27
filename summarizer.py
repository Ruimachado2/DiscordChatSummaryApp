"""Topic summarization for chat messages using classic NLP (no LLM).

Pipeline:
    1. Clean each message (strip URLs, mentions, code, punctuation) and stem its words.
    2. Split the chat into conversations wherever there is a long silence.
    3. Turn messages into TF-IDF vectors (words that are frequent in a message
       but rare overall get high weight).
    4. Group messages into topics with NMF (non-negative matrix factorization),
       which finds sets of words that tend to appear together.
    5. For each topic, pick the most representative real message with TextRank.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer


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
    participants: list[str]


@dataclass
class Summary:
    topics: list[Topic]
    message_count: int
    participant_count: int
    conversation_count: int


# Filler words that are common in chat but say nothing about the topic.
# fmt: off
CHAT_STOP_WORDS = {
    "lol", "lmao", "haha", "hahaha", "yeah", "yea", "yes", "yep", "nah", "nope",
    "okay", "ok", "oh", "ah", "hmm", "omg", "wow", "thanks", "thank", "thx",
    "pls", "please", "gonna", "wanna", "gotta", "dont", "doesnt", "didnt",
    "cant", "wont", "isnt", "arent", "wasnt", "im", "ive", "id", "ill",
    "youre", "youve", "hes", "shes", "theyre", "thats", "whats", "theres",
    "lets", "like", "just", "really", "actually", "think", "know", "got",
    "get", "good", "sure", "right", "tho", "though", "maybe", "probably",
    "guys", "hey", "hi", "hello", "btw", "idk", "imo", "tbh", "rn", "way",
    "thing", "things", "stuff", "need", "want", "going", "make", "did", "does",
    "let", "say", "said", "use", "used", "time", "today", "now", "still",
    "look", "looks", "anyone", "someone", "nice", "cool", "great", "bit",
}
# fmt: on
STOP_WORDS = ENGLISH_STOP_WORDS | CHAT_STOP_WORDS

_CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE = re.compile(r"`[^`]*`")
_URL = re.compile(r"https?://\S+")
# User/role/channel mentions and custom emoji, e.g. <@123>, <#456>, <:smile:789>
_DISCORD_MARKUP = re.compile(r"<(?:@[!&]?|#|a?:\w+:)\d+>")
_SPOILER = re.compile(r"\|\|.+?\|\|", re.DOTALL)
_MARKDOWN = re.compile(r"([\\*_~`|])")
_KEEP_INTACT = re.compile(r"(https?://\S+|<(?:@[!&]?|#|a?:\w+:)\d+>)")
_NON_WORD = re.compile(r"[^\w\s]")
# Words of 3+ letters (no digits/underscores).
_TOKEN = re.compile(r"\b[^\W\d_]{3,}\b")


def clean_text(text: str) -> str:
    """Lowercase and strip everything that isn't plain words."""
    text = _CODE_BLOCK.sub(" ", text)
    text = _SPOILER.sub(" ", text)  # never leak spoilers through keywords
    text = _INLINE_CODE.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _DISCORD_MARKUP.sub(" ", text)
    text = text.lower().replace("'", "").replace("’", "")
    text = _NON_WORD.sub(" ", text)
    return " ".join(text.split())


def stem(word: str) -> str:
    """Strip common English endings so "hike", "hikes" and "hiking" match.

    Deliberately small: the result is only a grouping key and is never shown.
    """
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith(("sses", "shes", "ches", "xes", "zes")):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        word = word[:-1]

    for suffix in ("ing", "ed"):
        base = word[: -len(suffix)]
        # The base needs 3+ letters and a vowel, which protects "bring" and "need".
        if word.endswith(suffix) and len(base) >= 3 and re.search(r"[aeiouy]", base):
            if base[-1] == base[-2] and base[-1] not in "lsz":
                base = base[:-1]  # planning -> plan
            word = base
            break
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """Split a message into meaningful words, without filler."""
    return [w for w in _TOKEN.findall(clean_text(text)) if w not in STOP_WORDS]


def split_conversations(
    messages: list[ChatMessage], gap: timedelta = timedelta(minutes=30)
) -> list[list[ChatMessage]]:
    """Split time-ordered messages into conversations separated by silences."""
    conversations: list[list[ChatMessage]] = []
    for msg in messages:
        if conversations and msg.timestamp - conversations[-1][-1].timestamp <= gap:
            conversations[-1].append(msg)
        else:
            conversations.append([msg])
    return conversations


def _textrank(vectors, damping: float = 0.85, iterations: int = 50) -> np.ndarray:
    """Score rows by how similar they are to other well-connected rows."""
    sim = (vectors @ vectors.T).toarray()
    np.fill_diagonal(sim, 0.0)
    n = sim.shape[0]
    row_sums = sim.sum(axis=1, keepdims=True)
    transition = np.divide(sim, row_sums, out=np.zeros_like(sim), where=row_sums > 0)
    scores = np.full(n, 1.0 / n)
    for _ in range(iterations):
        scores = (1 - damping) / n + damping * transition.T @ scores
    return scores


def summarize(
    messages: list[ChatMessage],
    max_topics: int = 5,
    min_topic_messages: int = 3,
    keywords_per_topic: int = 4,
    gap: timedelta = timedelta(minutes=30),
) -> Summary:
    """Find the main topics in a list of chat messages."""
    messages = sorted((m for m in messages if m.content.strip()), key=lambda m: m.timestamp)
    summary = Summary(
        topics=[],
        message_count=len(messages),
        participant_count=len({m.author for m in messages}),
        conversation_count=len(split_conversations(messages, gap)),
    )
    if len(messages) < min_topic_messages:
        return summary

    tokens = [tokenize(m.content) for m in messages]
    stems = [[stem(word) for word in words] for words in tokens]
    # Show each stem as the form people actually used most.
    forms: dict[str, Counter[str]] = defaultdict(Counter)
    for words, keys in zip(tokens, stems, strict=True):
        for word, key in zip(words, keys, strict=True):
            forms[key][word] += 1

    vectorizer = TfidfVectorizer(
        analyzer=lambda keys: keys,  # already tokenized
        min_df=2,  # a word must appear in at least 2 messages to count
        sublinear_tf=True,
    )
    try:
        vectors = vectorizer.fit_transform(stems)
    except ValueError:  # no word appears twice: nothing to group on
        return summary

    # Ignore messages with no meaningful words (e.g. "lol", emoji, links).
    useful = np.flatnonzero(np.asarray(vectors.sum(axis=1)).ravel() > 0)
    if len(useful) < min_topic_messages:
        return summary
    vectors_useful = vectors[useful]

    # Rough guess: about one topic per 8 messages. Small topics are dropped later.
    n_topics = max(1, min(max_topics, len(useful) // 8, vectors.shape[1]))
    nmf = NMF(n_components=n_topics, init="nndsvda", random_state=0, max_iter=500)
    weights = nmf.fit_transform(vectors_useful)
    assignment = weights.argmax(axis=1)
    terms = vectorizer.get_feature_names_out()

    for t in range(n_topics):
        members = useful[(assignment == t) & (weights.max(axis=1) > 0)]
        if len(members) < min_topic_messages:
            continue

        component = nmf.components_[t]
        top_terms = component.argsort()[::-1][:keywords_per_topic]
        keywords = [forms[terms[i]].most_common(1)[0][0] for i in top_terms if component[i] > 0]

        # Prefer quotes that are long enough to be informative.
        scores = _textrank(vectors[members])
        lengths = np.array([len(messages[i].content.split()) for i in members])
        scores = scores * np.minimum(1.0, lengths / 6)
        quote = messages[members[scores.argmax()]]

        authors = Counter(messages[i].author for i in members)
        summary.topics.append(
            Topic(
                keywords=keywords,
                quote=quote,
                message_count=len(members),
                participants=[name for name, _ in authors.most_common()],
            )
        )

    summary.topics.sort(key=lambda topic: topic.message_count, reverse=True)
    return summary


def _shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def escape_markdown(text: str) -> str:
    """Escape Discord formatting, leaving links and mentions intact."""
    return "".join(
        part if i % 2 else _MARKDOWN.sub(r"\\\1", part)
        for i, part in enumerate(_KEEP_INTACT.split(text))
    )


def render_quote(text: str, limit: int = 180) -> str:
    """Make a message safe to show on one quoted line.

    Spoilers and code blocks are replaced, not cut: truncating a spoiler would drop its
    closing bars and reveal it.
    """
    text = _CODE_BLOCK.sub(" [code] ", text)
    text = _SPOILER.sub(" [spoiler] ", text)
    return escape_markdown(_shorten(text, limit))


def format_summary(summary: Summary, title: str, limit: int = 2000) -> str:
    """Render a summary as Discord markdown, kept under Discord's 2000-char limit."""
    header = (
        f"**Topics in {title}**\n"
        f"-# {summary.message_count} messages · {summary.participant_count} people "
        f"· {summary.conversation_count} conversation(s)\n"
    )
    if not summary.topics:
        return header + "\nNot enough conversation to find clear topics."

    text = header
    for i, topic in enumerate(summary.topics, start=1):
        people = ", ".join(escape_markdown(name) for name in topic.participants[:3])
        if len(topic.participants) > 3:
            people += f" +{len(topic.participants) - 3}"
        keywords = " · ".join(topic.keywords)
        quote = render_quote(topic.quote.content)
        link = f" ([jump]({topic.quote.url}))" if topic.quote.url else ""
        block = (
            f"\n**{i}. {keywords}**  ({topic.message_count} msgs · {people})\n"
            f"> {quote} — *{escape_markdown(topic.quote.author)}*{link}\n"
        )
        if len(text) + len(block) > limit:
            break
        text += block
    return text

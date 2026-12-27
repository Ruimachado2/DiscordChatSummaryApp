"""Turn raw Discord messages into plain, comparable words."""

from __future__ import annotations

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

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

CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE = re.compile(r"`[^`]*`")
SPOILER = re.compile(r"\|\|.+?\|\|", re.DOTALL)
URL = re.compile(r"https?://\S+")
# User, role and channel mentions and custom emoji: <@123>, <@&123>, <#456>, <:smile:789>
DISCORD_MARKUP = re.compile(r"<(?:@[!&]?|#|a?:\w+:)\d+>")
PUNCTUATION = re.compile(r"[^\w\s]")
WORD = re.compile(r"\b[^\W\d_]{3,}\b")  # 3+ letters, no digits or underscores

# Spoilers are removed so that their words can never show up as topic keywords.
_NOT_PLAIN_TEXT = (CODE_BLOCK, SPOILER, INLINE_CODE, URL, DISCORD_MARKUP)


def clean_text(text: str) -> str:
    """Lowercase the text and strip everything that isn't plain words."""
    for pattern in _NOT_PLAIN_TEXT:
        text = pattern.sub(" ", text)
    # Drop apostrophes without leaving a space, so "don't" matches the stop word "dont".
    text = text.lower().replace("'", "").replace("’", "")
    text = PUNCTUATION.sub(" ", text)
    return " ".join(text.split())


def tokenize(text: str) -> list[str]:
    """Split a message into meaningful words, without filler."""
    return [word for word in WORD.findall(clean_text(text)) if word not in STOP_WORDS]


def stem(word: str) -> str:
    """Strip common English endings so "hike", "hikes" and "hiking" match.

    Deliberately small. A stem may not be a real word ("hik"), so use it only to group
    words and never show it to users.
    """
    word = _strip_plural(word)
    word = _strip_verb_ending(word)
    if word.endswith("e") and len(word) > 3:
        word = word[:-1]  # hike -> hik, to match hiking -> hik
    return word


def _strip_plural(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"  # parties -> party
    if word.endswith(("sses", "shes", "ches", "xes", "zes")):
        return word[:-2]  # matches -> match
    if word.endswith("s") and not word.endswith(("ss", "us", "is")) and len(word) > 3:
        return word[:-1]  # trails -> trail
    return word


def _strip_verb_ending(word: str) -> str:
    for ending in ("ing", "ed"):
        if not word.endswith(ending):
            continue
        base = word.removesuffix(ending)
        # "bring" and "need" only look like they have an ending: "br" and "ne" aren't words.
        if len(base) < 3 or not re.search(r"[aeiouy]", base):
            continue
        has_doubled_letter = base[-1] == base[-2] and base[-1] not in "lsz"
        return base[:-1] if has_doubled_letter else base  # planning -> plan
    return word

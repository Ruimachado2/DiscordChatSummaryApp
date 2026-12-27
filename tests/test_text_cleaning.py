import pytest

from text_cleaning import clean_text, stem


def test_clean_text_strips_discord_noise():
    raw = "Hey <@123456> check https://example.com and `code` ```block``` <:pog:987> Don't!"
    assert clean_text(raw) == "hey check and dont"


def test_spoilers_never_become_keywords():
    assert "vader" not in clean_text("his father is ||Vader||")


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

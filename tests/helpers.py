"""Shared test data builders."""

from datetime import datetime, timedelta

from summarizer import ChatMessage


def msg(text, minute=0, author="alice"):
    return ChatMessage(author, text, datetime(2026, 1, 1, 12, 0) + timedelta(minutes=minute))

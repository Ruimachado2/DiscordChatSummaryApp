"""Tests for the Discord layer, using fakes instead of a live connection."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import discord
import pytest

import bot

START = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def discord_msg(content, minute=0, author="alice", is_bot=False):
    return SimpleNamespace(
        content=content,
        author=SimpleNamespace(bot=is_bot, display_name=author),
        created_at=START + timedelta(minutes=minute),
    )


class FakeChannel:
    name = "general"

    def __init__(self, messages=(), error=None):
        self.messages = list(messages)
        self.error = error
        self.history_args = None

    async def history(self, **kwargs):
        self.history_args = kwargs
        if self.error:
            raise self.error
        for message in self.messages:
            yield message


def fake_interaction(channel):
    return SimpleNamespace(
        channel=channel,
        response=SimpleNamespace(defer=AsyncMock()),
        followup=SimpleNamespace(send=AsyncMock()),
    )


def test_fetch_skips_bots_and_empty_messages():
    channel = FakeChannel(
        [discord_msg("hello"), discord_msg("beep", is_bot=True), discord_msg("", author="bob")]
    )
    messages = asyncio.run(bot.fetch_messages(channel, limit=50))
    assert [(m.author, m.content) for m in messages] == [("alice", "hello")]
    assert channel.history_args["limit"] == 50


def test_reply_defers_then_sends_without_pings():
    interaction = fake_interaction(FakeChannel([discord_msg("hello")]))
    asyncio.run(bot.reply_with_summary(interaction, limit=50, scope="last 6h"))

    interaction.response.defer.assert_awaited_once()
    call = interaction.followup.send.await_args
    assert "#general — last 6h" in call.args[0]
    assert call.kwargs["allowed_mentions"] is bot.NO_PINGS


def test_reply_explains_missing_permissions():
    error = discord.Forbidden(Mock(status=403, reason="Forbidden"), "Missing Access")
    interaction = fake_interaction(FakeChannel(error=error))
    asyncio.run(bot.reply_with_summary(interaction, limit=50, scope="last 6h"))
    assert "Read Message History" in interaction.followup.send.await_args.args[0]


def test_main_requires_a_token(monkeypatch):
    monkeypatch.delenv("DISCORD_TOKEN", raising=False)
    with pytest.raises(SystemExit, match="DISCORD_TOKEN"):
        bot.main()

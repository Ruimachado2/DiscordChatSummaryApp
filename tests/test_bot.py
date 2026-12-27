"""Tests for the Discord layer, using fakes instead of a live connection."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import discord
import pytest

import bot

READER = discord.Permissions(view_channel=True, read_message_history=True)
START = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)


def discord_msg(content, minute=0, author="alice", is_bot=False, author_id=1):
    return SimpleNamespace(
        content=content,
        author=SimpleNamespace(bot=is_bot, display_name=author, id=author_id),
        created_at=START + timedelta(minutes=minute),
        jump_url="https://discord.com/channels/1/2/3",
    )


class FakeChannel:
    name = "general"

    def __init__(self, messages=(), error=None, channel_id=1, readable=True):
        self.id = channel_id
        self.permissions = READER if readable else discord.Permissions.none()
        self.messages = list(messages)
        self.error = error
        self.history_args = None

    def permissions_for(self, user):
        return self.permissions

    async def history(self, **kwargs):
        self.history_args = kwargs
        if self.error:
            raise self.error
        for message in self.messages:
            yield message


def fake_interaction(channel):
    return SimpleNamespace(
        channel=channel,
        channel_id=channel.id,
        permissions=channel.permissions,
        user=SimpleNamespace(id=7),
        response=SimpleNamespace(
            defer=AsyncMock(), send_message=AsyncMock(), is_done=Mock(return_value=False)
        ),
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


def test_other_channel_is_summarized_privately():
    here, other = FakeChannel(), FakeChannel([discord_msg("hello")], channel_id=2)
    other.name = "secret"
    interaction = fake_interaction(here)
    asyncio.run(bot.reply_with_summary(interaction, limit=50, scope="x", channel=other))

    assert interaction.response.defer.await_args.kwargs["ephemeral"] is True
    call = interaction.followup.send.await_args
    assert call.kwargs["ephemeral"] is True
    assert "#secret" in call.args[0]
    assert here.history_args is None


def test_current_channel_reply_is_public_unless_private():
    for private in (False, True):
        interaction = fake_interaction(FakeChannel())
        asyncio.run(bot.reply_with_summary(interaction, limit=50, scope="x", private=private))
        assert interaction.response.defer.await_args.kwargs["ephemeral"] is private


@pytest.mark.parametrize("use_option", [True, False])
def test_users_cannot_summarize_channels_they_cannot_read(use_option):
    hidden = FakeChannel([discord_msg("secret")], channel_id=2, readable=False)
    interaction = fake_interaction(FakeChannel() if use_option else hidden)
    channel = hidden if use_option else None
    asyncio.run(bot.reply_with_summary(interaction, limit=50, scope="x", channel=channel))

    assert hidden.history_args is None
    interaction.response.defer.assert_not_awaited()
    assert interaction.response.send_message.await_args.kwargs["ephemeral"] is True


def test_cooldown_error_tells_the_user_when_to_retry():
    interaction = fake_interaction(FakeChannel())
    error = discord.app_commands.CommandOnCooldown(discord.app_commands.Cooldown(2, 30), 12.0)
    asyncio.run(bot.on_command_error(interaction, error))
    assert "12s" in interaction.response.send_message.await_args.args[0]


def test_unexpected_error_after_defer_uses_followup():
    interaction = fake_interaction(FakeChannel())
    interaction.response.is_done.return_value = True
    asyncio.run(bot.on_command_error(interaction, discord.app_commands.AppCommandError("boom")))
    text = interaction.followup.send.await_args.args[0]
    assert "went wrong" in text
    assert "boom" not in text


def test_catchup_reads_only_what_is_newer_than_the_users_last_message():
    channel = FakeChannel(  # newest first, like Discord
        [
            discord_msg("newest"),
            discord_msg("newer"),
            discord_msg("mine", author_id=7),
            discord_msg("old"),
        ]
    )
    messages = asyncio.run(bot.fetch_messages(channel, limit=50, stop_at_author=7))
    assert [m.content for m in messages] == ["newest", "newer"]


def test_catchup_replies_privately():
    interaction = fake_interaction(FakeChannel([discord_msg("hello")]))
    asyncio.run(bot.catchup_command.callback(interaction))
    call = interaction.followup.send.await_args
    assert call.kwargs["ephemeral"] is True
    assert "since your last message" in call.args[0]


def test_catchup_with_nothing_new():
    interaction = fake_interaction(FakeChannel([discord_msg("mine", author_id=7)]))
    asyncio.run(bot.catchup_command.callback(interaction))
    assert "all caught up" in interaction.followup.send.await_args.args[0]


@pytest.mark.parametrize(("value", "expected"), [("", None), (" 123 ", 123)])
def test_guild_id_is_optional(monkeypatch, value, expected):
    monkeypatch.setenv("DISCORD_GUILD_ID", value)
    assert bot.read_guild_id() == expected


def test_invalid_guild_id_is_explained(monkeypatch):
    monkeypatch.setenv("DISCORD_GUILD_ID", "my-server")
    with pytest.raises(SystemExit, match="DISCORD_GUILD_ID"):
        bot.read_guild_id()


@pytest.mark.parametrize(
    ("error", "hint"),
    [
        (discord.LoginFailure("bad"), "DISCORD_TOKEN"),
        (discord.PrivilegedIntentsRequired(None), "Message Content Intent"),
    ],
)
def test_startup_errors_are_explained(monkeypatch, error, hint):
    monkeypatch.setenv("DISCORD_TOKEN", "test-token")
    monkeypatch.setenv("DISCORD_GUILD_ID", "")
    monkeypatch.setattr(bot.bot, "run", Mock(side_effect=error))
    with pytest.raises(SystemExit, match=hint):
        bot.main()

"""Discord bot that summarizes the topics of a channel's recent conversation."""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timedelta
from typing import cast

import discord
from discord import app_commands
from dotenv import load_dotenv

from formatting import format_summary
from summarizer import ChatMessage, Summary, summarize

load_dotenv()
log = logging.getLogger("summary-bot")

MAX_FETCH = 2000  # hard cap on messages read per command
SUMMARY_SLOTS = asyncio.Semaphore(2)  # summaries computed at once, across all servers
NO_PINGS = discord.AllowedMentions.none()  # quotes must never ping anyone


def read_guild_id() -> int | None:
    """Read the optional test server ID; exit with a clear message if it is invalid."""
    value = os.getenv("DISCORD_GUILD_ID", "").strip()
    if not value:
        return None
    if not value.isdecimal():
        raise SystemExit("DISCORD_GUILD_ID must be a server ID (digits only), or left empty.")
    return int(value)


class SummaryBot(discord.Client):
    def __init__(self) -> None:
        intents = discord.Intents.default()
        intents.message_content = True  # privileged: enable it in the Developer Portal
        super().__init__(intents=intents, allowed_mentions=NO_PINGS)
        self.tree = app_commands.CommandTree(self)

    async def setup_hook(self) -> None:
        guild_id = read_guild_id()
        if guild_id:
            # Syncing to one server makes commands appear instantly (good for testing).
            guild = discord.Object(id=guild_id)
            self.tree.copy_global_to(guild=guild)
            await self.tree.sync(guild=guild)
            log.info("Slash commands synced to guild %s", guild_id)
        else:
            await self.tree.sync()
            log.info("Slash commands synced globally")

    async def on_ready(self) -> None:
        log.info("Logged in as %s (id %s)", self.user, self.user.id if self.user else "?")


bot = SummaryBot()


def user_can_read(interaction: discord.Interaction, channel: discord.TextChannel | None) -> bool:
    """Check the user's own access: the bot can often read more than the person asking."""
    if channel is None:
        permissions = interaction.permissions  # the user's permissions in the current channel
    else:
        permissions = channel.permissions_for(interaction.user)  # type: ignore[arg-type]
    return permissions.view_channel and permissions.read_message_history


async def fetch_messages(
    channel: discord.abc.Messageable,
    *,
    limit: int,
    after: datetime | None = None,
    stop_at_author: int | None = None,
) -> list[ChatMessage]:
    """Read recent human messages from a channel, newest first.

    With `stop_at_author` (a user ID), only messages newer than that user's last one are
    returned.
    """
    messages = []
    async for message in channel.history(limit=limit, after=after, oldest_first=False):
        if message.author.id == stop_at_author:
            break
        if message.author.bot or not message.content:
            continue
        messages.append(
            ChatMessage(
                author=message.author.display_name,
                content=message.content,
                timestamp=message.created_at,
                url=message.jump_url,
            )
        )
    return messages


async def summarize_in_background(messages: list[ChatMessage]) -> Summary:
    """Run the CPU-heavy work in a thread, so the bot can keep answering others."""
    async with SUMMARY_SLOTS:
        return await asyncio.to_thread(summarize, messages)


async def reply_with_summary(
    interaction: discord.Interaction,
    *,
    limit: int,
    scope: str,
    after: datetime | None = None,
    channel: discord.TextChannel | None = None,
    private: bool = False,
    since_last_message: bool = False,
) -> None:
    """Summarize `channel` (default: the current one) and reply to the command.

    `scope` describes the messages covered, for the title. `since_last_message` stops at
    the user's own last message.
    """
    if not user_can_read(interaction, channel):
        await interaction.response.send_message(
            "You need permission to read that channel's history.", ephemeral=True
        )
        return

    # People here may not have access to the other channel, so keep that reply private.
    is_other_channel = channel is not None and channel.id != interaction.channel_id
    private = private or is_other_channel

    # Discord wants an answer within 3 seconds; deferring shows "thinking..." meanwhile.
    await interaction.response.defer(thinking=True, ephemeral=private)

    # The commands are server-only, where the current channel always holds messages.
    target = cast(discord.abc.Messageable, channel or interaction.channel)
    try:
        messages = await fetch_messages(
            target,
            limit=limit,
            after=after,
            stop_at_author=interaction.user.id if since_last_message else None,
        )
    except discord.Forbidden:
        await interaction.followup.send(
            "I can't read that channel's history. Give me the **View Channel** and "
            "**Read Message History** permissions there.",
            ephemeral=private,
        )
        return

    if since_last_message and not messages:
        await interaction.followup.send(
            "You're all caught up: nothing new since your last message.", ephemeral=private
        )
        return

    summary = await summarize_in_background(messages)
    channel_name = getattr(target, "name", None)
    title = f"#{channel_name} — {scope}" if channel_name else scope
    await interaction.followup.send(
        format_summary(summary, title),
        allowed_mentions=NO_PINGS,
        ephemeral=private,
        suppress_embeds=True,
    )


# Reading history is slow and rate limited, so stop one person from flooding the bot.
summary_cooldown = app_commands.checks.cooldown(2, 30.0)


@bot.tree.command(name="summary", description="Summarize what a channel talked about recently")
@app_commands.describe(
    hours="How many hours back to look (default 6)",
    channel="Channel to summarize (default: this one). Other channels reply privately",
    private="Only show the summary to you",
)
@app_commands.guild_only()
@summary_cooldown
async def summary_command(
    interaction: discord.Interaction,
    hours: app_commands.Range[int, 1, 168] = 6,
    channel: discord.TextChannel | None = None,
    private: bool = False,
) -> None:
    after = discord.utils.utcnow() - timedelta(hours=hours)
    await reply_with_summary(
        interaction,
        limit=MAX_FETCH,
        after=after,
        scope=f"last {hours}h",
        channel=channel,
        private=private,
    )


@bot.tree.command(name="topics", description="List the main topics in the last N messages")
@app_commands.describe(
    messages="How many recent messages to read (default 300)",
    channel="Channel to summarize (default: this one). Other channels reply privately",
    private="Only show the summary to you",
)
@app_commands.guild_only()
@summary_cooldown
async def topics_command(
    interaction: discord.Interaction,
    messages: app_commands.Range[int, 20, MAX_FETCH] = 300,
    channel: discord.TextChannel | None = None,
    private: bool = False,
) -> None:
    await reply_with_summary(
        interaction,
        limit=messages,
        scope=f"last {messages} messages",
        channel=channel,
        private=private,
    )


@bot.tree.command(name="catchup", description="What you missed since your last message here")
@app_commands.guild_only()
@summary_cooldown
async def catchup_command(interaction: discord.Interaction) -> None:
    await reply_with_summary(
        interaction,
        limit=MAX_FETCH,
        scope="since your last message",
        private=True,
        since_last_message=True,
    )


@bot.tree.error
async def on_command_error(
    interaction: discord.Interaction, error: app_commands.AppCommandError
) -> None:
    """Always answer the user; without this a failed command just hangs."""
    if isinstance(error, app_commands.CommandOnCooldown):
        text = f"Slow down a little: try again in {error.retry_after:.0f}s."
    else:
        log.error("Command failed", exc_info=error)
        text = "Something went wrong while making that summary. Please try again later."
    try:
        if interaction.response.is_done():
            await interaction.followup.send(text, ephemeral=True)
        else:
            await interaction.response.send_message(text, ephemeral=True)
    except discord.HTTPException:
        log.warning("Could not report the error to the user", exc_info=True)


def main() -> None:
    token = os.getenv("DISCORD_TOKEN", "").strip()
    if not token:
        raise SystemExit(
            "DISCORD_TOKEN is not set. Copy .env.example to .env and add your bot token."
        )
    read_guild_id()  # fail on a bad value before connecting
    try:
        bot.run(token, root_logger=True)
    except discord.LoginFailure:
        raise SystemExit(
            "Discord rejected DISCORD_TOKEN. Reset it in the Developer Portal."
        ) from None
    except discord.PrivilegedIntentsRequired:
        raise SystemExit(
            "Turn on Message Content Intent for this bot in the Developer Portal (Bot tab)."
        ) from None


if __name__ == "__main__":
    main()

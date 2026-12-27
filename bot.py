"""Discord bot that summarizes the topics of a channel's recent conversation."""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import timedelta

import discord
from discord import app_commands
from dotenv import load_dotenv

from summarizer import ChatMessage, format_summary, summarize

load_dotenv()
log = logging.getLogger("summary-bot")

MAX_FETCH = 2000  # hard cap on messages read per command
NO_PINGS = discord.AllowedMentions.none()  # quotes must never ping anyone


class SummaryBot(discord.Client):
    def __init__(self) -> None:
        intents = discord.Intents.default()
        intents.message_content = True  # privileged: enable it in the Developer Portal
        super().__init__(intents=intents, allowed_mentions=NO_PINGS)
        self.tree = app_commands.CommandTree(self)

    async def setup_hook(self) -> None:
        guild_id = os.getenv("DISCORD_GUILD_ID")
        if guild_id:
            # Syncing to one server makes commands appear instantly (good for testing).
            guild = discord.Object(id=int(guild_id))
            self.tree.copy_global_to(guild=guild)
            await self.tree.sync(guild=guild)
            log.info("Slash commands synced to guild %s", guild_id)
        else:
            await self.tree.sync()
            log.info("Slash commands synced globally")

    async def on_ready(self) -> None:
        log.info("Logged in as %s (id %s)", self.user, self.user.id if self.user else "?")


bot = SummaryBot()


async def fetch_messages(channel, *, limit: int, after=None) -> list[ChatMessage]:
    """Read recent human messages from a channel, newest first."""
    messages = []
    async for msg in channel.history(limit=limit, after=after, oldest_first=False):
        if msg.author.bot or not msg.content:
            continue
        messages.append(ChatMessage(msg.author.display_name, msg.content, msg.created_at))
    return messages


async def reply_with_summary(
    interaction: discord.Interaction, *, limit: int, after=None, scope: str
) -> None:
    await interaction.response.defer(thinking=True)
    try:
        messages = await fetch_messages(interaction.channel, limit=limit, after=after)
    except discord.Forbidden:
        await interaction.followup.send(
            "I can't read this channel's history. Give me the **View Channel** and "
            "**Read Message History** permissions here."
        )
        return

    # The NLP work is CPU-bound; run it off the event loop so the bot stays responsive.
    summary = await asyncio.to_thread(summarize, messages)
    name = getattr(interaction.channel, "name", None)
    title = f"#{name} — {scope}" if name else scope
    await interaction.followup.send(format_summary(summary, title), allowed_mentions=NO_PINGS)


@bot.tree.command(name="summary", description="Summarize what this channel talked about recently")
@app_commands.describe(hours="How many hours back to look (default 6)")
async def summary_command(
    interaction: discord.Interaction, hours: app_commands.Range[int, 1, 168] = 6
) -> None:
    after = discord.utils.utcnow() - timedelta(hours=hours)
    await reply_with_summary(interaction, limit=MAX_FETCH, after=after, scope=f"last {hours}h")


@bot.tree.command(name="topics", description="List the main topics in the last N messages")
@app_commands.describe(messages="How many recent messages to read (default 300)")
async def topics_command(
    interaction: discord.Interaction, messages: app_commands.Range[int, 20, MAX_FETCH] = 300
) -> None:
    await reply_with_summary(interaction, limit=messages, scope=f"last {messages} messages")


def main() -> None:
    token = os.getenv("DISCORD_TOKEN")
    if not token:
        raise SystemExit(
            "DISCORD_TOKEN is not set. Copy .env.example to .env and add your bot token."
        )
    bot.run(token, root_logger=True)


if __name__ == "__main__":
    main()

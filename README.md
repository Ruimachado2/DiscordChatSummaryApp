# Discord Chat Summary Bot

[![CI](https://github.com/Ruimachado2/DiscordChatSummaryApp/actions/workflows/ci.yml/badge.svg)](https://github.com/Ruimachado2/DiscordChatSummaryApp/actions/workflows/ci.yml)

A Python Discord bot that reads a channel's recent messages and summarizes the
**topics of conversation**, without using an LLM.

Example output:

```
Topics in #general — last 6h
37 messages · 5 people · 3 conversation(s)

1. trail · saturday · hike · ridge  (11 msgs · erin, dave, alice +2)
> the ridge trail is great but muddy after rain, bring good boots — alice

2. pizza · vegetarian · lunch · friday  (9 msgs · erin, carol, dave +2)
> yes! the margherita pizza is amazing, the crust is so thin — erin

3. docker · build · image · pinned  (8 msgs · alice, carol, bob)
> PR is up, the docker build passes with the pinned image — carol
```

## How it works

No AI model writes the summary. The bot uses older, statistical NLP methods (see [summarizer.py](summarizer.py)):

1. **Clean**: strip URLs, mentions, emoji, code, spoilers, punctuation and filler words ("lol", "yeah", "the").
2. **Match word forms**: "hike", "hikes" and "hiking" count as one word.
3. **Weight words (TF-IDF)**: words used a lot in a message but rarely overall score highest.
4. **Group into topics (NMF)**: finds sets of words that tend to appear together, and assigns each message to its strongest topic.
5. **Pick a quote (TextRank)**: chooses the one real message most similar to the rest of its topic.

Topics are found across all the messages read, so one topic can span several conversations.
The conversation count in the header is separate: a new conversation starts after more than
30 minutes of silence.

The [code guide](docs/CODE_GUIDE.md) explains each step in detail.

**Limits:** it can name topics and quote messages, but it can't write new sentences.
It works best on busy channels where people stay on a subject. It currently only
handles English filler words and word endings.

## Commands

| Command | Description |
|---------|-------------|
| `/summary [hours]` | Topics from the last N hours (default 6, max 168) |
| `/topics [messages]` | Topics from the last N messages (default 300, max 2000) |
| `/catchup` | What you missed since your own last message here (up to 2000 messages). Only you see it |

`/summary` and `/topics` also take:

- `channel`: summarize another text channel. You must be able to read it yourself, and the reply is only visible to you.
- `private`: only show the reply to you.

Each quote links to the original message. Bot messages are ignored, quotes never ping
anyone, and each person can ask for two summaries per 30 seconds.

## Setup

### 1. Install

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Try it without Discord

```powershell
python demo.py
```

This summarizes [samples/sample_chat.txt](samples/sample_chat.txt). Pass your own file in the same format to test other chats.

### 3. Create the Discord bot

1. Go to https://discord.com/developers/applications, then **New Application**.
2. **Bot** tab: click **Reset Token** and copy the token.
3. On the same tab, turn on **Message Content Intent** (without it the bot sees empty messages).
4. **OAuth2 → URL Generator**: tick scopes `bot` and `applications.commands`, and bot
   permissions **View Channels**, **Send Messages**, **Read Message History**. Open
   the generated URL to invite the bot to your server.

### 4. Configure and run

```powershell
Copy-Item .env.example .env
```

Put your token in `.env` as `DISCORD_TOKEN`. Optionally set `DISCORD_GUILD_ID` to your
test server's ID so slash commands appear instantly. Then:

```powershell
python bot.py
```

## Development

```powershell
pip install -r requirements-dev.txt
pre-commit install
```

`pre-commit install` is optional: it lints and formats files on each commit. The checks
CI runs on every pull request:

```powershell
python -m ruff check .
python -m ruff format --check .
python -m mypy
python -m pytest -n auto
```

## Project layout

| File | Purpose |
|------|---------|
| [text_cleaning.py](text_cleaning.py) | Turns messages into plain, comparable words |
| [summarizer.py](summarizer.py) | Finds the topics, no Discord code |
| [formatting.py](formatting.py) | Turns a summary into a safe Discord message |
| [bot.py](bot.py) | Discord client and slash commands |
| [demo.py](demo.py) | Run the summarizer on a text file |
| [tests/](tests/) | pytest tests |
| [pyproject.toml](pyproject.toml) | Ruff, mypy and pytest settings |
| [docs/CODE_GUIDE.md](docs/CODE_GUIDE.md) | Detailed explanation of the code |
| [CLAUDE.md](CLAUDE.md) | Project guide for Claude Code |

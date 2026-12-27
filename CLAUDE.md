# CLAUDE.md

Discord bot that summarizes a channel's topics with classic NLP. **No LLM**: that is the
point of the project, so don't add one.

## Commands

Run from the repo root with the virtual environment active (`.venv\Scripts\Activate.ps1`).

| Task | Command |
|------|---------|
| Install | `pip install -r requirements-dev.txt` |
| Tests | `python -m pytest -n auto` |
| Lint | `python -m ruff check .` |
| Format | `python -m ruff format .` |
| Types | `python -m mypy` |
| Try it offline | `python demo.py [chat.txt]` |
| Run the bot | `python bot.py` (needs `DISCORD_TOKEN` in `.env`) |

CI runs the lint, format, type and test commands on every PR. Run them all before pushing.

## Architecture

- `text_cleaning.py`: message text to plain words and stems.
- `summarizer.py`: topic finding.
- `formatting.py`: summary to Discord markdown, including escaping.
- These three must not import `discord`.
- `bot.py`: Discord client, slash commands, message fetching. Keep NLP out of it.
- `demo.py`: runs the summarizer on a text file.

`docs/CODE_GUIDE.md` explains the code in detail. Update it when behavior or defaults change.

## Code style

Write for a mid-level developer who doesn't know NLP: small functions named after what they
do, full words over abbreviations, and comments that explain why, not what.

## Rules

- Quotes come from users: always send with `AllowedMentions.none()`, so nothing pings.
- Never show a user messages they could not read themselves: check their permissions, and reply
  privately when summarizing another channel.
- Replies must stay within Discord's 2000-character limit.
- `summarize()` is CPU-bound: call it through `asyncio.to_thread`, never on the event loop.
- Results must be deterministic (fixed `random_state`).
- Tests never touch the network or need a token; fake the Discord objects.
- Never commit `.env`. Document new settings in `.env.example` and the README.
- Work on a branch and merge through a PR.

# Discord Chat Summary Bot

A Python Discord bot that reads a channel's recent messages and summarizes the
**topics of conversation**, without using an LLM.

## How it works (planned)

Instead of a large language model, the bot uses classic NLP and statistics:

1. **Collect** recent messages from a channel (e.g. the last N messages or last X hours).
2. **Clean** the text: strip URLs, mentions, emojis, code blocks, and stopwords.
3. **Segment** the chat into conversation chunks by time gaps between messages.
4. **Extract topics** using one or more of:
   - **Keyword extraction**: TF-IDF, RAKE, or YAKE to find the key terms per chunk.
   - **Topic modeling**: LDA/NMF (scikit-learn) to group messages into topics.
5. **Summarize** with extractive methods such as TextRank, which picks the most
   representative existing messages instead of generating new text.
6. **Report** back to Discord, for example:

   ```
   Topics in #general (last 6h):
   • deployment, server, docker - "has anyone fixed the docker build yet?"
   • weekend, hiking, weather   - "Saturday looks sunny, trail at 9?"
   ```

## Planned commands

| Command               | Description                                   |
|-----------------------|-----------------------------------------------|
| `/summary [hours]`    | Summarize topics from the last N hours        |
| `/topics [messages]`  | List top topics from the last N messages      |

## Tech stack

- Python 3.11+
- [discord.py](https://discordpy.readthedocs.io/): Discord API
- scikit-learn: TF-IDF, LDA/NMF
- YAKE / RAKE: keyword extraction
- sumy or networkx: TextRank extractive summarization

## Status

Early planning. No code yet.

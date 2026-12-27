# Code guide

How the bot works inside, file by file. For installing and running it, see the
[README](../README.md).

## Contents

1. [Overview](#overview)
2. [What happens when someone runs a command](#what-happens-when-someone-runs-a-command)
3. [text_cleaning.py: messages to words](#text_cleaningpy-messages-to-words)
4. [summarizer.py: finding topics](#summarizerpy-finding-topics)
5. [formatting.py: writing the reply](#formattingpy-writing-the-reply)
6. [bot.py: the Discord side](#botpy-the-discord-side)
7. [demo.py: running without Discord](#demopy-running-without-discord)
8. [Tests and CI](#tests-and-ci)
9. [Settings you can tune](#settings-you-can-tune)
10. [Known limits](#known-limits)
11. [How to make common changes](#how-to-make-common-changes)

## Overview

Messages flow through three modules that know nothing about Discord's API, so they can be
tested and run offline:

```mermaid
flowchart LR
    D[Discord channel] --> B[bot.py]
    F[Text file] --> E[demo.py]
    B -- list of ChatMessage --> S[summarizer.py]
    E -- list of ChatMessage --> S
    S <-- words and stems --> T[text_cleaning.py]
    S -- Summary --> R[formatting.py]
    R --> O[Reply text]
```

- [`text_cleaning.py`](../text_cleaning.py) turns a message into comparable words.
- [`summarizer.py`](../summarizer.py) finds the topics.
- [`formatting.py`](../formatting.py) turns the result into a safe Discord message.
- [`bot.py`](../bot.py) handles commands, permissions and fetching messages. It contains no
  language processing.
- [`demo.py`](../demo.py) runs the same steps on a text file.

No AI model is involved. Topics come from word statistics, and every quote is a real message.

## What happens when someone runs a command

Example: `/summary hours:6`.

1. Discord sends the bot an *interaction*. The cooldown is checked first.
2. `summary_command` works out the start time and calls `reply_with_summary`.
3. `reply_with_summary` checks that the **user** may read the channel.
4. It *defers* the reply, which shows "thinking…". Discord expects an answer within 3
   seconds, and reading history can take longer.
5. `fetch_messages` reads the history and turns it into `ChatMessage` objects.
6. `summarize_in_background` runs `summarize` in a separate thread and returns a `Summary`.
7. `format_summary` turns that into text, which is sent as the reply.

If a step raises an unexpected error, `on_command_error` logs it and tells the user.

## text_cleaning.py: messages to words

**`clean_text`** removes code, spoilers, links, mentions, custom emoji and punctuation, and
lowercases the rest. Apostrophes are deleted, not replaced by a space, so "don't" becomes
"dont" and matches the filler list. Spoilers are removed so their words can't become keywords.

**`tokenize`** keeps words of three or more letters that aren't in `STOP_WORDS`. That set
combines scikit-learn's English list ("the", "and") with `CHAT_STOP_WORDS` ("lol", "yeah").

**`stem`** cuts common endings so different forms of a word match:

| Words | Stem |
|-------|------|
| hike, hikes, hiking | `hik` |
| party, parties | `party` |
| plan, planning | `plan` |
| bring, need, class | unchanged |

Stems can look odd, but users never see them.

A full example:

```text
Hiking the <@12> ridge trails lol https://x.com ||secret||
clean_text -> "hiking the ridge trails lol"
tokenize   -> hiking, ridge, trails
stem       -> hik, ridg, trail
```

## summarizer.py: finding topics

### Data types

| Type | Holds |
|------|-------|
| `ChatMessage` | `author`, `content`, `timestamp`, and an optional `url` back to the original message |
| `Topic` | `keywords`, the chosen `quote` (a `ChatMessage`), `message_count`, and `participants`, most active first |
| `Summary` | The `topics`, largest first, plus message, participant and conversation counts |

### `summarize`

The entry point. It drops blank messages, sorts the rest by time (the bot supplies them newest
first), asks `_find_topics` for the topics, and adds the counts.

`split_conversations` starts a new conversation after more than 30 minutes of silence. That
number only appears in the reply's header: topics are found across all messages, so one topic
can span several conversations.

### `_find_topics`, step by step

**1. Score the words (`_score_words`).** TF-IDF turns each message into a row of numbers, one
per stem. A word scores high if it matters in that message but is uncommon overall.

- `min_df=2` ignores words found in only one message, since they can't connect messages.
- `sublinear_tf=True` stops a word repeated many times in one message from dominating.
- The `analyzer` only stems, because the words are already split.

If no word appears in two messages, scikit-learn raises `ValueError` and there are no topics.
Messages without any scored word are left out from here on, but still count in the header.

**2. Group the messages (`_group_into_topics`).** Non-negative matrix factorization (NMF) looks
for sets of words that tend to appear together. It produces two tables:

- `message_weights`: how strongly each message belongs to each topic. Each message goes to its
  strongest.
- `stem_weights`: how strongly each stem belongs to each topic. The top four become keywords.

NMF must be told how many topics to find. The code guesses one per 8 usable messages, with at
least 1 and at most 5. Groups with fewer than 3 messages are then dropped. A fixed
`random_state` makes the same input always give the same result.

**3. Name the topic (`_most_used_forms`).** Keywords are found as stems, so each is shown as the
real word people used most: "hiking", not "hik".

**4. Pick a quote (`_pick_quote`).** `_textrank` applies the idea behind Google's PageRank to
messages. Each message "votes" for messages with similar words, and votes from well-connected
messages count for more. After 50 rounds, the highest score is the most typical message of the
topic. Messages under six words have their score reduced, so "docker build" doesn't beat a
full sentence.

## formatting.py: writing the reply

`format_summary` writes a header and one block per topic. Discord rejects messages over 2000
characters, so it stops before a block that wouldn't fit. The smallest topics are lost first.

People write the quotes and names, so they are made safe first:

- `render_quote` replaces code blocks with `[code]` and spoilers with `[spoiler]`, **then**
  shortens to 180 characters. The order matters: cutting a spoiler in half would remove its
  closing `||` and reveal the text.
- `escape_markdown` puts a backslash before characters such as `*` and `_`, so they show as
  typed. It also escapes `[`, so a quote can't hide a link's address behind other text. Plain
  links and mentions are left alone, because escaping would break them.

## bot.py: the Discord side

### Startup

`main` reads settings from the environment, which `load_dotenv` fills from `.env`:

| Setting | Required | Purpose |
|---------|----------|---------|
| `DISCORD_TOKEN` | Yes | The bot's login |
| `DISCORD_GUILD_ID` | No | Registers commands in one server only, where they appear at once |

A missing or rejected token, an invalid server ID, or a disabled Message Content Intent ends
the program with a message saying what to fix.

`SummaryBot` is the Discord client. It requests the *message content* intent, without which
message text arrives empty. Discord calls `setup_hook` once at login, which registers the slash
commands.

### Commands

| Command | Reads | Visible to |
|---------|-------|------------|
| `/summary` | Last 1 to 168 hours, up to 2000 messages | Everyone, unless `private` or another channel |
| `/topics` | Last 20 to 2000 messages | Everyone, unless `private` or another channel |
| `/catchup` | Back to your own last message, up to 2000 messages | Only you |

Each command function is thin: it picks the limits and passes them to `reply_with_summary`.
Discord enforces the ranges (`app_commands.Range`) before the bot is called.
`guild_only` keeps the commands out of direct messages.

### `fetch_messages`

Reads history newest first, so when a limit is hit, the oldest messages are the ones left out.
It skips bots and messages without text, such as image-only posts. Skipped messages still
count towards the limit.

For `/catchup`, `stop_at_author` ends the loop at the user's own latest message. If there isn't
one within the limit, the summary covers everything that was read.

### Privacy and safety rules

- **The user's permissions are checked, not just the bot's.** The bot can often read more than
  the person asking, so `user_can_read` requires both *View Channel* and *Read Message History*.
- **Summaries of another channel are always private.** People in the current channel may not
  have access to the other one.
- **Nothing pings.** `NO_PINGS` is set on the client and again when sending a summary.
- **Link previews are off** (`suppress_embeds`), so quoted links don't fill the channel.

### Staying responsive

- `summarize_in_background` uses `asyncio.to_thread` to move the number crunching off the event loop. Otherwise the bot would
  freeze for everyone during a summary.
- `SUMMARY_SLOTS` lets two summaries compute at once across all servers. Others wait.
- `summary_cooldown` allows each person two summaries per 30 seconds in each server. One object
  is used on all three commands, so they share the allowance.

### Errors

`on_command_error` handles cooldowns and unexpected failures. A deferred interaction has
already been answered, so `is_done()` decides between a first response and a follow-up. The user
sees a general message, and the details go to the log.

If the *bot* lacks permission, `reply_with_summary` catches `discord.Forbidden` and names the
permissions it needs.

## demo.py: running without Discord

```powershell
python demo.py path\to\chat.txt
```

Without a path it uses [`samples/sample_chat.txt`](../samples/sample_chat.txt). Each line is
`YYYY-MM-DD HH:MM | author | message`. Blank lines and lines starting with `#` are skipped, and
only the first two `|` separate fields, so messages may contain more. This is the quickest way
to see the effect of a change to the summarizer.

## Tests and CI

| File | Covers |
|------|--------|
| [`tests/test_summarizer.py`](../tests/test_summarizer.py) | Topics in the sample chat, conversation splitting, edge cases |
| [`tests/test_text_cleaning.py`](../tests/test_text_cleaning.py) | Cleaning and stems |
| [`tests/test_formatting.py`](../tests/test_formatting.py) | Safe quotes, links, names, the length limit |
| [`tests/test_bot.py`](../tests/test_bot.py) | Fetching, permissions, private replies, `/catchup`, errors, startup settings |

The bot tests use small fakes (`FakeChannel`, `fake_interaction`) in place of Discord, so they
need no token or network. They can't prove that Discord itself accepts a command, so try new
commands on a test server too.

[`ci.yml`](../.github/workflows/ci.yml) runs linting, formatting and type checks on Python 3.12,
and the tests on 3.11, 3.12 and 3.13, for every pull request and every push to `main`.

## Settings you can tune

These are values in the code, not environment settings.

| Value | Where | Default | Effect of raising it |
|-------|-------|---------|----------------------|
| `max_topics` | `summarize` | 5 | Longer replies |
| `min_topic_messages` | `summarize` | 3 | Fewer, better supported topics |
| `keywords_per_topic` | `summarize` | 4 | Longer topic titles |
| `gap` | `summarize` | 30 min | Fewer conversations counted in the header |
| `MESSAGES_PER_TOPIC` | `summarizer.py` | 8 | Fewer, broader topics |
| `QUOTE_LIMIT` | `formatting.py` | 180 | Longer quotes, so fewer topics may fit |
| `MAX_FETCH` | `bot.py` | 2000 | Longer history, slower replies |
| `SUMMARY_SLOTS` | `bot.py` | 2 | More summaries at once, more CPU use |
| `summary_cooldown` | `bot.py` | 2 per 30 s | More requests per person |

## Known limits

- It can't write new sentences. It only names topics and quotes messages.
- Filler words and stems are English only.
- The stemmer is simple: irregular forms such as "ran" and "run" stay separate, and
  unrelated words can occasionally share a stem.
- Each message belongs to one topic, even if it mentions two.
- People are told apart by display name, so two with the same name count as one.
- The `channel` option accepts text and announcement channels, not threads. To summarize a
  thread, run the command inside it.

## How to make common changes

**Ignore another filler word.** Add it to `CHAT_STOP_WORDS` in `text_cleaning.py`, in lowercase and without
apostrophes.

**Add a command.** Copy the shape of `topics_command`: `guild_only`, `summary_cooldown`, then a
call to `reply_with_summary`, which brings the permission checks. Add a test and a README row.

**Change how topics are found.** Edit `summarizer.py`, compare `python demo.py` before and after,
then run the tests. Also try a chat of your own, because the sample is small and tidy.

Before opening a pull request, run the checks listed under *Development* in the
[README](../README.md#development).

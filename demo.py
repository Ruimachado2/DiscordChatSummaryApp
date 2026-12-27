"""Try the summarizer without Discord: python demo.py [path/to/chat.txt]

Chat file format, one message per line:
    YYYY-MM-DD HH:MM | author | message
Lines starting with # are ignored.
"""

from __future__ import annotations

import io
import sys
from datetime import datetime
from pathlib import Path

from formatting import format_summary
from summarizer import ChatMessage, summarize

DEFAULT_SAMPLE = Path(__file__).parent / "samples" / "sample_chat.txt"


def load_chat(path: Path) -> list[ChatMessage]:
    messages = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        when, author, content = (part.strip() for part in line.split("|", 2))
        messages.append(ChatMessage(author, content, datetime.strptime(when, "%Y-%m-%d %H:%M")))
    return messages


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SAMPLE
    summary = summarize(load_chat(path))
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles may default to cp1252
    print(format_summary(summary, path.name))


if __name__ == "__main__":
    main()

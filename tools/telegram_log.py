#!/usr/bin/env python3
"""Turn an Intent log pasted through a chat app (Telegram) back into one JSON object per line.

Chat apps split long messages and prefix each part with "[date time] Sender: "; this strips
those prefixes, rejoins the parts and writes clean JSONL.  Usage: telegram_log.py in.log out.jsonl
"""
import json, re, sys

text = open(sys.argv[1], encoding="utf-8").read()
# "[11/30/26 9:35 PM] Name: " (the space before AM/PM may be a narrow no-break space).
text = re.sub(r"\n?\[\d+/\d+/\d+\s[\d:]+\s[AP]M\][^:\n]*:\s", "", text)
out, bad = [], 0
for line in text.split("\n"):
    line = line.strip()
    if not line.startswith("{"):
        continue
    try:
        out.append(json.loads(line))
    except json.JSONDecodeError:
        bad += 1
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for d in out:
        f.write(json.dumps(d) + "\n")
print(f"{len(out)} events, {bad} unparseable", file=sys.stderr)

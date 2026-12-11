"""Compare the Swift tokenizer (corecheck tok) with HF tokenizers on sample strings.
Usage: python -I check_tokenizer.py <hf_dir> <corecheck binary> <resources dir>"""
import subprocess, sys
from tokenizers import Tokenizer
tk = Tokenizer.from_file(sys.argv[1] + "/tokenizer.json")
samples = [
    "Hello world", "I don't think it's going to rain today.", "  two  spaces and\ttab",
    "Numbers 12345 and 3.14!", "Line one\nLine two\n\nthree", "naïve café — résumé",
    "We'll see what they've done; it'll be OK?!", "emoji 😀 test", "(parenthesis) \"quotes\" 'single'",
    "trailing space ", " leading", "ALLCAPS WORDS", "can't won't shouldn't I'm", "x\n  indented",
]
inp = "\n".join(s.replace("\n", "\\n") for s in samples) + "\n"
out = subprocess.run([sys.argv[2], sys.argv[3], "tok"], input=inp, capture_output=True, text=True).stdout.splitlines()
bad = 0
for s, o in zip(samples, out):
    ref = tk.encode(s).ids
    got = [int(x) for x in o.split()]
    if ref != got:
        bad += 1
        print("MISMATCH", repr(s), "\n  ref", ref, "\n  got", got)
print(f"{len(samples) - bad}/{len(samples)} match")

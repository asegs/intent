"""Build the swipe lexicon: one line per word, "<display form>\t<zipf frequency>[\t<flags>]".

Flags: "o" = offensive (profanity / slurs, from the LDNOOBW list plus simple inflections),
"a" = abbreviation. Both stay swipeable but the keyboard down-ranks them, and offensive
words are never offered as unprompted next-word predictions.

Frequencies come from wordfreq (web/subtitle/etc. text), which also contains typos and
fragments ("somthing", "mt"). Every word must therefore also appear in SCOWL, the word
lists behind most open-source spell checkers (sizes <= 70, no abbreviation lists).
SCOWL's casing is used for display, so proper nouns come out capitalized ("London").

Zipf frequency = log10(occurrences per billion words); ~7 for "the", ~1 for rare
words. Only words whose letters (ignoring apostrophes) are a-z are kept, since those
are the only ones a swipe over the letter keys can produce.

Usage: python -I build_lexicon.py <out_file> <scowl final dir> <ldnoobw en file> [count]
"""
import os
import re
import sys

from wordfreq import top_n_list, zipf_frequency

OK = re.compile(r"^[A-Za-z]+('[A-Za-z]+)?$")
SPELLINGS = ("english", "american", "british", "british_z", "canadian", "australian", "variant_1")
KINDS = ("words", "upper", "proper-names", "contractions")
MAX_SIZE = 70
ABBREV_MAX_SIZE = 50
# Ordinary / clinical words the blocklist (or our suffix expansion) catches; not down-ranked.
NOT_OFFENSIVE = set("""
sex sexes sexual sexually sexuality sexy suck sucks sucking sucked sucker butter butts butt
spicy spices spiced hardcore escort escorts escorted escorting domination intercourse nipple
nipples nude nudes nudity naked penis vagina anus genitals pornography playboy snatch snatched
snatching cummings cocky cockpit rape rapes raped raping rapist rapists incest pedophile topless
kinky masturbation orgasm orgasms panties erotic xx bondage semen threesome viagra breast breasts
gay gays lesbian lesbians queer homosexual bisexual transgender trans negro hooker hookers
""".split())
SUFFIXES = ("", "s", "es", "ed", "ing", "in", "er", "ers", "y", "head", "heads")
# Abbreviations / chat words worth swiping even though SCOWL files them separately.
EXTRA = {
    "mr": "Mr", "mrs": "Mrs", "ms": "Ms", "dr": "Dr", "st": "St", "tv": "TV", "uk": "UK",
    "usa": "USA", "eu": "EU", "lol": "lol", "omg": "omg", "btw": "btw", "app": "app",
    "apps": "apps", "vs": "vs", "etc": "etc", "pm": "pm", "am": "am", "ai": "AI",
    "haha": "haha", "bro": "bro", "youtube": "YouTube", "iphone": "iPhone", "ipad": "iPad",
    "wifi": "wifi", "email": "email", "emails": "emails", "online": "online", "ok": "OK",
}


def load_scowl(final_dir, kinds=KINDS, max_size=MAX_SIZE):
    words = set()
    for name in os.listdir(final_dir):
        base, _, size = name.rpartition(".")
        if not size.isdigit() or int(size) > max_size:
            continue
        spelling, _, kind = base.partition("-")
        if spelling in SPELLINGS and kind in kinds:
            with open(os.path.join(final_dir, name), encoding="iso-8859-1") as f:
                words.update(line.strip() for line in f)
    return words


def load_offensive(path):
    roots = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            w = line.strip().lower()
            if re.match(r"^[a-z']+$", w):
                roots.add(w)
    return {r + suf for r in roots for suf in SUFFIXES} - NOT_OFFENSIVE


def display_form(w, dictionary, abbrevs, offensive):
    """wordfreq is lowercase; return (display form, flags) or None if not a word."""
    if len(w) == 1:
        return {"a": ("a", ""), "i": ("I", "")}.get(w)
    if w in EXTRA:
        return EXTRA[w], ""
    flags = "o" if w in offensive else ""
    for form in (w, w[0].upper() + w[1:], w.upper()):
        if form in dictionary and OK.match(form):
            return form, flags
    if flags and OK.match(w):
        return w, flags  # offensive words stay typeable even if the dictionary omits them
    for form in (w, w[0].upper() + w[1:], w.upper()):
        if form in abbrevs and OK.match(form):
            return form, "a"
    return None


def main():
    out, scowl_dir, bad_path = sys.argv[1], sys.argv[2], sys.argv[3]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 60000
    dictionary = load_scowl(scowl_dir)
    abbrevs = load_scowl(scowl_dir, kinds=("abbreviations",), max_size=ABBREV_MAX_SIZE)
    offensive = load_offensive(bad_path)
    seen = set()
    rows = []
    dropped = []
    for w in top_n_list("en", n * 4, wordlist="large"):
        if w in seen:
            continue
        seen.add(w)
        res = display_form(w, dictionary, abbrevs, offensive)
        if res is None:
            if len(dropped) < 40 and re.match(r"^[a-z']+$", w):
                dropped.append(w)
            continue
        form, flags = res
        rows.append((form, zipf_frequency(w, "en", wordlist="large"), flags))
        if len(rows) >= n:
            break
    with open(out, "w", encoding="utf-8") as f:
        for w, z, fl in rows:
            f.write(f"{w}\t{z:.2f}\t{fl}\n" if fl else f"{w}\t{z:.2f}\n")
    print(len(rows), "words from", len(dictionary), "dictionary entries; last:", rows[-1])
    print("examples dropped:", " ".join(dropped))
    print("flagged offensive:", sum(1 for r in rows if r[2] == "o"), "abbreviations:", sum(1 for r in rows if r[2] == "a"))


if __name__ == "__main__":
    main()

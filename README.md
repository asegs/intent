# Intent: a swipe keyboard with a local LLM

An iOS custom keyboard with gesture typing. Swipe shapes are matched against about 60k
English words, and the best candidates are re-ranked by a small language model
(SmolLM2-135M, int8) that runs entirely on the phone and reads the text around the
cursor. Nothing leaves the device. The keyboard learns how you swipe as you use it.

## Install

Build and install with [xtool](https://github.com/xtool-org/xtool). `model.bin` isn't in the
repo (it's too big for GitHub), so generate it first: see
[Building the resources](#building-the-resources).

```sh
xtool dev run -c release        # phone connected via USB, or on the same network
```

On the phone, go to Settings → General → Keyboard → Keyboards → Add New Keyboard… and add
**Intent**. Switch to it with 🌐. Full Access is optional: it only lets the keyboard hand
its log to the Intent app. Bundle IDs and target names say SwipeKeyboard; only the
visible name is "Intent".

## How a swipe is decoded

1. **Shape** (`SwipeDecoder.swift`). The gesture is resampled to 48 points. Candidates are
   words whose first and last letters lie near the gesture's start and end. Each word's
   path through its keys is compared with the gesture in two ways: DTW for the overall
   shape, and a minimax DP that checks every letter was passed near, in order. Both
   become a heavy-tailed log-likelihood. An upper bound prunes the candidates exactly.
   - **Lift-off.** Fingers overshoot the last letter, or lift before reaching it. So the
     end of the gesture may be trimmed back (up to 2 keys) or extended along its final
     direction (up to 1.6 keys). Either one costs score, depending on how fast the finger
     was moving.
   - **Retries.** A word you just deleted in the same spot is penalized on the re-swipe.
2. **Timing** (`SwipeTiming.swift`). Stops, slowdowns and sharp corners mid-gesture should
   fall on the word's letters, which separates shape-identical words (tip/top). A
   deliberate stall on a letter counts as a doubled letter (to/too, of/off).
3. **Frequency.** Wordfreq Zipf scores as ln P(word), plus boosts learned from your picks.
4. **LLM** (`LlamaModel.swift`, `SwipeEngine.swift`). The candidates that could still win
   (up to about 18) are scored as ln P(word, then a word boundary | text before the cursor).
   - The boundary term stops fragments ("coff") from scoring like the words they start.
   - When editing mid-sentence, the text after the cursor is scored too.
   - All candidates go through one batched tree pass over the cached context. It takes
     about 80–150 ms on a phone.
   - The LLM's own top next words join the candidates if their shape is close.
5. **Personal model** (`PersonalModel.swift`). Counts of the words and word pairs you
   actually end up with.
6. **Score.** A weighted sum of the features above (shape, LLM, frequency, offensive,
   abbreviation, timing, double letter, retry, personal word and pair). The weights are
   tuned on the phone (see Learning). Two optional signals start switched off, and tuning
   turns them on only if your swipes support them: the LLM counting for less when there's
   little text before the cursor, and the shape counting for more on a slow, careful swipe.
7. **Previous-word fix.** Once the current word is ranked, the previous and current words
   are also scored as pairs. If a different previous word is far likelier together with
   the new one, and was already a close second, it's swapped in ("fall me" → "call me").
   The bar offers an undo.

The shape + frequency winner is inserted at once, and the word is swapped if the LLM
disagrees a moment later. The strip shows the alternatives, and backspace right after a
swipe deletes the whole word. While you tap, the strip offers completions; after a space
it offers next-word predictions, both ranked with the LLM.

## Learning

- **Weights.** Every swiped word becomes a training example once its fate is known: kept,
  replaced by a tapped suggestion, deleted and retyped, or a previous-word fix you kept
  or undid. Every 5 examples the weights are refitted (a conditional-logit fit with a
  Gaussian prior toward the defaults). A correction the decoder never offered is scored
  on the failed gesture and added as the chosen candidate, so misses still teach.
- **Touch** (`TouchModel.swift`). Learns where your finger lands on each key, from the
  start and end of swipes and from taps in words you didn't correct. It also learns how
  far short of a key you turn at corners ("reach"). Offsets are shrunk toward the row's
  offset and capped. Word templates are then built through those points.
- **Words.** A word you tap out that isn't in the dictionary is added the second time you
  type it, or the first time if you tap "＋ word". Tapping another suggestion boosts that
  word's frequency.
- **Linked words.** One of your words can be linked (Link… in settings) to dictionary words
  or phrases that mean the same (brb ≡ be right back); the bar offers the most common
  words as you type one. Linked words are scored by the LLM together (summed probability)
  and share their best frequency and personal counts. The keyboard still types what you
  swiped.

## Keyboard features

- **Suggestions** show `swipe · freq · llm`: each word's share of that signal across all
  candidates. The grey line underneath says what happened ("LLM changed tomb → typing").
- **Debug panel.** Tap the grey line to open it. Its left page has the last swipe's top
  candidates with their total, swipe, frequency and LLM shares; tap a row to use that
  word. Its right page has the next-word predictions and completions, with LLM time and
  memory.
- **Blocking.** Hold any suggestion to block that word everywhere. You can still tap it
  out letter by letter.
- **Settings** (⚙︎): toggles for tuning, touch learning, the previous-word fix, learning
  from picks and auto-capitalize, plus lists of your words, links, boosts, blocks and
  recent crashes, each with remove and reset controls.
- **Emoji.** The full set up to Emoji 15.1, with recents and search by CLDR name plus
  chat aliases ("lol", "thanks"). `tools/build_emoji.py` generates `EmojiData.swift`.

## Word list

`tools/build_lexicon.py` takes words from wordfreq that also appear in SCOWL (size ≤ 70),
so common web typos are excluded, and uses SCOWL's casing. Abbreviations are kept, with a
penalty. Profanity and slurs (the LDNOOBW list plus inflections, minus ordinary or
clinical words) can still be swiped but are penalized. The keyboard never offers them as
predictions, and only completes them after 3 typed letters.

## Decision log and privacy

The keyboard logs each swipe on the device (gesture, context, candidates, scores, final
word), along with corrections, backspaces, launches, crashes and memory use. The log is
capped at 3 MB. It exists only to tune and debug the keyboard, and is only shared if you
choose to:

- **⚙︎ → Save log file** (needs Full Access) hands it to the Intent app over a private,
  device-only pasteboard entry that expires after 10 minutes. In the app, **Get log from
  keyboard** splits it into blocks of typed text (`LogBlocks.swift`). You tick the ones to
  share; events without text are always included.
- **⚙︎ → Export as text** types the log into the current text field instead.
  `tools/telegram_log.py` cleans a log that was pasted through a chat app.

**Crashes.** Signal handlers write the stack to disk, and the next launch logs it with the
build UUID. A crash with no signal means iOS killed the keyboard, most likely for memory.
Run `tools/symbolize.py archive` after each release build, then `tools/symbolize.py LOG`.

## Memory

iOS kills a keyboard extension that uses too much memory; Apple doesn't document the
limit, and it's roughly 50–120 MB. The model, word list and tokenizer (`model.bin`,
`lexicon.bin`, `tokenizer.bin`) are all mapped read-only from disk. Those pages are clean
and file-backed, so iOS doesn't count them. What does count is about 8 MB after a few
swipes with a long message (on Linux): mostly the KV cache, which is half precision
(up to 6 MB), plus a small cache of word shapes and scoring caches.

## Layout

```
Sources/CKernels/          C hot loops (int8 matmul, attention, RMSNorm, RoPE), always -O3
Sources/KeyboardCore/      Pure Swift, no UIKit: tokenizer, model, lexicon, decoder, engine,
                           timing, touch model, tuning, log blocks
Sources/SwipeKeyboardExtension/
    KeyboardViewController.swift   text handling, async LLM reranking, suggestion strip
    KeyboardView.swift             custom-drawn keys, swipe trail, debug panel
    Resources/                     model.bin, lexicon.*, tokenizer.* (generated)
Sources/SwipeKeyboard/     container app: setup, try-it text box, log picker
Support/                   Info.plists and entitlements
Harness/                   Linux test harness (corecheck)
tools/                     model conversion, lexicon/emoji build, log tools, symbolication
```

## Building the resources

```sh
uv venv tools/.venv && uv pip install --python tools/.venv/bin/python numpy wordfreq tokenizers
# Put config.json, tokenizer.json and model.safetensors from HuggingFaceTB/SmolLM2-135M
# in downloads/smollm2-135m/
R=Sources/SwipeKeyboardExtension/Resources
tools/.venv/bin/python -I tools/convert_model.py downloads/smollm2-135m $R
tools/.venv/bin/python -I tools/build_lexicon.py $R/lexicon.txt 60000
(cd Harness && swift run -c release corecheck ../$R pack)   # lexicon.bin, tokenizer.bin
```

Each `.bin` records the hash of the `.txt` it was packed from. If they don't match, the
keyboard reads the `.txt` instead.

## Testing on Linux

The harness links the same KeyboardCore and CKernels code as the keyboard.

```sh
cd Harness && swift build -c release && cd ..
H=Harness/.build/release/corecheck; R=Sources/SwipeKeyboardExtension/Resources
tools/.venv/bin/python -I tools/check_tokenizer.py downloads/smollm2-135m $H $R   # tokenizer == HF
$H $R eval Harness/sentences.txt         # synthetic swipe accuracy
$H $R replay exported.jsonl              # re-decode real swipes from a log
$H $R mem                                # memory by stage
$H $R dectime Harness/sentences.txt      # decoder speed
```

Other modes, all in `Harness/Sources/corecheck/main.swift`:
- `ab`, `timing`, `trim`, `touch`, `calib` and `retro` test individual features on
  synthetic swipes.
- `fitcv` does weight fitting on logs.
- `treecheck`, `wordend`, `prof` and `lm` check the LLM internals.
- `userwords`, `links` and `blocks` test word lists, links and log blocks.

## Known gaps

- A lift-off before the final turn (like "Actually" ending at k) isn't recovered.
- Taps teach the touch model but aren't offset-corrected themselves.
- No autocorrect for tapped words; no key popups, accent long-press or cursor drag.
- Timing thresholds are set from synthetic swipes and don't adapt yet.

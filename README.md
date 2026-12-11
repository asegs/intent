# Intent: swipe keyboard with a local LLM (draft)

An iOS custom keyboard with gesture typing. Swipe shapes are matched against ~60k
English words, and the best candidates are re-ranked by a 135M-parameter language
model (SmolLM2-135M, int8, about 135 MB) running fully on the device. The model reads the
text before the cursor. A word-frequency prior is added on top.

## Install on your phone

```sh
cd ~/SwipeKeyboard
xtool dev run -c release        # phone connected via USB, or on the same network
```

Then on the phone: Settings → General → Keyboard → Keyboards → Add New Keyboard… →
**Intent**. Switch to it with 🌐 in any text field. Full Access is optional. Nothing
leaves the device either way; turning it on only lets the keyboard hand its decision log
to the Intent app as a file (Settings → General → Keyboard → Keyboards → Intent → Allow
Full Access). If iOS says the developer is untrusted, approve it under Settings →
General → VPN & Device Management.

Only the visible name is "Intent". Bundle IDs and target names still say SwipeKeyboard,
because renaming them would register new app IDs with Apple and install a second copy.

After a swipe, each of the three suggestions has tiny numbers under it:
`swipe · freq · llm`. Each is that word's share (in percent, via softmax) of that signal
across all candidates considered. The llm number shows "…" until the model answers. The
grey line below says what happened, e.g. "LLM changed tomb → typing · 84 ms".
Swiping works before the model has loaded, ranked by shape and frequency only.

## Debug panel

Tap the small grey line under the suggestions to toggle it (the setting is remembered). The
keyboard grows by about 115 pt. It has two pages; **swipe the panel sideways** to switch
(the dots at its top right show which one you're on):

- **last swipe** (left page): the top 5 candidates of the last swipe, as below.
- **next word** (right page): what the keyboard expects next. After a space, the LLM's own
  probability of each predicted word coming next (`llm p(next)`) and how common it is.
  While you type a word, its completions with their total / llm / common shares. The
  header also shows how long the LLM took and the keyboard's memory use.

The panel has its own opaque background in the keyboard's colors.

```
candidates            total   swipe   common   llm
typing                 71%     64%      2%     38%
young ...
```

Each percentage is that word's share of one signal across *all* candidates considered
(up to about 19 per swipe), via softmax. "swipe 64%" means the gesture alone (its shape
plus its timing) puts 64% of its weight on that word. `total` is the combined score
(weights × features, see below), so it is not a simple product of the other columns. ⚑ marks an offensive
word and ᵃᵇ an abbreviation (both penalized). Bold is the word currently in the text.
Tapping a row puts that word in instead, and is logged like a suggestion tap. Until the
LLM answers, the llm column shows "…".

## Settings (⚙︎ at the right end of the grey line)

- **Tune to how I swipe** (on by default). Replaces the old weight sliders. Every swiped
  word becomes a training example once its fate is known:
  - *kept* (you moved on; weight 0.7),
  - *picked* (you tapped another suggestion or debug row; 1.0),
  - *retyped* (you deleted it, or backspaced into it, and swiped or typed a word in the
    same spot; 1.0),
  - *retro* (a previous-word fix you didn't undo; 0.7), or *undo* (you did undo it; 1.0).
  
  Each example stores all candidates' feature vectors and which one you ended up with.
  A kept word is held back for three more words before it counts, in case you backspace
  into it after all (then it becomes a miss, not a "kept").
  Every 5 examples the weights are refitted on the phone: a conditional-logit fit,
  pulled toward the defaults by a Gaussian prior so that a few examples only nudge
  things. The fit takes a few ms. It starts being used after about 10 decisions. The
  panel shows how many decisions it learned from, how often the tuned weights vs the
  defaults rank your word first, and each weight next to its default. **Reset tuning**
  forgets the examples. Turning it off uses the defaults and stops collecting.
- **Learn where I touch** (on by default). Learns where your finger really lands on each
  key (`TouchModel.swift`). It learns from:
  - the words you keep, pick or retype: the touch-down point and the end of the gesture
    (after any lift-off trim);
  - every tap in a word you tapped out without backspacing that is a real word (each tap
    counts half as much as a swipe's touch-down).

  It also learns your **corner reach**: at a letter where the word's path turns, how far
  short of the key you turn, toward the inside of the turn. It's learned separately for
  the keys at the ends of the rows (q a z / p l m), which get undershot most. It starts at
  0.25 / 0.15 key for a full reversal, scaled down for gentler turns, and is fitted by
  least squares. Word templates then turn where you turn instead of at key centers. Each key's
  offset is pulled toward its row's offset, and each row's toward zero, so a few swipes
  only nudge things. Offsets are capped at 0.45 key. The decoder then matches gestures
  against those spots. The panel shows the per-row offsets; **Reset touch** forgets them.
  Stored in Documents/touch.json and handed to the decoder every 8 swipes.
- **Fix previous word** (on by default) toggles the previous-word fix.
- **Save log file** hands the whole decision log to the Intent app (needs Allow Full
  Access); open the app and tap **Share log file** (AirDrop, Save to Files, Telegram…). It's
  also in the Files app under On My iPhone › Intent. **Export as text** types it into the
  text field instead (the old way). **Clear log** empties it.
- **Your words.** A word you tap out that isn't in the dictionary (letters and
  apostrophes, 2+ letters) is added the second time you type it. The first time, the bar
  shows "＋ word": tap it to add the word right away. A word capitalized only because it
  starts a sentence is stored lowercase. Added words can be swiped and completed straight
  away (Zipf 3.3, raised by picks like any word). The list has Remove per word. Stored in
  the keyboard's UserDefaults; logged as `addword` / `delword`.
- **Learn from my picks** (on by default). When you tap a different suggestion (or debug
  row) after a swipe, that word's frequency gets +0.25 on the Zipf scale (about 1.8× as
  common), capped at +1.0 (10×).
- **Learned words.** Lists each boost, with ✕ to remove one and "Clear all".
- **Blocked words.** **Hold any suggestion** (or debug row) and confirm to block that word.
  It's never offered again: not from swipes, completions or predictions. You can still tap
  it out letter by letter. If it's the word you just swiped, the next-best word replaces it.
  This list has Unblock per word and "Unblock all". Blocks are logged as `block`.

Everything that clears or resets something asks for confirmation first, apart from Clear
log.

Everything is stored inside the keyboard extension: the toggles in its UserDefaults,
boosts in `Documents/learned-words.json`, tuning examples (the latest 1,500) in
`Documents/training.json`. (Without Full Access the container app can't read them.)

## Emoji

The 😀 key opens the picker (recent emoji first). It has every emoji up to Emoji 15.1
(iOS 17.4+): 1,898 in all, without skin-tone variants, grouped like the iPhone picker
(Smileys & People, Animals & Nature, Food & Drink, Activity, Travel & Places, Objects,
Symbols, Flags). `tools/build_emoji.py` regenerates `EmojiData.swift` from Unicode's
`emoji-test.txt`. 🔍 in its category strip starts a
search: type on the normal letter keys and matches appear in the suggestion bar. Return
inserts the first match; tap the search box to go back. Matching uses the emoji's official
CLDR names ("dog face") plus aliases for common chat words ("lol", "thanks", "party").

## Decision log

Each swipe is logged on the device: the gesture (in key-width units), the text before it,
the candidates and scores, and the final word. So are your corrections: tapping a
different suggestion (`pick`), or backspacing the swiped word straight away (`del`).
Every other run of backspaces is logged too (`bs`: how many, what they deleted, and the text
left). If a run reaches back into a recently swiped word, that is logged as `bs_into`, and
the word becomes a miss: whatever you put in its place next is what you meant. A re-swipe
in the same spot logs the words it was told to avoid (`avoid`). The text before each swipe
is now logged up to 160 characters (it was 80), so replays see the same context as the phone.

Since version 4 the log is written with at most 3 decimals per number (JSONSerialization
wrote 1.08 as 1.0800000000000001), which roughly halves it. It also records:
- `start` (memory at launch) and `crash`: the keyboard was still on screen when it last
  went away, so it crashed or was killed, with its memory use and what it was doing then;
- `memwarn` when iOS warns about memory (the decoder's template cache is dropped);
- `mem` (MB) on every swipe and on `geo`, which now also carries the tuned `weights` and
  the corner `reach`, so replays can reproduce the phone exactly.

To get the log: ⚙︎ → **Save log file**, then the Intent app → **Share log file**. Without
Full Access, ⚙︎ → **Export as text** types it into a note, about 40 KB at a time; logs pasted
through a chat app can be cleaned with `tools/telegram_log.py in.log out.jsonl`.

The log never grows past 3 MB. When a write takes it over that, the oldest half is dropped
(cut at a line boundary), and the export position moves with it, so nothing already exported
is sent again. **Clear log** empties it without asking.

```sh
Harness/.build/release/corecheck Sources/SwipeKeyboardExtension/Resources replay path/to/log.txt
```

## Word list policy

- Words must be in SCOWL, the word lists behind most open-source spell checkers
  (size ≤ 70), so typos that are common on the web ("somthing") are excluded. SCOWL casing
  is used ("London", "OK").
- Abbreviations (SCOWL ≤ 50, e.g. "Mt") are included but get a 1.5-nat penalty. A short
  allowlist (Mr, Dr, TV, lol, app…) gets no penalty.
- Profanity and slurs (LDNOOBW list plus inflections, minus ordinary or clinical words such
  as "sex" or "gay") are included, with a small 0.5-nat penalty. Only half of the LLM's gap
  to the best candidate counts against them, because the small model, trained on filtered
  text, underrates them even where people use them. They are never offered as
  next-word predictions, and appear as completions only after 3 typed letters. The
  closest shape match is always shown in the suggestion bar, so an exact swipe of any word
  is one tap away even when it isn't auto-inserted.

## How a swipe is decoded

1. **Shape** (`SwipeDecoder.swift`). The gesture is resampled to 48 points. Candidate
   words are those whose first and last letters sit near the gesture's start and end.
   Each word's ideal path through its key centers is compared to the gesture with
   - DTW mean distance (overall shape), and
   - a minimax DP that checks every letter of the word was passed near, in order.
   Both become a heavy-tailed log-likelihood in key-width units, plus start and
   end-point terms.

   **Lift-off overshoot.** Fingers often keep moving past the last letter as they lift,
   or land on it and flick off. So the end of the gesture may be trimmed back along the
   path, up to 2 keys (and at most 35% of it), in 0.3-key steps. Each trim costs score per
   key trimmed:
   - 0.7 if the finger was still at full speed when it lifted (over the last 40 ms);
   - 1.5 if it was slowing;
   - 0.5 when cutting back to a stop or slowdown in the tail ("landed, then flicked").

   **Early lift-off** (version 4). On long words the finger often lifts *before* reaching
   the last key: in the real logs, words of 8+ letters ended 0.35 key short on average, and
   "installing", "happening", "confirming" ended 1.3–1.7 keys short. Those words were never
   even considered, because candidates must end within 1.25 keys of the lift-off. So the
   gesture may also be *extended* along its final direction, by 0.4 keys at a time, up
   to 6% of its length (at most 1.6 keys), at 1.3 per key (2.5 if the finger had slowed to
   a stop, meaning it probably ended on purpose).

   Each word is matched against the cut that best explains its last letter. Candidate
   words are pruned exactly with a cheap upper bound (start and end terms), which made
   decoding faster than before trimming was added.

   **Retries.** A word you just deleted in this same spot loses 3 points on the re-swipe
   (`retryPenalty`; not one of the tuned features). Retries also switch on an 8th tuned
   feature, "retry": the shape score again, so tuning can learn to trust shape more on
   careful re-swipes. It starts at 0.3. Older stored examples get 0 for it.

   **Corrections the decoder never offered.** If you delete a swipe and type or swipe a
   word that wasn't among its candidates (like "each" when you meant "was"), the keyboard
   scores that word on the failed gesture, in the same context (`SwipeEngine.forcedInput`).
   It's added as the chosen candidate, so the miss still teaches the weights. Before, such
   misses taught nothing.
2. **Timing** (`SwipeTiming.swift`). The view records every touch sample with its
   timestamp (coalesced touches, up to 240 Hz). The analysis finds:
   - **stops**: the finger stayed put,
   - **slowdowns**: local speed minima,
   - **corners**: sharp turns.
   
   Two features come out of this:
   - *timing*: mid-gesture stops, slowdowns and corners should sit on one of the word's
     letters. This separates shape-identical words such as tip/top and pit/pot.
   - *double*: a deliberate stall (≥ 140 ms mid-swipe, ≥ 220 ms at the ends) on a letter
     the word doubles counts for it, and a stall on a letter it doesn't double counts
     against it: too/to, off/of, fell/feel, door/four.
3. **Frequency prior**: wordfreq Zipf scores, as ln P(word), plus learned boosts.
4. **LLM** (`SwipeEngine.swift`, `LlamaModel.swift`). Candidates that could still win
   (up to 18) are scored with ln P(word, then a word boundary | text before the cursor).
   - The **word-boundary term** is the probability that the next token starts a new
     word (space, punctuation or end). Without it, a fragment such as "coff" or "inf"
     looks as likely as the word it starts. With it, whole words are unchanged and
     fragments drop by 3–10 nats.
   - With **text after the cursor** (editing mid-sentence), the word is scored together
     with the next few tokens instead: "The ___ is barking" favors dog over fog by 7.6
     instead of 1.9.
   - All candidates go through **one batched tree pass**. Every candidate's tokens share
     the cached context, and shared prefixes are deduplicated, which is about 8× faster
     than scoring candidates one by one.
5. **Score**: `total = w · [shape, llm, freq, offensive, abbrev, timing, double]` with
   defaults `[1.0, 0.6, 0.5, −0.5, −1.5, 0.6, 1.5]` (or the tuned weights, see Settings).
   Offensive words count only half of their LLM gap to the best candidate.
6. **Previous-word fix**. Once the LLM has ranked the current word, the keyboard also
   scores pairs (top 4 previous × top 3 current) jointly. If a different previous word is
   far better together with the new word (by ≥ 4 score units, about 800× likelier to the LLM) and was already a close second on its own (within 3), it replaces it, for example
   "fall me" → "call me" or "have me" → "gave me". The bar shows "↺ fall" in its left slot
   to undo, and an undo is a strong tuning signal. This only happens when both words were
   swiped back to back and the text hasn't been touched since. Offensive words are never
   introduced this way.

The keyboard first inserts the shape+frequency+timing winner, which takes a few ms. If
the LLM disagrees a moment later, the word is swapped. The suggestion strip shows the
alternatives, and tapping one replaces the word. Backspace straight after a swipe
deletes the whole word.

When tapping, the strip shows completions of the current word ranked by LLM +
frequency. After a space, it shows next-word predictions from the LLM.

### Synthetic accuracy (first version's settings; Harness `eval`, 293 swipes over 40 sentences)

| noise (key widths) | shape | + frequency | + LLM |
|---|---|---|---|
| 0.25 | 79% | 92.5% | **97%** |
| 0.40 | 44% | 83% | **93%** |

These are synthetic gestures, and the weights were tuned on the same sentences. Real
swipes will differ; that is what on-device tuning is for.

### Version 2 checks (Harness; timed synthetic swipes at 120 Hz)

| check | result |
|---|---|
| `ab`: full pipeline, noise 0.3 | 97.3% without timing → **98.3%** with timing |
| `timing`: 28 shape-identical cases × 4 | 84/112 → **95/112** with timing |
| `wordend`: fragments vs words | whole words unchanged; "coff" −10 → −20, "inf" −9 → −13 |
| `calib`: a "user" who weighs signals differently | 92.5% (defaults) → 97% after 20 decisions → **98.9%** after ~440 |
| `retro`: noise 0.45 | margin 1.5: repaired 13, broke 1 · margin 4 (now): repaired 5, broke 0 |
| `treecheck`: batched tree vs sequential | identical log-probs; 11 ms vs 88 ms for 8 words |

### Version 3 checks (from real logs)

| check | result |
|---|---|
| `trim`: synthetic swipes with realistic lift-offs | **71.3% → 98.3%** with trimming (and corner reach) |
| `trim`: synthetic swipes that stop cleanly | 96.9% → 97.3% |
| `touch`: simulated user landing off-centre, held-out half | 91.1% → **94.2%** after learning from 293 swipes |
| `touch`: same user, also turning ~0.45 / 0.3 key short of corners | 89.4% (no reach) → 90.1% (default reach) → **92.5%** learned |
| `ab`: full pipeline, timed swipes | 98.3% → **99.0%** |
| your logs: measured corner reach | 0.29 key short at row ends, 0.22 elsewhere |
| real logs (21 swipes, `replay`) | "calling" → **called**; "each" and "wad" → **was** (the word you wanted) |

### Version 4 checks (log of 377 real swipes, 42 corrections)

The replay now reproduces the phone's state: the touch offsets logged in `geo`, the words
to avoid on re-swipes, and the tuned weights (fitted from the logged scores: shape 1.35,
llm 0.57, freq 0.25; later logs carry them). It then agrees with what the phone did on
297 of 308 accepted swipes.

| check | result |
|---|---|
| corrections fixed by early-lift extension | 11 → **14** of 42 (working, installing, confirming); accepted words unchanged (297/308 either way) |
| `trim`: synthetic, realistic lift-offs | 98.3% (unchanged) |
| `trim`: synthetic, clean ends | 97.3% (unchanged) |
| `userwords`: added words | swipeable and completable right away; removed ones aren't |

What the 42 corrections were: about 10 long words the decoder never considered (lifted
early, now partly fixed); about 12 where the shape clearly favored the right word but
frequency + LLM overruled it ("stone", "Sorry", "Ordered", "Thursday"); a few words missing
from the dictionary ("intent"), now covered by Your words; and the rest messy swipes.

### Version 5: LLM candidates, personal words, shape trust

- **LLM candidates.** The LLM's top 5 next words (computed anyway for the suggestion bar,
  or right after each swiped word) are scored against the swipe and added to its
  candidates if their shape is within 6 of the best. On the log: corrections 14 → **16**
  of 42 ("an→and", "ti→to"), one accepted word changed ("Ithaca→is").
- **Personal word model** (`PersonalModel.swift`, Documents/personal.json). It counts the
  words you end up with (settled swipes, tapped-out words) and word pairs. Two tuned
  features, log(1 + count), start at weights 0.3 / 0.2 (the offline fit found 0.5 / 0.3).
  Neutral on one day of log (it pays off as words recur). ⚙︎ shows the counts, with Reset.
- **Shape trust on long swipes / clear wins** (features `long`, `clear` = shape × 0…1).
  Fitting them offline on all logs (train on the first 50–70% in time, test on the rest) gave
  ≈0 or slightly negative weights, so they start at 0. Tuning keeps them if your data
  supports them.
- **Tuning outlier fix.** A correction whose shape is 10+ worse than the best candidate
  (e.g. "me" on a gesture that was nothing like it) is left out of the fit. That single
  example dragged the fitted shape weight from about 1.2 to 0.46.

Offline fit (`fitcv`, 371 labelled swipes): defaults 84.4%, the phone's weights 86.6%,
refit with personal features 86.6% (train half / test half). With 17–27 corrections in
each test half, differences of one or two words are noise. More logs will settle it.

Desktop timing: about 75 ms per LLM rerank (it was about 55 ms before the word-boundary
term, which needs one more token per candidate) plus about 25 ms for the previous-word
check.

### Version 6: auto-cap toggle, choosing what to share, crash reports

- **Auto-capitalize toggle** (⚙︎). Off: shift never turns on by itself.
- **Choose what to share.** The Intent app splits the saved log into blocks of typed text
  (a new block at every keyboard launch/appearance, after 60 s without typing, or when a
  swipe starts in an empty field after real text). Tick blocks and share only those; events
  without text (layout, launches, crashes, memory) are always included. Logic in
  `KeyboardCore/LogBlocks.swift`; `corecheck <res> blocks LOG` prints the blocks, `KEEP=1,4`
  prints the filtered log.
- **Crash reports.** `CrashReporter.swift` installs signal handlers that write the signal and
  stack (offsets into the binary) to crash.txt; the next launch logs
  `{"e":"crash","sig","stack","uuid","last","mem","up"}`. No `sig` means iOS killed it
  (memory or a slow start). Breadcrumbs: launch, load lexicon, load model, tuning, ready,
  appear, swipe, llm rerank, after swipe, settings, memwarn. The last 10 are listed in ⚙︎ →
  Crashes. `start` events carry the build UUID; new `appear` events mark each time the
  keyboard comes up.
- **Decoding crash stacks:** after each release build run `tools/symbolize.py archive` (saves
  the debug symbols under tools/dsyms/<UUID>), then `tools/symbolize.py LOG`.

### Version 7: word links, log hand-off without the app group, steadier debug panel

- **Linked words** (⚙︎ → Linked words → Link two words…, or Link… next to one of your words): spellings that mean the same, like OK ≡ ok or gonna ≡ going to. A candidate is scored by the LLM with all its spellings together (log of the summed probabilities) and gets the best frequency and personal counts among them; it still types what you swiped.
- **Save log file** no longer needs the app group (xtool's install doesn't provide one): with Full Access the keyboard puts the log on the pasteboard under a private type (this device only, expires in 10 minutes). In the Intent app, **Get log from keyboard** takes it and opens the block picker.
- **Debug panel**: the keyboard height is requested at priority 999 and re-applied whenever the keyboard appears. If iOS still keeps the keyboard short, the keys stay whole, the panel is skipped and a `height` event is logged.
- **Crash diagnostics**: breadcrumbs and `start`/`appear`/`memwarn` events carry `avail` (`os_proc_available_memory`), so a crash entry shows the real limit (used + to spare). Being discarded while the host app is in the background is no longer reported as a kill.

### Version 8: word list and tokenizer mapped from disk

- `lexicon.bin` and `tokenizer.bin` are packed tables built from the `.txt` files by `corecheck … pack`, and mapped from disk like the model. That's about 23 MB less counted memory, with the same results: the Harness tokenizes 180,000 lines identically and gives identical replays and eval. Swipe decoding takes the same time, and tokenizing is about 35% faster (BPE runs on token ids).
- Each `.bin` records the size and hash of the `.txt` it came from. If the `.txt` changes and nobody re-packs it, the app notices and reads the `.txt` instead, as before. `TXT=1` makes the Harness do the same.
- A `ready` event logs the load time, memory, and whether the packed files were used.

## Memory

The weights, the word list and the tokenizer are all `mmap`'d read-only from files in the
bundle (`model.bin`, `lexicon.bin`, `tokenizer.bin`). Those pages are clean and
file-backed: iOS can drop them under pressure and read them back from disk, so they don't
count against the keyboard's memory limit. On Linux the private (counted) memory after a
few swipes is about 16 MB, down from about 39 MB when the word list and tokenizer were
built in memory. What's left is mostly the KV cache (up to 12 MB as it fills), the
decoder's cached word shapes (up to about 8 MB) and the scoring caches. Measure it with
`corecheck … mem`.

## Layout

```
Sources/CKernels/          C hot loops (int8 matmul, attention, RMSNorm, RoPE), always -O3
Sources/KeyboardCore/      Pure Swift, no UIKit: tokenizer, model, lexicon, decoder, engine
Sources/SwipeKeyboardExtension/
    KeyboardViewController.swift   text handling, async LLM reranking, suggestion strip
    KeyboardView.swift             custom-drawn keys, swipe trail, touch tracking
    Resources/                     model.bin, tokenizer.txt, lexicon.txt (generated)
Sources/SwipeKeyboard/     container app: setup instructions + a text box to try it
Support/                   Info.plists (keyboard NSExtension config)
Harness/                   Linux test harness (symlinks KeyboardCore + CKernels)
tools/                     model conversion, lexicon build, reference checks
```

## Rebuilding the generated resources

```sh
uv venv tools/.venv && uv pip install --python tools/.venv/bin/python numpy wordfreq tokenizers
# downloads/smollm2-135m/ holds config.json, tokenizer.json, model.safetensors from HuggingFaceTB/SmolLM2-135M
R=Sources/SwipeKeyboardExtension/Resources
tools/.venv/bin/python -I tools/convert_model.py downloads/smollm2-135m $R
tools/.venv/bin/python -I tools/build_lexicon.py $R/lexicon.txt 60000
(cd Harness && swift run -c release corecheck ../$R pack)   # lexicon.bin, tokenizer.bin
```

## Testing on Linux

```sh
cd Harness && swift build -c release && cd ..
H=Harness/.build/release/corecheck; R=Sources/SwipeKeyboardExtension/Resources
tools/.venv/bin/python -I tools/check_tokenizer.py downloads/smollm2-135m $H $R   # tokenizer == HF
$H $R lm "The quick brown fox jumps over the lazy"                                # vs tools/reference_lm.py
$H $R eval Harness/sentences.txt 0.3                                              # synthetic accuracy
$H $R demo                                                                        # end-to-end + timing + memory
$H $R ab Harness/sentences.txt [stall]      # word-end / timing on-off, timed swipes
$H $R timing                                # shape-identical pairs (tip/top, to/too...)
$H $R calib Harness/sentences.txt 0.45 shifted   # can tuning find a different user's weights?
$H $R retro Harness/sentences.txt 0.45      # previous-word fixes: repaired vs broke
$H $R treecheck | wordend | after | prof    # LLM scoring internals
$H $R trim Harness/sentences.txt 0.3        # lift-off trimming on/off, clean vs realistic lift-offs
$H $R touch Harness/sentences.txt 0.35      # touch-offset learning on a simulated off-centre user
$H $R replay exported.jsonl                 # re-decode real swipes (TRIM=0: no trimming, LEARN=1: learn touch online,
                                            #   W=1.35,0.57,0.25: weights, EXT=cost,frac,max: early-lift knobs, WHY=1: score parts)
$H $R userwords                             # adding / removing the user's own words
# replay knobs: LLMC=5 (LLM candidates), PERS=1 (personal model online), DUMP=f.json (features)
$H $R fitcv a.json b.json                   # time-split weight fit; TRAIN=0.6, PW=phone weights
```

## Known gaps / next steps

- On the phone the LLM rerank takes 81–151 ms per swipe (from real logs), close to desktop.
- Early lift-offs are extended only along the final direction; a lift before a turn
  (like "Actually" ending at k) still isn't recovered.
- Taps teach the touch model but aren't offset-corrected themselves.
- Timing thresholds (stall lengths, slowdown ratio) are set from synthetic swipes. The
  weights adapt to you, but the thresholds don't yet. Real logs (which now include
  timestamps and detected pauses) will show whether they need adjusting.
- No length-bias correction in LLM scores yet. Tuning can only partly absorb it.
- No autocorrect for tapped words (taps insert literally; the strip offers completions).
- Missing: key popups, accent long-press, spacebar cursor drag, landscape tuning.
- Proper nouns come out lowercase (wordfreq is lowercased), apart from I/I'm/I'll…
- The lexicon tail (around the 50k–60k mark) has some web junk ("sct", "sdg").
- Typed words that *are* in the dictionary don't get a frequency boost (only picks do).

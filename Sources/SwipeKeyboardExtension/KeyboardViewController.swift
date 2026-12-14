import KeyboardCore
import UIKit

/// Thread-safety: `engine.decoder` is only used on the main thread; the LLM
/// (`engine.scorer`) only on `lmQueue`. The lexicon is immutable and shared.
@objc(KeyboardViewController)
final class KeyboardViewController: UIInputViewController, KeyboardViewDelegate {
    private let kb = KeyboardView()
    private let lmQueue = DispatchQueue(label: "intent.lm", qos: .userInitiated)
    private let log = DecisionLog.shared
    private let settings = IntentSettings.shared
    private var engine: SwipeEngine?
    private var lmReady = false
    private var heightConstraint: NSLayoutConstraint?

    /// Bumped on every edit; async results for an older generation are dropped.
    private var generation = 0
    private struct LastSwipe {
        var word: String
        var alternatives: [String]
        /// Closest shape match: always offered in the bar, even if frequency/LLM/penalties
        /// ranked it lower (e.g. a rare or offensive word that was swiped exactly).
        var bestShape: String?
        /// word -> "swipe · freq · llm" share percentages, for the tiny text under suggestions.
        var scores: [String: String] = [:]
        let before: String      // text before the word (incl. any separating space)
        let capitalize: Bool
        let id: Int             // log id, to link later corrections to this swipe
    }
    private var lastSwipe: LastSwipe?

    /// A swiped word whose real outcome (what the user wanted) isn't known yet. Once it is
    /// (kept, picked, deleted-and-retyped, retro-fixed, undone), it becomes a tuning example.
    private struct Pending {
        let id: Int
        let ranked: [RankedWord]
        var word: String
        let before: String
        var kind = "kept"
        var weight = 0.7
        let locked: Bool
        /// The gesture (key-width units, keys as drawn), to learn touch offsets from.
        let path: [Pt]
        /// Touch times (seconds) of `path`, if known.
        let times: [Double]?
        /// Key centers (key-width units) when it was swiped.
        let centers: [Pt]
        /// Text after the cursor, capitalization and words to avoid at the time: enough to
        /// score a word the decoder didn't offer, the same way the others were scored.
        let after: String
        let cap: Bool
        let avoid: Set<String>
        /// How clearly the decoder's best shape won (a tuned feature; see SwipeInput).
        var clearness = 0.0
        /// Cursor position (see `cursor`) right after the word, to notice backspacing into it.
        var end: Int
        /// Words settled since it became a miss.
        var age = 0
    }
    private var pending: [Pending] = []
    /// Settled words not yet written as tuning examples: held for a few more words in case
    /// the user backspaces into them after all (then they become misses instead).
    private var held: [Pending] = []
    private static let holdWords = 3
    /// Swiped words the user deleted (whole, or by backspacing into them): if they then swipe
    /// or type a word in the same spot, that's the word they meant. Several in a row when
    /// retries fail too.
    private var misses: [Pending] = []
    /// Characters inserted minus deleted by this keyboard: a cursor position good enough to
    /// tell whether a backspace reached back into a recent word (checked against the text).
    private var cursor = 0
    /// The current run of single-character backspaces (logged as one event).
    private var bsRun: (n: Int, text: String, into: [String])?
    /// The last retroactive fix of the previous word, undoable from the suggestion bar.
    private struct RetroUndo { let original: String; let fixed: String; var p: Pending }
    private var retroUndo: RetroUndo?
    private static let undoMark = "↺ "
    /// The LLM's top next words for the text `ctx` (lowercase): added to a swipe's candidates
    /// there, so a word the LLM expects gets considered even if the shape match missed it.
    private var predictions: (ctx: String, words: [String])?
    private static let llmCandidates = 5
    /// A word just tapped out that isn't in the dictionary: offered as "＋ word" in the bar.
    private var offerAdd: String?
    private var lastSpaceTap: Date?
    private var lastShiftTap: Date?
    private var loggedGeometry: KeyGeometry?
    private var swipeCounter = 0
    private static let debugKey = "intent.debugPanel"

    // Coalesce suggestion refreshes so fast typing doesn't queue up LLM work.
    private let pendingLock = NSLock()
    private var pendingRequest: (() -> Void)?
    private var refreshScheduled = false

    // MARK: Lifecycle

    override func viewDidLoad() {
        super.viewDidLoad()
        CrashReporter.install()
        noteSession()   // before any breadcrumb overwrites the last run's
        noteAlive("launch")
        // Count a crash while starting up (before it ever appears) too.
        CrashReporter.setVisible(true)
        kb.delegate = self
        kb.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(kb)
        NSLayoutConstraint.activate([
            kb.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            kb.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            kb.topAnchor.constraint(equalTo: view.topAnchor),
            kb.bottomAnchor.constraint(equalTo: view.bottomAnchor),
        ])
        kb.debugEnabled = UserDefaults.standard.bool(forKey: Self.debugKey)
        // 999, not .defaultHigh: below that, iOS's own keyboard height can win and the debug
        // panel's extra room never arrives.
        let h = view.heightAnchor.constraint(equalToConstant: KeyboardView.totalHeight(debug: kb.debugEnabled))
        h.priority = UILayoutPriority(999)
        h.isActive = true
        heightConstraint = h
        kb.info = "Intent · loading…"
        configureSettingsPanel()
        watchHost()
        load()
    }

    /// When the app being typed in goes to the background, the keyboard is suspended with it
    /// and iOS may quietly discard it later: that's routine, not a crash, so it stops counting
    /// as "on screen" until the app comes back.
    private func watchHost() {
        let nc = NotificationCenter.default
        nc.addObserver(forName: .NSExtensionHostDidEnterBackground, object: nil, queue: .main) { [weak self] _ in
            CrashReporter.setVisible(false)
            self?.noteAlive("background")
        }
        nc.addObserver(forName: .NSExtensionHostWillEnterForeground, object: nil, queue: .main) { [weak self] _ in
            guard let self, self.view.window != nil else { return }
            CrashReporter.setVisible(true)
            self.noteAlive("foreground")
        }
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        CrashReporter.setVisible(true)
        noteAlive("appear")
        log.append(["e": "appear", "mem": Self.memoryMB(), "avail": CrashReporter.availableMB()])
        kb.showGlobe = needsInputModeSwitchKey
        applyHeight()
        updateAppearance()
        updateAutoShift()
    }

    /// Ask for the height again (iOS sometimes keeps the previous one when the keyboard
    /// reappears or the panel is toggled).
    private func applyHeight() {
        heightRetried = false
        heightConstraint?.constant = KeyboardView.totalHeight(debug: kb.debugEnabled)
        view.setNeedsLayout()
    }
    private var heightRetried = false

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        let want = KeyboardView.totalHeight(debug: kb.debugEnabled), got = view.bounds.height
        guard kb.debugEnabled, got > 0, got < want - 1, !heightRetried else { return }
        // Didn't get the room for the debug panel: log it and ask once more.
        heightRetried = true
        log.append(["e": "height", "want": Double(want), "got": Double(got)])
        heightConstraint?.isActive = false
        heightConstraint?.isActive = true
        view.setNeedsLayout()
    }

    override func viewWillDisappear(_ animated: Bool) {
        super.viewWillDisappear(animated)
        CrashReporter.setVisible(false)
        if linking != nil { endLink() }
        flushBackspaces()
        finalizeAll()
        commitHeld(all: true)
        misses.removeAll()
        TouchStore.shared.flush()
        PersonalStore.shared.flush()
        lmQueue.async { TrainingStore.shared.flush() }
    }

    // MARK: Crash / memory diagnostics

    /// Memory this extension uses, as iOS counts it for its limit (MB).
    static func memoryMB() -> Int {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return kr == KERN_SUCCESS ? Int(info.phys_footprint / 1_048_576) : -1
    }

    /// Remember the latest memory use and action, so a crash can be reported next launch.
    private func noteAlive(_ what: String) {
        CrashReporter.alive(what, mem: Self.memoryMB())
    }

    /// Log how the previous run ended if it crashed or was killed while on screen, then
    /// this launch (with the build, so crash addresses can be looked up).
    private func noteSession() {
        if let c = CrashReporter.previousCrash() { log.append(c) }
        log.append(["e": "start", "mem": Self.memoryMB(), "avail": CrashReporter.availableMB(), "uuid": CrashReporter.image.uuid,
                    "v": Bundle.main.infoDictionary?["CFBundleVersion"] as? String ?? ""])
    }

    override func didReceiveMemoryWarning() {
        super.didReceiveMemoryWarning()
        let before = Self.memoryMB()
        engine?.decoder.purgeCaches()
        noteAlive("memwarn")
        log.append(["e": "memwarn", "mem": before, "after": Self.memoryMB(), "avail": CrashReporter.availableMB()])
    }

    override func textDidChange(_ textInput: UITextInput?) {
        updateAppearance()
        updateAutoShift()
        refreshSuggestions()
    }

    private func load() {
        guard let dir = Self.resourceDirectory() else {
            kb.info = "Intent · resources not found"
            return
        }
        lmQueue.async { [weak self] in
            do {
                CrashReporter.alive("load lexicon", mem: Self.memoryMB())
                let e = try SwipeEngine(lexiconPath: dir.appendingPathComponent("lexicon.txt").path)
                self?.engineRef.withLock { $0 = e }
                e.boosts = IntentSettings.shared.boosts
                e.blocked = Set(IntentSettings.shared.blocked)
                DispatchQueue.main.async {
                    if IntentSettings.shared.learnTouch { e.touch = TouchStore.shared.model }
                    e.setUserWords(IntentSettings.shared.userWords)
                    e.links = SwipeEngine.linkIndex(IntentSettings.shared.links)
                    e.personal = PersonalStore.shared.model
                    self?.engine = e
                    self?.kb.info = "Intent · swipe ready · loading language model…"
                }
                let t0 = Date()
                CrashReporter.alive("load model", mem: Self.memoryMB())
                try e.loadModel(modelPath: dir.appendingPathComponent("model.bin").path,
                                tokenizerPath: dir.appendingPathComponent("tokenizer.txt").path)
                let ms = Int(Date().timeIntervalSince(t0) * 1000)
                CrashReporter.alive("tuning", mem: Self.memoryMB())
                self?.refit(e)
                CrashReporter.alive("ready", mem: Self.memoryMB())
                // "packed": the word list and tokenizer are mapped from their .bin files (not
                // counted as the keyboard's memory) rather than built from the .txt.
                self?.log.append(["e": "ready", "ms": ms, "mem": Self.memoryMB(), "avail": CrashReporter.availableMB(),
                                  "packed": e.lexicon.isMapped && (e.scorer?.tokenizer.isMapped ?? false)])
                DispatchQueue.main.async {
                    self?.lmReady = true
                    self?.kb.info = "Intent · LLM ready (\(ms) ms, \(Self.memoryMB()) MB) · tap this line: debug panel · hold a suggestion: block it"
                    self?.refreshSuggestions()
                }
            } catch {
                DispatchQueue.main.async { self?.kb.info = "Intent · load failed: \(error)" }
            }
        }
    }

    /// SwiftPM copies `Resources` into a resource bundle; where xtool puts that bundle
    /// (inside the .appex or the containing app) is checked at runtime.
    static func resourceDirectory() -> URL? {
        let fm = FileManager.default
        let appex = Bundle(for: KeyboardViewController.self).bundleURL
        let roots = [appex, appex.deletingLastPathComponent().deletingLastPathComponent()]
        for root in roots {
            var dirs = [root, root.appendingPathComponent("Resources")]
            if let items = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) {
                for b in items where b.pathExtension == "bundle" {
                    dirs += [b, b.appendingPathComponent("Resources"), b.appendingPathComponent("Contents/Resources/Resources")]
                }
            }
            if let d = dirs.first(where: { fm.fileExists(atPath: $0.appendingPathComponent("model.bin").path) }) { return d }
        }
        return nil
    }

    private func updateAppearance() {
        kb.dark = textDocumentProxy.keyboardAppearance == .dark || traitCollection.userInterfaceStyle == .dark
        switch textDocumentProxy.returnKeyType {
        case .go: kb.returnLabel = "go"
        case .search, .google, .yahoo: kb.returnLabel = "search"
        case .send: kb.returnLabel = "send"
        case .done: kb.returnLabel = "done"
        case .next: kb.returnLabel = "next"
        default: kb.returnLabel = "return"
        }
    }

    // MARK: Text helpers

    private var before: String { textDocumentProxy.documentContextBeforeInput ?? "" }

    private static func isWordChar(_ c: Character) -> Bool { c.isLetter || c.isNumber || c == "'" || c == "’" }

    private var partialWord: String {
        String(before.reversed().prefix(while: Self.isWordChar).reversed())
    }

    private var sentenceStart: Bool {
        if !settings.autoCapitalize || textDocumentProxy.autocapitalizationType == UITextAutocapitalizationType.none { return false }
        let b = before
        if b.hasSuffix("\n") { return true }
        let t = b.trimmingCharacters(in: .whitespaces)
        if t.isEmpty { return true }
        return b.last == " " && ".!?".contains(t.last!)
    }

    /// True right after a swipe, while the swiped word is still the last thing in the text.
    private var justSwiped: Bool {
        guard let s = lastSwipe else { return false }
        return before.hasSuffix(s.word)
    }

    private func updateAutoShift() {
        guard kb.shift != .locked else { return }
        kb.shift = sentenceStart ? .on : .off
    }

    private func insert(_ s: String) {
        cursor += s.count
        textDocumentProxy.insertText(s)
        generation += 1
    }

    private func deleteChars(_ n: Int) {
        for _ in 0..<n { textDocumentProxy.deleteBackward() }
        cursor -= n
        generation += 1
    }

    // MARK: KeyboardViewDelegate

    func keyboardView(_ v: KeyboardView, didTap key: KeyKind) {
        if let q = kb.emojiSearchQuery {
            if linking != nil { handleLinkKey(key, text: q) } else { handleSearchKey(key, query: q) }
            return
        }
        if key != .backspace { flushBackspaces() }
        offerAdd = nil
        // Learning bookkeeping: a word typed where a swiped word was just deleted is the word
        // that swipe should have produced; anything typed after a swipe accepts it.
        switch key {
        case .space, .returnKey:
            noteTypedWord()
            commitTaps()
            resolveMissWithTyped()
            finalizeAll()
        case .char(let c):
            if let ch = c.first, !(ch.isLetter || ch.isNumber || ch == "'") { noteTypedWord(); commitTaps(); resolveMissWithTyped() }
            else if let ch = c.first, kb.layer_ == .letters { noteTap(ch) }
            else { tapWordDirty = true }
            finalizeAll()
        case .backspace:
            tapWordDirty = true
            if !justSwiped { retroUndo = nil }
        default: break
        }
        switch key {
        case .char(let c):
            // Typing a letter (or an opening bracket) right after a swiped word starts a new word.
            if justSwiped, let ch = c.first, ch.isLetter || ch.isNumber || "([{".contains(ch) { insert(" ") }
            lastSwipe = nil
            insert(kb.shift != .off && kb.layer_ == .letters ? c.uppercased() : c)
            if kb.shift == .on { kb.shift = .off }
            if kb.layer_ != .letters, c == "'" { kb.layer_ = .letters }
        case .space:
            lastSwipe = nil
            let b = before
            // A lone "i" becomes "I".
            if partialWord == "i", b.dropLast().last.map({ $0.isWhitespace }) ?? true {
                deleteChars(1)
                insert("I")
            }
            if let t = lastSpaceTap, Date().timeIntervalSince(t) < 0.4, b.hasSuffix(" "),
               let prev = b.dropLast().last, prev.isLetter || prev.isNumber {
                deleteChars(1)
                insert(". ")
                lastSpaceTap = nil
            } else {
                insert(" ")
                lastSpaceTap = Date()
            }
            if kb.layer_ == .numbers || kb.layer_ == .symbols { kb.layer_ = .letters }
        case .backspace:
            if justSwiped, let s = lastSwipe {
                // Backspace right after a swipe deletes the whole word.
                flushBackspaces()
                resolveRetroUndo()
                if let i = pending.firstIndex(where: { $0.id == s.id }) {
                    misses.append(pending.remove(at: i))
                }
                deleteChars(s.word.count)
                log.append(["e": "del", "id": s.id, "word": s.word])
                kb.info = "deleted “\(s.word)” · a re-swipe here won't offer it first"
                lastSwipe = nil
            } else {
                lastSwipe = nil
                let gone = before.last.map(String.init) ?? ""
                var run = bsRun ?? (0, "", [])
                run.n += 1
                run.text = gone + run.text
                deleteChars(1)
                run.into += backspacedIntoWords()
                bsRun = run
            }
        case .returnKey:
            lastSwipe = nil
            insert("\n")
        case .globe:
            advanceToNextInputMode()
            return
        case .shift:
            switch kb.shift {
            case .off: kb.shift = .on
            case .on: kb.shift = (lastShiftTap.map { Date().timeIntervalSince($0) < 0.35 } ?? false) ? .locked : .off
            case .locked: kb.shift = .off
            }
            lastShiftTap = Date()
            return
        case .layer(let l):
            kb.layer_ = l
            return
        }
        if key != .space { lastSpaceTap = nil }
        updateAutoShift()
        refreshSuggestions()
    }

    func keyboardView(_ v: KeyboardView, didPickEmoji emoji: String) {
        finalizeAll()
        if justSwiped { insert(" ") }
        lastSwipe = nil
        lastSpaceTap = nil
        insert(emoji)
    }

    func keyboardView(_ v: KeyboardView, didSwipe points: [CGPoint], times: [TimeInterval]) {
        guard kb.emojiSearchQuery == nil, let engine, let geom = kb.letterGeometry() else { return }
        flushBackspaces()
        resolveRetroUndo()
        offerAdd = nil
        noteAlive("swipe")
        let cap = kb.shift != .off
        let path = points.map { Pt(Double($0.x), Double($0.y)) }
        let ts = times.count == points.count ? times : nil
        // Words just rejected in this same spot (deleted, then re-swiped).
        let here = before.last.map { $0.isWhitespace || "([{\"“‘/-".contains($0) } ?? true ? before : before + " "
        let rejected = misses.filter { Self.sameSpot($0.before, here) }.map { $0.word.lowercased() }
        let (quick, decoded) = engine.quickDecode(path, times: ts, geometry: geom, capitalize: cap, avoid: Set(rejected), before: here)
        var input = decoded
        if let p = predictions, p.ctx == here {
            input = engine.addingCandidates(input, words: p.words, path: path, times: ts, geometry: geom)
        }
        guard let top = quick.first else {
            kb.info = "no word matches that swipe"
            return
        }
        var b = before
        if let last = b.last, !(last.isWhitespace || "([{\"“‘/-".contains(last)) {
            insert(" ")
            b += " "
        }
        let after = textDocumentProxy.documentContextAfterInput ?? ""
        let locked = kb.shift == .locked
        let word = locked ? top.word.uppercased() : top.word
        insert(word)
        if kb.shift == .on { kb.shift = .off }
        lastSpaceTap = nil
        swipeCounter += 1
        let id = Int(Date().timeIntervalSince1970 * 10) % 100_000_000 * 100 + swipeCounter % 100

        // The previous swiped word, if it is directly before this one, may be fixed once
        // this word is known; any older pending words are settled now.
        var prev: Pending?
        let older = pending
        pending = []
        for p in older {
            if p.id == older.last?.id, p.kind == "kept", !p.locked, !locked, settings.retroFix, Self.sameSpot(b, p.before + p.word + " ") {
                prev = p
            } else {
                finalize(p)
            }
        }

        lastSwipe = LastSwipe(word: word, alternatives: quick.map(\.word), bestShape: Self.bestShape(quick),
                              before: b, capitalize: cap, id: id)
        lastSwipe?.scores = scoreLabels(quick)
        showAlternatives()
        kb.info = lmReady ? "shape+freq: \(word) · asking LLM…" : "shape+freq: \(word) (LLM not loaded)"
        showDebug(quick, current: word, note: lmReady ? "shape + frequency only · LLM pending…" : "shape + frequency only (LLM not loaded)")

        // Log geometry once per layout, then the swipe itself (in key-width units, times in ms).
        let kw = geom.keyWidth
        if loggedGeometry != geom {
            loggedGeometry = geom
            var g: [String: Any] = ["e": "geo", "kw": kw, "keys": geom.centers.map { [Self.r($0.x / kw), Self.r($0.y / kw)] }]
            let t = engine.touch
            if t.swipes > 0 { g["touch"] = t.offsets().map { [Self.r($0.x), Self.r($0.y)] }; g["touch_n"] = t.swipes }
            g["reach"] = t.reach.map(Self.r)
            g["weights"] = engine.weights.v.map { ($0 * 1000).rounded() / 1000 }
            g["mem"] = Self.memoryMB()
            log.append(g)
        }
        let step = max(1, path.count / 100)
        var idx = Array(stride(from: 0, to: path.count, by: step))
        if idx.last != path.count - 1 { idx.append(path.count - 1) }
        var entry: [String: Any] = [
            "e": "swipe", "id": id, "cap": cap,
            "ctx": String(b.suffix(160)),
            "pts": idx.map { [Self.r(path[$0].x / kw), Self.r(path[$0].y / kw)] },
            "quick": quick.prefix(6).map { Self.json($0) },
            "final": word,
            "mem": Self.memoryMB(),
        ]
        if let ts, let t0 = ts.first { entry["ts"] = idx.map { Int(((ts[$0] - t0) * 1000).rounded()) } }
        if !after.isEmpty { entry["after"] = String(after.prefix(40)) }
        if !rejected.isEmpty { entry["avoid"] = rejected }
        if !input.timing.pauses.isEmpty {
            entry["pauses"] = input.timing.pauses.map {
                ["k": $0.kind.rawValue, "x": Self.r($0.p.x), "y": Self.r($0.p.y), "ms": Int($0.dwell * 1000), "edge": $0.edge] as [String: Any]
            }
        }

        guard lmReady else {
            if let prev { finalize(prev) }
            log.append(entry)
            return
        }
        let gen = generation
        let ctx = b
        let t0 = Date()
        lmQueue.async { [weak self] in
            CrashReporter.alive("llm rerank", mem: Self.memoryMB())
            let ranked = engine.rerank(input, before: ctx, after: after, capitalize: cap)
            CrashReporter.alive("after swipe", mem: Self.memoryMB())
            let ms = Int(Date().timeIntervalSince(t0) * 1000)
            DispatchQueue.main.async {
                guard let self else { return }
                entry["ranked"] = ranked.prefix(8).map { Self.json($0) }
                entry["lm_ms"] = ms
                guard self.generation == gen, var s = self.lastSwipe, s.id == id, let best = ranked.first else {
                    entry["note"] = "stale: user kept typing before the LLM finished"
                    self.log.append(entry)
                    if let prev { self.finalize(prev) }
                    return
                }
                let bestWord = locked ? best.word.uppercased() : best.word
                s.alternatives = ranked.map(\.word)
                s.bestShape = Self.bestShape(ranked)
                s.scores = self.scoreLabels(ranked)
                let head: String
                if bestWord != s.word, self.before.hasSuffix(s.word) {
                    head = "LLM changed \(s.word) → \(bestWord) · \(ms) ms"
                    self.deleteChars(s.word.count)
                    self.insert(bestWord)
                    s.word = bestWord
                } else {
                    head = "LLM agrees: \(bestWord) · \(ms) ms"
                }
                entry["final"] = s.word
                self.log.append(entry)
                self.lastSwipe = s
                self.pending.append(Pending(id: id, ranked: ranked, word: s.word, before: ctx, locked: locked,
                                            path: path.map { Pt($0.x / kw, $0.y / kw) }, times: ts,
                                            centers: geom.centers.map { Pt($0.x / kw, $0.y / kw) },
                                            after: after, cap: cap, avoid: Set(rejected), clearness: input.clearness, end: self.cursor))
                self.showAlternatives()
                self.kb.info = head
                self.showDebug(ranked, current: s.word, note: nil)
                if let prev { self.checkRetro(prev: prev, cur: s.word, curRanked: ranked, id: id) }
                // Pre-compute the context for the next word while the user lines up the next swipe.
                let next = ctx + s.word + " "
                self.lmQueue.async { [weak self] in
                    engine.warm(before: next)
                    let words = engine.predictNext(before: next, capitalize: false, count: Self.llmCandidates)
                    DispatchQueue.main.async { self?.predictions = (next, words) }
                }
            }
        }
    }

    // MARK: Retroactive fix of the previous word

    /// Now that the current word is known, ask whether the previous swiped word should change
    /// ("the shot door" → "the shut door"). Applied only if the text is still exactly as left.
    private func checkRetro(prev: Pending, cur: String, curRanked: [RankedWord], id: Int) {
        guard let engine else { finalize(prev); return }
        let gen = generation
        lmQueue.async { [weak self] in
            let fix = engine.retroFix(prev: prev.ranked, prevWord: prev.word, prevBefore: prev.before,
                                      cur: curRanked, curWord: cur)
            DispatchQueue.main.async {
                guard let self else { return }
                guard let fix, self.generation == gen, var s = self.lastSwipe, s.id == id, s.word == cur,
                      Self.sameSpot(self.before, prev.before + prev.word + " " + cur) else {
                    self.finalize(prev)
                    return
                }
                self.deleteChars(prev.word.count + 1 + cur.count)
                self.insert(fix.prev + " " + fix.cur)
                s.word = fix.cur
                self.lastSwipe = s
                if let i = self.pending.firstIndex(where: { $0.id == id }) {
                    self.pending[i].word = fix.cur
                    self.pending[i].end = self.cursor
                }
                var fixed = prev
                fixed.word = fix.prev
                fixed.end = self.cursor - fix.cur.count - 1
                self.retroUndo = RetroUndo(original: prev.word, fixed: fix.prev, p: fixed)
                self.log.append(["e": "retro", "id": prev.id, "from": prev.word, "to": fix.prev, "next": cur,
                                 "next_to": fix.cur, "gain": Self.r(fix.gain)])
                self.kb.info = "↺ fixed “\(prev.word)” → “\(fix.prev)” (fits “\(fix.cur)”) · tap ↺ to undo"
                self.showAlternatives()
            }
        }
    }

    private func undoRetro() {
        guard let r = retroUndo, let s = lastSwipe, before.hasSuffix(r.fixed + " " + s.word) else {
            retroUndo = nil
            showAlternatives()
            return
        }
        deleteChars(r.fixed.count + 1 + s.word.count)
        insert(r.original + " " + s.word)
        record(r.p, chosen: r.original, kind: "undo", weight: 1.0)
        log.append(["e": "undo", "id": r.p.id, "from": r.fixed, "to": r.original])
        retroUndo = nil
        kb.info = "undid: back to “\(r.original)” · noted for tuning"
        showAlternatives()
    }

    // MARK: Learning from outcomes

    /// Store a resolved decision as a tuning example (refit now and then, LLM queue) and learn
    /// touch offsets from its gesture.
    private func record(_ p: Pending, chosen word: String, kind: String, weight: Double) {
        // A retyped word was often not even a candidate: its gesture still says where the
        // finger went, but less reliably.
        learnTouch(p, word: word, weight: kind == "kept" || kind == "pick" ? 1 : 0.5)
        learnPersonal(word, before: p.before)
        guard settings.autoTune, !p.ranked.isEmpty else { return }
        if let y = p.ranked.firstIndex(where: { $0.word.lowercased() == word.lowercased() }) {
            guard p.ranked.count > 1 else { return }
            let ex = TrainingExample(candidates: p.ranked.map(\.features), chosen: y, weight: weight, kind: kind)
            lmQueue.async { [weak self] in
                guard let self, let engine = self.engineForQueue else { return }
                if TrainingStore.shared.add(ex) { self.refit(engine) }
            }
            return
        }
        // The word the user typed instead wasn't even a candidate: score it on the failed
        // gesture, in the same context, and add it, so the miss still teaches the weights.
        guard kind == "retype", let engine,
              let input = engine.forcedInput(word: word, path: p.path, times: p.times,
                                             geometry: KeyGeometry(centers: p.centers, keyWidth: 1), avoid: p.avoid,
                                             before: p.before, clearness: p.clearness)
        else { return }
        let now = before
        lmQueue.async { [weak self] in
            guard let self, let engine = self.engineForQueue else { return }
            let r = engine.rerank(input, before: p.before, after: p.after, capitalize: p.cap)
            engine.warm(before: now)   // put the LLM cache back on the current text
            guard let f = r.first?.features, f.count == ScoreWeights.count else { return }
            let ex = TrainingExample(candidates: p.ranked.map(\.features) + [f], chosen: p.ranked.count,
                                     weight: weight, kind: "retype-new")
            if TrainingStore.shared.add(ex) { self.refit(engine) }
        }
    }

    // MARK: Learning from taps

    /// Letters tapped in the current word: key and touch-down point (key-width units).
    private var tapWord: [(key: Int, p: Pt)] = []
    private var tapWordDirty = false
    private var tapCenters: [Pt] = []

    private func noteTap(_ ch: Character) {
        if partialWord.isEmpty || justSwiped { tapWord = []; tapWordDirty = false }
        guard let a = ch.lowercased().unicodeScalars.first, a.value >= 97, a.value <= 122,
              let pt = kb.lastTapPoint, let g = kb.letterGeometry() else { tapWordDirty = true; return }
        let kw = g.keyWidth
        tapCenters = g.centers.map { Pt($0.x / kw, $0.y / kw) }
        tapWord.append((Int(a.value) - 97, Pt(Double(pt.x) / kw, Double(pt.y) / kw)))
    }

    /// The word being typed just ended: if it was tapped cleanly (no backspace) and is a real
    /// word, every tap in it was aimed at the key it hit; learn where the finger landed.
    private func commitTaps() {
        defer { tapWord = []; tapWordDirty = false }
        let w = partialWord.lowercased()
        guard settings.learnTouch, !tapWordDirty, tapWord.count >= 2, tapWord.count == w.count,
              String(tapWord.map { Character(UnicodeScalar(UInt8(97 + $0.key))) }) == w,
              let engine, engine.lexicon.contains(w) else { return }
        if TouchStore.shared.observeTaps(tapWord.map { ($0.key, $0.p) }, centers: tapCenters) {
            engine.touch = TouchStore.shared.model
        }
    }

    /// A word that ended up in the text (swiped and settled, or tapped out).
    private func learnPersonal(_ word: String, before: String) {
        guard settings.learnFromPicks, let engine else { return }
        PersonalStore.shared.observe(word, before: before)
        engine.personal = PersonalStore.shared.model
    }

    private func learnTouch(_ p: Pending, word: String, weight: Double) {
        guard settings.learnTouch, let engine, let e = engine.lexicon.entry(for: word) else { return }
        let trimmed = p.ranked.first { $0.word.lowercased() == word.lowercased() }?.trimmed ?? 0
        if TouchStore.shared.observe(path: p.path, keys: e.keys, centers: p.centers, trimmed: trimmed, weight: weight) {
            engine.touch = TouchStore.shared.model
        }
    }

    /// A word's outcome is settled: it resolves any misses in its spot, and is held for a few
    /// words before becoming a tuning example (unless the user backspaces into it meanwhile).
    private func finalize(_ p: Pending) {
        resolveMisses(with: p.word, at: p.before, except: p.id)
        held.append(p)
        commitHeld(all: false)
    }

    private func commitHeld(all: Bool) {
        while !held.isEmpty, all || held.count > Self.holdWords {
            let p = held.removeFirst()
            record(p, chosen: p.word, kind: p.kind, weight: p.weight)
        }
    }

    /// The user moved on: everything pending stands as it is.
    private func finalizeAll() {
        resolveRetroUndo()
        let all = pending
        pending.removeAll()
        all.forEach(finalize)
    }

    private func resolveRetroUndo() {
        guard let r = retroUndo else { return }
        retroUndo = nil
        record(r.p, chosen: r.fixed, kind: "retro", weight: 0.7)
    }

    /// Misses in `spot` were meant to be `word`. Misses elsewhere expire after a couple of words.
    private func resolveMisses(with word: String, at spot: String, except: Int? = nil) {
        guard !misses.isEmpty else { return }
        var keep: [Pending] = []
        for var m in misses where m.id != except {
            if Self.sameSpot(m.before, spot) {
                record(m, chosen: word, kind: "retype", weight: 1.0)
            } else {
                m.age += 1
                if m.age <= 2 { keep.append(m) }
            }
        }
        misses = keep
    }

    /// After deleting a swiped word, the user typed a word in its place: that's what they meant.
    private func resolveMissWithTyped(_ typed: String? = nil) {
        guard !misses.isEmpty else { return }
        let word = typed ?? partialWord
        guard !word.isEmpty else { return }
        resolveMisses(with: word, at: String(before.dropLast(partialWord.count)))
    }

    /// After a single-character backspace: did it reach back into a recent swiped word? Those
    /// words become misses (whatever goes in their place next is what the user meant). The
    /// cursor count is checked against the actual text, so a moved cursor can't fool it.
    private func backspacedIntoWords() -> [String] {
        let text = before
        func damaged(_ p: Pending) -> Bool {
            guard p.end > cursor else { return false }
            let full = p.before + p.word
            let keep = full.count - (p.end - cursor)
            guard keep > 0 else { return true }
            let expect = full.prefix(keep)
            let n = min(30, text.count, expect.count)
            return n > 0 && text.suffix(n) == expect.suffix(n)
        }
        var hit: [String] = []
        for p in pending + held where damaged(p) {
            pending.removeAll { $0.id == p.id }
            held.removeAll { $0.id == p.id }
            if !misses.contains(where: { $0.id == p.id }) { misses.append(p) }
            log.append(["e": "bs_into", "id": p.id, "word": p.word])
            hit.append(p.word)
        }
        return hit
    }

    /// Log the run of backspaces that just ended (count, what they deleted, words hit).
    private func flushBackspaces() {
        guard let r = bsRun else { return }
        bsRun = nil
        var e: [String: Any] = ["e": "bs", "n": r.n, "text": r.text, "ctx": String(before.suffix(60))]
        if !r.into.isEmpty { e["into"] = r.into }
        log.append(e)
    }

    /// Same place in the text? iOS may hand us more or less of the text before the cursor
    /// from one call to the next, so compare only the end of it.
    private static func sameSpot(_ a: String, _ b: String) -> Bool {
        a.hasSuffix(b.suffix(40)) && b.hasSuffix(a.suffix(40))
    }

    /// Refit the weights from stored examples (LLM queue).
    private func refit(_ engine: SwipeEngine) {
        let auto = IntentSettings.shared.autoTune
        let store = TrainingStore.shared
        let (w, fit) = store.fit()
        engine.weights = auto ? w : .defaults
        let summary = Self.describeTuning(fit: fit, counts: store.counts, auto: auto, applied: auto ? w : .defaults)
        DispatchQueue.main.async { [weak self] in
            guard let self else { return }
            self.tuneSummary = summary
            self.kb.settingsPanel.set(tuneStatus: summary.status, weights: summary.weights)
        }
    }

    /// Engine reference for work already running on the LLM queue.
    private var engineForQueue: SwipeEngine? { engineRef.withLock { $0 } }
    private let engineRef = LockedBox<SwipeEngine?>(nil)
    private var tuneSummary = (status: "", weights: "")

    private static func describeTuning(fit: Calibrator.Fit?, counts: (total: Int, corrections: Int), auto: Bool,
                                       applied: ScoreWeights) -> (status: String, weights: String) {
        let status: String
        if let fit, fit.evidence >= TrainingStore.minEvidence {
            status = String(format: "Tuned from %d decisions (%d corrections). With these weights your word ranks first %.0f%% of the time, vs %.0f%% with the defaults.",
                            counts.total, counts.corrections, fit.accuracy * 100, fit.defaultAccuracy * 100)
                + (auto ? "" : " Tuning is off: using defaults.")
        } else if counts.total > 0 {
            status = "Learning: \(counts.total) decisions so far (\(counts.corrections) corrections). Tuning kicks in after about 10."
        } else {
            status = "Nothing learned yet, so the defaults are in use. Just type: it learns from what you keep and what you fix."
        }
        let d = ScoreWeights.defaults
        let shown = fit.map { $0.weights } ?? applied
        let parts = ScoreWeights.names.indices.filter { $0 != 3 && $0 != 4 }.map { i in
            String(format: "%@ %.2f (%.2f)", ScoreWeights.names[i], shown.v[i], d.v[i])
        }
        return (status, "weights now (default):\n" + parts.joined(separator: " · "))
    }

    func keyboardView(_ v: KeyboardView, didPickSuggestion index: Int) {
        guard index < kb.suggestions.count else { return }
        let choice = kb.suggestions[index]
        if choice.hasPrefix(Self.undoMark) {
            undoRetro()
            return
        }
        if choice.hasPrefix(Self.addMark) {
            addWord(String(choice.dropFirst(Self.addMark.count)), via: "bar")
            return
        }
        if justSwiped {
            replaceSwiped(with: choice, via: "bar")
            return
        }
        let p = partialWord
        resolveMissWithTyped(choice)
        finalizeAll()
        deleteChars(p.count)
        insert(choice + " ")
        lastSwipe = nil
        updateAutoShift()
        refreshSuggestions()
    }

    func keyboardView(_ v: KeyboardView, didPickDebugRow index: Int) {
        guard index < kb.debugRows.count, justSwiped else { return }
        replaceSwiped(with: kb.debugRows[index].word, via: "debug")
    }

    func keyboardViewDidTapInfo(_ v: KeyboardView) {
        kb.debugEnabled.toggle()
        UserDefaults.standard.set(kb.debugEnabled, forKey: Self.debugKey)
        applyHeight()
        kb.info = kb.debugEnabled ? "debug panel on · tap this line to hide" : "debug panel off · tap this line to show"
    }

    /// Replace the just-swiped word with a user's choice and log the correction.
    private func replaceSwiped(with choice: String, via: String) {
        guard let s = lastSwipe else { return }
        if choice != s.word {
            deleteChars(s.word.count)
            insert(choice)
            log.append(["e": "pick", "id": s.id, "from": s.word, "to": choice, "via": via,
                        "rank": s.alternatives.firstIndex(of: choice) ?? -1])
            if via == "block" {
                // Not a pick the user made: no tuning example, no frequency boost.
                pending.removeAll { $0.id == s.id }
                lastSwipe?.word = choice
                showAlternatives()
                return
            }
            if let i = pending.firstIndex(where: { $0.id == s.id }) {
                pending[i].word = choice
                pending[i].kind = "pick"
                pending[i].weight = 1.0
                pending[i].end = cursor
            }
            if let boost = settings.recordPick(choice) {
                engine?.boosts = settings.boosts
                kb.info = "picked “\(choice)” over “\(s.word)” · learned (+\(String(format: "%.2f", boost)))"
            } else {
                kb.info = "picked “\(choice)” over “\(s.word)” (logged)"
            }
            lastSwipe?.word = choice
        }
        showAlternatives()
        kb.debugRows = kb.debugRows.map {
            DebugRow(word: $0.word, current: $0.word == choice, total: $0.total, shape: $0.shape, common: $0.common,
                     llm: $0.llm, penalty: $0.penalty, offensive: $0.offensive, abbreviation: $0.abbreviation)
        }
    }

    // MARK: Settings

    private func configureSettingsPanel() {
        let p = kb.settingsPanel
        p.onDone = { [weak self] in self?.toggleSettings(false) }
        p.onAutoTune = { [weak self] on in
            guard let self else { return }
            self.settings.autoTune = on
            self.lmQueue.async { if let e = self.engineForQueue { self.refit(e) } }
        }
        p.onResetTuning = { [weak self] in
            guard let self else { return }
            self.lmQueue.async {
                TrainingStore.shared.clear()
                if let e = self.engineForQueue { self.refit(e) }
            }
        }
        p.onLearn = { [weak self] on in self?.settings.learnFromPicks = on }
        p.onRetro = { [weak self] on in self?.settings.retroFix = on }
        p.onAutoCap = { [weak self] on in
            guard let self else { return }
            self.settings.autoCapitalize = on
            if self.kb.shift != .locked { self.kb.shift = on && self.sentenceStart ? .on : .off }
        }
        p.onClearCrashes = { [weak self] in
            CrashReporter.clearHistory()
            self?.kb.settingsPanel.set(crashes: [])
        }
        p.onTouch = { [weak self] on in
            guard let self else { return }
            self.settings.learnTouch = on
            self.engine?.touch = on ? TouchStore.shared.model : TouchModel()
            self.kb.settingsPanel.set(touch: on, status: self.touchStatus)
        }
        p.onResetTouch = { [weak self] in
            guard let self else { return }
            TouchStore.shared.clear()
            self.engine?.touch = TouchModel()
            self.kb.settingsPanel.set(touch: self.settings.learnTouch, status: self.touchStatus)
        }
        p.onClearLog = { [weak self] in
            guard let self else { return }
            self.log.clear()
            self.loggedGeometry = nil   // re-log the key layout with the next swipe
            self.kb.settingsPanel.set(logStatus: "Decision log: empty")
            self.kb.info = "log cleared"
        }
        p.onExportLog = { [weak self] in self?.exportLog() }
        p.onSaveLog = { [weak self] in self?.saveLogFile() }
        p.onRemoveUserWord = { [weak self] w in
            guard let self else { return }
            self.settings.removeUserWord(w)
            self.engine?.setUserWords(self.settings.userWords)
            self.engine?.boosts = self.settings.boosts
            self.log.append(["e": "delword", "word": w])
            self.kb.settingsPanel.set(userWords: self.settings.userWords, links: self.settings.links)
        }
        p.onEditLinks = { [weak self] w in self?.editLinks(w) }
        p.onUnblock = { [weak self] w in
            guard let self else { return }
            self.settings.unblock(w)
            self.engine?.blocked = Set(self.settings.blocked)
            self.kb.settingsPanel.set(blocked: self.settings.blocked)
        }
        p.onUnblockAll = { [weak self] in
            guard let self else { return }
            self.settings.unblockAll()
            self.engine?.blocked = []
            self.kb.settingsPanel.set(blocked: [])
        }
        p.onClearWord = { [weak self] w in
            guard let self else { return }
            self.settings.clear(w)
            self.engine?.boosts = self.settings.boosts
            self.kb.settingsPanel.set(boosts: self.settings.boosts)
        }
        p.onResetPersonal = { [weak self] in
            guard let self else { return }
            PersonalStore.shared.clear()
            self.engine?.personal = PersonalModel()
            self.kb.settingsPanel.set(personal: self.personalStatus)
        }
        p.onClearAll = { [weak self] in
            guard let self else { return }
            self.settings.clearAll()
            self.engine?.boosts = [:]
            self.kb.settingsPanel.set(boosts: [:])
        }
    }

    private func toggleSettings(_ show: Bool) {
        noteAlive(show ? "settings" : "typing")
        if show {
            kb.settingsPanel.set(autoTune: settings.autoTune)
            kb.settingsPanel.set(tuneStatus: tuneSummary.status, weights: tuneSummary.weights)
            kb.settingsPanel.set(learn: settings.learnFromPicks)
            kb.settingsPanel.set(retro: settings.retroFix)
            kb.settingsPanel.set(autoCap: settings.autoCapitalize)
            kb.settingsPanel.set(crashes: CrashReporter.history)
            kb.settingsPanel.set(touch: settings.learnTouch, status: touchStatus)
            kb.settingsPanel.set(logStatus: "Decision log: \(log.sizeDescription)")
            kb.settingsPanel.set(boosts: settings.boosts)
            kb.settingsPanel.set(blocked: settings.blocked)
            kb.settingsPanel.set(userWords: settings.userWords, links: settings.links)
            kb.settingsPanel.set(personal: personalStatus)
        }
        kb.showingSettings = show
        kb.info = show ? "settings · tap ⚙︎ or Done to close" : "settings saved"
    }

    private var personalStatus: String {
        let m = PersonalStore.shared.model
        return m.words == 0 ? "Nothing counted yet." : "Counted \(m.words) words: \(m.uni.count) different, \(m.bi.count) word pairs."
    }

    private var touchStatus: String {
        let m = TouchStore.shared.model
        guard m.swipes + m.taps > 0 else { return "Nothing learned yet: it learns from the words you keep and the words you tap out cleanly." }
        return "From \(m.swipes) swipes and \(m.taps) taps. Where you land vs. the key centers (in key widths), and how far short you turn: \(m.summary)"
            + (settings.learnTouch ? "" : " (off: not used)")
    }

    func keyboardViewDidTapSettings(_ v: KeyboardView) {
        toggleSettings(!kb.showingSettings)
    }

    // MARK: Linking words

    /// Typing a word to link to `first` (in the bar, like emoji search). It has to be a
    /// dictionary word (or one of the user's), a phrase of them, or a word already linked to
    /// something; the bar offers the most common words starting with what's typed.
    private struct Linking { var first: String }
    private var linking: Linking?

    /// The card listing what's linked to `word`, over the settings panel (opened if needed).
    private func editLinks(_ word: String) {
        if !kb.showingSettings { toggleSettings(true) }
        LinkEditor.show(in: kb.settingsPanel, dark: kb.settingsPanel.dark, word: word, group: settings.group(of: word),
                        onRemove: { [weak self] w in
                            guard let self else { return }
                            let g = self.settings.group(of: w)
                            self.settings.removeLink(w)
                            self.linksChanged()
                            self.log.append(["e": "unlink", "words": [w], "from": g])
                            self.editLinks(word)
                        },
                        onAdd: { [weak self] in self?.startLink(word) })
    }

    /// After links change: hand them to the engine and refresh the settings list.
    private func linksChanged() {
        engine?.links = SwipeEngine.linkIndex(settings.links)
        kb.settingsPanel.set(userWords: settings.userWords, links: settings.links)
    }

    private func startLink(_ word: String) {
        toggleSettings(false)
        linking = Linking(first: word)
        kb.queryPrompt = "\(word) ≡ "
        kb.emojiSearchQuery = ""
        kb.emojiResults = []
        kb.layer_ = .letters
        kb.shift = .off
        kb.info = "type a word to link to “\(word)” · tap the box to go back"
    }

    /// Leave link typing, back to the word's card.
    private func cancelLink() {
        let back = linking?.first
        endLink()
        if let back { editLinks(back) }
    }

    private func endLink() {
        linking = nil
        kb.queryPrompt = nil
        kb.emojiSearchQuery = nil
        kb.emojiResults = []
        kb.layer_ = .letters
        updateAutoShift()
    }

    /// Words already in some link group (they can be linked again even if not in the dictionary).
    private var linkedWords: [String] { settings.links.flatMap { $0 } }

    /// Whether `w` can be linked: every word of it is in the lexicon, or it's already linked.
    private func linkable(_ w: String) -> Bool {
        let lw = w.lowercased()
        if linkedWords.contains(where: { $0.lowercased() == lw }) { return true }
        guard let lex = engine?.lexicon else { return true }   // still loading: don't block
        return w.split(separator: " ").allSatisfy { lex.index(of: String($0)) != nil }
    }

    /// Up to 10 candidates completing the last word typed, most common first.
    private func linkCandidates(_ text: String) -> [String] {
        guard let link = linking, let lex = engine?.lexicon else { return [] }
        let lead = text.hasSuffix(" ") ? text : text.split(separator: " ").dropLast().map { $0 + " " }.joined()
        let last = text.hasSuffix(" ") ? "" : String(text.split(separator: " ").last ?? "")
        guard !last.isEmpty else { return [] }
        let taken = Set(settings.group(of: link.first).map { $0.lowercased() })
        var out: [String] = []
        var seen = Set<String>()
        func add(_ w: String) {
            let full = lead + w
            let k = full.lowercased()
            guard out.count < 10, !taken.contains(k), seen.insert(k).inserted else { return }
            out.append(full)
        }
        if lead.isEmpty {
            for w in linkedWords where w.lowercased().hasPrefix(last.lowercased()) { add(w) }
        }
        for i in lex.completions(of: last, limit: 16) where !lex.isOffensive(i) { add(lex.word(i)) }
        return out
    }

    /// Link `w` to the word being linked, if it's allowed.
    private func commitLink(_ w: String) {
        guard let link = linking else { return }
        let first = link.first
        guard w.lowercased() != first.lowercased(), !settings.group(of: first).contains(w) else {
            kb.info = "“\(w)” is already linked to “\(first)”"; return
        }
        guard linkable(w) else {
            kb.info = "“\(w)” isn't in the dictionary: pick a word from the bar"; return
        }
        settings.link(first, w)
        log.append(["e": "link", "words": [first, w]])
        endLink()
        refreshSuggestions()
        editLinks(first)
        linksChanged()
        kb.info = "linked “\(first)” ≡ “\(w)”"
    }

    private func handleLinkKey(_ key: KeyKind, text: String) {
        var t = text
        switch key {
        case .char(let c):
            t += kb.shift == .off ? c : c.uppercased()
            if kb.shift == .on { kb.shift = .off }
        case .space: if !t.isEmpty, !t.hasSuffix(" ") { t += " " }
        case .backspace: if !t.isEmpty { t.removeLast() }
        case .shift: kb.shift = kb.shift == .off ? .on : .off
        case .globe: advanceToNextInputMode(); return
        case .layer(let l):
            if l == .emoji { cancelLink(); return }
            kb.layer_ = l
            return
        case .returnKey:
            let w = t.trimmingCharacters(in: .whitespaces)
            guard !w.isEmpty else { return }
            // As typed if it's a word; otherwise the top candidate (like emoji search).
            if linkable(w) { commitLink(w) } else if let c = kb.emojiResults.first { commitLink(c) } else { commitLink(w) }
            return
        }
        kb.emojiSearchQuery = t
        kb.emojiResults = linkCandidates(t)
    }

    // MARK: Emoji search

    func keyboardViewDidStartEmojiSearch(_ v: KeyboardView) {
        kb.emojiSearchQuery = ""
        kb.emojiResults = []
        kb.layer_ = .letters
        kb.shift = .off
        kb.info = "type to search emoji · tap the search box to go back"
    }

    func keyboardViewDidCancelEmojiSearch(_ v: KeyboardView) {
        if linking != nil { cancelLink(); return }
        kb.emojiSearchQuery = nil
        kb.emojiResults = []
        kb.layer_ = .emoji
        kb.info = nil
    }

    func keyboardView(_ v: KeyboardView, didPickSearchResult emoji: String) {
        if linking != nil { commitLink(emoji); return }
        EmojiPanel.remember(emoji)
        kb.emojiSearchQuery = nil
        kb.emojiResults = []
        keyboardView(v, didPickEmoji: emoji)
        kb.info = nil
        updateAutoShift()
        refreshSuggestions()
    }

    private func handleSearchKey(_ key: KeyKind, query: String) {
        var q = query
        switch key {
        case .char(let c): q += c.lowercased()
        case .space: if !q.isEmpty, !q.hasSuffix(" ") { q += " " }
        case .backspace: if !q.isEmpty { q.removeLast() }
        case .returnKey:
            if let first = kb.emojiResults.first { keyboardView(kb, didPickSearchResult: first) }
            return
        case .globe: advanceToNextInputMode(); return
        case .layer(let l):
            if l == .emoji { keyboardViewDidCancelEmojiSearch(kb); return }
            kb.layer_ = l
            return
        case .shift: return
        }
        kb.emojiSearchQuery = q
        kb.emojiResults = EmojiSearch.search(q)
    }

    /// Hand the whole log to the Intent app (needs Full Access): through the shared app group
    /// if the install has one, otherwise on the pasteboard under a private type (this device
    /// only, gone after 10 minutes) for the app to pick up.
    private func saveLogFile() {
        let status: String
        let header = "INTENT-LOG v2 \(UIDevice.current.model) \(Int(Date().timeIntervalSince1970))\n"
        if !hasFullAccess {
            status = "Needs Full Access: Settings → General → Keyboard → Keyboards → Intent → Allow Full Access. (Or use Export as text.)"
        } else if let dir = SharedContainer.url {
            do {
                let n = try log.save(to: dir.appendingPathComponent(SharedContainer.logName), header: header)
                status = "Saved \(n / 1000) KB · open the Intent app and tap Share log file."
            } catch {
                status = "Couldn't save: \(error.localizedDescription)"
            }
        } else {
            let data = log.contents(header: header)
            UIPasteboard.general.setItems([[SharedContainer.pasteboardType: data]],
                                          options: [.localOnly: true, .expirationDate: Date().addingTimeInterval(600)])
            status = "Handed \(data.count / 1000) KB to the Intent app · open it within 10 min and tap Get log from keyboard."
        }
        kb.settingsPanel.set(logStatus: "Decision log: \(log.sizeDescription)\n" + status)
        kb.info = status
    }

    // MARK: The user's own words

    private static let addMark = "＋ "

    /// A word just tapped out (by taps, ended by space/punctuation). Words not in the
    /// dictionary are counted and added on the second time; the first time, the bar offers
    /// "＋ word" to add it right away.
    private func noteTypedWord() {
        let w = partialWord.replacingOccurrences(of: "’", with: "'")
        guard !tapWord.isEmpty, !justSwiped, w.count >= 2, w.count <= 30, let engine,
              w.unicodeScalars.allSatisfy({ ($0.value >= 65 && $0.value <= 90) || ($0.value >= 97 && $0.value <= 122) || $0 == "'" }),
              w.unicodeScalars.filter({ $0 != "'" }).count >= 2
        else { return }
        learnPersonal(w, before: String(before.dropLast(partialWord.count)))
        guard !engine.lexicon.contains(w) else { return }
        // Capitalized only because it starts a sentence: that's not part of the word.
        var form = w
        let ctx = String(before.dropLast(partialWord.count))
        let t = ctx.trimmingCharacters(in: .whitespaces)
        let atStart = t.isEmpty || ctx.hasSuffix("\n") || (ctx.last == " " && ".!?".contains(t.last!))
        if atStart, form.dropFirst().allSatisfy({ $0.isLowercase || $0 == "'" }) { form = form.lowercased() }
        if settings.noteNewWord(form) {
            engine.setUserWords(settings.userWords)
            log.append(["e": "addword", "word": form, "via": "typed"])
            kb.info = "added “\(form)” to your words · it can be swiped now (⚙︎ to remove)"
        } else {
            offerAdd = form
            kb.info = "“\(form)” isn't in the dictionary · tap ＋ to add it"
        }
    }

    private func addWord(_ w: String, via: String) {
        settings.addUserWord(w)
        engine?.setUserWords(settings.userWords)
        engine?.blocked = Set(settings.blocked)
        offerAdd = nil
        log.append(["e": "addword", "word": w, "via": via])
        kb.info = "added “\(w)” to your words · it can be swiped now (⚙︎ to remove)"
        refreshSuggestions()
    }

    /// Type the not-yet-exported part of the log into the current text field (Settings → Export).
    private func exportLog() {
        let chunk = log.exportChunk()
        let status: String
        if chunk.events == 0 {
            log.rewindExport()
            status = "Nothing new to export. Tap Export again to re-export everything."
        } else {
            lastSwipe = nil
            let header = "INTENT-LOG v1 \(UIDevice.current.model) \(Int(Date().timeIntervalSince1970))\n"
            insert(header + chunk.text + "INTENT-LOG end\n")
            status = chunk.remainingBytes > 0
                ? "Exported \(chunk.events) events · \(chunk.remainingBytes / 1000) KB left: tap Export again."
                : "Exported \(chunk.events) events · all done."
        }
        kb.settingsPanel.set(logStatus: "Decision log: \(log.sizeDescription)\n" + status)
        kb.info = status
    }

    // MARK: Blocking words

    func keyboardView(_ v: KeyboardView, didLongPressWord word: String) {
        ConfirmOverlay.show(in: kb, dark: kb.dark, message: "Block “\(word)”?\nIt won't be suggested or swiped again (you can still tap it out). Unblock in ⚙︎.",
                            action: "Block") { [weak self] in self?.block(word) }
    }

    private func block(_ word: String) {
        settings.block(word)
        engine?.blocked = Set(settings.blocked)
        engine?.boosts = settings.boosts
        log.append(["e": "block", "word": word.lowercased()])
        let k = word.lowercased()
        kb.debugRows.removeAll { $0.word.lowercased() == k }
        if var s = lastSwipe {
            s.alternatives.removeAll { $0.lowercased() == k }
            if s.bestShape?.lowercased() == k { s.bestShape = nil }
            lastSwipe = s
            if s.word.lowercased() == k, justSwiped, let next = s.alternatives.first {
                // The word in the text is the one being blocked: swap in the next best.
                replaceSwiped(with: next, via: "block")
            } else {
                showAlternatives()
            }
        } else {
            refreshSuggestions()
        }
        kb.info = "blocked “\(word)” · unblock in ⚙︎"
    }

    // MARK: Suggestions & info

    private func showAlternatives() {
        guard let s = lastSwipe else { return }
        var alts = [s.word]
        if let b = s.bestShape, b != s.word { alts.append(b) }
        for a in s.alternatives where !alts.contains(a) && alts.count < 3 { alts.append(a) }
        // Current word in the middle, like the system keyboard.
        if alts.count == 3 { alts.swapAt(0, 1) }
        var scores = alts.map { s.scores[$0.lowercased()] }
        if let r = retroUndo {
            // Left slot: undo the retroactive fix of the previous word.
            let chip = Self.undoMark + r.original
            if alts.count == 3 { alts[0] = chip; scores[0] = nil } else { alts.insert(chip, at: 0); scores.insert(nil, at: 0) }
        }
        kb.suggestions = alts
        kb.suggestionScores = scores
        kb.boldIndex = alts.firstIndex(of: s.word)
    }

    /// Fill the debug panel: each signal turned into a share across all candidates (softmax).
    private func showDebug(_ ranked: [RankedWord], current: String, note: String?) {
        guard kb.debugEnabled, !ranked.isEmpty else { return }
        func shares(_ v: [Double]) -> [Double] {
            let m = v.max() ?? 0
            let e = v.map { exp($0 - m) }
            let sum = e.reduce(0, +)
            return e.map { $0 / sum }
        }
        let tot = shares(ranked.map(\.total))
        let shp = shares(ranked.map(gesture))
        let com = shares(ranked.map(\.prior))
        let hasLM = ranked.allSatisfy { $0.lm != nil }
        let llm = hasLM ? shares(ranked.map { $0.lm! }) : []
        let order = ranked.indices.sorted { tot[$0] > tot[$1] }.prefix(KeyboardView.debugRowCount)
        kb.debugRows = order.map { i in
            let r = ranked[i]
            return DebugRow(word: r.word, current: r.word == current, total: tot[i], shape: shp[i], common: com[i],
                            llm: hasLM ? llm[i] : nil, penalty: r.penalty, offensive: r.offensive, abbreviation: r.abbreviation)
        }
        kb.debugNote = note
    }

    /// Each candidate's share (softmax across all candidates) of swipe, frequency and LLM
    /// scores, formatted "82·91·32" (percent; "…" while the LLM hasn't answered).
    /// Gesture evidence in shape units: shape match plus what timing (pauses, stalls) adds.
    private func gesture(_ r: RankedWord) -> Double {
        let w = engine?.weights ?? .defaults
        return r.shape + (w.timing * r.timing + w.doubles * r.doubles) / max(0.1, w.shape)
    }

    private func scoreLabels(_ ranked: [RankedWord]) -> [String: String] {
        guard !ranked.isEmpty else { return [:] }
        func shares(_ v: [Double]) -> [Double] {
            let m = v.max() ?? 0
            let e = v.map { exp($0 - m) }
            let sum = e.reduce(0, +)
            return e.map { $0 / sum }
        }
        func pct(_ x: Double) -> String { String(Int((x * 100).rounded())) }
        let shp = shares(ranked.map(gesture))
        let frq = shares(ranked.map(\.prior))
        let hasLM = ranked.allSatisfy { $0.lm != nil }
        let llm = hasLM ? shares(ranked.map { $0.lm! }) : []
        var out: [String: String] = [:]
        for (i, r) in ranked.enumerated() where out[r.word.lowercased()] == nil {
            out[r.word.lowercased()] = "\(pct(shp[i])) · \(pct(frq[i])) · \(hasLM ? pct(llm[i]) : "…")"
        }
        return out
    }

    private static func bestShape(_ ranked: [RankedWord]) -> String? {
        ranked.max { $0.shape < $1.shape }?.word
    }

    private static func f(_ x: Double) -> String { String(format: "%.1f", x) }
    private static func r(_ x: Double) -> Double { (x * 100).rounded() / 100 }

    private static func json(_ w: RankedWord) -> [String: Any] {
        var d: [String: Any] = ["w": w.word, "s": r(w.shape), "p": r(w.prior), "tot": r(w.total)]
        if w.timing != 0 { d["tm"] = r(w.timing) }
        if w.doubles != 0 { d["db"] = r(w.doubles) }
        if let lm = w.lm { d["l"] = r(lm) }
        return d
    }

    private func refreshSuggestions() {
        guard lastSwipe == nil, let engine, lmReady else {
            if lastSwipe == nil, engine != nil, !lmReady { kb.suggestions = offerAdd.map { [Self.addMark + $0] } ?? [] }
            return
        }
        let b = before
        let partial = partialWord
        let cap = sentenceStart || kb.shift != .off
        let gen = generation
        let debug = kb.debugEnabled
        let job = { [weak self] in
            let t0 = Date()
            let scored: [Suggestion]
            let what: String
            let n = max(debug ? KeyboardView.debugRowCount : 3, Self.llmCandidates)
            if partial.isEmpty {
                scored = (b.isEmpty || b.last!.isWhitespace) ? engine.predictNextScored(before: b, capitalize: cap, count: n) : []
                what = "next-word prediction"
            } else {
                scored = engine.completeScored(partial: partial, before: String(b.dropLast(partial.count)), capitalize: false, count: n)
                what = "completing “\(partial)”"
            }
            let ms = Int(Date().timeIntervalSince(t0) * 1000)
            DispatchQueue.main.async {
                guard let self, self.generation == gen, self.lastSwipe == nil else { return }
                if partial.isEmpty { self.predictions = (b, scored.map { $0.word.lowercased() }) }
                var words = scored.prefix(3).map(\.word)
                if let a = self.offerAdd { words = [Self.addMark + a] + words.prefix(2) }
                self.kb.suggestions = words
                self.kb.suggestionScores = []
                self.kb.boldIndex = nil
                if debug { self.showNext(scored, completing: partial.isEmpty ? nil : partial, ms: ms) }
                if !words.isEmpty, self.offerAdd == nil { self.kb.info = "\(what) · LLM \(ms) ms" }
            }
        }
        pendingLock.lock()
        pendingRequest = job
        let schedule = !refreshScheduled
        refreshScheduled = true
        pendingLock.unlock()
        guard schedule else { return }
        lmQueue.async { [weak self] in
            guard let self else { return }
            self.pendingLock.lock()
            let j = self.pendingRequest
            self.pendingRequest = nil
            self.refreshScheduled = false
            self.pendingLock.unlock()
            j?()
        }
    }

    /// Debug panel, "next word" page: what the LLM and frequency make of the next word.
    private func showNext(_ s: [Suggestion], completing: String?, ms: Int) {
        func shares(_ v: [Double]) -> [Double] {
            let m = v.max() ?? 0
            let e = v.map { exp($0 - m) }
            let sum = e.reduce(0, +)
            return e.map { $0 / max(1e-12, sum) }
        }
        let mem = Self.memoryMB()
        if let completing {
            // Completions: shares of the ranking score, the LLM and frequency.
            let tot = shares(s.map(\.total)), lm = shares(s.map { $0.lm ?? 0 }), fq = shares(s.map(\.prior))
            kb.nextColumns = ["total", "llm", "common"]
            kb.nextRows = s.indices.map { i in
                NextRow(word: s[i].word, values: [tot[i], s[i].lm == nil ? nil : lm[i], fq[i]],
                        texts: [pct(tot[i]), s[i].lm.map { _ in pct(lm[i]) } ?? "…", pct(fq[i])])
            }
            kb.nextNote = "completing “\(completing)” · \(ms) ms · \(mem) MB"
        } else {
            // Predictions: the LLM's own probability of each word coming next (first token),
            // and how common the word is.
            let fq = shares(s.map(\.prior))
            kb.nextColumns = ["llm p(next)", "common"]
            kb.nextRows = s.indices.map { i in
                let p = exp(s[i].lm ?? -50)
                return NextRow(word: s[i].word, values: [min(1, p * 2), fq[i]], texts: [pct(p), pct(fq[i])])
            }
            kb.nextNote = s.isEmpty ? "next word: no prediction here · \(mem) MB" : "next word · LLM \(ms) ms · \(mem) MB"
        }
    }

    private func pct(_ x: Double) -> String { x >= 0.995 ? "100%" : x < 0.005 ? "<1%" : String(format: "%.0f%%", x * 100) }
}

/// A value shared between the main thread and the LLM queue.
final class LockedBox<T> {
    private var value: T
    private let lock = NSLock()
    init(_ v: T) { value = v }
    func withLock<R>(_ f: (inout T) -> R) -> R {
        lock.lock()
        defer { lock.unlock() }
        return f(&value)
    }
}

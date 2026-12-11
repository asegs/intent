import Foundation

/// Scores words in context with the local LLM, reusing the KV cache across calls
/// so that only newly typed text has to be processed.
public final class LanguageScorer {
    public let model: LlamaModel
    public let tokenizer: Tokenizer
    private var cachedTokens: [Int] = []
    private var lastLogProbs: [Float] = []
    private var wordCache: [String: Double] = [:]
    /// Tokens that can follow a finished word: anything not starting with a letter/digit
    /// (" the", ".", ",", "\n", "'s", end of text). "n't"-style pieces are excluded.
    private let boundary: [Int32]
    /// Context kept in the KV cache; the rest of the cache is for scoring candidates.
    public static let contextTokens = 128
    /// Include ln P(word boundary | word) in word scores (off only for A/B tests).
    public var useWordEnd = true

    public init(model: LlamaModel, tokenizer: Tokenizer) {
        self.model = model
        self.tokenizer = tokenizer
        var b: [Int32] = []
        for id in 0..<model.vocabSize {
            let s = tokenizer.decode([id])
            guard let c = s.first else { b.append(Int32(id)); continue }
            if c.isLetter || c.isNumber { continue }
            let low = s.lowercased()
            if low.hasPrefix("'t") || low.hasPrefix("’t") { continue }
            b.append(Int32(id))
        }
        boundary = b
    }

    /// Split "text before the word" into the model context and the prefix the word
    /// should carry (a leading space if the text ends with one).
    static func split(_ before: String) -> (context: String, lead: String) {
        if before.allSatisfy(\.isWhitespace), let o = opening { return o }
        if before.hasSuffix(" ") { return (String(before.dropLast()), " ") }
        return (before, "")
    }

    /// What the model reads before the first word of a text (nil: nothing but the start
    /// token, which makes it guess how a web page starts rather than a message).
    public static var opening: (context: String, lead: String)? = nil

    /// Feed `context` to the model (incrementally) and keep the next-token distribution.
    public func prepare(context: String) {
        var body = tokenizer.encode(String(context.suffix(600)))
        let room = Self.contextTokens
        if body.count > room - 1 {
            // Drop whole 32-token chunks so the cached prefix stays stable between calls.
            let drop = ((body.count - (room - 1) + 31) / 32) * 32
            body = Array(body.dropFirst(drop))
        }
        let tokens = [Tokenizer.endOfText] + body
        if tokens == cachedTokens, !lastLogProbs.isEmpty { return }
        var common = 0
        while common < min(tokens.count, cachedTokens.count, model.length), tokens[common] == cachedTokens[common] {
            common += 1
        }
        if common == tokens.count { common -= 1 }  // need logits for the final position
        model.truncate(to: common)
        let rest = Array(tokens[common...])
        lastLogProbs = model.forward(rest, logitsAt: [rest.count - 1]).first ?? []
        cachedTokens = tokens
        wordCache.removeAll()
    }

    /// Score token sequences continuing the prepared context in batched tree passes.
    /// Returns ln P(tokens) per sequence plus, where `end[i]`, ln P(a word boundary follows).
    public func scoreSequences(_ seqs: [[Int]], end: [Bool]) -> [Double] {
        var result = [Double](repeating: 0, count: seqs.count)
        var i = 0
        while i < seqs.count {
            // Trie of the sequences that fit in the free cache.
            var nodeOf: [Int: [Int: Int]] = [:]   // parent -> token -> node
            var tokens: [Int] = [], parents: [Int] = []
            var paths: [(seq: Int, nodes: [Int])] = []
            let room = model.room
            while i < seqs.count {
                let seq = seqs[i]
                let needed = end[i] ? seq.count : seq.count - 1
                var tentative = 0
                var parent = -1, nodes: [Int] = []
                // Count new nodes first so a sequence is never split across passes.
                var p = -1
                for j in 0..<max(0, needed) {
                    if let n = nodeOf[p]?[seq[j]] { p = n } else { tentative += needed - j; break }
                }
                if tokens.count + tentative > room, !paths.isEmpty { break }
                precondition(tokens.count + tentative <= room, "sequence too long for the cache")
                for j in 0..<max(0, needed) {
                    if let n = nodeOf[parent]?[seq[j]] { parent = n } else {
                        tokens.append(seq[j]); parents.append(parent)
                        nodeOf[parent, default: [:]][seq[j]] = tokens.count - 1
                        parent = tokens.count - 1
                    }
                    nodes.append(parent)
                }
                paths.append((i, nodes))
                i += 1
            }
            // What each head node must report.
            var targets: [Int: Set<Int>] = [:]
            var wantsEnd = Set<Int>()
            for (s, nodes) in paths {
                let seq = seqs[s]
                for j in 1..<max(1, seq.count) { targets[nodes[j - 1], default: []].insert(seq[j]) }
                if end[s], let last = nodes.last { wantsEnd.insert(last) }
            }
            var lp: [Int: [Int: Double]] = [:]
            var endLP: [Int: Double] = [:]
            let heads = Array(Set(targets.keys).union(wantsEnd)).sorted()
            model.forwardTree(tokens, parents: parents, heads: heads) { node, row in
                for t in targets[node] ?? [] { lp[node, default: [:]][t] = Double(row[t]) }
                if wantsEnd.contains(node) {
                    var m: Float = -.infinity
                    for b in boundary { m = max(m, row[Int(b)]) }
                    var sum: Float = 0
                    for b in boundary { sum += expf(row[Int(b)] - m) }
                    endLP[node] = Double(m + logf(sum))
                }
            }
            for (s, nodes) in paths {
                let seq = seqs[s]
                guard let first = seq.first else { result[s] = -50; continue }
                var total = Double(lastLogProbs[first])
                for j in 1..<seq.count { total += lp[nodes[j - 1]]?[seq[j]] ?? -50 }
                if end[s], let last = nodes.last { total += endLP[last] ?? 0 }
                result[s] = total
            }
        }
        return result
    }

    /// Text after the cursor worth scoring a word against: up to `maxTokens` tokens, only
    /// when it starts at a word boundary (space or punctuation).
    func afterTokens(_ after: String, maxTokens: Int = 3) -> [Int] {
        guard let c = after.first, !(c.isLetter || c.isNumber) else { return [] }
        let line = after.prefix { $0 != "\n" }
        guard !line.trimmingCharacters(in: .whitespaces).isEmpty else { return [] }
        return Array(tokenizer.encode(String(line.prefix(40))).prefix(maxTokens))
    }

    /// ln P(word, then the end of the word | text before it) for each word. If `after` (text
    /// after the cursor) is given, the word is instead scored together with what follows it.
    public func score(words: [String], before: String, after: String = "") -> [Double] {
        let (ctx, lead) = Self.split(before)
        prepare(context: ctx)
        let tail = afterTokens(after)
        var out = [Double](repeating: 0, count: words.count)
        var todo: [(Int, String, [Int])] = []
        for (i, w) in words.enumerated() {
            let key = lead + w + "\u{1}" + after.prefix(40) + (useWordEnd ? "" : "\u{2}")
            if let c = wordCache[key] { out[i] = c } else { todo.append((i, key, tokenizer.encode(lead + w) + tail)) }
        }
        if !todo.isEmpty {
            let scores = scoreSequences(todo.map(\.2), end: todo.map { _ in tail.isEmpty && useWordEnd })
            for (t, sc) in zip(todo, scores) {
                out[t.0] = sc
                wordCache[t.1] = sc
            }
        }
        return out
    }

    /// Joint scores for two consecutive words: `[a][b]` = ln P(a b <end> | before).
    public func scorePairs(firsts: [String], seconds: [String], before: String) -> [[Double]] {
        let (ctx, lead) = Self.split(before)
        prepare(context: ctx)
        var seqs: [[Int]] = []
        for a in firsts {
            let ta = tokenizer.encode(lead + a)
            for b in seconds { seqs.append(ta + tokenizer.encode(" " + b)) }
        }
        let flat = scoreSequences(seqs, end: seqs.map { _ in true })
        return firsts.indices.map { i in Array(flat[(i * seconds.count)..<((i + 1) * seconds.count)]) }
    }

    /// Most likely next whole words after `before` (single-token words only; fast).
    public func nextWords(before: String, count: Int, accept: (String) -> Bool) -> [String] {
        nextWordsScored(before: before, count: count, accept: accept).map(\.0)
    }

    /// Like `nextWords`, with each word's LLM log-probability (of its first token).
    public func nextWordsScored(before: String, count: Int, accept: (String) -> Bool) -> [(String, Double)] {
        let (ctx, lead) = Self.split(before)
        prepare(context: ctx)
        let order = lastLogProbs.indices.sorted { lastLogProbs[$0] > lastLogProbs[$1] }.prefix(400)
        var out: [(String, Double)] = []
        for id in order {
            let s = tokenizer.decode([id])
            let word: Substring
            if lead.isEmpty, !ctx.isEmpty, !ctx.hasSuffix("\n") {
                // Text ends mid-line without a space: next word should start with a space.
                guard s.hasPrefix(" ") else { continue }
                word = s.dropFirst()
            } else if lead == " " {
                guard s.hasPrefix(" ") else { continue }
                word = s.dropFirst()
            } else {
                word = Substring(s)
            }
            guard word.count >= 1, word.allSatisfy({ $0.isLetter || $0 == "'" }), accept(String(word)) else { continue }
            if !out.contains(where: { $0.0 == String(word) }) { out.append((String(word), Double(lastLogProbs[id]))) }
            if out.count >= count { break }
        }
        return out
    }
}

/// A completion or next-word prediction and why it was offered.
public struct Suggestion {
    public let word: String
    /// LLM log-probability (nil without the LLM).
    public let lm: Double?
    /// Frequency prior incl. learned boosts (natural log).
    public let prior: Double
    /// What it was ranked by.
    public let total: Double
}

public struct RankedWord {
    public let word: String
    public var total: Double
    public let shape: Double
    /// Raw LLM log-probability (nil before the LLM has run).
    public let lm: Double?
    /// Frequency prior incl. learned boosts (natural log).
    public let prior: Double
    /// Down-ranking applied (nats): offensive / abbreviation.
    public var penalty: Double = 0
    public var offensive = false
    public var abbreviation = false
    public var timing = 0.0
    public var doubles = 0.0
    /// Key widths of lift-off overshoot trimmed to match this word.
    public var trimmed = 0.0
    /// What the weights multiply (LLM after the offensive discount, 0 if absent).
    public var features: [Double] = []
}

/// A decoded gesture: shape candidates plus what the gesture's timing says about each.
public struct SwipeInput {
    public let candidates: [SwipeCandidate]
    public let timing: SwipeTiming
    /// entry index -> (timing, doubles) features
    let timingFeatures: [Int: (Double, Double)]
    /// Words (lowercase) the user just rejected in this spot.
    public let avoid: Set<String>
    /// How much the gesture says on its own: 0 for a short swipe (≤ 3 key widths) up to 1
    /// for a long one (≥ 15). Long swipes pin a word down far better than short ones.
    public var lengthTrust = 0.0
    /// How clearly the best shape beat the runner-up: 0 (a tie) up to 1 (≥ 3 shape units).
    public var clearness = 0.0
    /// How little the LLM has to go on: 1 with no text before the cursor, down to 0 from
    /// 4 words on.
    public var fewWords = 0.0
    /// How slow the swipe was: 0 at a typical speed or faster, 1 at half of it or slower
    /// (0 without timestamps).
    public var slowness = 0.0
    /// The previous word (for the personal word-pair counts); "" at a sentence start.
    public var prev = ""
    /// entry index -> personal (word, word-pair) features
    var personal: [Int: (Double, Double)] = [:]
}

/// Everything the keyboard needs, independent of UIKit. Not thread-safe: own it from one queue
/// (weights and boosts may be set from any thread).
public final class SwipeEngine {
    /// The small LLM was trained on filtered text and underrates profanity/slurs even where
    /// people use them: offensive words only count this fraction of their LLM gap to the best.
    public static let offensiveLMDiscount = 0.5
    /// A retroactive fix of the previous word must beat the current pair by this much (score
    /// units; 4 ≈ the pair being ~800x likelier to the LLM): it should make *way* more sense.
    public var retroMargin = 4.0
    /// ...and the replacement must have been a close call for the previous word on its own.
    public var retroCloseness = 3.0
    /// A word the user just deleted in this same spot is probably not what they're re-swiping:
    /// it loses this much (score units) on the retry. Not part of the tuned features.
    public var retryPenalty = 3.0

    private var _lexicon: Lexicon
    /// The bundled words plus the user's own. Replaced as a whole when those change (see
    /// `setUserWords`), so a reference taken on any thread stays valid and unchanging.
    public var lexicon: Lexicon {
        settingsLock.lock(); defer { settingsLock.unlock() }; return _lexicon
    }
    public let decoder: SwipeDecoder
    public private(set) var scorer: LanguageScorer?

    private let settingsLock = NSLock()
    private var _weights = ScoreWeights.defaults
    private var _boosts: [String: Double] = [:]
    private var _touch = TouchModel()
    private var _blocked: Set<String> = []
    /// Words (lowercase) the user never wants offered: not from swipes, completions or predictions.
    public var blocked: Set<String> {
        get { settingsLock.lock(); defer { settingsLock.unlock() }; return _blocked }
        set { settingsLock.lock(); _blocked = newValue; settingsLock.unlock() }
    }
    /// Where this user's finger lands on each key; gestures are matched against those spots.
    public var touch: TouchModel {
        get { settingsLock.lock(); defer { settingsLock.unlock() }; return _touch }
        set { settingsLock.lock(); _touch = newValue; settingsLock.unlock() }
    }
    /// Scoring weights (defaults, or fitted to the user's choices).
    public var weights: ScoreWeights {
        get { settingsLock.lock(); defer { settingsLock.unlock() }; return _weights }
        set { settingsLock.lock(); _weights = newValue; settingsLock.unlock() }
    }
    /// Learned frequency boosts in Zipf units (+1 = 10x as common), keyed by lowercase word.
    public var boosts: [String: Double] {
        get { settingsLock.lock(); defer { settingsLock.unlock() }; return _boosts }
        set { settingsLock.lock(); _boosts = newValue; settingsLock.unlock() }
    }

    private var _links: [String: [String]] = [:]
    /// Words the user said mean the same ("OK" ≡ "ok", "gonna" ≡ "going to"): keyed by a
    /// lowercase member, the whole group. A candidate gets the LLM probability of all its
    /// spellings together, and the best frequency and personal counts among them.
    public var links: [String: [String]] {
        get { settingsLock.lock(); defer { settingsLock.unlock() }; return _links }
        set { settingsLock.lock(); _links = newValue; settingsLock.unlock() }
    }

    /// Groups as stored (lists of equivalent spellings) -> lookup by lowercase member.
    public static func linkIndex(_ groups: [[String]]) -> [String: [String]] {
        var out: [String: [String]] = [:]
        for g in groups where g.count > 1 { for w in g { out[w.lowercased()] = g } }
        return out
    }

    /// The other spellings linked to `word` (not `word` itself).
    static func alternates(_ word: String, _ links: [String: [String]]) -> [String] {
        guard let g = links[word.lowercased()] else { return [] }
        return g.filter { $0 != word }
    }

    /// LLM scores where each word counts with its linked spellings: ln Σ P(spelling).
    func linkedScores(_ scorer: LanguageScorer, words: [String], before: String, after: String,
                      capitalize: Bool) -> [Double] {
        let links = self.links
        let alts = words.map { w -> [String] in
            Self.alternates(w, links).map { Self.cased($0, capitalize) }.filter { $0 != w }
        }
        if alts.allSatisfy(\.isEmpty) { return scorer.score(words: words, before: before, after: after) }
        var all = words
        for a in alts { all += a }
        let sc = scorer.score(words: all, before: before, after: after)
        var k = words.count
        return words.indices.map { i in
            var v = [sc[i]]
            for _ in alts[i] { v.append(sc[k]); k += 1 }
            let m = v.max()!
            return m + log(v.reduce(0) { $0 + exp($1 - m) })
        }
    }

    /// Frequency prior, the best among the word's linked spellings.
    func linkedPrior(_ word: String, _ logPrior: Double, _ b: [String: Double], _ links: [String: [String]]) -> Double {
        var p = Self.boosted(word, logPrior, b)
        for a in Self.alternates(word, links) {
            if let e = lexicon.entry(for: a) { p = max(p, Self.boosted(e.word, e.logPrior, b)) }
        }
        return p
    }

    /// Personal-model features, the best among the word's linked spellings.
    static func linkedPersonal(_ pm: PersonalModel, _ word: String, prev: String, _ links: [String: [String]]) -> (Double, Double) {
        var (u, b) = pm.features(word, prev: prev)
        for a in alternates(word, links) {
            let (u2, b2) = pm.features(a, prev: prev)
            u = max(u, u2); b = max(b, b2)
        }
        return (u, b)
    }

    static func boosted(_ word: String, _ logPrior: Double, _ boosts: [String: Double]) -> Double {
        logPrior + (boosts[word.lowercased()] ?? 0) * 2.302585
    }

    public init(lexiconPath: String) throws {
        let l = try Lexicon(path: lexiconPath)
        _lexicon = l
        decoder = SwipeDecoder(lexicon: l)
    }

    /// Make the user's own words swipeable and completable. Call on the main thread (the
    /// decoder's thread).
    public func setUserWords(_ words: [String]) {
        let l = lexicon.withUserWords(words)
        settingsLock.lock(); _lexicon = l; settingsLock.unlock()
        decoder.lexicon = l
    }

    public func loadModel(modelPath: String, tokenizerPath: String) throws {
        let m = try LlamaModel(path: modelPath)
        let t = try Tokenizer(path: tokenizerPath)
        scorer = LanguageScorer(model: m, tokenizer: t)
    }

    static func featureVector(shape: Double, lm: Double?, prior: Double, offensive: Bool, abbreviation: Bool,
                              timing: Double, doubles: Double, retry: Bool = false, lengthTrust: Double = 0,
                              clearness: Double = 0, mine: Double = 0, minePair: Double = 0,
                              fewWords: Double = 0, slowness: Double = 0) -> [Double] {
        [shape, lm ?? 0, prior, offensive ? 1 : 0, abbreviation ? 1 : 0, timing, doubles, retry ? shape : 0,
         lengthTrust * shape, clearness * shape, mine, minePair, fewWords * (lm ?? 0), slowness * shape]
    }

    /// Typical swipe speed (key widths per second): the median of real logs was about 30.
    static let typicalSpeed = 30.0

    /// See `SwipeInput.fewWords`.
    static func fewWords(_ before: String) -> Double {
        let n = before.split(whereSeparator: { $0.isWhitespace }).count
        return max(0, 1 - Double(n) / 4)
    }

    /// See `SwipeInput.slowness`. `length` in key widths, `duration` in seconds.
    static func slowness(length: Double, duration: Double) -> Double {
        guard duration > 0.02 else { return 0 }
        let speed = length / duration
        return min(1, max(0, (typicalSpeed - speed) / (typicalSpeed / 2)))
    }

    private var _personal = PersonalModel()
    /// The user's own word and word-pair counts (see PersonalModel).
    public var personal: PersonalModel {
        get { settingsLock.lock(); defer { settingsLock.unlock() }; return _personal }
        set { settingsLock.lock(); _personal = newValue; settingsLock.unlock() }
    }

    func ranked(_ c: SwipeCandidate, _ input: SwipeInput, word: String, lm: Double?, lmFeature: Double?,
                _ w: ScoreWeights, _ b: [String: Double]) -> RankedWord {
        let links = self.links
        let prior = links.isEmpty ? Self.boosted(c.word, c.logPrior, b) : linkedPrior(c.word, c.logPrior, b, links)
        let (tm, db) = input.timingFeatures[c.entry] ?? (0, 0)
        let (mu, mp) = input.personal[c.entry] ?? (0, 0)
        let f = Self.featureVector(shape: c.shapeScore, lm: lmFeature, prior: prior, offensive: c.offensive,
                                   abbreviation: c.abbreviation, timing: tm, doubles: db, retry: !input.avoid.isEmpty,
                                   lengthTrust: input.lengthTrust, clearness: input.clearness, mine: mu, minePair: mp,
                                   fewWords: input.fewWords, slowness: input.slowness)
        let retry = input.avoid.contains(c.word.lowercased()) ? retryPenalty : 0
        let penalty = -(w.offensive * f[3] + w.abbreviation * f[4]) + retry
        return RankedWord(word: word, total: w.dot(f) - retry, shape: c.shapeScore, lm: lm, prior: prior, penalty: penalty,
                          offensive: c.offensive, abbreviation: c.abbreviation, timing: tm, doubles: db,
                          trimmed: c.trimmed, features: f)
    }

    /// Shape + frequency (+ timing) only: fast enough to run on every swipe immediately.
    /// `times` are the touch timestamps (seconds) of `path`, if known.
    public func quickDecode(_ path: [Pt], times: [Double]? = nil, geometry drawn: KeyGeometry,
                            capitalize: Bool, avoid: Set<String> = [], before: String = "") -> (best: [RankedWord], input: SwipeInput) {
        let t0 = touch
        let geometry = t0.apply(to: drawn)
        if decoder.params.reach != t0.reach { decoder.params.reach = t0.reach }
        // Two routes into the LLM pool: best shapes (so rare-but-exact words get a chance)
        // and best shape+frequency (so common words with a sloppy swipe get a chance).
        let t = times?.count == path.count ? times : nil
        var cands = decoder.decode(path, times: t, geometry: geometry, limit: 18, priorWeight: 0.15)
        for c in decoder.decode(path, times: t, geometry: geometry, limit: 8, priorWeight: 0.8) where !cands.contains(where: { $0.entry == c.entry }) {
            cands.append(c)
        }
        let blocked = self.blocked
        if !blocked.isEmpty {
            cands.removeAll { blocked.contains($0.word.lowercased()) }
            if cands.isEmpty {
                // Everything near the top was blocked: look deeper.
                cands = decoder.decode(path, times: t, geometry: geometry, limit: 40, priorWeight: 0.3)
                    .filter { !blocked.contains($0.word.lowercased()) }
            }
        }
        var input = makeInput(cands, path, times, geometry, avoid, before: before)
        let shapes = cands.map(\.shapeScore).sorted(by: >)
        input.clearness = shapes.count >= 2 ? min(1, max(0, (shapes[0] - shapes[1]) / 3)) : 1
        let w = weights, b = boosts
        let best = cands.map { ranked($0, input, word: Self.cased($0.word, capitalize), lm: nil, lmFeature: nil, w, b) }
            .sorted { $0.total > $1.total }
        return (best, input)
    }

    private func makeInput(_ cands: [SwipeCandidate], _ path: [Pt], _ times: [Double]?, _ geometry: KeyGeometry,
                           _ avoid: Set<String>, before: String) -> SwipeInput {
        let kw = geometry.keyWidth
        let length = SwipeDecoder.length(path) / kw
        let prev = PersonalModel.previousWord(before)
        let pm = personal
        var pf: [Int: (Double, Double)] = [:]
        let links = self.links
        for c in cands { pf[c.entry] = Self.linkedPersonal(pm, c.word, prev: prev, links) }
        var timing = SwipeTiming.none
        var tf: [Int: (Double, Double)] = [:]
        if let times, times.count == path.count {
            timing = SwipeTiming.analyze(path.map { Pt($0.x / kw, $0.y / kw) }, times)
            let centers = geometry.centers.map { Pt($0.x / kw, $0.y / kw) }
            let lexicon = decoder.lexicon
            for c in cands { tf[c.entry] = timing.features(keys: lexicon.entries[c.entry].keys, centers: centers) }
        }
        var input = SwipeInput(candidates: cands, timing: timing, timingFeatures: tf, avoid: avoid)
        input.lengthTrust = min(1, max(0, (length - 3) / 12))
        input.fewWords = Self.fewWords(before)
        if let times, times.count == path.count, let a = times.first, let z = times.last {
            input.slowness = Self.slowness(length: length, duration: z - a)
        }
        input.prev = prev
        input.personal = pf
        return input
    }

    /// A gesture scored for one given word the decoder didn't offer (main thread, like
    /// quickDecode). Feed it to `rerank` for its full features, so a "deleted it and typed
    /// the real word" correction can still teach the weights.
    public func forcedInput(word: String, path: [Pt], times: [Double]? = nil, geometry drawn: KeyGeometry,
                            avoid: Set<String> = [], before: String = "", clearness: Double = 0) -> SwipeInput? {
        guard let idx = decoder.lexicon.index(of: word) else { return nil }
        let t0 = touch
        let geometry = t0.apply(to: drawn)
        if decoder.params.reach != t0.reach { decoder.params.reach = t0.reach }
        let t = times?.count == path.count ? times : nil
        guard let c = decoder.score(entry: idx, path, times: t, geometry: geometry) else { return nil }
        var input = makeInput([c], path, t, geometry, avoid, before: before)
        input.clearness = clearness   // the swipe's, from when it was decoded
        return input
    }

    /// Add words the decoder didn't propose (e.g. the LLM's own next-word guesses), each
    /// scored on the gesture, keeping only those whose shape is within `maxGap` of the best.
    /// Main thread (uses the decoder), like quickDecode.
    public func addingCandidates(_ input: SwipeInput, words: [String], path: [Pt], times: [Double]? = nil,
                                 geometry drawn: KeyGeometry, maxGap: Double = 6) -> SwipeInput {
        let have = Set(input.candidates.map(\.entry))
        let best = input.candidates.map(\.shapeScore).max() ?? 0
        let t0 = touch
        let geometry = t0.apply(to: drawn)
        if decoder.params.reach != t0.reach { decoder.params.reach = t0.reach }
        let t = times?.count == path.count ? times : nil
        var extra: [SwipeCandidate] = []
        for w in words {
            guard let idx = decoder.lexicon.index(of: w), !have.contains(idx), !extra.contains(where: { $0.entry == idx }),
                  !blocked.contains(w.lowercased()),
                  let c = decoder.score(entry: idx, path, times: t, geometry: geometry), c.shapeScore > best - maxGap else { continue }
            extra.append(c)
        }
        guard !extra.isEmpty else { return input }
        let more = makeInput(extra, path, t, geometry, input.avoid, before: "")
        var out = SwipeInput(candidates: input.candidates + extra, timing: input.timing,
                             timingFeatures: input.timingFeatures.merging(more.timingFeatures) { a, _ in a }, avoid: input.avoid)
        out.lengthTrust = input.lengthTrust
        out.clearness = input.clearness   // still about the decoder's own candidates
        out.fewWords = input.fewWords
        out.slowness = input.slowness
        out.prev = input.prev
        let pm = personal
        out.personal = input.personal
        let links = self.links
        for c in extra { out.personal[c.entry] = Self.linkedPersonal(pm, c.word, prev: input.prev, links) }
        return out
    }

    /// Re-rank shape candidates with the LLM given the text around the cursor.
    public func rerank(_ input: SwipeInput, before: String, after: String = "", capitalize: Bool, keep: Int = 18) -> [RankedWord] {
        let w = weights, b = boosts
        let quick = input.candidates.map { ranked($0, input, word: Self.cased($0.word, capitalize), lm: nil, lmFeature: nil, w, b) }
        guard let scorer, !quick.isEmpty else { return quick.sorted { $0.total > $1.total } }
        // Only words whose shape is plausible and that could still win with a good LLM
        // score are worth LLM time.
        let bestShape = input.candidates.map(\.shapeScore).max() ?? 0
        let bestQuick = quick.map(\.total).max() ?? 0
        var order = input.candidates.indices.filter {
            input.candidates[$0].shapeScore > bestShape - 12 && quick[$0].total > bestQuick - 12
        }.sorted { quick[$0].total > quick[$1].total }
        order = Array(order.prefix(keep))
        if let bs = input.candidates.indices.max(by: { input.candidates[$0].shapeScore < input.candidates[$1].shapeScore }),
           !order.contains(bs) { order.append(bs) }
        let pool = order.map { input.candidates[$0] }
        let words = pool.map { Self.cased($0.word, capitalize) }
        let lms = linkedScores(scorer, words: words, before: before, after: after, capitalize: capitalize)
        let bestLM = lms.max() ?? 0
        return zip(pool, zip(words, lms)).map { c, wl in
            let lmF = c.offensive ? bestLM - Self.offensiveLMDiscount * (bestLM - wl.1) : wl.1
            return ranked(c, input, word: wl.0, lm: wl.1, lmFeature: lmF, w, b)
        }.sorted { $0.total > $1.total }
    }

    /// Retroactive fix: with the next word now known, is a different previous word much more
    /// likely? `prev` and `cur` are ranked lists (with features) whose current choices are
    /// `prevWord` / `curWord`; `prevBefore` is the text before the previous word.
    /// Returns the better pair and its gain in score units, or nil to keep things as they are.
    public func retroFix(prev: [RankedWord], prevWord: String, prevBefore: String,
                         cur: [RankedWord], curWord: String) -> (prev: String, cur: String, gain: Double)? {
        guard let scorer,
              let a0 = prev.first(where: { $0.word == prevWord }), let b0 = cur.first(where: { $0.word == curWord }),
              !a0.offensive, !b0.offensive else { return nil }
        let w = weights
        // Plausible alternatives only: near the top of each ranking, never offensive.
        let alts = [a0] + prev.filter { $0.word != prevWord && !$0.offensive && $0.total > a0.total - retroCloseness }.prefix(3)
        guard alts.count > 1 else { return nil }
        let nexts = [b0] + cur.filter { $0.word != curWord && !$0.offensive && $0.total > b0.total - 6 }.prefix(2)
        let pair = scorer.scorePairs(firsts: alts.map(\.word), seconds: nexts.map(\.word), before: prevBefore)
        func noLM(_ r: RankedWord) -> Double {
            var f = r.features
            f[1] = 0
            return w.dot(f)
        }
        var best = (i: 0, j: 0, score: -Double.infinity)
        var base = 0.0
        for (i, a) in alts.enumerated() {
            for (j, bw) in nexts.enumerated() {
                let sc = noLM(a) + noLM(bw) + w.lm * pair[i][j]
                if i == 0 && j == 0 { base = sc }
                if sc > best.score { best = (i, j, sc) }
            }
        }
        let gain = best.score - base
        guard best.i != 0, gain >= retroMargin else { return nil }
        return (alts[best.i].word, nexts[best.j].word, gain)
    }

    /// Suggestions while tapping: completions of `partial`, ranked by LLM + frequency.
    public func complete(partial: String, before: String, capitalize: Bool, count: Int = 3) -> [String] {
        completeScored(partial: partial, before: before, capitalize: capitalize, count: count).map(\.word)
    }

    /// Completions with their scores (for the debug panel), best first.
    public func completeScored(partial: String, before: String, capitalize: Bool, count: Int = 3) -> [Suggestion] {
        let lexicon = self.lexicon
        // Offensive words only once the user has clearly started typing one.
        let blocked = self.blocked
        let idx = lexicon.completions(of: partial, limit: 16 + min(16, blocked.count))
            .filter { partial.count >= 3 || !lexicon.isOffensive($0) }
            .filter { !blocked.contains(lexicon.word($0).lowercased()) }
            .prefix(12).map { $0 }
        guard !idx.isEmpty else { return [] }
        let words = idx.map { Self.matchCase(lexicon.word($0), to: partial, capitalize: capitalize) }
        let w = weights, b = boosts
        let links = self.links
        let priors = idx.map { linkedPrior(lexicon.word($0), lexicon.logPrior($0), b, links) }
        guard let scorer else {
            return zip(words, priors).prefix(count).map { Suggestion(word: $0.0, lm: nil, prior: $0.1, total: w.prior * $0.1) }
        }
        let lms = linkedScores(scorer, words: words, before: before, after: "", capitalize: capitalize)
        // LLM counted at full strength here (no swipe shape to balance it), scaled with the
        // learned LLM weight relative to its default.
        let lmScale = w.lm / ScoreWeights.defaults.lm
        let ranked = idx.indices.map { k -> Suggestion in
            let e = lexicon.entries[idx[k]]
            let t = lmScale * lms[k] + w.prior * priors[k] + (e.offensive ? w.offensive : 0) + (e.abbreviation ? w.abbreviation : 0)
            return Suggestion(word: words[k], lm: lms[k], prior: priors[k], total: t)
        }
        return Array(ranked.sorted { $0.total > $1.total }.prefix(count))
    }

    /// Predictions for the next word (after a space).
    public func predictNext(before: String, capitalize: Bool, count: Int = 3) -> [String] {
        predictNextScored(before: before, capitalize: capitalize, count: count).map(\.word)
    }

    /// Next-word predictions with the LLM's log-probability, best first.
    public func predictNextScored(before: String, capitalize: Bool, count: Int = 3) -> [Suggestion] {
        guard let scorer else { return [] }
        let lexicon = self.lexicon, b = boosts
        // Unprompted predictions never offer offensive words or abbreviations.
        let blocked = self.blocked
        return scorer.nextWordsScored(before: before, count: count, accept: { w in
            guard !blocked.contains(w.lowercased()), let e = lexicon.entry(for: w) else { return false }
            return !e.offensive && !e.abbreviation
        }).map { w, lp in
            let e = lexicon.entry(for: w)
            let prior = e.map { Self.boosted($0.word, $0.logPrior, b) } ?? 0
            return Suggestion(word: Self.cased(w, capitalize), lm: lp, prior: prior, total: lp)
        }
    }

    /// Warm the KV cache for the current text so the next swipe only scores candidates.
    public func warm(before: String) {
        scorer?.prepare(context: LanguageScorer.split(before).context)
    }

    static func cased(_ w: String, _ cap: Bool) -> String {
        guard cap, let f = w.first else { return w }
        return f.uppercased() + w.dropFirst()
    }

    static func matchCase(_ w: String, to typed: String, capitalize: Bool) -> String {
        if typed.count > 1, typed == typed.uppercased() { return w.uppercased() }
        // Proper nouns / acronyms from the dictionary keep their own casing.
        if w != w.lowercased() { return w }
        let cap = capitalize || (typed.first?.isUppercase ?? false)
        // Keep the user's typed prefix casing.
        let rest = w.dropFirst(typed.count)
        return cased(typed + rest, cap)
    }
}

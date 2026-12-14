import Foundation

public struct Pt: Equatable {
    public var x: Double
    public var y: Double
    public init(_ x: Double, _ y: Double) { self.x = x; self.y = y }
    @inline(__always) public func dist(_ o: Pt) -> Double { ((x - o.x) * (x - o.x) + (y - o.y) * (y - o.y)).squareRoot() }
}

/// Positions of the 26 letter keys (index 0 = "a") in any coordinate space, plus
/// the width of one key in that space (all distances are normalized by it).
public struct KeyGeometry: Equatable {
    public var centers: [Pt]
    public var keyWidth: Double
    public init(centers: [Pt], keyWidth: Double) { self.centers = centers; self.keyWidth = keyWidth }

    /// Standard QWERTY in key-width units, rows `rowHeight` apart (used by tests).
    public static func qwerty(rowHeight: Double = 1.35) -> KeyGeometry {
        var c = [Pt](repeating: Pt(0, 0), count: 26)
        let rows = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
        let offsets = [0.5, 1.0, 2.0]
        for (r, row) in rows.enumerated() {
            for (i, ch) in row.utf8.enumerated() {
                c[Int(ch) - 97] = Pt(offsets[r] + Double(i), (Double(r) + 0.5) * rowHeight)
            }
        }
        return KeyGeometry(centers: c, keyWidth: 1)
    }
}

public struct SwipeCandidate {
    public let entry: Int
    public let word: String
    /// Log-likelihood of the gesture given this word (higher is better).
    public let shapeScore: Double
    /// Natural-log unigram prior.
    public let logPrior: Double
    public let offensive: Bool
    public let abbreviation: Bool
    /// Key widths cut off the end of the gesture to match this word (lift-off overshoot).
    public var trimmed = 0.0
}

/// Shape-matching decoder in the spirit of SHARK2: every word has an ideal path
/// through its key centers; the gesture is compared against those paths.
public final class SwipeDecoder {
    public struct Params {
        public var samples = 48
        /// Gaussian width (key units) for mean DTW distance.
        public var sigmaPath = 0.33
        /// Gaussian width (key units) for the worst-covered letter, after slack.
        public var sigmaLetter = 0.45
        public var letterSlack = 0.55
        /// Touch-down is precise, lift-off less so (hooks): explicit endpoint terms.
        public var sigmaStart = 0.45
        public var sigmaEnd = 0.65
        /// Radius (key units) around the first/last touch to consider start/end letters.
        public var endRadius = 1.25
        /// Student-t style tail: shape penalties grow only logarithmically for large
        /// deviations, so frequency + LLM can overrule borderline shape differences.
        /// (Infinity = plain Gaussian.)
        public var tail = 4.0
        /// Lift-off overshoot: fingers often keep moving past the last letter as they lift
        /// (or flick off it). The end of the gesture may be trimmed back along the path by up
        /// to this much (key units), at a cost per key trimmed that depends on how the finger
        /// left: still accelerating = cheap, slowing to a stop = expensive.
        public var maxTrim = 2.0
        public var trimCostFast = 0.7
        public var trimCostNormal = 1.5
        /// Cutting back to a stop/slowdown near the end ("landed, then flicked off").
        public var trimCostToStop = 0.5
        public var trimCostNoTimes = 1.3
        /// Early lift-off: on long words the finger often lifts before reaching the last key
        /// (in this user's logs, words of 8+ letters ended ~0.35 key short, some 1.5 short).
        /// The gesture may be extended along its final direction by up to this much (key
        /// units, and at most `extendFraction` of the gesture's length), at a cost per key.
        public var maxExtend = 1.6
        public var extendFraction = 0.06
        public var extendCost = 1.3
        /// Extending a gesture that slowed to a stop at its end (it probably ended on purpose).
        public var extendCostStopped = 2.5
        /// Corner reach [row-end keys, other keys]: word templates turn this far (key widths,
        /// for a full reversal) short of a key where the word's path turns. Learned per user
        /// (TouchModel); 0 = templates go through key centers.
        public var reach = TouchModel.reachDefault
        public init() {}
    }

    /// Main thread only. Replaced (never mutated) when the user's own words change.
    public var lexicon: Lexicon {
        didSet { templates.removeAll(keepingCapacity: true); lengths.removeAll(keepingCapacity: true) }
    }
    public var params = Params()
    private var geometry: KeyGeometry?
    private var templateReach: [Double] = []
    private var templates: [Int: [Pt]] = [:]
    /// Resampled templates kept (~0.8 KB each). Rebuilding one costs about as much as scoring
    /// it, so the cache barely helps (3.43 vs 3.47 ms a swipe with 8000 vs none) and stays small.
    static let templateCap = 1000

    public init(lexicon: Lexicon) { self.lexicon = lexicon }

    /// One way to read where the gesture ended: the whole path, or the path with its last
    /// `trimmed` key-widths cut off (lift-off overshoot), at a score cost.
    public struct Cut {
        public let user: [Pt]
        public let length: Double
        public let end: Pt
        public let trimmed: Double
        public let cost: Double
    }

    /// Candidate end cuts for a gesture (key units). `times` (seconds) tell a flick from a stop.
    public func cuts(_ pts: [Pt], times: [Double]?) -> [Cut] {
        let n = params.samples
        var arc = [0.0]
        for i in 1..<pts.count { arc.append(arc[i - 1] + pts[i].dist(pts[i - 1])) }
        let total = arc.last!
        var out = [Cut(user: Self.resample(pts, n), length: total, end: pts.last!, trimmed: 0, cost: 0)]
        let maxTrim = min(params.maxTrim, 0.35 * total)
        let maxExtend = min(params.maxExtend, params.extendFraction * total)
        guard maxTrim >= 0.3 || maxExtend >= 0.3 else { return out }

        // How did the finger leave? Compare the speed over the last ~40 ms with its typical
        // speed; find any stop/slowdown inside the trimmable tail.
        var perKey = params.trimCostNoTimes
        var stopArc: [Double] = []
        var stopped = false
        if let times, times.count == pts.count, let tEnd = times.last, tEnd - times[0] > 0.1 {
            var sp: [Double] = []
            for i in 1..<pts.count {
                let dt = times[i] - times[i - 1]
                if dt > 0.002 { sp.append(pts[i].dist(pts[i - 1]) / dt) }
            }
            let sorted = sp.sorted()
            let typ = sorted.isEmpty ? 0 : sorted[min(sorted.count - 1, sorted.count * 3 / 4)]
            var j = times.count - 1
            while j > 0, tEnd - times[j] < 0.04 { j -= 1 }
            let endSpeed = tEnd - times[j] > 0.005 ? (arc.last! - arc[j]) / (tEnd - times[j]) : 0
            if typ > 1.5 {
                stopped = endSpeed < 0.35 * typ
                perKey = endSpeed >= 0.9 * typ ? params.trimCostFast : params.trimCostNormal
                // Slow spots in the tail (excluding the last 15 ms, where every lift-off slows).
                let slow = 0.35 * typ
                for i in 1..<(pts.count - 1) where total - arc[i] <= maxTrim && total - arc[i] >= 0.3 && tEnd - times[i] > 0.015 {
                    let lo = max(0, i - 1), hi = min(pts.count - 1, i + 1)
                    let dt = times[hi] - times[lo]
                    if dt > 0.002, (arc[hi] - arc[lo]) / dt < slow { stopArc.append(arc[i]) }
                }
            }
        }

        func cut(at c: Double, cost: Double) {
            var p: [Pt] = []
            for i in 0..<pts.count {
                if arc[i] < c { p.append(pts[i]); continue }
                let a = p.last ?? pts[0], seg = arc[i] - arc[i - 1]
                let t = seg > 1e-9 ? (c - arc[i - 1]) / seg : 0
                p.append(Pt(a.x + t * (pts[i].x - a.x), a.y + t * (pts[i].y - a.y)))
                break
            }
            guard p.count >= 2 else { return }
            out.append(Cut(user: Self.resample(p, n), length: c, end: p.last!, trimmed: total - c, cost: cost))
        }
        // Early lift-off: carry the gesture on along its final direction (over its last ~0.6 key).
        if maxExtend >= 0.3, let last = pts.last {
            var j = pts.count - 1
            while j > 0, total - arc[j] < 0.6 { j -= 1 }
            let d = last.dist(pts[j])
            if d > 0.2 {
                let u = Pt((last.x - pts[j].x) / d, (last.y - pts[j].y) / d)
                let per = stopped ? params.extendCostStopped : params.extendCost
                var e = 0.4
                while e <= maxExtend + 1e-9 {
                    let p = pts + [Pt(last.x + u.x * e, last.y + u.y * e)]
                    out.append(Cut(user: Self.resample(p, n), length: total + e, end: p.last!, trimmed: -e, cost: per * e))
                    e += 0.4
                }
            }
        }
        guard maxTrim >= 0.3 else { return out }
        var c = total - 0.3
        while c > total - maxTrim + 0.05 {
            cut(at: c, cost: perKey * (total - c))
            c -= 0.3
        }
        cut(at: total - maxTrim, cost: perKey * maxTrim)   // always try the deepest trim too
        // Merge runs of slow points into one cut each.
        var lastStop = -1.0
        for a in stopArc where abs(a - lastStop) > 0.25 {
            cut(at: a, cost: params.trimCostToStop * (total - a))
            lastStop = a
        }
        return out
    }

    public func decode(_ raw: [Pt], times: [Double]? = nil, geometry g: KeyGeometry, limit: Int = 16,
                       priorWeight: Double = 0.3) -> [SwipeCandidate] {
        prepare(g)
        let lexicon = self.lexicon
        guard raw.count >= 2 else { return [] }
        let kw = g.keyWidth
        let pts = raw.map { Pt($0.x / kw, $0.y / kw) }
        let centers = g.centers.map { Pt($0.x / kw, $0.y / kw) }
        let n = params.samples
        let cuts = self.cuts(pts, times: times)

        func near(_ p: Pt, _ radius: Double) -> [Int] {
            let d = centers.enumerated().map { ($0.offset, $0.element.dist(p)) }.sorted { $0.1 < $1.1 }
            return d.filter { $0.1 <= radius }.map(\.0).ifEmpty([d[0].0])
        }
        let starts = near(pts.first!, params.endRadius)
        var ends: [Int] = []
        // A trimmed end is a guess along a fast-moving path: look a little wider around it
        // (the end-distance term still decides how much that costs).
        for c in cuts {
            for e in near(c.end, params.endRadius + (c.trimmed != 0 ? 0.2 : 0)) where !ends.contains(e) { ends.append(e) }
        }

        // Pass 1: cheap upper bound per word (start + end terms; the path terms are <= 0).
        struct Pending { let idx: Int; let cut: Int; let bound: Double }
        var pending: [Pending] = []
        let p0 = pts[0]
        for s in starts {
            let startTerm = penalty(p0.dist(centers[s]), params.sigmaStart)
            for e in ends {
                // The cut that best explains ending on this key (end distance vs trimming cost).
                let ec = centers[e]
                var bc = 0, bv = -Double.infinity
                for (i, c) in cuts.enumerated() {
                    let v = penalty(c.end.dist(ec), params.sigmaEnd) - c.cost
                    if v > bv { bv = v; bc = i }
                }
                let userLen = cuts[bc].length
                lexicon.forEach(inBucket: s * 26 + e) { idx in
                    let tLen = templateLength(idx, centers)
                    if abs(tLen - userLen) > max(2.0, 0.6 * userLen) { return }
                    pending.append(Pending(idx: idx, cut: bc, bound: startTerm + bv + priorWeight * lexicon.logPrior(idx)))
                }
            }
        }
        pending.sort { $0.bound > $1.bound }

        // Pass 2: full scores, best bounds first, until no remaining word can make the top `limit`.
        var out: [SwipeCandidate] = []
        var top: [Double] = []   // best totals so far, descending, at most `limit`
        for c in pending {
            if top.count >= limit, c.bound <= top[limit - 1] { break }
            let entry = lexicon.entries[c.idx]
            let cut = cuts[c.cut]
            let keyPts = aimPoints(c.idx, centers)
            let tpl: [Pt]
            if let t = templates[c.idx] { tpl = t } else {
                tpl = keyPts.count == 1 ? [Pt](repeating: keyPts[0], count: n) : Self.resample(keyPts, n)
                if templates.count > SwipeDecoder.templateCap { templates.removeAll(keepingCapacity: true) }
                templates[c.idx] = tpl
            }
            let score = shapeScore(user: cut.user, template: tpl, letters: keyPts) - cut.cost
            out.append(SwipeCandidate(entry: c.idx, word: entry.word, shapeScore: score, logPrior: entry.logPrior,
                                      offensive: entry.offensive, abbreviation: entry.abbreviation, trimmed: cut.trimmed))
            let total = score + priorWeight * entry.logPrior
            let at = top.firstIndex { $0 < total } ?? top.count
            if at < limit {
                top.insert(total, at: at)
                if top.count > limit { top.removeLast() }
            }
        }
        out.sort { $0.shapeScore + priorWeight * $0.logPrior > $1.shapeScore + priorWeight * $1.logPrior }
        return Array(out.prefix(limit))
    }

    /// Drop cached word templates (memory pressure); they're rebuilt as needed.
    public func purgeCaches() {
        templates = [:]
        lengths = [:]
    }

    private func prepare(_ g: KeyGeometry) {
        if g != geometry || templateReach != params.reach {
            geometry = g
            templateReach = params.reach
            templates.removeAll(keepingCapacity: true)
            lengths.removeAll(keepingCapacity: true)
        }
    }

    /// Score one given word against a gesture, whatever its first/last letters: for learning
    /// from words the decoder didn't propose (the user deleted the swipe and typed the word).
    public func score(entry idx: Int, _ raw: [Pt], times: [Double]? = nil, geometry g: KeyGeometry) -> SwipeCandidate? {
        prepare(g)
        guard raw.count >= 2, idx >= 0, idx < lexicon.entries.count else { return nil }
        let kw = g.keyWidth
        let pts = raw.map { Pt($0.x / kw, $0.y / kw) }
        let centers = g.centers.map { Pt($0.x / kw, $0.y / kw) }
        let cuts = self.cuts(pts, times: times)
        let entry = lexicon.entries[idx]
        let keyPts = aimPoints(idx, centers)
        let ec = keyPts.last!
        let cut = cuts.max { penalty($0.end.dist(ec), params.sigmaEnd) - $0.cost < penalty($1.end.dist(ec), params.sigmaEnd) - $1.cost }!
        let tpl = keyPts.count == 1 ? [Pt](repeating: keyPts[0], count: params.samples) : Self.resample(keyPts, params.samples)
        let sc = shapeScore(user: cut.user, template: tpl, letters: keyPts) - cut.cost
        return SwipeCandidate(entry: idx, word: entry.word, shapeScore: sc, logPrior: entry.logPrior,
                              offensive: entry.offensive, abbreviation: entry.abbreviation, trimmed: cut.trimmed)
    }

    /// Diagnostics: the parts of a word's best-cut shape score (key units).
    public func explain(entry idx: Int, _ raw: [Pt], times: [Double]? = nil, geometry g: KeyGeometry) -> [String: Double] {
        prepare(g)
        let kw = g.keyWidth
        let pts = raw.map { Pt($0.x / kw, $0.y / kw) }
        let centers = g.centers.map { Pt($0.x / kw, $0.y / kw) }
        let cuts = self.cuts(pts, times: times)
        let keyPts = aimPoints(idx, centers)
        let ec = keyPts.last!
        let cut = cuts.max { penalty($0.end.dist(ec), params.sigmaEnd) - $0.cost < penalty($1.end.dist(ec), params.sigmaEnd) - $1.cost }!
        let tpl = keyPts.count == 1 ? [Pt](repeating: keyPts[0], count: params.samples) : Self.resample(keyPts, params.samples)
        let user = cut.user
        let dtw = Self.dtw(user, tpl, band: max(4, user.count / 4))
        let worst = Self.worstLetter(user, keyPts)
        let ds = user[0].dist(keyPts[0]), de = user[user.count - 1].dist(keyPts[keyPts.count - 1])
        return ["dtw": dtw, "worst": worst, "ds": ds, "de": de, "cut": cut.trimmed, "cutCost": cut.cost,
                "pDtw": penalty(dtw, params.sigmaPath), "pWorst": penalty(max(0, worst - params.letterSlack), params.sigmaLetter),
                "pS": penalty(ds, params.sigmaStart), "pE": penalty(de, params.sigmaEnd),
                "userLen": cut.length, "tplLen": templateLength(idx, centers)]
    }

    private var lengths: [Int: Double] = [:]
    /// The points a word's gesture should pass: key centers, corners pulled in by the reach.
    private func aimPoints(_ idx: Int, _ centers: [Pt]) -> [Pt] {
        TouchModel.aimPoints(lexicon.path(idx).map(Int.init), centers: centers, reach: params.reach)
    }
    private func templateLength(_ idx: Int, _ centers: [Pt]) -> Double {
        if let l = lengths[idx] { return l }
        let l = Self.length(aimPoints(idx, centers))
        if lengths.count > 20000 { lengths.removeAll(keepingCapacity: true) }
        lengths[idx] = l
        return l
    }

    func shapeScore(user: [Pt], template: [Pt], letters: [Pt]) -> Double {
        let dtw = Self.dtw(user, template, band: max(4, user.count / 4))
        let miss = max(0, Self.worstLetter(user, letters) - params.letterSlack)
        let ds = user[0].dist(letters[0])
        let de = user[user.count - 1].dist(letters[letters.count - 1])
        return penalty(dtw, params.sigmaPath) + penalty(miss, params.sigmaLetter)
            + penalty(ds, params.sigmaStart) + penalty(de, params.sigmaEnd)
    }

    private func penalty(_ x: Double, _ sigma: Double) -> Double {
        let g = (x * x) / (2 * sigma * sigma)
        return params.tail.isFinite ? -params.tail * log(1 + g / params.tail) : -g
    }

    /// Every letter of the word should have been passed near, in order. Assign letters to
    /// gesture points monotonically so that the worst letter distance is minimal (minimax DP).
    static func worstLetter(_ user: [Pt], _ letters: [Pt]) -> Double {
        let n = user.count
        var prev = [Double](repeating: 0, count: n)  // best over letters so far, using points <= j
        var cur = [Double](repeating: 0, count: n)
        for (li, c) in letters.enumerated() {
            var runMin = Double.infinity
            for j in 0..<n {
                // First letter must be the start of the gesture, last letter its end.
                if li == 0 && j > 0 { cur[j] = cur[j - 1]; continue }
                let d = c.dist(user[j])
                let before = li == 0 ? 0 : prev[j]
                let v = max(d, before)
                runMin = min(runMin, v)
                cur[j] = runMin
            }
            if li == 0 { for j in 0..<n { cur[j] = c.dist(user[0]) } }
            swap(&prev, &cur)
        }
        let lastD = letters.last.map { $0.dist(user[n - 1]) } ?? 0
        return max(prev[n - 1], lastD)
    }

    /// Mean point distance along the best monotonic alignment.
    static func dtw(_ a: [Pt], _ b: [Pt], band: Int) -> Double {
        let n = a.count, m = b.count
        let inf = Double.infinity
        var prev = [Double](repeating: inf, count: m + 1)
        var cur = [Double](repeating: inf, count: m + 1)
        var prevLen = [Int](repeating: 0, count: m + 1)
        var curLen = [Int](repeating: 0, count: m + 1)
        prev[0] = 0
        for i in 1...n {
            for j in 0...m { cur[j] = inf }
            let center = Int(Double(i) * Double(m) / Double(n))
            let lo = max(1, center - band), hi = min(m, center + band)
            if lo <= hi {
                for j in lo...hi {
                    let d = a[i - 1].dist(b[j - 1])
                    var best = prev[j - 1], len = prevLen[j - 1]
                    if prev[j] < best { best = prev[j]; len = prevLen[j] }
                    if cur[j - 1] < best { best = cur[j - 1]; len = curLen[j - 1] }
                    cur[j] = best + d
                    curLen[j] = len + 1
                }
            }
            swap(&prev, &cur)
            swap(&prevLen, &curLen)
        }
        return prev[m] / Double(max(1, prevLen[m]))
    }

    static func length(_ p: [Pt]) -> Double {
        var l = 0.0
        for i in 1..<max(1, p.count) { l += p[i].dist(p[i - 1]) }
        return l
    }

    /// Resample a polyline to `n` points evenly spaced by arc length.
    static func resample(_ p: [Pt], _ n: Int) -> [Pt] {
        let total = length(p)
        guard total > 1e-9, p.count > 1 else { return [Pt](repeating: p[0], count: n) }
        let step = total / Double(n - 1)
        var out = [p[0]]
        var acc = 0.0
        var i = 1
        var prev = p[0]
        while i < p.count, out.count < n - 1 {
            let d = prev.dist(p[i])
            if acc + d >= step, d > 0 {
                let t = (step - acc) / d
                let q = Pt(prev.x + t * (p[i].x - prev.x), prev.y + t * (p[i].y - prev.y))
                out.append(q)
                prev = q
                acc = 0
            } else {
                acc += d
                prev = p[i]
                i += 1
            }
        }
        while out.count < n { out.append(p.last!) }
        return out
    }
}

extension Array {
    func ifEmpty(_ other: [Element]) -> [Element] { isEmpty ? other : self }
}

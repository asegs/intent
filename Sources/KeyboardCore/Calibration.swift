import Foundation

/// The scoring weights: every candidate's total is `dot(weights, features)`.
public struct ScoreWeights: Equatable, Codable {
    public static let names = ["swipe", "llm", "freq", "offensive", "abbrev", "timing", "double", "retry",
                               "long", "clear", "mine", "mine2", "llm·few", "slow"]
    public static let count = names.count

    /// Hand-tuned defaults (synthetic swipes + early real use). Feature order:
    /// shape, LLM, frequency, offensive flag, abbreviation flag, timing, double-letter stall,
    /// retry shape (the shape score again, only on a re-swipe right after deleting a word:
    /// retries are slower and more careful, so their shape deserves extra trust).
    /// long / clear: extra shape trust on long swipes / clear shape wins (start at 0: the
    /// real logs didn't support either yet, tuning can still find them). mine / mine2: the
    /// personal word and word-pair counts (log scale), started below what the logs fitted.
    /// llm·few: the LLM score again, scaled by how little text there is before the cursor
    /// (1 with none, 0 from 4 words on), so the LLM can count for less when it knows little.
    /// slow: the shape score again, scaled by how slow the swipe was (0 at a typical speed,
    /// 1 at half of it): a slow swipe is a careful one.
    public static let defaults = ScoreWeights(v: [1.0, 0.6, 0.5, -0.5, -1.5, 0.6, 1.5, 0.3, 0, 0, 0.3, 0.2, 0, 0])

    public var v: [Double]
    public init(v: [Double]) { precondition(v.count == Self.count); self.v = v }

    public var shape: Double { v[0] }
    public var lm: Double { v[1] }
    public var prior: Double { v[2] }
    public var offensive: Double { v[3] }
    public var abbreviation: Double { v[4] }
    public var timing: Double { v[5] }
    public var doubles: Double { v[6] }
    public var retry: Double { v[7] }

    public func dot(_ f: [Double]) -> Double {
        var s = 0.0
        for i in 0..<Self.count { s += v[i] * f[i] }
        return s
    }
}

/// One real decision: the candidates the keyboard considered (feature vectors) and which
/// one the user ended up with.
public struct TrainingExample: Codable {
    public var c: [[Double]]
    /// Index of the word the user kept / picked.
    public var y: Int
    /// How much to trust the label: an explicit pick says more than silently keeping a word.
    public var w: Double
    /// "kept", "pick", "retype", "retro", "undo"
    public var k: String
    public var t: Int

    public init(candidates: [[Double]], chosen: Int, weight: Double, kind: String) {
        c = candidates.map { $0.map { ($0 * 1000).rounded() / 1000 } }
        y = chosen
        w = weight
        k = kind
        t = Int(Date().timeIntervalSince1970)
    }
}

/// Fits the weights to the user's own choices: a conditional-logit (softmax over each
/// swipe's candidates) maximum-likelihood fit, pulled toward the defaults by a Gaussian
/// prior so a handful of examples can only nudge things and hundreds can move them a lot.
public enum Calibrator {
    /// Prior width per weight: how far it can drift with strong evidence.
    /// (One entry per feature, in `ScoreWeights.names` order: a missing one would crash the fit.)
    static let priorSigma: [Double] = [0.35, 0.3, 0.3, 0.5, 0.8, 0.5, 0.8, 0.4, 0.5, 0.5, 0.5, 0.5, 0.4, 0.5]
    /// Weights that must stay positive (the signals themselves), and their floor. llm·few
    /// can take back at most 0.5 of the LLM's weight when there's no text before the cursor.
    static let floor: [Double?] = [0.1, 0.05, 0.05, nil, nil, 0, 0, -0.5, -0.5, -0.5, 0, 0, -0.5, -0.5]

    public struct Fit {
        public let weights: ScoreWeights
        public let examples: Int
        /// Effective weight of the examples (picks count more than silent keeps).
        public let evidence: Double
        /// How often the fitted / default weights rank the user's choice first (weighted).
        public let accuracy: Double
        public let defaultAccuracy: Double
    }

    public static func fit(_ data: [TrainingExample], from start: ScoreWeights = .defaults) -> Fit {
        let d = ScoreWeights.count
        precondition(priorSigma.count == d && floor.count == d, "Calibrator: one prior and floor per feature")
        let mu = ScoreWeights.defaults.v
        var w = start.v
        // Examples stored before a feature existed get 0 for it (it was off for them).
        let usable = data.map { ex -> TrainingExample in
            var e = ex
            e.c = ex.c.map { $0.count < d ? $0 + [Double](repeating: 0, count: d - $0.count) : $0 }
            return e
        }.filter { $0.c.count >= 2 && $0.y >= 0 && $0.y < $0.c.count && $0.c.allSatisfy { $0.count == d } }
        // A "chosen" word whose shape is hopeless (10+ worse than the best) wasn't what the
        // gesture was: a scribble, or the user rewrote the sentence. Such outliers would drag
        // the shape weight down hard, so they're left out.
        .filter { (ex: TrainingExample) -> Bool in
            let best: Double = ex.c.map { $0[0] }.max() ?? 0
            return ex.c[ex.y][0] > best - 10
        }

        func objective(_ w: [Double]) -> Double {
            var ll = 0.0
            for ex in usable {
                let s = ex.c.map { f in (0..<d).reduce(0.0) { $0 + w[$1] * f[$1] } }
                let m = s.max()!
                let lse = m + log(s.reduce(0.0) { $0 + exp($1 - m) })
                ll += ex.w * (s[ex.y] - lse)
            }
            for i in 0..<d { ll -= 0.5 * pow((w[i] - mu[i]) / priorSigma[i], 2) }
            return ll
        }

        var current = objective(w)
        for _ in 0..<30 {
            // Gradient and Hessian of the penalized log-likelihood.
            var g = [Double](repeating: 0, count: d)
            var H = [[Double]](repeating: [Double](repeating: 0, count: d), count: d)
            for ex in usable {
                let s = ex.c.map { f in (0..<d).reduce(0.0) { $0 + w[$1] * f[$1] } }
                let m = s.max()!
                let e = s.map { exp($0 - m) }
                let z = e.reduce(0, +)
                let p = e.map { $0 / z }
                var mean = [Double](repeating: 0, count: d)
                for (j, f) in ex.c.enumerated() { for i in 0..<d { mean[i] += p[j] * f[i] } }
                for i in 0..<d { g[i] += ex.w * (ex.c[ex.y][i] - mean[i]) }
                for (j, f) in ex.c.enumerated() {
                    for a in 0..<d {
                        let da = f[a] - mean[a]
                        for b in a..<d { H[a][b] -= ex.w * p[j] * da * (f[b] - mean[b]) }
                    }
                }
            }
            for a in 0..<d { for b in 0..<a { H[a][b] = H[b][a] } }
            for i in 0..<d {
                g[i] -= (w[i] - mu[i]) / (priorSigma[i] * priorSigma[i])
                H[i][i] -= 1 / (priorSigma[i] * priorSigma[i])
            }
            // Newton step: solve (-H) step = g, then backtrack until the objective improves.
            guard let step = solve(H.map { $0.map { -$0 } }, g) else { break }
            var t = 1.0
            var improved = false
            while t > 1e-4 {
                var cand = w
                for i in 0..<d {
                    cand[i] += t * step[i]
                    if let f = floor[i] { cand[i] = max(f, cand[i]) }
                }
                let o = objective(cand)
                if o >= current - 1e-12 {
                    let gain = o - current
                    w = cand
                    current = o
                    improved = gain > 1e-7
                    break
                }
                t *= 0.5
            }
            if !improved { break }
        }

        func acc(_ w: [Double]) -> Double {
            var hit = 0.0, all = 0.0
            for ex in usable {
                let s = ex.c.map { f in (0..<d).reduce(0.0) { $0 + w[$1] * f[$1] } }
                let best = s.indices.max { s[$0] < s[$1] }!
                all += ex.w
                if best == ex.y { hit += ex.w }
            }
            return all > 0 ? hit / all : 0
        }
        return Fit(weights: ScoreWeights(v: w), examples: usable.count,
                   evidence: usable.reduce(0) { $0 + $1.w }, accuracy: acc(w), defaultAccuracy: acc(mu))
    }

    /// Gaussian elimination with partial pivoting; nil if singular.
    static func solve(_ A: [[Double]], _ b: [Double]) -> [Double]? {
        let n = b.count
        var M = A
        var r = b
        for col in 0..<n {
            guard let piv = (col..<n).max(by: { abs(M[$0][col]) < abs(M[$1][col]) }), abs(M[piv][col]) > 1e-12 else { return nil }
            M.swapAt(col, piv)
            r.swapAt(col, piv)
            for row in (col + 1)..<n {
                let f = M[row][col] / M[col][col]
                if f == 0 { continue }
                for k in col..<n { M[row][k] -= f * M[col][k] }
                r[row] -= f * r[col]
            }
        }
        var x = [Double](repeating: 0, count: n)
        for i in stride(from: n - 1, through: 0, by: -1) {
            var s = r[i]
            for k in (i + 1)..<n { s -= M[i][k] * x[k] }
            x[i] = s / M[i][i]
        }
        return x
    }
}

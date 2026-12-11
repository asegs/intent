import Foundation

/// Where this user's finger actually lands relative to each key, learned from swipes whose
/// word is known (kept, picked or retyped). Offsets are in key widths; the decoder then
/// matches gestures against the keys where the user *aims*, not where they are drawn.
///
/// Each key's offset is shrunk toward its row's offset, and each row's toward zero, so a few
/// swipes only nudge things and a key the user rarely swipes through borrows from its row.
public struct TouchModel: Codable, Equatable {
    /// Weighted sums of observed (dx, dy) per key, and the weights.
    public var sx = [Double](repeating: 0, count: 26)
    public var sy = [Double](repeating: 0, count: 26)
    public var n = [Double](repeating: 0, count: 26)
    /// Swipes learned from.
    public var swipes = 0
    /// Taps learned from.
    public var taps = 0
    /// Corner reach: at a letter where the word's path turns, how far short of the key the
    /// finger turns (key widths, for a full reversal; scaled down for gentler turns). Separate
    /// for keys at the ends of a row (q a z / p l m), which people undershoot most.
    /// Least-squares sums Σ sharpness·shortfall and Σ sharpness²: [edge, inner].
    public var reachSum = [0.0, 0.0]
    public var reachN = [0.0, 0.0]
    /// Starting assumption, and how much evidence it takes to move off it.
    public static var reachDefault = [0.25, 0.15]
    static let reachPrior = 3.0
    static let edgeKeys: Set<Int> = Set("qazplm".utf8.map { Int($0) - 97 })

    enum CodingKeys: String, CodingKey { case sx, sy, n, swipes, taps, reachSum, reachN }
    public init(from decoder: Decoder) throws {
        // Fields added later default when an older touch.json lacks them.
        let c = try decoder.container(keyedBy: CodingKeys.self)
        sx = try c.decode([Double].self, forKey: .sx)
        sy = try c.decode([Double].self, forKey: .sy)
        n = try c.decode([Double].self, forKey: .n)
        swipes = try c.decodeIfPresent(Int.self, forKey: .swipes) ?? 0
        taps = try c.decodeIfPresent(Int.self, forKey: .taps) ?? 0
        reachSum = try c.decodeIfPresent([Double].self, forKey: .reachSum) ?? [0, 0]
        reachN = try c.decodeIfPresent([Double].self, forKey: .reachN) ?? [0, 0]
    }

    /// Learned corner reach [edge keys, other keys] (key widths).
    public var reach: [Double] {
        (0..<2).map { (reachSum[$0] + Self.reachPrior * Self.reachDefault[$0]) / (reachN[$0] + Self.reachPrior) }
    }

    /// Where a finger aims for letter `c` on its way from `a` to `b`: short of the key, toward
    /// the inside of the turn. Returns the unit direction "inside" and how sharp the turn is
    /// (0 straight on, 1 full reversal); nil if it's nearly straight.
    public static func corner(_ a: Pt, _ c: Pt, _ b: Pt) -> (dir: Pt, sharp: Double)? {
        let ia = a.dist(c), ob = c.dist(b)
        guard ia > 0.3, ob > 0.3 else { return nil }
        let ui = Pt((c.x - a.x) / ia, (c.y - a.y) / ia), uo = Pt((b.x - c.x) / ob, (b.y - c.y) / ob)
        let sharp = (1 - (ui.x * uo.x + ui.y * uo.y)) / 2
        guard sharp >= 0.2 else { return nil }
        let d = Pt(ui.x - uo.x, ui.y - uo.y)
        let nd = (d.x * d.x + d.y * d.y).squareRoot()
        guard nd > 1e-6 else { return nil }
        // Pointing back toward where the finger came from / is going: the inside of the turn.
        return (Pt(-d.x / nd, -d.y / nd), sharp)
    }

    /// The points a gesture for `letters` (key indices, repeats collapsed) is expected to pass:
    /// key centers, with turns pulled in by the corner reach.
    public static func aimPoints(_ letters: [Int], centers: [Pt], reach: [Double]) -> [Pt] {
        var pts = letters.map { centers[$0] }
        guard letters.count >= 3 else { return pts }
        for i in 1..<(letters.count - 1) {
            guard let (dir, sharp) = corner(centers[letters[i - 1]], centers[letters[i]], centers[letters[i + 1]]) else { continue }
            let r = reach[edgeKeys.contains(letters[i]) ? 0 : 1] * sharp
            pts[i] = Pt(pts[i].x + dir.x * r, pts[i].y + dir.y * r)
        }
        return pts
    }

    /// A tapped letter: the touch-down point (key units) vs the key's center. Only taps in
    /// words that were finished without backspacing should come here.
    public mutating func observeTap(key: Int, at p: Pt, centers: [Pt], weight: Double = 0.5) {
        guard key >= 0, key < 26 else { return }
        let dx = p.x - centers[key].x, dy = p.y - centers[key].y
        guard (dx * dx + dy * dy).squareRoot() <= Self.maxObservation else { return }
        sx[key] += weight * dx; sy[key] += weight * dy; n[key] += weight
        taps += 1
    }

    static let rowOf: [Int] = {
        var r = [Int](repeating: 0, count: 26)
        for (i, row) in ["qwertyuiop", "asdfghjkl", "zxcvbnm"].enumerated() {
            for b in row.utf8 { r[Int(b) - 97] = i }
        }
        return r
    }()
    /// Pseudo-counts: how much evidence it takes to move a row / a key off its prior.
    static let rowPrior = 12.0
    static let keyPrior = 8.0
    /// Never shift a key by more than this (key widths).
    static let maxOffset = 0.45
    /// Observations farther than this from the key are probably not aimed at it.
    static let maxObservation = 0.9

    public init() {}

    /// Offset per key (key widths), shrunk as described above.
    public func offsets() -> [Pt] {
        var rx = [Double](repeating: 0, count: 3), ry = rx, rn = rx
        for k in 0..<26 { let r = Self.rowOf[k]; rx[r] += sx[k]; ry[r] += sy[k]; rn[r] += n[k] }
        return (0..<26).map { k in
            let r = Self.rowOf[k]
            let rowX = rx[r] / (rn[r] + Self.rowPrior), rowY = ry[r] / (rn[r] + Self.rowPrior)
            var x = (sx[k] + Self.keyPrior * rowX) / (n[k] + Self.keyPrior)
            var y = (sy[k] + Self.keyPrior * rowY) / (n[k] + Self.keyPrior)
            let m = (x * x + y * y).squareRoot()
            if m > Self.maxOffset { x *= Self.maxOffset / m; y *= Self.maxOffset / m }
            return Pt(x, y)
        }
    }

    /// The geometry with every key moved to where this user aims for it.
    public func apply(to g: KeyGeometry) -> KeyGeometry {
        guard swipes + taps > 0 else { return g }
        let o = offsets()
        return KeyGeometry(centers: g.centers.enumerated().map { i, c in
            Pt(c.x + o[i].x * g.keyWidth, c.y + o[i].y * g.keyWidth)
        }, keyWidth: g.keyWidth)
    }

    /// Learn from one swipe of a known word. `path` and `centers` in key-width units (centers
    /// as drawn, not adjusted); `trimmed` = lift-off overshoot the decoder cut off for this word
    /// (negative: the finger lifted early and the decoder extended the gesture).
    public mutating func observe(path: [Pt], keys: String, centers: [Pt], trimmed: Double = 0, weight: Double = 1) {
        var letters: [Int] = []
        for b in keys.utf8 where b >= 97 && b <= 122 {
            let k = Int(b) - 97
            if letters.last != k { letters.append(k) }
        }
        guard path.count >= 3, letters.count >= 2, centers.count == 26 else { return }
        var arc = [0.0]
        for i in 1..<path.count { arc.append(arc[i - 1] + path[i].dist(path[i - 1])) }
        let total = arc.last!

        // Where the word ended along the path (after cutting off lift-off overshoot).
        let endArc = max(0, total - trimmed)
        var endIdx = path.count - 1
        while endIdx > 1, arc[endIdx - 1] >= endArc { endIdx -= 1 }
        let pts = Array(path[0...endIdx])

        // Monotone alignment of letters to points (first letter = first point, last = last),
        // minimizing the summed distance.
        let m = letters.count, np = pts.count
        let inf = Double.infinity
        var cost = [[Double]](repeating: [Double](repeating: inf, count: np), count: m)
        var from = [[Int]](repeating: [Int](repeating: 0, count: np), count: m)
        cost[0][0] = pts[0].dist(centers[letters[0]])
        for i in 1..<m {
            var best = inf, arg = 0
            for j in 0..<np {
                if cost[i - 1][j] < best { best = cost[i - 1][j]; arg = j }
                if best < inf, j > 0 || i == 0 {
                    cost[i][j] = best + pts[j].dist(centers[letters[i]])
                    from[i][j] = arg
                }
            }
        }
        var idx = [Int](repeating: 0, count: m)
        idx[m - 1] = np - 1
        for i in stride(from: m - 1, to: 0, by: -1) { idx[i - 1] = from[i][idx[i]] }

        func add(_ k: Int, _ p: Pt, _ w: Double) {
            let dx = p.x - centers[k].x, dy = p.y - centers[k].y
            guard (dx * dx + dy * dy).squareRoot() <= Self.maxObservation else { return }
            sx[k] += w * weight * dx; sy[k] += w * weight * dy; n[k] += w * weight
        }
        // Touch-down is where the finger aimed most precisely; the (trimmed) end less so.
        add(letters[0], pts[0], 1.0)
        // (Not when the finger lifted early and the decoder had to extend the gesture.)
        if trimmed >= 0 { add(letters[m - 1], pts[np - 1], 0.5) }
        // Corners teach the reach: how far short of the key (toward the inside of the turn)
        // the finger turned. Measured against the learned key positions.
        let o = offsets()
        let aimed = (0..<26).map { Pt(centers[$0].x + o[$0].x, centers[$0].y + o[$0].y) }
        for i in 1..<(m - 1) {
            guard let (dir, sharp) = Self.corner(aimed[letters[i - 1]], aimed[letters[i]], aimed[letters[i + 1]]) else { continue }
            let c = aimed[letters[i]], p = pts[idx[i]]
            let short = (p.x - c.x) * dir.x + (p.y - c.y) * dir.y
            guard c.dist(p) <= 1.6 else { continue }   // probably not aimed at this letter
            // Model: shortfall = reach × sharpness (+ noise). Least squares through the origin
            // (no clipping, so noise on gentle turns can't bias it).
            let k = Self.edgeKeys.contains(letters[i]) ? 0 : 1
            reachSum[k] += weight * sharp * short
            reachN[k] += weight * sharp * sharp
        }
        swipes += 1

    }

    /// One line for the settings screen, e.g. "top row: 0.32 low · home row: 0.05 right".
    public var summary: String {
        guard swipes + taps > 0 else { return "nothing learned yet" }
        let o = offsets()
        var parts: [String] = []
        for (r, name) in ["top", "home", "bottom"].enumerated() {
            let ks = (0..<26).filter { Self.rowOf[$0] == r }
            let x = ks.map { o[$0].x }.reduce(0, +) / Double(ks.count)
            let y = ks.map { o[$0].y }.reduce(0, +) / Double(ks.count)
            var d: [String] = []
            if abs(y) >= 0.03 { d.append(String(format: "%.2f %@", abs(y), y > 0 ? "low" : "high")) }
            if abs(x) >= 0.03 { d.append(String(format: "%.2f %@", abs(x), x > 0 ? "right" : "left")) }
            parts.append("\(name): " + (d.isEmpty ? "on center" : d.joined(separator: ", ")))
        }
        let r = reach
        parts.append(String(format: "turns: %.2f short at row ends, %.2f elsewhere", r[0], r[1]))
        return parts.joined(separator: " · ")
    }
}

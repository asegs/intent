import Foundation

/// What the *timing* of a gesture says, beyond its shape: fingers slow down or stop on
/// letters they mean and speed through the rest, turn sharply at letters, and a deliberate
/// stall on a key is the closest thing a swipe has to "type this letter twice".
public struct SwipeTiming {
    public struct Pause {
        /// Where (key-width units, same space as the decoder's normalized key centers).
        public let p: Pt
        /// Seconds spent there (0 for a brief slowdown or a corner).
        public let dwell: Double
        /// 0...1: how sure we are this marks an intended letter.
        public let strength: Double
        /// -1 touch-down, 0 mid-gesture, 1 lift-off.
        public let edge: Int
        public let kind: Kind
        public enum Kind: String { case stop, slow, corner }
    }

    public let pauses: [Pause]
    /// Dwell (seconds) counted as a deliberate "double letter" stall.
    public static let doubleDwellMid = 0.14
    public static let doubleDwellEdge = 0.22

    public static let none = SwipeTiming(pauses: [])

    public init(pauses: [Pause]) { self.pauses = pauses }

    /// `pts` in key-width units, `times` in seconds (same count, non-decreasing).
    public static func analyze(_ pts: [Pt], _ times: [Double]) -> SwipeTiming {
        let n = pts.count
        guard n >= 6, times.count == n, let t0 = times.first, let t1 = times.last, t1 - t0 > 0.08 else { return .none }
        let total = t1 - t0

        // Speed at each point over a ~±25 ms window (robust to uneven touch sampling).
        var speed = [Double](repeating: 0, count: n)
        for i in 0..<n {
            var lo = i, hi = i
            while lo > 0, times[i] - times[lo] < 0.025 { lo -= 1 }
            while hi < n - 1, times[hi] - times[i] < 0.025 { hi += 1 }
            let dt = times[hi] - times[lo]
            speed[i] = dt > 1e-4 ? pts[hi].dist(pts[lo]) / dt : 0
        }
        // Typical *moving* speed: an upper percentile, so long stalls can't drag it down.
        let sorted = speed.sorted()
        let median = sorted[min(n - 1, n * 3 / 4)]
        guard median > 1.5 else { return .none }  // barely moving: no usable rhythm
        // Slow = well below typical, but never below finger jitter at rest (~1 key/s).
        let slow = min(0.5 * median, max(0.25 * median, 1.5))
        let edgeWindow = min(0.07, total * 0.12)

        func edgeOf(_ a: Int, _ b: Int) -> Int {
            if times[a] - t0 <= edgeWindow { return -1 }
            if t1 - times[b] <= edgeWindow { return 1 }
            return 0
        }

        var pauses: [Pause] = []
        // 1. Stops: runs of slow points.
        var i = 0
        var lastStopEnd = -Double.infinity
        while i < n {
            guard speed[i] < slow else { i += 1; continue }
            var j = i
            while j + 1 < n, speed[j + 1] < slow { j += 1 }
            let dwell = times[j] - times[i] + 0.008
            var cx = 0.0, cy = 0.0
            for k in i...j { cx += pts[k].x; cy += pts[k].y }
            let c = Pt(cx / Double(j - i + 1), cy / Double(j - i + 1))
            // Jitter can split one stop in two: merge with the previous stop if adjacent.
            if let last = pauses.last, last.kind == .stop, i > 0, times[i] - lastStopEnd < 0.04, last.p.dist(c) < 0.35 {
                let d = last.dwell + dwell
                pauses[pauses.count - 1] = Pause(p: last.p, dwell: d, strength: min(1, max(0.5, d / 0.08)),
                                                 edge: last.edge == 0 ? edgeOf(i, j) : last.edge, kind: .stop)
            } else {
                pauses.append(Pause(p: c, dwell: dwell, strength: min(1, max(0.5, dwell / 0.08)), edge: edgeOf(i, j), kind: .stop))
            }
            lastStopEnd = times[j]
            i = j + 1
        }
        // 2. Slowdowns: local speed minima clearly below the typical speed.
        for k in 1..<(n - 1) where speed[k] >= slow && speed[k] < 0.5 * median && speed[k] <= speed[k - 1] && speed[k] <= speed[k + 1] {
            let p = pts[k]
            if pauses.contains(where: { $0.p.dist(p) < 0.5 }) { continue }
            pauses.append(Pause(p: p, dwell: 0, strength: 0.4, edge: edgeOf(k, k), kind: .slow))
        }
        // 3. Corners: sharp turns, measured over ±0.35 key widths of path.
        var arc = [Double](repeating: 0, count: n)
        for k in 1..<n { arc[k] = arc[k - 1] + pts[k].dist(pts[k - 1]) }
        var turn = [Double](repeating: 0, count: n)
        var a = 0, b = 0
        for k in 0..<n {
            while a < k, arc[k] - arc[a + 1] >= 0.35 { a += 1 }
            if b < k { b = k }
            while b < n - 1, arc[b] - arc[k] < 0.35 { b += 1 }
            guard arc[k] - arc[a] >= 0.3, arc[b] - arc[k] >= 0.3 else { continue }
            let ux = pts[k].x - pts[a].x, uy = pts[k].y - pts[a].y
            let vx = pts[b].x - pts[k].x, vy = pts[b].y - pts[k].y
            let cos = (ux * vx + uy * vy) / max(1e-9, (ux * ux + uy * uy).squareRoot() * (vx * vx + vy * vy).squareRoot())
            turn[k] = acos(max(-1, min(1, cos)))
        }
        for k in 1..<(n - 1) where turn[k] > 1.2 && turn[k] >= turn[k - 1] && turn[k] >= turn[k + 1] {
            let p = pts[k]
            if pauses.contains(where: { $0.p.dist(p) < 0.5 }) { continue }
            let e = edgeOf(k, k)
            if e != 0 { continue }
            pauses.append(Pause(p: p, dwell: 0, strength: 0.4, edge: 0, kind: .corner))
        }
        return SwipeTiming(pauses: pauses)
    }

    /// Two features for a candidate word (higher = better fit):
    ///   timing  - mid-gesture stops/slowdowns/corners should sit on one of the word's letters
    ///   doubles - a long stall on a letter the word doubles (+1), or on a letter it doesn't (-1)
    /// `keys` = lowercase a-z of the word, `centers` = normalized key centers (index 0 = "a").
    public func features(keys: String, centers: [Pt]) -> (timing: Double, doubles: Double) {
        guard !pauses.isEmpty else { return (0, 0) }
        let letters = keys.utf8.map { Int($0) - 97 }.filter { $0 >= 0 && $0 < 26 }
        guard !letters.isEmpty else { return (0, 0) }
        var timing = 0.0
        for p in pauses where p.edge == 0 {
            var d = Double.infinity
            for l in letters { d = min(d, centers[l].dist(p.p)) }
            let miss = max(0, d - 0.4)
            timing -= p.strength * min(miss * miss / (2 * 0.3 * 0.3), 3)
        }
        var doubled = Set<Int>()
        for i in 1..<letters.count where letters[i] == letters[i - 1] { doubled.insert(letters[i]) }
        var doubles = 0.0
        var credited = Set<Int>()
        for p in pauses where p.kind == .stop && p.dwell >= (p.edge == 0 ? Self.doubleDwellMid : Self.doubleDwellEdge) {
            // The word's letter nearest the stall.
            var best = -1, bd = Double.infinity
            for l in Set(letters) {
                let d = centers[l].dist(p.p)
                if d < bd { bd = d; best = l }
            }
            guard best >= 0, bd < 0.6 else { continue }
            if doubled.contains(best) {
                if credited.insert(best).inserted { doubles += 1 }
            } else {
                doubles -= 1
            }
        }
        return (timing, doubles)
    }
}

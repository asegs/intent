import Foundation

/// The words (and word pairs) this user actually writes, counted from what ends up in their
/// text: swiped words they kept or corrected to, and words they tapped out. Two tuned
/// features come out of it: how often they've used the word, and how often after the
/// previous word. Counts saturate (log), so a word used a lot can't take over.
public struct PersonalModel: Codable, Equatable {
    /// Lowercase word -> count.
    public var uni: [String: Double] = [:]
    /// "previous word" + " " + word -> count.
    public var bi: [String: Double] = [:]
    public var words = 0

    /// Keep the store small: past these sizes the rarest entries are dropped.
    static let maxUni = 8000
    static let maxBi = 20000
    /// A single word's count stops growing here (it's already "one of mine").
    static let cap = 50.0

    public init() {}

    /// The previous word for bigrams: the last word of `before` if only spaces separate it
    /// from the cursor (a sentence end or other punctuation in between breaks the pair).
    public static func previousWord(_ before: String) -> String {
        var s = Substring(before)
        while let l = s.last, l == " " { s.removeLast() }
        var w = ""
        while let l = s.last, l.isLetter || l == "'" || l == "’" { w.insert(l, at: w.startIndex); s.removeLast() }
        return w.lowercased().replacingOccurrences(of: "’", with: "'")
    }

    public mutating func observe(_ word: String, before: String) {
        let w = word.lowercased().replacingOccurrences(of: "’", with: "'")
        guard w.contains(where: \.isLetter) else { return }
        uni[w] = min(Self.cap, (uni[w] ?? 0) + 1)
        let p = Self.previousWord(before)
        if !p.isEmpty { bi[p + " " + w] = min(Self.cap, (bi[p + " " + w] ?? 0) + 1) }
        words += 1
        if uni.count > Self.maxUni { uni = Self.prune(uni, to: Self.maxUni * 3 / 4) }
        if bi.count > Self.maxBi { bi = Self.prune(bi, to: Self.maxBi * 3 / 4) }
    }

    private static func prune(_ d: [String: Double], to n: Int) -> [String: Double] {
        Dictionary(uniqueKeysWithValues: d.sorted { $0.value > $1.value }.prefix(n).map { ($0.key, $0.value) })
    }

    /// (word used before, word used after this previous word), each log(1 + count).
    public func features(_ word: String, prev: String) -> (Double, Double) {
        let w = word.lowercased()
        let u = log(1 + (uni[w] ?? 0))
        let b = prev.isEmpty ? 0 : log(1 + (bi[prev + " " + w] ?? 0))
        return (u, b)
    }
}

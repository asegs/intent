import Foundation

public struct LexiconEntry {
    /// What gets inserted ("don't", "I'm", "hello").
    public let word: String
    /// Lowercase a-z only, apostrophes removed ("dont").
    public let keys: String
    /// Key indices (0 = a) with consecutive repeats collapsed: the swipe path.
    public let path: [UInt8]
    /// Zipf frequency: log10 of occurrences per billion words.
    public let zipf: Float
    /// Profanity / slur: still swipeable, but down-ranked and never predicted unprompted.
    public let offensive: Bool
    /// Abbreviation ("Mt", "Co"): down-ranked a little.
    public let abbreviation: Bool

    /// Natural-log unigram probability (approximate).
    public var logPrior: Double { Self.logPrior(zipf) }
    static func logPrior(_ zipf: Float) -> Double { (Double(zipf) - 9.0) * 2.302585 }
}

/// The word list. The bundled words live in a packed table (lexicon.bin, built from
/// lexicon.txt by `corecheck pack`) that is mapped from disk rather than loaded, so it
/// doesn't count against the keyboard's memory limit; the user's own words are a small
/// list in memory on top of it.
///
/// lexicon.bin layout (little-endian u32 unless noted), after the magic "ILX1":
///   n, source size, source hash, then offsets of: meta[n] (word, keys and path lengths,
///   flags: a byte each), record[n] (where an entry's word, keys and path bytes start),
///   zipf[n] (f32), bucket start[677] and bucket entries[n] (entries by first*26 + last path
///   letter), and by-keys[n] (entry indices sorted by keys, then index).
public final class Lexicon {
    private let store: PackedBytes
    private let oMeta, oRec, oZipf, oBucket, oBucketIdx, oSorted: Int
    /// Entries from `baseCount` on are the user's own words (added after the bundled list).
    public let baseCount: Int
    private let user: [LexiconEntry]
    private let userBuckets: [Int: [Int32]]
    private let userByKeys: [String: [Int]]
    /// Frequency given to a user's own word (about as common as "anyway"'s rarer cousins;
    /// learned boosts raise it as the word gets used).
    public static let userZipf: Float = 3.3
    /// Use lexicon.bin when it's there and current (off: always read the .txt).
    public static var usePacked = true
    static let magic = "ILX1"

    /// `path` is lexicon.txt: lexicon.bin next to it is used instead if it was packed from
    /// this exact file.
    public init(path: String) throws {
        let bin = (path as NSString).deletingPathExtension + ".bin"
        var s: PackedBytes?
        if Self.usePacked, path.hasSuffix(".txt"), let m = try? PackedBytes(mapping: bin), m.magic() == Self.magic,
           let stamp = sourceStamp(path), m.u32(8) == stamp.size, m.u32(12) == stamp.hash {
            s = m
        }
        if s == nil { s = PackedBytes(try Self.pack(text: String(contentsOfFile: path, encoding: .utf8), stamp: sourceStamp(path))) }
        store = s!
        guard store.magic() == Self.magic else { throw ModelError.format("lexicon magic") }
        baseCount = Int(store.u32(4))
        oMeta = Int(store.u32(16)); oRec = Int(store.u32(20)); oZipf = Int(store.u32(24))
        oBucket = Int(store.u32(28)); oBucketIdx = Int(store.u32(32)); oSorted = Int(store.u32(36))
        user = []; userBuckets = [:]; userByKeys = [:]
    }

    /// Whether this lexicon is mapped from lexicon.bin (rather than built from the .txt).
    public var isMapped: Bool { store.isMapped }

    private init(base: Lexicon, user: [LexiconEntry], userBuckets: [Int: [Int32]], userByKeys: [String: [Int]]) {
        store = base.store
        oMeta = base.oMeta; oRec = base.oRec; oZipf = base.oZipf
        oBucket = base.oBucket; oBucketIdx = base.oBucketIdx; oSorted = base.oSorted
        baseCount = base.baseCount
        self.user = user; self.userBuckets = userBuckets; self.userByKeys = userByKeys
    }

    /// Write lexicon.bin for `textPath` (lexicon.txt).
    public static func pack(textPath: String, to binPath: String) throws {
        let b = try pack(text: String(contentsOfFile: textPath, encoding: .utf8), stamp: sourceStamp(textPath))
        try Data(b).write(to: URL(fileURLWithPath: binPath))
    }

    static func pack(text: String, stamp: (size: UInt32, hash: UInt32)?) throws -> [UInt8] {
        var entries: [LexiconEntry] = []
        for line in text.split(separator: "\n") {
            let parts = line.split(separator: "\t")
            guard parts.count >= 2, let z = Float(parts[1]) else { continue }
            let flags = parts.count > 2 ? String(parts[2]) : ""
            guard let e = makeEntry(String(parts[0]), zipf: z, flags: flags) else { continue }
            guard e.word.utf8.count < 256, e.keys.utf8.count < 256 else { continue }
            entries.append(e)
        }
        let n = entries.count
        var w = PackWriter(magic: magic)
        w.u32(UInt32(n)); w.u32(stamp?.size ?? 0); w.u32(stamp?.hash ?? 0)
        let offs = w.offset
        for _ in 0..<6 { w.u32(0) }
        w.patch(offs, UInt32(w.offset))
        for e in entries {
            w.u8(UInt8(e.word.utf8.count)); w.u8(UInt8(e.keys.utf8.count)); w.u8(UInt8(e.path.count))
            w.u8((e.offensive ? 1 : 0) | (e.abbreviation ? 2 : 0))
        }
        // Records go after the fixed-size sections; their offsets are known once those are.
        w.patch(offs + 4, UInt32(w.offset))
        let fixed = w.offset + 4 * n + 4 * n + 4 * 677 + 4 * n + 4 * n
        var at = fixed
        for e in entries {
            w.u32(UInt32(at))
            at += e.word.utf8.count + e.keys.utf8.count + e.path.count
        }
        w.patch(offs + 8, UInt32(w.offset))
        for e in entries { w.f32(e.zipf) }
        var buckets = [[UInt32]](repeating: [], count: 26 * 26)
        for (i, e) in entries.enumerated() { buckets[Int(e.path.first!) * 26 + Int(e.path.last!)].append(UInt32(i)) }
        w.patch(offs + 12, UInt32(w.offset))
        var start: UInt32 = 0
        for b in buckets { w.u32(start); start += UInt32(b.count) }
        w.u32(start)
        w.patch(offs + 16, UInt32(w.offset))
        for b in buckets { for i in b { w.u32(i) } }
        w.patch(offs + 20, UInt32(w.offset))
        let sorted = entries.indices.sorted {
            let a = entries[$0].keys, b = entries[$1].keys
            return a == b ? $0 < $1 : a.utf8.lexicographicallyPrecedes(b.utf8)
        }
        for i in sorted { w.u32(UInt32(i)) }
        guard w.offset == fixed else { throw ModelError.format("lexicon pack layout") }
        for e in entries { w.raw(e.word.utf8); w.raw(e.keys.utf8); w.raw(e.path) }
        return w.bytes
    }

    static func makeEntry(_ word: String, zipf: Float, flags: String = "") -> LexiconEntry? {
        let keys = word.lowercased().filter { $0 >= "a" && $0 <= "z" }
        guard !keys.isEmpty else { return nil }
        var p: [UInt8] = []
        for b in keys.utf8 {
            let k = b - 97
            if p.last != k { p.append(k) }
        }
        return LexiconEntry(word: word, keys: keys, path: p, zipf: zipf,
                            offensive: flags.contains("o"), abbreviation: flags.contains("a"))
    }

    // MARK: Packed entries

    @inline(__always) private func meta(_ i: Int) -> (w: Int, k: Int, p: Int, flags: UInt8) {
        let m = store.u32(oMeta + 4 * i)
        return (Int(m & 0xff), Int((m >> 8) & 0xff), Int((m >> 16) & 0xff), UInt8(m >> 24))
    }
    @inline(__always) private func rec(_ i: Int) -> Int { Int(store.u32(oRec + 4 * i)) }
    private func keyBytes(_ i: Int) -> UnsafeRawBufferPointer {
        let m = meta(i)
        return store.bytes(rec(i) + m.w, m.k)
    }

    /// Every entry, bundled then the user's: `entries[i]` builds entry i.
    public var entries: Entries { Entries(lexicon: self) }

    public struct Entries: RandomAccessCollection {
        let lexicon: Lexicon
        public var startIndex: Int { 0 }
        public var endIndex: Int { lexicon.baseCount + lexicon.user.count }
        public subscript(i: Int) -> LexiconEntry { lexicon.entry(at: i) }
    }

    func entry(at i: Int) -> LexiconEntry {
        guard i < baseCount else { return user[i - baseCount] }
        let m = meta(i), r = rec(i)
        return LexiconEntry(word: store.string(r, m.w), keys: store.string(r + m.w, m.k),
                            path: Array(store.bytes(r + m.w + m.k, m.p)), zipf: zipf(i),
                            offensive: m.flags & 1 != 0, abbreviation: m.flags & 2 != 0)
    }

    public func word(_ i: Int) -> String {
        guard i < baseCount else { return user[i - baseCount].word }
        return store.string(rec(i), meta(i).w)
    }

    public func zipf(_ i: Int) -> Float {
        i < baseCount ? store.f32(oZipf + 4 * i) : user[i - baseCount].zipf
    }

    public func logPrior(_ i: Int) -> Double { LexiconEntry.logPrior(zipf(i)) }

    public func isOffensive(_ i: Int) -> Bool { i < baseCount ? meta(i).flags & 1 != 0 : user[i - baseCount].offensive }

    /// The swipe path (key indices) of entry i.
    public func path(_ i: Int) -> [UInt8] {
        guard i < baseCount else { return user[i - baseCount].path }
        let m = meta(i)
        return Array(store.bytes(rec(i) + m.w + m.k, m.p))
    }

    /// Calls `body` with every entry whose path starts on key `first` and ends on `last`
    /// (bucket first*26 + last).
    @inline(__always) func forEach(inBucket b: Int, _ body: (Int) -> Void) {
        let lo = Int(store.u32(oBucket + 4 * b)), hi = Int(store.u32(oBucket + 4 * b + 4))
        for j in lo..<hi { body(Int(store.u32(oBucketIdx + 4 * j))) }
        if let u = userBuckets[b] { for i in u { body(Int(i)) } }
    }

    /// Bundled entries with these keys, in index order.
    private func baseEntries(forKeys keys: String) -> [Int] {
        var k = keys
        return k.withUTF8 { key -> [Int] in
            let target = UnsafeRawBufferPointer(key)
            func less(_ i: Int) -> Bool { keyBytes(i).lexicographicallyPrecedes(target) }
            var lo = 0, hi = baseCount
            while lo < hi {
                let mid = (lo + hi) / 2
                if less(Int(store.u32(oSorted + 4 * mid))) { lo = mid + 1 } else { hi = mid }
            }
            var out: [Int] = []
            while lo < baseCount {
                let i = Int(store.u32(oSorted + 4 * lo))
                guard keyBytes(i).elementsEqual(target) else { break }
                out.append(i); lo += 1
            }
            return out
        }
    }

    /// The bundled words plus `words` (the user's own; ones already in the bundled list are
    /// skipped). A new lexicon: this one is never changed, so other threads can keep using it.
    public func withUserWords(_ words: [String]) -> Lexicon {
        var entries: [LexiconEntry] = []
        var buckets: [Int: [Int32]] = [:]
        var byKeys: [String: [Int]] = [:]
        for w in words {
            let lw = w.lowercased()
            guard let e = Self.makeEntry(w, zipf: Self.userZipf),
                  !baseEntries(forKeys: e.keys).contains(where: { word($0).lowercased() == lw }),
                  !(byKeys[e.keys] ?? []).contains(where: { entries[$0 - baseCount].word.lowercased() == lw }) else { continue }
            let idx = baseCount + entries.count
            entries.append(e)
            buckets[Int(e.path.first!) * 26 + Int(e.path.last!), default: []].append(Int32(idx))
            byKeys[e.keys, default: []].append(idx)
        }
        return Lexicon(base: self, user: entries, userBuckets: buckets, userByKeys: byKeys)
    }

    public func contains(_ word: String) -> Bool {
        !entries(forKeys: word.lowercased().filter { $0 >= "a" && $0 <= "z" }).isEmpty
    }

    /// Entry whose display form matches `word` (case-insensitive), if any.
    public func entry(for word: String) -> LexiconEntry? {
        index(of: word).map { entry(at: $0) }
    }

    /// Index of the entry whose display form matches `word` (case-insensitive), if any.
    public func index(of word: String) -> Int? {
        let lw = word.lowercased()
        return entries(forKeys: lw.filter { $0 >= "a" && $0 <= "z" }).first { self.word($0).lowercased() == lw }
    }

    public func entries(forKeys keys: String) -> [Int] {
        let b = keys.isEmpty ? [] : baseEntries(forKeys: keys)
        guard let u = userByKeys[keys] else { return b }
        return b + u
    }

    /// Whether word i, lowercased, starts with `p` (already lowercase). ASCII is compared
    /// byte by byte; anything else goes through String, as before.
    private func hasLowercasePrefix(_ i: Int, _ p: String, ascii: [UInt8]?) -> Bool {
        if let ascii, i < baseCount {
            let m = meta(i)
            let wb = store.bytes(rec(i), m.w)
            if wb.count < ascii.count { return false }
            // The byte after the prefix must be ASCII too, or a combining mark could join the
            // last letter into a different character.
            let n = min(wb.count, ascii.count + 1)
            var plain = true
            for j in 0..<n where wb[j] >= 0x80 { plain = false; break }
            if plain {
                for j in 0..<ascii.count {
                    var c = wb[j]
                    if c >= 65 && c <= 90 { c += 32 }
                    if c != ascii[j] { return false }
                }
                return true
            }
        }
        return word(i).lowercased().hasPrefix(p)
    }

    /// Most frequent words starting with `prefix` (case-insensitive), most frequent first.
    public func completions(of prefix: String, limit: Int) -> [Int] {
        let p = prefix.lowercased()
        guard !p.isEmpty else { return [] }
        let ascii: [UInt8]? = p.utf8.allSatisfy { $0 < 0x80 } ? Array(p.utf8) : nil
        var out: [Int] = []
        for i in 0..<baseCount where hasLowercasePrefix(i, p, ascii: ascii) {
            out.append(i)
            if out.count >= limit { break }
        }
        let mine = user.indices.filter { user[$0].word.lowercased().hasPrefix(p) }.map { $0 + baseCount }
        guard !mine.isEmpty else { return out }
        // Base entries are in frequency order; slot the user's words in by frequency.
        return Array((out + mine).sorted { zipf($0) > zipf($1) }.prefix(limit))
    }
}

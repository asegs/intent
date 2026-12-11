import Foundation

/// Byte-level BPE tokenizer compatible with SmolLM2 (GPT-2 style byte mapping,
/// individual-digit splitting, GPT-2 pre-tokenization regex).
///
/// The vocabulary and merges live in a packed table (tokenizer.bin, built from
/// tokenizer.txt by `corecheck pack`) that is mapped from disk, so they don't count against
/// the keyboard's memory limit. BPE runs on token ids: a merge is looked up by the pair of
/// ids, which gives the same result as merging the token strings.
///
/// tokenizer.bin layout (little-endian u32), after the magic "ITK1": vocabulary size,
/// source size, source hash, id table size, merge table size, then offsets of: token
/// string starts[n+1], token byte starts[n+1] (what each token decodes to), the id table
/// (open addressing by FNV-1a of the token string: id + 1, 0 = empty), the merge table
/// (open addressing by pair: first id + 1, second id, rank, merged id), the token of each
/// byte[256], then the string and byte blobs.
public final class Tokenizer {
    private let store: PackedBytes
    public let count: Int
    private let idSlots, mergeSlots: Int
    private let oStr, oRaw, oIds, oMerges, oBytes: Int
    private var cache: [String: [Int]] = [:]

    public static let endOfText = 0
    /// Use tokenizer.bin when it's there and current (off: always read the .txt).
    public static var usePacked = true
    static let magic = "ITK1"

    /// `path` is tokenizer.txt: tokenizer.bin next to it is used instead if it was packed
    /// from this exact file.
    public init(path: String) throws {
        let bin = (path as NSString).deletingPathExtension + ".bin"
        var s: PackedBytes?
        if Self.usePacked, path.hasSuffix(".txt"), let m = try? PackedBytes(mapping: bin), m.magic() == Self.magic,
           let stamp = sourceStamp(path), m.u32(8) == stamp.size, m.u32(12) == stamp.hash {
            s = m
        }
        if s == nil { s = PackedBytes(try Self.pack(text: String(contentsOfFile: path, encoding: .utf8), stamp: sourceStamp(path))) }
        store = s!
        guard store.magic() == Self.magic else { throw ModelError.format("tokenizer magic") }
        count = Int(store.u32(4))
        idSlots = Int(store.u32(16)); mergeSlots = Int(store.u32(20))
        oStr = Int(store.u32(24)); oRaw = Int(store.u32(28)); oIds = Int(store.u32(32))
        oMerges = Int(store.u32(36)); oBytes = Int(store.u32(40))
    }

    /// Whether this tokenizer is mapped from tokenizer.bin (rather than built from the .txt).
    public var isMapped: Bool { store.isMapped }

    /// Write tokenizer.bin for `textPath` (tokenizer.txt).
    public static func pack(textPath: String, to binPath: String) throws {
        let b = try pack(text: String(contentsOfFile: textPath, encoding: .utf8), stamp: sourceStamp(textPath))
        try Data(b).write(to: URL(fileURLWithPath: binPath))
    }

    /// GPT-2 bytes_to_unicode: the character standing for each byte in token strings.
    static func byteChars() -> [Character] {
        var b2c = [Character](repeating: " ", count: 256)
        var extra = 0
        for b in 0..<256 {
            let printable = (33...126).contains(b) || (161...172).contains(b) || (174...255).contains(b)
            let scalar = printable ? b : 256 + extra
            if !printable { extra += 1 }
            b2c[b] = Character(Unicode.Scalar(UInt32(scalar))!)
        }
        return b2c
    }

    static func pack(text: String, stamp: (size: UInt32, hash: UInt32)?) throws -> [UInt8] {
        var lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        let counts = lines.removeFirst().split(separator: " ").compactMap { Int($0) }
        guard counts.count == 2, lines.count >= counts[0] + counts[1] else {
            throw ModelError.format("tokenizer header")
        }
        let nv = counts[0], nm = counts[1]
        let vocab = lines[0..<nv].map(String.init)
        var ids = [String: Int](minimumCapacity: nv)
        for (i, s) in vocab.enumerated() where ids[s] == nil { ids[s] = i }
        let b2c = byteChars()
        var c2b: [Character: UInt8] = [:]
        for (b, c) in b2c.enumerated() { c2b[c] = UInt8(b) }

        // A few rare control bytes have no token (-1 here): they never merge and come out
        // as token 0, as they did when BPE ran on strings. Every merge must be made of tokens
        // and make one, so every other symbol BPE produces is a token and merging ids is the
        // same as merging strings.
        var byteTok = [Int32](repeating: -1, count: 256)
        for b in 0..<256 { if let id = ids[String(b2c[b])] { byteTok[b] = Int32(id) } }
        var merges: [(a: Int, b: Int, rank: Int, merged: Int)] = []
        var seen = Set<UInt64>()
        for (rank, m) in lines[nv..<(nv + nm)].enumerated() {
            let parts = m.split(separator: " ", maxSplits: 1, omittingEmptySubsequences: false)
            guard parts.count == 2 else { continue }
            let a = String(parts[0]), b = String(parts[1])
            guard let ia = ids[a], let ib = ids[b], let merged = ids[a + b] else {
                throw ModelError.format("tokenizer: merge \(rank) isn't made of tokens")
            }
            let key = UInt64(ia) << 32 | UInt64(ib)
            if !seen.insert(key).inserted {
                // A repeated merge line: the later rank wins (the text version kept merges in
                // a dictionary keyed by the line, so the later line overwrote it).
                if let k = merges.firstIndex(where: { $0.a == ia && $0.b == ib }) { merges[k].rank = rank }
                continue
            }
            merges.append((ia, ib, rank, merged))
        }

        func slots(_ n: Int) -> Int { var t = 1; while t < 2 * n { t <<= 1 }; return t }
        let idSlots = slots(nv), mergeSlots = slots(merges.count)
        var idTable = [UInt32](repeating: 0, count: idSlots)
        for (s, id) in ids {
            var h = Int(fnv1a(s.utf8)) & (idSlots - 1)
            while idTable[h] != 0 { h = (h + 1) & (idSlots - 1) }
            idTable[h] = UInt32(id + 1)
        }
        var mergeTable = [UInt32](repeating: 0, count: 4 * mergeSlots)
        for m in merges {
            var h = Int(pairHash(m.a, m.b)) & (mergeSlots - 1)
            while mergeTable[4 * h] != 0 { h = (h + 1) & (mergeSlots - 1) }
            mergeTable[4 * h] = UInt32(m.a + 1); mergeTable[4 * h + 1] = UInt32(m.b)
            mergeTable[4 * h + 2] = UInt32(m.rank); mergeTable[4 * h + 3] = UInt32(m.merged)
        }
        // What each token decodes to (characters outside the byte mapping are dropped, as before).
        let raws = vocab.map { v in v.compactMap { c2b[$0] } }

        var w = PackWriter(magic: magic)
        w.u32(UInt32(nv)); w.u32(stamp?.size ?? 0); w.u32(stamp?.hash ?? 0)
        w.u32(UInt32(idSlots)); w.u32(UInt32(mergeSlots))
        let offs = w.offset
        for _ in 0..<5 { w.u32(0) }
        let strBlob = offs + 20 + 4 * (nv + 1) * 2 + 4 * idSlots + 16 * mergeSlots + 4 * 256
        let rawBlob = strBlob + vocab.reduce(0) { $0 + $1.utf8.count }
        w.patch(offs, UInt32(w.offset))
        var at = strBlob
        for v in vocab { w.u32(UInt32(at)); at += v.utf8.count }
        w.u32(UInt32(at))
        w.patch(offs + 4, UInt32(w.offset))
        at = rawBlob
        for r in raws { w.u32(UInt32(at)); at += r.count }
        w.u32(UInt32(at))
        w.patch(offs + 8, UInt32(w.offset))
        for x in idTable { w.u32(x) }
        w.patch(offs + 12, UInt32(w.offset))
        for x in mergeTable { w.u32(x) }
        w.patch(offs + 16, UInt32(w.offset))
        for x in byteTok { w.i32(x) }
        guard w.offset == strBlob else { throw ModelError.format("tokenizer pack layout") }
        for v in vocab { w.raw(v.utf8) }
        for r in raws { w.raw(r) }
        return w.bytes
    }

    @inline(__always) static func pairHash(_ a: Int, _ b: Int) -> UInt32 {
        var x = UInt64(a) << 32 | UInt64(b)
        x = (x ^ (x >> 33)) &* 0xff51afd7ed558ccd
        x = (x ^ (x >> 33)) &* 0xc4ceb9fe1a85ec53
        return UInt32(truncatingIfNeeded: x ^ (x >> 33))
    }

    /// The token string of `id` (byte-level characters, e.g. "Ġthe").
    public func token(_ id: Int) -> String {
        let a = Int(store.u32(oStr + 4 * id)), b = Int(store.u32(oStr + 4 * id + 4))
        return store.string(a, b - a)
    }

    public func id(of token: String) -> Int? {
        var t = token
        return t.withUTF8 { key -> Int? in
            let k = UnsafeRawBufferPointer(key)
            var h = Int(fnv1a(k)) & (idSlots - 1)
            while true {
                let v = Int(store.u32(oIds + 4 * h))
                if v == 0 { return nil }
                let id = v - 1
                let a = Int(store.u32(oStr + 4 * id)), b = Int(store.u32(oStr + 4 * id + 4))
                if store.bytes(a, b - a).elementsEqual(k) { return id }
                h = (h + 1) & (idSlots - 1)
            }
        }
    }

    /// The merge of tokens a and b, if there is one: its rank (lower merges first) and the
    /// token it makes.
    @inline(__always) private func merge(_ a: Int, _ b: Int) -> (rank: Int, id: Int)? {
        guard a >= 0, b >= 0 else { return nil }
        var h = Int(Self.pairHash(a, b)) & (mergeSlots - 1)
        while true {
            let o = oMerges + 16 * h
            let va = Int(store.u32(o))
            if va == 0 { return nil }
            if va == a + 1, Int(store.u32(o + 4)) == b { return (Int(store.u32(o + 8)), Int(store.u32(o + 12))) }
            h = (h + 1) & (mergeSlots - 1)
        }
    }

    public func encode(_ text: String) -> [Int] {
        var out: [Int] = []
        for piece in Self.pretokenize(text) {
            if let c = cache[piece] { out += c; continue }
            let r = bpe(piece)
            if cache.count > 20000 { cache.removeAll() }
            cache[piece] = r
            out += r
        }
        return out
    }

    /// Decode a single token to text (may be a partial UTF-8 sequence → lossy).
    public func decode(_ ids: [Int]) -> String {
        var bytes: [UInt8] = []
        for i in ids where i >= 0 && i < count {
            let a = Int(store.u32(oRaw + 4 * i)), b = Int(store.u32(oRaw + 4 * i + 4))
            bytes += store.bytes(a, b - a)
        }
        return String(decoding: bytes, as: UTF8.self)
    }

    private func bpe(_ piece: String) -> [Int] {
        var syms = piece.utf8.map { Int(store.i32(oBytes + 4 * Int($0))) }
        while syms.count > 1 {
            var best = Int.max, bestIdx = -1, bestId = 0
            for i in 0..<(syms.count - 1) {
                if let m = merge(syms[i], syms[i + 1]), m.rank < best { best = m.rank; bestIdx = i; bestId = m.id }
            }
            if bestIdx < 0 { break }
            let a = syms[bestIdx], b = syms[bestIdx + 1]
            var next: [Int] = []
            next.reserveCapacity(syms.count)
            var i = 0
            while i < syms.count {
                if i < syms.count - 1, syms[i] == a, syms[i + 1] == b {
                    next.append(bestId); i += 2
                } else {
                    next.append(syms[i]); i += 1
                }
            }
            syms = next
        }
        return syms.map { max(0, $0) }
    }

    // MARK: Pre-tokenization

    private enum Cls { case letter, number, space, other }

    private static func cls(_ s: Unicode.Scalar) -> Cls {
        let p = s.properties
        if p.isWhitespace { return .space }
        switch p.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter: return .letter
        case .decimalNumber, .letterNumber, .otherNumber: return .number
        default: return .other
        }
    }

    /// Digits split individually, then the GPT-2 regex:
    /// 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
    static func pretokenize(_ text: String) -> [String] {
        var out: [String] = []
        // Stage 1: isolate each decimal digit.
        var segs: [[Unicode.Scalar]] = []
        var cur: [Unicode.Scalar] = []
        for s in text.unicodeScalars {
            if s.properties.numericType == .decimal {
                if !cur.isEmpty { segs.append(cur); cur = [] }
                segs.append([s])
            } else {
                cur.append(s)
            }
        }
        if !cur.isEmpty { segs.append(cur) }

        let contractions: [[Unicode.Scalar]] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"].map { Array($0.unicodeScalars) }
        for seg in segs {
            let c = seg
            var i = 0
            func emit(_ a: Int, _ b: Int) {
                var s = String.UnicodeScalarView()
                s.append(contentsOf: c[a..<b])
                out.append(String(s))
            }
            func run(from j: Int, _ k: Cls) -> Int {
                var e = j
                while e < c.count, cls(c[e]) == k { e += 1 }
                return e
            }
            while i < c.count {
                if c[i] == "'" {
                    if let m = contractions.first(where: { m in
                        i + m.count <= c.count && Array(c[i..<(i + m.count)]) == m
                    }) {
                        emit(i, i + m.count); i += m.count; continue
                    }
                }
                let k = cls(c[i])
                if c[i] == " ", i + 1 < c.count, cls(c[i + 1]) != .space {
                    let e = run(from: i + 1, cls(c[i + 1]))
                    emit(i, e); i = e; continue
                }
                if k != .space {
                    let e = run(from: i, k)
                    emit(i, e); i = e; continue
                }
                let e = run(from: i, .space)
                if e < c.count, e - i > 1 {
                    emit(i, e - 1); i = e - 1
                } else {
                    emit(i, e); i = e
                }
            }
        }
        return out
    }
}

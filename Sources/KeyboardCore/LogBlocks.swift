import Foundation

/// Splits the decision log into blocks of text the user typed (one message, note, search…),
/// so they can choose which ones to share and leave out anything private.
///
/// A block starts when the keyboard (re)appears or launches, after a pause of more than
/// `gap` seconds, or when a swipe starts in an empty field after real text. Events that
/// carry no typed text (key layout, launches, crashes, memory) belong to no block and are
/// always kept: they're what replays and crash reports need.
public struct LogBlocks {
    public struct Block: Identifiable {
        public let id: Int
        /// Unix time of the first and last event.
        public let start: Int
        public let end: Int
        /// The text as the log shows it (reconstructed from the context each swipe saw).
        public let preview: String
        public let swipes: Int
        /// Line numbers (in `lines`) of this block's events.
        let members: [Int]
    }

    /// Raw log lines (without the newline).
    public let lines: [Substring]
    public let blocks: [Block]
    /// Lines that are always kept.
    let shared: [Int]

    public static let gap = 60
    /// Event kinds that never contain typed text.
    static let textless: Set<String> = ["geo", "start", "crash", "memwarn", "appear", "height", "ready"]
    /// Events that start a new block.
    static let breakers: Set<String> = ["start", "appear"]

    public init(log: String, gap: Int = LogBlocks.gap) {
        lines = log.split(separator: "\n", omittingEmptySubsequences: true)
        var blocks: [Block] = []
        var shared: [Int] = []
        var cur: [Int] = []
        var curStart = 0, curEnd = 0, curSwipes = 0
        var text = ""          // reconstructed text of the current block
        var fallback = ""      // deleted text etc., if the block has no swipes
        var lastT = Int.min

        func close() {
            guard !cur.isEmpty else { return }
            let p = text.isEmpty ? fallback : text
            blocks.append(Block(id: blocks.count, start: curStart, end: curEnd,
                                preview: p.trimmingCharacters(in: .whitespacesAndNewlines),
                                swipes: curSwipes, members: cur))
            cur = []; curSwipes = 0; text = ""; fallback = ""
        }

        for (i, line) in lines.enumerated() {
            guard let data = line.data(using: .utf8),
                  let e = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
                  let kind = e["e"] as? String else {
                // Header lines and anything unreadable: keep only if clearly not text.
                if !line.hasPrefix("{") { shared.append(i) }
                continue
            }
            let t = (e["t"] as? Int) ?? lastT
            if Self.textless.contains(kind) {
                shared.append(i)
                if Self.breakers.contains(kind) { close() }
                continue
            }
            let ctx = (e["ctx"] as? String) ?? ""
            var brk = lastT != Int.min && t - lastT > gap
            if kind == "swipe", ctx.isEmpty, text.split(separator: " ").count >= 3 { brk = true }
            if brk { close() }
            if cur.isEmpty { curStart = t }
            cur.append(i); curEnd = t; lastT = t

            switch kind {
            case "swipe":
                curSwipes += 1
                let s = ctx + ((e["final"] as? String) ?? "")
                text = Self.merge(text, s, ctx: ctx)
            case "pick":
                if let from = e["from"] as? String, let to = e["to"] as? String,
                   let r = text.range(of: from, options: .backwards) {
                    text.replaceSubrange(r, with: to)
                }
            default:
                for k in ["text", "word", "to"] {
                    if let s = e[k] as? String, !s.isEmpty { fallback += (fallback.isEmpty ? "" : " ") + s }
                }
            }
        }
        close()
        self.blocks = blocks
        self.shared = shared
    }

    /// `ctx` is the tail of the document before the swiped word: line it up with what we
    /// have so far and replace everything after that point.
    static func merge(_ text: String, _ s: String, ctx: String) -> String {
        if text.isEmpty { return s }
        if ctx.isEmpty {
            // Started over in an empty field: a retry if what we had was a word or two.
            return text.split(separator: " ").count < 3 ? s : text + " ⏎ " + s
        }
        // Longest prefix of ctx found in text (short contexts must match in full).
        var n = min(ctx.count, 40)
        let least = min(4, ctx.count)
        while n >= least {
            let head = String(ctx.prefix(n))
            if let r = text.range(of: head, options: .backwards) {
                return String(text[..<r.lowerBound]) + s
            }
            n = n > least ? max(least, n / 2) : 0
        }
        return text + " … " + s
    }

    /// The log with only the chosen blocks' events (plus the always-kept ones), in order.
    public func filtered(keeping ids: Set<Int>) -> String {
        var keep = Set(shared)
        for b in blocks where ids.contains(b.id) { keep.formUnion(b.members) }
        return lines.indices.filter { keep.contains($0) }.map { String(lines[$0]) }.joined(separator: "\n") + "\n"
    }
}

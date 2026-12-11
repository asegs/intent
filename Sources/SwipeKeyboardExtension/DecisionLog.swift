import Foundation
import CoreGraphics

/// Append-only JSON-lines log of what the keyboard decided and how the user reacted,
/// stored in the extension's own container. Without Full Access a keyboard cannot share
/// files or use the pasteboard, so the log is exported by *typing it* into the current
/// text field (Settings → Export), e.g. into a note you then send. Past 3 MB the oldest half
/// is dropped, so it never grows beyond that.
///
/// Events (all have "e" = kind and "t" = unix time):
///   geo   key centers in key-width units (logged when the layout changes)
///   swipe gesture points (key-width units) + times (ms), detected pauses/corners, context
///         before (and after) the word, shape+freq pick, LLM-ranked candidates with their
///         score components, final word, LLM latency
///   pick  user replaced a swiped word with a suggestion
///   del   user deleted a swiped word with backspace right after swiping
///   retro the previous word was changed once the next word was known
///   undo  user undid a retro fix
///   bs    a run of backspaces (count, deleted text); bs_into: it reached a swiped word
///   block user blocked a word
final class DecisionLog {
    static let shared = DecisionLog()

    private let queue = DispatchQueue(label: "intent.log", qos: .utility)
    private let url: URL
    private let markerKey = "intent.log.exportedOffset"
    private let maxBytes = 3_000_000

    private init() {
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        url = dir.appendingPathComponent("decisions.jsonl")
    }

    func append(_ event: [String: Any]) {
        var e = event
        e["t"] = Int(Date().timeIntervalSince1970)
        var data = Data(Self.json(e).utf8)
        data.append(0x0A)
        queue.async { [url, maxBytes, markerKey] in
            let fm = FileManager.default
            if !fm.fileExists(atPath: url.path) { fm.createFile(atPath: url.path, contents: nil) }
            guard let h = try? FileHandle(forWritingTo: url) else { return }
            h.seekToEndOfFile()
            h.write(data)
            let size = h.offsetInFile
            try? h.close()
            if size > UInt64(maxBytes), let all = try? Data(contentsOf: url) {
                // Keep the newer half, starting at a line boundary.
                var cut = all.count / 2
                while cut < all.count, all[cut] != 0x0A { cut += 1 }
                let drop = min(all.count, cut + 1)
                try? all.suffix(from: drop).write(to: url)
                // Keep the export marker on the same event (or the start, if it was dropped).
                let marker = UserDefaults.standard.integer(forKey: markerKey)
                UserDefaults.standard.set(max(0, marker - drop), forKey: markerKey)
            }
        }
    }

    /// Compact JSON (sorted keys). Numbers keep at most 3 decimals: JSONSerialization would
    /// write 1.08 as 1.0800000000000001, which made the log twice as big.
    static func json(_ v: Any) -> String {
        if v is Bool, let b = v as? Bool, type(of: v) == Bool.self { return b ? "true" : "false" }
        switch v {
        case let x as Int: return String(x)
        case let x as Double: return number(x)
        case let x as Float: return number(Double(x))
        case let x as CGFloat: return number(Double(x))
        case let x as String: return string(x)
        case let x as [Any]: return "[" + x.map(json).joined(separator: ",") + "]"
        case let x as [String: Any]:
            return "{" + x.keys.sorted().map { string($0) + ":" + json(x[$0]!) }.joined(separator: ",") + "}"
        default: return "null"
        }
    }

    private static func number(_ x: Double) -> String {
        guard x.isFinite else { return "null" }
        if x == x.rounded(), abs(x) < 1e15 { return String(Int(x)) }
        var s = String(format: "%.3f", x)
        while s.hasSuffix("0") { s.removeLast() }
        if s.hasSuffix(".") { s.removeLast() }
        return s == "-0" ? "0" : s
    }

    private static func string(_ s: String) -> String {
        var out = "\""
        for u in s.unicodeScalars {
            switch u {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            default:
                if u.value < 0x20 { out += String(format: "\\u%04x", u.value) } else { out.unicodeScalars.append(u) }
            }
        }
        return out + "\""
    }

    /// Write the whole log (with a header line) to `url`, e.g. in the app group container so
    /// the Intent app can share it as a file. Returns the number of bytes written.
    /// The whole log with a header line in front.
    func contents(header: String) -> Data {
        queue.sync {
            var data = Data(header.utf8)
            if let all = try? Data(contentsOf: self.url) { data.append(all) }
            return data
        }
    }

    func save(to url: URL, header: String) throws -> Int {
        try queue.sync {
            var data = Data(header.utf8)
            if let all = try? Data(contentsOf: self.url) { data.append(all) }
            try data.write(to: url, options: .atomic)
            return data.count
        }
    }

    /// Text of events not yet exported (at most `limit` bytes, oldest first), and how many
    /// bytes remain after it. Advances the export marker.
    func exportChunk(limit: Int = 40_000) -> (text: String, events: Int, remainingBytes: Int) {
        queue.sync {
            guard let all = try? Data(contentsOf: url) else { return ("", 0, 0) }
            var start = UserDefaults.standard.integer(forKey: markerKey)
            if start > all.count { start = 0 }
            var end = min(all.count, start + limit)
            if end < all.count {
                while end > start, all[end - 1] != 0x0A { end -= 1 }
            }
            let chunk = all.subdata(in: start..<end)
            UserDefaults.standard.set(end, forKey: markerKey)
            let text = String(decoding: chunk, as: UTF8.self)
            let n = text.split(separator: "\n").count
            return (text, n, all.count - end)
        }
    }

    /// "123 KB" / "empty".
    var sizeDescription: String {
        queue.sync {
            let n = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0
            return n == 0 ? "empty" : n < 1000 ? "\(n) bytes" : "\(n / 1000) KB"
        }
    }

    /// Delete everything logged so far.
    func clear() {
        queue.sync {
            try? FileManager.default.removeItem(at: url)
            UserDefaults.standard.set(0, forKey: markerKey)
        }
    }

    /// Make the next export start from the beginning of the stored log.
    func rewindExport() {
        queue.sync { UserDefaults.standard.set(0, forKey: markerKey) }
    }
}

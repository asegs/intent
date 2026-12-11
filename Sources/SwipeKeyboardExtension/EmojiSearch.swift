import Foundation

/// Emoji search over official CLDR names (see EmojiData) plus a small
/// table of everyday aliases, e.g. "lol" -> 😂, "thanks" -> 🙏.
enum EmojiSearch {
    private struct Item {
        let emoji: String
        let words: [String]     // name words + aliases, lowercase
    }

    private static let aliases: [String: String] = [
        "😂": "lol haha laugh funny lmao", "🤣": "lol rofl lmao laugh", "😭": "cry sob sad tears",
        "😊": "happy smile blush", "😍": "love heart eyes crush", "🥰": "love hearts adore",
        "😘": "kiss love", "😎": "cool sunglasses", "🤔": "think hmm wonder", "🙄": "eyeroll whatever",
        "😴": "sleep tired zzz", "😡": "angry mad rage", "🤯": "mind blown shocked", "🥳": "party celebrate birthday",
        "😅": "phew nervous sweat", "😬": "awkward yikes grimace", "🥺": "please puppy eyes", "😢": "sad cry tear",
        "👍": "yes ok good like thumbs up agree", "👎": "no bad dislike thumbs down", "👌": "ok perfect",
        "🙏": "thanks thank you please pray", "👏": "clap applause bravo", "🙌": "yay hooray celebrate",
        "💪": "strong muscle flex gym", "👋": "hi hello bye wave", "🤝": "deal handshake agree",
        "❤️": "love heart red", "💔": "heartbreak broken sad", "🔥": "fire lit hot", "✨": "sparkle magic shiny",
        "🎉": "party celebrate congrats tada", "🎂": "birthday cake", "🎁": "gift present birthday",
        "💯": "hundred perfect 100 keep it", "✅": "done yes check ok", "❌": "no wrong cross",
        "👀": "eyes look see", "💀": "dead skull lol", "🤷": "shrug idk dunno", "🤦": "facepalm ugh",
        "☕️": "coffee tea morning", "🍕": "pizza food", "🍺": "beer drink cheers", "🍷": "wine drink",
        "🚗": "car drive", "✈️": "plane flight travel", "🏠": "home house", "💼": "work job office",
        "📱": "phone mobile", "💻": "laptop computer work", "⏰": "alarm clock time late", "💸": "money spend",
        "🐶": "dog puppy", "🐱": "cat kitty", "☀️": "sun sunny weather", "🌧": "rain weather", "❄️": "snow cold winter",
    ]

    private static func bare(_ e: String) -> String { e.replacingOccurrences(of: "\u{FE0F}", with: "") }

    private static let index: [Item] = {
        let aliasWords = Dictionary(aliases.map { (bare($0.key), $0.value) }, uniquingKeysWith: { a, b in a + " " + b })
        var seen = Set<String>()
        var items: [Item] = []
        for cat in EmojiData.categories {
            for (i, e) in cat.emojis.enumerated() where seen.insert(e).inserted {
                let name = i < cat.names.count ? cat.names[i] : ""
                var words = name.split(whereSeparator: { $0 == " " || $0 == ":" || $0 == "," || $0 == "-" }).map(String.init)
                if let a = aliasWords[bare(e)] { words += a.split(separator: " ").map(String.init) }
                items.append(Item(emoji: e, words: words))
            }
        }
        return items
    }()

    /// Emoji whose name/alias words start with every word of `query`, best matches first.
    static func search(_ query: String, limit: Int = 40) -> [String] {
        let terms = query.lowercased().split(separator: " ").map(String.init)
        guard !terms.isEmpty else { return [] }
        var scored: [(String, Int)] = []
        for (i, item) in index.enumerated() {
            var score = 0
            var ok = true
            for t in terms {
                if item.words.contains(t) { score += 3 }
                else if item.words.contains(where: { $0.hasPrefix(t) }) { score += 1 }
                else { ok = false; break }
            }
            if ok { scored.append((item.emoji, score * 10_000 - i)) }  // ties keep picker order
        }
        return scored.sorted { $0.1 > $1.1 }.prefix(limit).map(\.0)
    }
}

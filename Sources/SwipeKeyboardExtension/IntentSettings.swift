import Foundation
import KeyboardCore

/// Keyboard-local settings. Without Full Access the keyboard can't share storage with the
/// container app, so everything lives in the extension's own container:
///   - toggles: UserDefaults (extension domain)
///   - learned word boosts: Documents/learned-words.json  ({"word": zipfBoost, ...})
///   - tuning examples (real decisions, as feature vectors): Documents/training.json
///   - learned touch offsets per key: Documents/touch.json
///   - blocked words: UserDefaults "intent.blocked"
final class IntentSettings {
    static let shared = IntentSettings()

    /// Each pick of a word over the swiped one adds this (Zipf units: +0.25 ≈ 1.8x as common).
    static let boostStep = 0.25
    /// Learned boosts are capped (+1.0 = 10x as common) so a word can't take over.
    static let boostCap = 1.0

    private let d = UserDefaults.standard
    private let boostsURL: URL
    private(set) var boosts: [String: Double] = [:]

    /// Fit the scoring weights to the user's own decisions.
    var autoTune: Bool {
        get { d.object(forKey: "intent.autotune") as? Bool ?? true }
        set { d.set(newValue, forKey: "intent.autotune") }
    }

    /// Change the previous swiped word when the next one makes a different one far likelier.
    var retroFix: Bool {
        get { d.object(forKey: "intent.retro") as? Bool ?? true }
        set { d.set(newValue, forKey: "intent.retro") }
    }

    /// Learn where the user's finger lands on each key and match swipes against that.
    var learnTouch: Bool {
        get { d.object(forKey: "intent.touch") as? Bool ?? true }
        set { d.set(newValue, forKey: "intent.touch") }
    }

    /// Capitalize the first word of a sentence (shift turns on by itself).
    var autoCapitalize: Bool {
        get { d.object(forKey: "intent.autocap") as? Bool ?? true }
        set { d.set(newValue, forKey: "intent.autocap") }
    }

    var learnFromPicks: Bool {
        get { d.object(forKey: "intent.learn") as? Bool ?? true }
        set { d.set(newValue, forKey: "intent.learn") }
    }

    private init() {
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        boostsURL = dir.appendingPathComponent("learned-words.json")
        if let data = try? Data(contentsOf: boostsURL),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Double] {
            boosts = obj
        }
    }

    /// Returns the new boost for `word`, or nil if learning is off.
    @discardableResult
    func recordPick(_ word: String) -> Double? {
        guard learnFromPicks else { return nil }
        let k = word.lowercased()
        let v = min(Self.boostCap, (boosts[k] ?? 0) + Self.boostStep)
        boosts[k] = v
        save()
        return v
    }

    func clear(_ word: String) {
        boosts[word.lowercased()] = nil
        save()
    }

    func clearAll() {
        boosts = [:]
        save()
    }

    /// Words the user never wants offered (lowercase), in the order they were blocked.
    private(set) var blocked: [String] {
        get { d.stringArray(forKey: "intent.blocked") ?? [] }
        set { d.set(newValue, forKey: "intent.blocked") }
    }

    func block(_ word: String) {
        let k = word.lowercased()
        if !blocked.contains(k) { blocked.append(k) }
        boosts[k] = nil   // a learned boost would only fight the block
        save()
    }

    func unblock(_ word: String) { blocked.removeAll { $0 == word.lowercased() } }
    func unblockAll() { blocked = [] }

    /// The user's own words (as they type them, e.g. "Nordic", "RG6" is skipped: letters
    /// and apostrophes only), swipeable and completable like dictionary words.
    private(set) var userWords: [String] {
        get { d.stringArray(forKey: "intent.userWords") ?? [] }
        set { d.set(newValue, forKey: "intent.userWords") }
    }
    /// Typed words not in the dictionary, and how often: added on the second time.
    private var newWordCounts: [String: Int] {
        get { d.dictionary(forKey: "intent.newWordCounts") as? [String: Int] ?? [:] }
        set { d.set(newValue, forKey: "intent.newWordCounts") }
    }
    static let addAfter = 2

    /// A word the user tapped out that isn't in the dictionary. Returns true once it has
    /// been typed often enough to be added (and adds it).
    func noteNewWord(_ word: String) -> Bool {
        let k = word.lowercased()
        guard !userWords.contains(where: { $0.lowercased() == k }) else { return false }
        var c = newWordCounts
        c[k, default: 0] += 1
        if c.count > 500 { c = c.filter { $0.value > 1 } }   // forget one-off typos
        newWordCounts = c
        guard c[k]! >= Self.addAfter else { return false }
        addUserWord(word)
        return true
    }

    func addUserWord(_ word: String) {
        let k = word.lowercased()
        var w = userWords
        if let i = w.firstIndex(where: { $0.lowercased() == k }) { w[i] = word } else { w.append(word) }
        userWords = w
        var c = newWordCounts
        c[k] = nil
        newWordCounts = c
        unblock(k)
    }

    /// Groups of equivalents: words or phrases that mean the same to the keyboard ("OK", "ok").
    private(set) var links: [[String]] {
        get { (d.array(forKey: "intent.links") as? [[String]]) ?? [] }
        set { d.set(newValue, forKey: "intent.links") }
    }

    /// Link `a` and `b` (merging any groups either is already in).
    func link(_ a: String, _ b: String) {
        guard a != b else { return }
        var gs = links
        let hit = gs.indices.filter { gs[$0].contains(a) || gs[$0].contains(b) }
        var g = hit.flatMap { gs[$0] }
        for w in [a, b] where !g.contains(w) { g.append(w) }
        for i in hit.reversed() { gs.remove(at: i) }
        gs.append(g)
        links = gs
    }

    /// Every equivalent linked to `word`, itself included (`[word]` if it has no links).
    func group(of word: String) -> [String] {
        links.first { $0.contains(word) } ?? links.first { $0.contains { $0.lowercased() == word.lowercased() } } ?? [word]
    }

    /// Take `word` out of its group (the group goes once fewer than two are left).
    func removeLink(_ word: String) {
        var gs = links
        guard let i = gs.firstIndex(where: { $0.contains(word) }) else { return }
        gs[i].removeAll { $0 == word }
        if gs[i].count < 2 { gs.remove(at: i) }
        links = gs
    }

    func removeUserWord(_ word: String) {
        let k = word.lowercased()
        userWords.removeAll { $0.lowercased() == k }
        boosts[k] = nil
        save()
    }

    private func save() {
        if let data = try? JSONSerialization.data(withJSONObject: boosts, options: [.sortedKeys, .prettyPrinted]) {
            try? data.write(to: boostsURL, options: .atomic)
        }
    }
}

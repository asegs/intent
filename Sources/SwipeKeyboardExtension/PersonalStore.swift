import Foundation
import KeyboardCore

/// The user's own word and word-pair counts (PersonalModel), kept in the keyboard's own
/// container: Documents/personal.json. Main thread only.
final class PersonalStore {
    static let shared = PersonalStore()
    private let url: URL
    private(set) var model = PersonalModel()
    private var unsaved = 0

    private init() {
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        url = dir.appendingPathComponent("personal.json")
        if let data = try? Data(contentsOf: url), let m = try? JSONDecoder().decode(PersonalModel.self, from: data) {
            model = m
        }
    }

    /// A word that ended up in the text, after `before`.
    func observe(_ word: String, before: String) {
        model.observe(word, before: before)
        unsaved += 1
        if unsaved >= 20 { save() }
    }

    func flush() { if unsaved > 0 { save() } }

    func clear() {
        model = PersonalModel()
        save()
    }

    private func save() {
        unsaved = 0
        if let data = try? JSONEncoder().encode(model) { try? data.write(to: url, options: .atomic) }
    }
}

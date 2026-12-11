import Foundation
import KeyboardCore

/// The learned touch offsets (where this user's finger lands on each key), kept in the
/// keyboard's own container: Documents/touch.json. Main thread only.
final class TouchStore {
    static let shared = TouchStore()
    /// Hand the engine a new model this often (it rebuilds its word templates each time).
    static let applyEvery = 8

    private let url: URL
    private(set) var model = TouchModel()
    private var sinceApply = 0

    private init() {
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        url = dir.appendingPathComponent("touch.json")
        if let data = try? Data(contentsOf: url), let m = try? JSONDecoder().decode(TouchModel.self, from: data) {
            model = m
        }
    }

    /// Learn from one swipe of a known word; returns true when the engine should get the new model.
    func observe(path: [Pt], keys: String, centers: [Pt], trimmed: Double, weight: Double) -> Bool {
        model.observe(path: path, keys: keys, centers: centers, trimmed: trimmed, weight: weight)
        sinceApply += 1
        guard sinceApply >= Self.applyEvery else { return false }
        sinceApply = 0
        save()
        return true
    }

    /// Learn from the taps of one cleanly typed word (counts as one observation).
    func observeTaps(_ taps: [(Int, Pt)], centers: [Pt]) -> Bool {
        for (k, p) in taps { model.observeTap(key: k, at: p, centers: centers) }
        sinceApply += 1
        guard sinceApply >= Self.applyEvery else { return false }
        sinceApply = 0
        save()
        return true
    }

    func flush() { if sinceApply > 0 { save() } }

    func clear() {
        model = TouchModel()
        sinceApply = 0
        save()
    }

    private func save() {
        if let data = try? JSONEncoder().encode(model) { try? data.write(to: url, options: .atomic) }
    }
}

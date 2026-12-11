import Foundation
import KeyboardCore

/// The user's real decisions (candidates as feature vectors + what they ended up with),
/// kept in the keyboard's own container and used to fit the scoring weights on-device.
/// Thread-safety: use from one queue (the LLM queue).
final class TrainingStore {
    static let shared = TrainingStore()

    /// Oldest examples are dropped past this, so the fit follows the user's current habits.
    static let maxExamples = 1500
    /// Below this much evidence the defaults are kept (a few examples say little).
    static let minEvidence = 10.0
    /// Refit after this many new examples.
    static let refitEvery = 5

    private let url: URL
    private(set) var examples: [TrainingExample] = []
    private var sinceFit = 0
    private var dirty = false
    private(set) var lastFit: Calibrator.Fit?

    private init() {
        let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
        url = dir.appendingPathComponent("training.json")
        if let data = try? Data(contentsOf: url),
           let ex = try? JSONDecoder().decode([TrainingExample].self, from: data) {
            examples = ex
        }
    }

    /// Adds an example; returns true when it's time to refit.
    func add(_ e: TrainingExample) -> Bool {
        examples.append(e)
        if examples.count > Self.maxExamples { examples.removeFirst(examples.count - Self.maxExamples) }
        sinceFit += 1
        dirty = true
        // Written in batches (the file can be ~1 MB); flush() on the way out.
        if sinceFit >= Self.refitEvery { save(); return true }
        return false
    }

    func flush() { if dirty { save() } }

    func clear() {
        examples = []
        lastFit = nil
        sinceFit = 0
        save()
    }

    /// Fit and return the weights to use (defaults when there isn't enough evidence yet).
    func fit() -> (weights: ScoreWeights, fit: Calibrator.Fit?) {
        sinceFit = 0
        guard !examples.isEmpty else { lastFit = nil; return (.defaults, nil) }
        let f = Calibrator.fit(examples)
        lastFit = f
        return (f.evidence >= Self.minEvidence ? f.weights : .defaults, f)
    }

    var counts: (total: Int, corrections: Int) {
        (examples.count, examples.filter { $0.k != "kept" }.count)
    }

    private func save() {
        dirty = false
        if let data = try? JSONEncoder().encode(examples) { try? data.write(to: url, options: .atomic) }
    }
}

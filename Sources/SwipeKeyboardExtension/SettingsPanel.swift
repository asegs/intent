import KeyboardCore
import UIKit

/// In-keyboard settings: tuning, touch offsets, previous-word fix, log, learned words.
final class SettingsPanel: UIView {
    var onDone: (() -> Void)?
    var onAutoTune: ((Bool) -> Void)?
    var onResetTuning: (() -> Void)?
    var onLearn: ((Bool) -> Void)?
    var onRetro: ((Bool) -> Void)?
    var onAutoCap: ((Bool) -> Void)?
    var onClearCrashes: (() -> Void)?
    var onTouch: ((Bool) -> Void)?
    var onResetTouch: (() -> Void)?
    var onClearLog: (() -> Void)?
    var onExportLog: (() -> Void)?
    var onSaveLog: (() -> Void)?
    var onRemoveUserWord: ((String) -> Void)?
    var onUnblock: ((String) -> Void)?
    /// Start linking two words typed in the bar.
    var onStartLink: (() -> Void)?
    /// Open the card listing the equivalents linked to a word.
    var onEditLinks: ((String) -> Void)?
    var onUnblockAll: (() -> Void)?
    var onClearWord: ((String) -> Void)?
    var onClearAll: (() -> Void)?
    var onResetPersonal: (() -> Void)?

    var dark = false { didSet { applyColors() } }

    private let scroll = UIScrollView()
    private let stack = UIStackView()
    private let autoTuneSwitch = UISwitch()
    private let tuneStatus = UILabel()
    private let tuneWeights = UILabel()
    private let learnSwitch = UISwitch()
    private let retroSwitch = UISwitch()
    private let autoCapSwitch = UISwitch()
    private let crashStatus = UILabel()
    private let touchSwitch = UISwitch()
    private let touchStatus = UILabel()
    private let logStatus = UILabel()
    private let learnedHeader = UILabel()
    private let wordsStack = UIStackView()
    private let linksStack = UIStackView()
    private let linksHeader = UILabel()
    private let blockedHeader = UILabel()
    private let userHeader = UILabel()
    private let personalStatus = UILabel()
    private let userStack = UIStackView()
    private let blockedStack = UIStackView()
    private var labels: [UILabel] = []

    override init(frame: CGRect) {
        super.init(frame: frame)
        scroll.alwaysBounceVertical = true
        addSubview(scroll)
        stack.axis = .vertical
        stack.spacing = 6
        stack.isLayoutMarginsRelativeArrangement = true
        stack.layoutMargins = UIEdgeInsets(top: 6, left: 12, bottom: 12, right: 12)
        scroll.addSubview(stack)

        // Header
        let title = label("Intent settings", size: 15, bold: true)
        let done = button("Done") { [weak self] in self?.onDone?() }
        stack.addArrangedSubview(row([title, UIView(), done]))

        // Auto-tuning
        autoTuneSwitch.addTarget(self, action: #selector(autoTuneChanged), for: .valueChanged)
        stack.addArrangedSubview(row([label("Tune to how I swipe", size: 13), UIView(), autoTuneSwitch]))
        stack.addArrangedSubview(label("Learns how much to trust swipe shape, frequency, context and timing from the words you keep, pick, retype or undo.", size: 11, faint: true))
        for l in [tuneStatus, tuneWeights] {
            l.numberOfLines = 0
            labels.append(l)
        }
        tuneStatus.font = .systemFont(ofSize: 12)
        tuneWeights.font = .monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        tuneWeights.tag = 1
        stack.addArrangedSubview(tuneStatus)
        stack.addArrangedSubview(tuneWeights)
        stack.addArrangedSubview(row([UIView(), button("Reset tuning") { [weak self] in
            self?.confirm("Forget everything tuning has learned and go back to the default weights?", "Reset") { self?.onResetTuning?() }
        }]))

        // Touch offsets
        touchSwitch.addTarget(self, action: #selector(touchChanged), for: .valueChanged)
        stack.addArrangedSubview(row([label("Learn where I touch", size: 13), UIView(), touchSwitch]))
        stack.addArrangedSubview(label("Learns where your finger really lands on each key (e.g. a bit below the top row) and matches swipes against that.", size: 11, faint: true))
        touchStatus.numberOfLines = 0
        touchStatus.font = .systemFont(ofSize: 12)
        labels.append(touchStatus)
        stack.addArrangedSubview(touchStatus)
        stack.addArrangedSubview(row([UIView(), button("Reset touch") { [weak self] in
            self?.confirm("Forget where you touch each key and start learning again?", "Reset") { self?.onResetTouch?() }
        }]))

        // Auto-capitalization
        autoCapSwitch.addTarget(self, action: #selector(autoCapChanged), for: .valueChanged)
        stack.addArrangedSubview(row([label("Auto-capitalize", size: 13), UIView(), autoCapSwitch]))
        stack.addArrangedSubview(label("Turns shift on at the start of a sentence. Off: everything stays lowercase unless you tap shift.", size: 11, faint: true))

        // Previous-word fix
        retroSwitch.addTarget(self, action: #selector(retroChanged), for: .valueChanged)
        stack.addArrangedSubview(row([label("Fix previous word", size: 13), UIView(), retroSwitch]))
        stack.addArrangedSubview(label("Changes the word before the one you just swiped only when the pair makes far more sense (↺ in the bar undoes it).", size: 11, faint: true))

        // Decision log
        logStatus.font = .systemFont(ofSize: 13)
        labels.append(logStatus)
        logStatus.numberOfLines = 0
        stack.addArrangedSubview(row([logStatus, UIView(), button("Save log file") { [weak self] in self?.onSaveLog?() }]))
        stack.addArrangedSubview(row([UIView(), button("Export as text") { [weak self] in self?.onExportLog?() },
                                      button("Clear log") { [weak self] in self?.onClearLog?() }]))
        stack.addArrangedSubview(label("Save log file hands the whole log to the Intent app (needs Allow Full Access); open the app and tap Share. Export as text types it into the text field you're in instead, about 40 KB per tap. The log keeps the newest ~1.5–3 MB.", size: 11, faint: true))

        // Crashes
        crashStatus.font = .systemFont(ofSize: 12)
        crashStatus.numberOfLines = 0
        labels.append(crashStatus)
        stack.addArrangedSubview(row([label("Crashes", size: 13, bold: true), UIView(), button("Clear") { [weak self] in self?.onClearCrashes?() }]))
        stack.addArrangedSubview(crashStatus)
        stack.addArrangedSubview(label("Times the keyboard died while on screen (the newest 10), also in the log. “Killed by iOS” is usually memory or a slow start: that's when it switches back to another keyboard.", size: 11, faint: true))

        // The user's own words
        userHeader.font = .systemFont(ofSize: 13, weight: .semibold)
        labels.append(userHeader)
        stack.addArrangedSubview(userHeader)
        stack.addArrangedSubview(label("Words you tap out that aren't in the dictionary are added the second time you type them (or right away: tap ＋ in the bar just after typing one). Then they can be swiped.", size: 11, faint: true))
        userStack.axis = .vertical
        userStack.spacing = 2
        stack.addArrangedSubview(userStack)

        // Linked words
        linksHeader.font = .systemFont(ofSize: 13, weight: .semibold)
        labels.append(linksHeader)
        stack.addArrangedSubview(row([linksHeader, UIView(), button("Link two words…") { [weak self] in self?.onStartLink?() }]))
        stack.addArrangedSubview(label("Words that mean the same to you, like OK and ok, gonna and going to, or brb and be right back. When one is a candidate, the language model counts all its equivalents together, and it gets the best frequency and usage among them. It still types the word you swiped.", size: 11, faint: true))
        linksStack.axis = .vertical
        linksStack.spacing = 2
        stack.addArrangedSubview(linksStack)

        // Blocked words
        blockedHeader.font = .systemFont(ofSize: 13, weight: .semibold)
        labels.append(blockedHeader)
        stack.addArrangedSubview(row([blockedHeader, UIView(), button("Unblock all") { [weak self] in
            self?.confirm("Unblock every blocked word?", "Unblock all") { self?.onUnblockAll?() }
        }]))
        stack.addArrangedSubview(label("Hold a suggestion to block that word: it's never offered again (you can still tap it out).", size: 11, faint: true))
        blockedStack.axis = .vertical
        blockedStack.spacing = 2
        stack.addArrangedSubview(blockedStack)

        // Learning
        learnSwitch.addTarget(self, action: #selector(learnChanged), for: .valueChanged)
        stack.addArrangedSubview(row([label("Learn from my picks", size: 13), UIView(), learnSwitch]))
        stack.addArrangedSubview(label("Picking a different suggestion after a swipe makes that word a little more common (up to 10×). It also counts the words (and word pairs) you write, so the ones you use get a lift; tuning learns how much.", size: 11, faint: true))
        personalStatus.font = .systemFont(ofSize: 12)
        personalStatus.numberOfLines = 0
        labels.append(personalStatus)
        stack.addArrangedSubview(row([personalStatus, UIView(), button("Reset counts") { [weak self] in
            self?.confirm("Forget the counts of the words you write?", "Reset") { self?.onResetPersonal?() }
        }]))
        learnedHeader.font = .systemFont(ofSize: 13, weight: .semibold)
        labels.append(learnedHeader)
        stack.addArrangedSubview(row([learnedHeader, UIView(), button("Clear all") { [weak self] in
            self?.confirm("Forget all learned words?", "Clear all") { self?.onClearAll?() }
        }]))
        wordsStack.axis = .vertical
        wordsStack.spacing = 2
        stack.addArrangedSubview(wordsStack)
        applyColors()
    }

    required init?(coder: NSCoder) { fatalError() }

    override func layoutSubviews() {
        super.layoutSubviews()
        scroll.frame = bounds
        let size = stack.systemLayoutSizeFitting(CGSize(width: bounds.width, height: 0),
                                                 withHorizontalFittingPriority: .required, verticalFittingPriority: .fittingSizeLevel)
        stack.frame = CGRect(x: 0, y: 0, width: bounds.width, height: size.height)
        scroll.contentSize = stack.frame.size
    }

    func set(autoTune: Bool) { autoTuneSwitch.isOn = autoTune }

    /// `status`: one line about how much has been learned; `weights`: current vs default.
    func set(tuneStatus status: String, weights: String) {
        tuneStatus.text = status
        tuneWeights.text = weights
        setNeedsLayout()
    }

    func set(learn: Bool) { learnSwitch.isOn = learn }
    func set(retro: Bool) { retroSwitch.isOn = retro }
    func set(autoCap: Bool) { autoCapSwitch.isOn = autoCap }
    func set(crashes: [String]) {
        crashStatus.text = crashes.isEmpty ? "None recorded." : crashes.reversed().joined(separator: "\n")
        setNeedsLayout()
    }
    func set(touch: Bool, status: String) {
        touchSwitch.isOn = touch
        touchStatus.text = status
        setNeedsLayout()
    }
    func set(logStatus s: String) { logStatus.text = s }

    func set(boosts: [String: Double]) {
        labels.removeAll { $0.isDescendant(of: wordsStack) }
        wordsStack.arrangedSubviews.forEach { $0.removeFromSuperview() }
        learnedHeader.text = "Learned words (\(boosts.count))"
        let sorted = boosts.sorted { $0.value != $1.value ? $0.value > $1.value : $0.key < $1.key }
        if sorted.isEmpty {
            wordsStack.addArrangedSubview(label("none yet", size: 12, faint: true))
        }
        for (w, v) in sorted.prefix(200) {
            let name = label(w, size: 13)
            let amount = label(String(format: "+%.2f", v), size: 12, faint: true)
            let x = button("✕") { [weak self] in
                self?.confirm("Forget the learned boost for “\(w)”?", "Forget") { self?.onClearWord?(w) }
            }
            wordsStack.addArrangedSubview(row([name, UIView(), amount, x]))
        }
        setNeedsLayout()
    }

    func set(personal: String) { personalStatus.text = personal; setNeedsLayout() }

    func set(userWords: [String], links: [[String]] = []) {
        labels.removeAll { $0.isDescendant(of: userStack) }
        userStack.arrangedSubviews.forEach { $0.removeFromSuperview() }
        userHeader.text = "Your words (\(userWords.count))"
        if userWords.isEmpty { userStack.addArrangedSubview(label("none yet", size: 12, faint: true)) }
        for w in userWords.reversed() {
            let x = button("Remove") { [weak self] in
                self?.confirm("Remove “\(w)” from your words? It won't be swipeable any more.", "Remove") { self?.onRemoveUserWord?(w) }
            }
            let l = button("Link…") { [weak self] in self?.onEditLinks?(w) }
            // Show what it's linked to, if anything: "brb ≡ be right back".
            let g = links.first { $0.contains(w) } ?? []
            let name = g.count > 1 ? ([w] + g.filter { $0 != w }).joined(separator: " ≡ ") : w
            userStack.addArrangedSubview(row([label(name, size: 13), UIView(), l, x]))
        }
        setNeedsLayout()
    }

    func set(links: [[String]]) {
        labels.removeAll { $0.isDescendant(of: linksStack) }
        linksStack.arrangedSubviews.forEach { $0.removeFromSuperview() }
        linksHeader.text = "Linked words (\(links.count))"
        if links.isEmpty { linksStack.addArrangedSubview(label("none yet", size: 12, faint: true)) }
        for g in links.reversed() {
            let x = button("Edit…") { [weak self] in self?.onEditLinks?(g[0]) }
            linksStack.addArrangedSubview(row([label(g.joined(separator: " ≡ "), size: 13), UIView(), x]))
        }
        setNeedsLayout()
    }

    func set(blocked: [String]) {
        labels.removeAll { $0.isDescendant(of: blockedStack) }
        blockedStack.arrangedSubviews.forEach { $0.removeFromSuperview() }
        blockedHeader.text = "Blocked words (\(blocked.count))"
        if blocked.isEmpty { blockedStack.addArrangedSubview(label("none", size: 12, faint: true)) }
        for w in blocked.reversed() {
            let x = button("Unblock") { [weak self] in
                self?.confirm("Unblock “\(w)”? It can be suggested again.", "Unblock", destructive: false) { self?.onUnblock?(w) }
            }
            blockedStack.addArrangedSubview(row([label(w, size: 13), UIView(), x]))
        }
        setNeedsLayout()
    }

    private func confirm(_ message: String, _ action: String, destructive: Bool = true, _ then: @escaping () -> Void) {
        ConfirmOverlay.show(in: self, dark: dark, message: message, action: action, destructive: destructive, onConfirm: then)
    }

    @objc private func autoTuneChanged() { onAutoTune?(autoTuneSwitch.isOn) }

    @objc private func learnChanged() { onLearn?(learnSwitch.isOn) }
    @objc private func retroChanged() { onRetro?(retroSwitch.isOn) }
    @objc private func autoCapChanged() { onAutoCap?(autoCapSwitch.isOn) }
    @objc private func touchChanged() { onTouch?(touchSwitch.isOn) }

    private func applyColors() {
        backgroundColor = Palette.background(dark)
        for l in labels { l.textColor = (dark ? UIColor.white : .black).withAlphaComponent(l.tag == 1 ? 0.55 : 1) }
    }

    // MARK: Builders

    private func label(_ text: String, size: CGFloat, bold: Bool = false, faint: Bool = false) -> UILabel {
        let l = UILabel()
        l.text = text
        l.font = .systemFont(ofSize: size, weight: bold ? .semibold : .regular)
        l.numberOfLines = 0
        l.tag = faint ? 1 : 0
        l.textColor = dark ? .white : .black
        labels.append(l)
        return l
    }

    private func button(_ title: String, action: @escaping () -> Void) -> UIButton {
        let b = UIButton(type: .system, primaryAction: UIAction { _ in action() })
        b.setTitle(title, for: .normal)
        b.titleLabel?.font = .systemFont(ofSize: 14, weight: .medium)
        b.setContentHuggingPriority(.required, for: .horizontal)
        return b
    }

    private func row(_ views: [UIView]) -> UIStackView {
        let r = UIStackView(arrangedSubviews: views)
        r.axis = .horizontal
        r.alignment = .center
        r.spacing = 8
        return r
    }
}

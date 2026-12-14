import KeyboardCore
import UIKit

enum KeyKind: Equatable {
    case char(String)
    case shift, backspace, space, returnKey, globe
    case layer(KeyboardView.Layer)
}

struct Key {
    let kind: KeyKind
    var frame: CGRect
    var label: String
}

/// One candidate row in the debug panel. Percentages (0...1) are this word's share of
/// each signal across all candidates considered (softmax), not absolute confidences.
struct DebugRow {
    let word: String
    let current: Bool
    let total: Double
    let shape: Double
    let common: Double
    let llm: Double?
    let penalty: Double
    let offensive: Bool
    let abbreviation: Bool
}

/// One row of the debug panel's "next word" page: a prediction or completion and how the
/// LLM and frequency rated it. `values` are bar fills (0...1), `texts` what to print.
struct NextRow {
    let word: String
    let values: [Double?]
    let texts: [String]
}

protocol KeyboardViewDelegate: AnyObject {
    func keyboardView(_ v: KeyboardView, didTap key: KeyKind)
    func keyboardView(_ v: KeyboardView, didSwipe points: [CGPoint], times: [TimeInterval])
    func keyboardView(_ v: KeyboardView, didPickSuggestion index: Int)
    func keyboardView(_ v: KeyboardView, didPickEmoji emoji: String)
    /// Held a suggestion (or debug row): offer to block that word.
    func keyboardView(_ v: KeyboardView, didLongPressWord word: String)
    func keyboardViewDidTapInfo(_ v: KeyboardView)
    func keyboardView(_ v: KeyboardView, didPickDebugRow index: Int)
    func keyboardViewDidTapSettings(_ v: KeyboardView)
    func keyboardViewDidStartEmojiSearch(_ v: KeyboardView)
    func keyboardView(_ v: KeyboardView, didPickSearchResult emoji: String)
    func keyboardViewDidCancelEmojiSearch(_ v: KeyboardView)
}

/// Intent's colors: a very light purple-grey (and a deep purple-grey in dark mode).
enum Palette {
    static func background(_ dark: Bool) -> UIColor {
        dark ? UIColor(red: 0.15, green: 0.14, blue: 0.18, alpha: 1) : UIColor(red: 0.87, green: 0.85, blue: 0.91, alpha: 1)
    }
    static func key(_ dark: Bool) -> UIColor {
        dark ? UIColor(red: 0.39, green: 0.37, blue: 0.45, alpha: 1) : UIColor(red: 0.995, green: 0.99, blue: 1.0, alpha: 1)
    }
    static func specialKey(_ dark: Bool) -> UIColor {
        dark ? UIColor(red: 0.25, green: 0.24, blue: 0.30, alpha: 1) : UIColor(red: 0.73, green: 0.70, blue: 0.80, alpha: 1)
    }
}

/// Custom-drawn keyboard: one view, manual touch tracking so taps and swipes share a path.
final class KeyboardView: UIView, UIInputViewAudioFeedback {
    enum Layer { case letters, numbers, symbols, emoji }
    enum Shift { case off, on, locked }

    weak var delegate: KeyboardViewDelegate?

    var layer_: Layer = .letters {
        didSet {
            guard oldValue != layer_ else { return }
            emojiPanel.isHidden = layer_ != .emoji
            if layer_ == .emoji { emojiPanel.reload() }
            setNeedsLayout()
            setNeedsDisplay()
        }
    }
    var shift: Shift = .off { didSet { if oldValue != shift { relabel(); setNeedsDisplay() } } }
    var showGlobe = true { didSet { if oldValue != showGlobe { setNeedsLayout() } } }
    var returnLabel = "return" { didSet { relabel(); setNeedsDisplay() } }
    var dark = false { didSet { emojiPanel.dark = dark; settingsPanel.dark = dark; setNeedsDisplay() } }
    /// Suggestion strip contents; `boldIndex` marks the word currently in the text.
    var suggestions: [String] = [] { didSet { setNeedsDisplay() } }
    var boldIndex: Int? { didSet { setNeedsDisplay() } }
    /// Tiny "swipe · freq · llm" percentages under each suggestion (nil = none).
    var suggestionScores: [String?] = [] { didSet { setNeedsDisplay() } }
    /// Small line under the suggestions explaining what the keyboard just decided.
    var info: String? { didSet { setNeedsDisplay() } }

    /// Debug panel above the suggestions: top candidates and how each signal scored them.
    var debugEnabled = false { didSet { if oldValue != debugEnabled { setNeedsLayout(); setNeedsDisplay() } } }
    var debugRows: [DebugRow] = [] { didSet { setNeedsDisplay() } }
    var debugNote: String? { didSet { setNeedsDisplay() } }
    /// Debug page: 0 = how the last swipe was decided, 1 = what's predicted next. Swipe the
    /// panel sideways to switch.
    var debugPage = 0 { didSet { if oldValue != debugPage { setNeedsDisplay() } } }
    var nextRows: [NextRow] = [] { didSet { if debugPage == 1 { setNeedsDisplay() } } }
    var nextColumns: [String] = [] { didSet { if debugPage == 1 { setNeedsDisplay() } } }
    var nextNote: String? { didSet { if debugPage == 1 { setNeedsDisplay() } } }

    /// Settings panel shown over the key area.
    let settingsPanel = SettingsPanel()
    var showingSettings = false { didSet { settingsPanel.isHidden = !showingSettings } }
    /// Emoji search mode: letter keys type into this query; results replace the suggestions.
    var emojiSearchQuery: String? { didSet { setNeedsDisplay() } }
    var emojiResults: [String] = [] { didSet { setNeedsDisplay() } }
    /// Set while the search box is used to type something else (linking words): drawn in
    /// place of the 🔍, with the box across the whole bar and no emoji results.
    var queryPrompt: String? { didSet { setNeedsDisplay() } }
    private var resultFrames: [CGRect] = []
    private var queryFrame: CGRect = .zero
    private var gearFrame: CGRect = .zero

    static let suggestionHeight: CGFloat = 38
    static let infoHeight: CGFloat = 16
    static var barHeight: CGFloat { suggestionHeight + infoHeight }
    static let rowHeight: CGFloat = 54
    static let debugHeaderHeight: CGFloat = 26
    static let debugRowHeight: CGFloat = 18
    static let debugRowCount = 5
    static var debugHeight: CGFloat { debugHeaderHeight + CGFloat(debugRowCount) * debugRowHeight + 4 }
    static func totalHeight(debug: Bool) -> CGFloat { (debug ? debugHeight : 0) + barHeight + 4 * rowHeight + 6 }

    /// The panel is drawn only when iOS actually gave the keyboard the room for it: if it
    /// kept the shorter height, the keys stay whole and the controller asks again.
    var debugShown: Bool { debugEnabled && (bounds.height == 0 || bounds.height >= Self.totalHeight(debug: true) - 1) }
    private var barTop: CGFloat { debugShown ? Self.debugHeight : 0 }
    private var keysTop: CGFloat { barTop + Self.barHeight }

    private var keys: [Key] = []
    private var suggestionFrames: [CGRect] = []
    private var pressed: Int?
    private let trail = CAShapeLayer()
    private let emojiPanel = EmojiPanel()

    // Touch tracking
    private var activeTouch: UITouch?
    private var startPoint: CGPoint = .zero
    private var startKey: Int?
    private var points: [CGPoint] = []
    private var times: [TimeInterval] = []
    private var swiping = false
    private var repeatTimer: Timer?
    private var barTouch: UITouch?
    /// When a key touch last began or ended (touch timestamps).
    private var lastKeyTime: TimeInterval = 0
    /// Touches on the debug panel or info line this soon after a key are ignored.
    static let strayTouchWindow: TimeInterval = 0.5
    private var barTimer: Timer?
    private var barLongPressed = false
    private var barStart: CGPoint = .zero
    /// Touch-down point of the tap being reported (for learning where the user touches keys).
    private(set) var lastTapPoint: CGPoint?

    var enableInputClicksWhenVisible: Bool { true }

    override init(frame: CGRect) {
        super.init(frame: frame)
        isMultipleTouchEnabled = true
        contentMode = .redraw
        trail.fillColor = nil
        trail.lineWidth = 7
        trail.lineCap = .round
        trail.lineJoin = .round
        trail.strokeColor = UIColor(red: 0.52, green: 0.42, blue: 0.86, alpha: 0.55).cgColor
        layer.addSublayer(trail)
        emojiPanel.isHidden = true
        emojiPanel.onPick = { [weak self] e in
            guard let self else { return }
            self.delegate?.keyboardView(self, didPickEmoji: e)
        }
        emojiPanel.onSearch = { [weak self] in
            guard let self else { return }
            self.delegate?.keyboardViewDidStartEmojiSearch(self)
        }
        addSubview(emojiPanel)
        settingsPanel.isHidden = true
        addSubview(settingsPanel)
    }

    required init?(coder: NSCoder) { fatalError() }

    // MARK: Layout

    override func layoutSubviews() {
        super.layoutSubviews()
        buildKeys()
        trail.frame = bounds
        emojiPanel.frame = CGRect(x: 0, y: keysTop, width: bounds.width, height: 3 * Self.rowHeight)
        settingsPanel.frame = CGRect(x: 0, y: keysTop, width: bounds.width, height: bounds.height - keysTop)
        setNeedsDisplay()
    }

    private func buildKeys() {
        let W = bounds.width
        let pad: CGFloat = 3, gap: CGFloat = 6
        let unit = (W - 2 * pad) / 10
        let top = keysTop
        var ks: [Key] = []
        func add(_ kind: KeyKind, _ label: String, x: CGFloat, w: CGFloat, row: Int) {
            let r = CGRect(x: pad + x + gap / 2, y: top + CGFloat(row) * Self.rowHeight + 5,
                           width: w - gap, height: Self.rowHeight - 10)
            ks.append(Key(kind: kind, frame: r, label: label))
        }
        func charRow(_ s: [String], row: Int, x0: CGFloat, w: CGFloat? = nil) {
            for (i, c) in s.enumerated() { add(.char(c), c, x: x0 + CGFloat(i) * (w ?? unit), w: w ?? unit, row: row) }
        }
        switch layer_ {
        case .letters:
            charRow("qwertyuiop".map(String.init), row: 0, x0: 0)
            charRow("asdfghjkl".map(String.init), row: 1, x0: unit / 2)
            add(.shift, "⇧", x: 0, w: unit * 1.5, row: 2)
            charRow("zxcvbnm".map(String.init), row: 2, x0: unit * 1.5)
            add(.backspace, "⌫", x: unit * 8.5, w: unit * 1.5, row: 2)
        case .numbers, .symbols:
            let r0 = layer_ == .numbers ? "1234567890" : "[]{}#%^*+="
            let r1 = layer_ == .numbers ? ["-", "/", ":", ";", "(", ")", "$", "&", "@", "\""] : ["_", "\\", "|", "~", "<", ">", "€", "£", "¥", "•"]
            charRow(r0.map(String.init), row: 0, x0: 0)
            charRow(r1, row: 1, x0: 0)
            add(.layer(layer_ == .numbers ? .symbols : .numbers), layer_ == .numbers ? "#+=" : "123", x: 0, w: unit * 1.5, row: 2)
            charRow([".", ",", "?", "!", "'"], row: 2, x0: unit * 1.5, w: unit * 1.4)
            add(.backspace, "⌫", x: unit * 8.5, w: unit * 1.5, row: 2)
        case .emoji:
            break  // rows 0-2 are the emoji panel
        }
        if layer_ == .emoji {
            add(.layer(.letters), "ABC", x: 0, w: unit * 1.5, row: 3)
            add(.space, "space", x: unit * 1.5, w: unit * 7, row: 3)
            add(.backspace, "⌫", x: unit * 8.5, w: unit * 1.5, row: 3)
        } else {
            var x: CGFloat = 0
            add(.layer(layer_ == .letters ? .numbers : .letters), layer_ == .letters ? "123" : "ABC", x: x, w: unit * 1.25, row: 3)
            x += unit * 1.25
            if showGlobe { add(.globe, "🌐", x: x, w: unit * 1.1, row: 3); x += unit * 1.1 }
            add(.layer(.emoji), "😀", x: x, w: unit * 1.1, row: 3)
            x += unit * 1.1
            let retW = unit * 2.0
            add(.space, "space", x: x, w: 10 * unit - x - retW, row: 3)
            add(.returnKey, returnLabel, x: 10 * unit - retW, w: retW, row: 3)
        }
        keys = ks
        relabel()

        let sw = W / 3
        suggestionFrames = (0..<3).map { CGRect(x: CGFloat($0) * sw, y: barTop, width: sw, height: Self.suggestionHeight) }
    }

    private func relabel() {
        for i in keys.indices {
            switch keys[i].kind {
            case .char(let c) where layer_ == .letters: keys[i].label = shift == .off ? c : c.uppercased()
            case .returnKey: keys[i].label = returnLabel
            case .shift: keys[i].label = shift == .locked ? "⇪" : "⇧"
            default: break
            }
        }
    }

    /// Letter key centers in view coordinates, for the swipe decoder.
    func letterGeometry() -> KeyGeometry? {
        guard layer_ == .letters else { return nil }
        var c = [Pt](repeating: Pt(0, 0), count: 26)
        var w: CGFloat = 0
        for k in keys {
            if case .char(let s) = k.kind, let a = s.unicodeScalars.first, a.value >= 97, a.value <= 122 {
                c[Int(a.value) - 97] = Pt(Double(k.frame.midX), Double(k.frame.midY))
                w = k.frame.width + 6
            }
        }
        return w > 0 ? KeyGeometry(centers: c, keyWidth: Double(w)) : nil
    }

    private func keyIndex(at p: CGPoint) -> Int? {
        if let i = keys.firstIndex(where: { $0.frame.insetBy(dx: -3.01, dy: -5.01).contains(p) }) { return i }
        guard p.y > keysTop else { return nil }
        return keys.indices.min { hypot(keys[$0].frame.midX - p.x, keys[$0].frame.midY - p.y) < hypot(keys[$1].frame.midX - p.x, keys[$1].frame.midY - p.y) }
    }

    // MARK: Drawing

    override func draw(_ rect: CGRect) {
        let bg = Palette.background(dark)
        let keyBG = Palette.key(dark)
        let specialBG = Palette.specialKey(dark)
        let fg: UIColor = dark ? .white : .black
        bg.setFill()
        UIRectFill(bounds)

        // Suggestion strip
        let para = NSMutableParagraphStyle()
        para.alignment = .center
        para.lineBreakMode = .byTruncatingMiddle
        resultFrames = []
        if let q = emojiSearchQuery {
            drawSearchBar(query: q, fg: fg)
        } else {
        for (i, f) in suggestionFrames.enumerated() {
            if i > 0 {
                fg.withAlphaComponent(0.2).setFill()
                UIRectFillUsingBlendMode(CGRect(x: f.minX, y: f.minY + 9, width: 1, height: f.height - 18), .normal)
            }
            guard i < suggestions.count else { continue }
            let font = i == boldIndex ? UIFont.systemFont(ofSize: 17, weight: .semibold) : UIFont.systemFont(ofSize: 17)
            let s = suggestions[i] as NSString
            let attrs: [NSAttributedString.Key: Any] = [.font: font, .foregroundColor: fg, .paragraphStyle: para]
            let h = s.size(withAttributes: attrs).height
            if i < suggestionScores.count, let sc = suggestionScores[i] {
                s.draw(in: CGRect(x: f.minX + 4, y: f.minY + 3, width: f.width - 8, height: h), withAttributes: attrs)
                let tiny: [NSAttributedString.Key: Any] = [
                    .font: UIFont.monospacedDigitSystemFont(ofSize: 9, weight: .regular),
                    .foregroundColor: fg.withAlphaComponent(0.5), .paragraphStyle: para,
                ]
                (sc as NSString).draw(in: CGRect(x: f.minX + 2, y: f.maxY - 13, width: f.width - 4, height: 11), withAttributes: tiny)
            } else {
                s.draw(in: CGRect(x: f.minX + 4, y: f.midY - h / 2, width: f.width - 8, height: h), withAttributes: attrs)
            }
        }
        }
        if let info {
            let ip = NSMutableParagraphStyle()
            ip.alignment = .center
            ip.lineBreakMode = .byTruncatingTail
            let attrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.monospacedDigitSystemFont(ofSize: 10.5, weight: .regular),
                .foregroundColor: fg.withAlphaComponent(0.55), .paragraphStyle: ip,
            ]
            (info as NSString).draw(in: CGRect(x: 6, y: barTop + Self.suggestionHeight, width: bounds.width - 44, height: Self.infoHeight), withAttributes: attrs)
        }
        gearFrame = CGRect(x: bounds.width - 44, y: barTop + Self.suggestionHeight - 4, width: 44, height: Self.infoHeight + 4)
        ("⚙︎" as NSString).draw(in: CGRect(x: gearFrame.minX, y: barTop + Self.suggestionHeight - 1, width: 38, height: Self.infoHeight), withAttributes: [
            .font: UIFont.systemFont(ofSize: 13), .foregroundColor: fg.withAlphaComponent(0.6), .paragraphStyle: para,
        ])
        if debugShown { drawDebug(fg: fg) }

        for (i, k) in keys.enumerated() {
            var special = true
            if case .char = k.kind { special = false }
            if case .space = k.kind { special = false }
            if case .shift = k.kind, shift != .off { special = false }
            var color = special ? specialBG : keyBG
            if i == pressed { color = special ? keyBG : specialBG }
            UIColor.black.withAlphaComponent(0.3).setFill()
            UIBezierPath(roundedRect: k.frame.offsetBy(dx: 0, dy: 1), cornerRadius: 5).fill()
            color.setFill()
            UIBezierPath(roundedRect: k.frame, cornerRadius: 5).fill()
            let size: CGFloat
            switch k.kind {
            case .char: size = layer_ == .letters ? 23 : 21
            case .space, .returnKey: size = 15
            case .layer(let l): size = l == .emoji ? 20 : 15
            default: size = 20
            }
            let attrs: [NSAttributedString.Key: Any] = [.font: UIFont.systemFont(ofSize: size), .foregroundColor: fg, .paragraphStyle: para]
            if k.kind == .space {
                // Just a faint "(Intent)", so it's clear which keyboard is active.
                let label = NSAttributedString(string: "(Intent)", attributes: [
                    .font: UIFont.systemFont(ofSize: 13), .foregroundColor: fg.withAlphaComponent(0.3), .paragraphStyle: para,
                ])
                let h = label.size().height
                label.draw(in: CGRect(x: k.frame.minX, y: k.frame.midY - h / 2, width: k.frame.width, height: h))
                continue
            }
            let s = k.label as NSString
            let h = s.size(withAttributes: attrs).height
            s.draw(in: CGRect(x: k.frame.minX, y: k.frame.midY - h / 2, width: k.frame.width, height: h), withAttributes: attrs)
        }
    }

    private func drawSearchBar(query: String, fg: UIColor) {
        let W = bounds.width
        let boxW = queryPrompt == nil ? W * 0.34 : emojiResults.isEmpty ? W - 8 : W * 0.42
        queryFrame = CGRect(x: 4, y: barTop + 4, width: boxW, height: Self.suggestionHeight - 8)
        fg.withAlphaComponent(0.1).setFill()
        UIBezierPath(roundedRect: queryFrame, cornerRadius: 8).fill()
        let left = NSMutableParagraphStyle()
        left.lineBreakMode = .byTruncatingHead
        if let prompt = queryPrompt {
            let shown = prompt + (query.isEmpty ? "…" : query + "▏")
            (shown as NSString).draw(in: queryFrame.insetBy(dx: 8, dy: 7), withAttributes: [
                .font: UIFont.systemFont(ofSize: 15), .foregroundColor: fg, .paragraphStyle: left,
            ])
            // Word candidates (for linking), most common first, as many as fit; each shows
            // its last word (a phrase's earlier words are already in the box).
            let font = UIFont.systemFont(ofSize: 15)
            var x = queryFrame.maxX + 2
            for e in emojiResults {
                let shown = String(e.split(separator: " ").last ?? Substring(e)) as NSString
                let w = max(36, shown.size(withAttributes: [.font: font]).width + 16)
                guard x + w <= W else { break }
                let f = CGRect(x: x, y: barTop + 2, width: w, height: Self.suggestionHeight - 4)
                let h = shown.size(withAttributes: [.font: font]).height
                let c = NSMutableParagraphStyle()
                c.alignment = .center
                shown.draw(in: CGRect(x: f.minX, y: f.midY - h / 2, width: f.width, height: h), withAttributes: [
                    .font: font, .foregroundColor: fg, .paragraphStyle: c,
                ])
                resultFrames.append(f)
                x += w
            }
            return
        }
        let shown = query.isEmpty ? "search emoji" : query + "▏"
        (("🔍 " + shown) as NSString).draw(in: queryFrame.insetBy(dx: 6, dy: 7), withAttributes: [
            .font: UIFont.systemFont(ofSize: 15), .foregroundColor: fg.withAlphaComponent(query.isEmpty ? 0.45 : 1), .paragraphStyle: left,
        ])
        var x = queryFrame.maxX + 4
        let cell: CGFloat = 36
        if emojiResults.isEmpty, !query.isEmpty {
            ("no matches" as NSString).draw(in: CGRect(x: x + 6, y: barTop + 11, width: W - x, height: 18), withAttributes: [
                .font: UIFont.systemFont(ofSize: 14), .foregroundColor: fg.withAlphaComponent(0.45),
            ])
        }
        for e in emojiResults where x + cell <= W {
            let f = CGRect(x: x, y: barTop + 2, width: cell, height: Self.suggestionHeight - 4)
            (e as NSString).draw(in: f.insetBy(dx: 2, dy: 3), withAttributes: [.font: UIFont.systemFont(ofSize: 26)])
            resultFrames.append(f)
            x += cell
        }
    }

    private func drawDebug(fg: UIColor) {
        let W = bounds.width
        let small = UIFont.monospacedDigitSystemFont(ofSize: 10, weight: .regular)
        let center = NSMutableParagraphStyle()
        center.alignment = .center
        let left = NSMutableParagraphStyle()
        left.alignment = .left
        left.lineBreakMode = .byTruncatingTail
        let right = NSMutableParagraphStyle()
        right.alignment = .right
        // Opaque backing in the keyboard's own colors. (UIRectFill *copies* pixels, alpha
        // included: a translucent fill with it punches a hole to the black window behind,
        // which is what made this panel black with black text in light mode.)
        Palette.background(dark).setFill()
        UIRectFill(CGRect(x: 0, y: 0, width: W, height: Self.debugHeight))
        fg.withAlphaComponent(0.05).setFill()
        UIRectFillUsingBlendMode(CGRect(x: 0, y: 0, width: W, height: Self.debugHeight), .normal)
        let faint = fg.withAlphaComponent(0.5)

        // Rows to draw, whichever page.
        struct Row { let word: String; let bold: Bool; let values: [Double?]; let texts: [String?] }
        let palette: [UIColor] = [.systemBlue, .systemOrange, .systemGreen, .systemPurple]
        var cols: [(String, UIColor)]
        var rows: [Row]
        let note: String
        if debugPage == 0 {
            cols = [("total", palette[0]), ("swipe", palette[1]), ("common", palette[2]), ("llm", palette[3])]
            rows = debugRows.prefix(Self.debugRowCount).map { r in
                var label = r.word
                if r.offensive { label += " ⚑" }
                if r.abbreviation { label += " ᵃᵇ" }
                // Points lost outside the columns (retry penalty for a word just deleted here,
                // offensive / abbreviation penalties), so a row that "wins on paper" can lose.
                if r.penalty > 0.05 { label += String(format: " −%.1f", r.penalty) }
                return Row(word: label, bold: r.current, values: [r.total, r.shape, r.common, r.llm], texts: [nil, nil, nil, nil])
            }
            note = debugNote ?? (debugRows.isEmpty ? "last swipe: swipe a word to see its candidates" : "last swipe (share of each signal)")
        } else {
            let colors = [palette[0], palette[3], palette[2], palette[1]]
            cols = nextColumns.enumerated().map { ($0.element, colors[$0.offset % colors.count]) }
            rows = nextRows.prefix(Self.debugRowCount).map { Row(word: $0.word, bold: false, values: $0.values, texts: $0.texts.map { Optional($0) }) }
            note = nextNote ?? "next word: nothing predicted yet"
        }
        let wordW = W * 0.27
        let colW = (W - wordW - 8) / CGFloat(max(1, cols.count))
        let head: [NSAttributedString.Key: Any] = [.font: small, .foregroundColor: faint, .paragraphStyle: center]
        (note as NSString).draw(in: CGRect(x: 8, y: 1, width: W - 60, height: 12), withAttributes:
            [.font: small, .foregroundColor: faint, .paragraphStyle: left])
        // Page dots: swipe the panel sideways to switch.
        ((debugPage == 0 ? "● ○ ›" : "‹ ○ ●") as NSString).draw(in: CGRect(x: W - 50, y: 1, width: 44, height: 12), withAttributes:
            [.font: small, .foregroundColor: faint, .paragraphStyle: right])
        // Column titles on their own line under the note.
        if !rows.isEmpty {
            for (j, c) in cols.enumerated() {
                (c.0 as NSString).draw(in: CGRect(x: 4 + wordW + CGFloat(j) * colW, y: 13, width: colW, height: 12), withAttributes: head)
            }
        }
        for (i, r) in rows.enumerated() {
            let y = Self.debugHeaderHeight + CGFloat(i) * Self.debugRowHeight
            let wf = UIFont.systemFont(ofSize: 12, weight: r.bold ? .bold : .regular)
            (r.word as NSString).draw(in: CGRect(x: 8, y: y + 2, width: wordW - 4, height: 15), withAttributes:
                [.font: wf, .foregroundColor: fg, .paragraphStyle: left])
            for (j, v) in r.values.enumerated() where j < cols.count {
                let x = 4 + wordW + CGFloat(j) * colW
                let cell = CGRect(x: x + 3, y: y + 3, width: colW - 6, height: Self.debugRowHeight - 5)
                cols[j].1.withAlphaComponent(0.12).setFill()
                UIBezierPath(roundedRect: cell, cornerRadius: 2).fill()
                var text: String
                if let v {
                    cols[j].1.withAlphaComponent(0.45).setFill()
                    UIBezierPath(roundedRect: CGRect(x: cell.minX, y: cell.minY, width: cell.width * CGFloat(max(0, min(1, v))), height: cell.height), cornerRadius: 2).fill()
                    text = v >= 0.995 ? "100%" : v < 0.005 ? "<1%" : String(format: "%.0f%%", v * 100)
                } else {
                    text = "…"
                }
                if j < r.texts.count, let t = r.texts[j] { text = t }
                (text as NSString).draw(in: CGRect(x: cell.minX, y: cell.minY, width: cell.width, height: cell.height), withAttributes:
                    [.font: small, .foregroundColor: fg, .paragraphStyle: center])
            }
        }
    }

    // MARK: Touches

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        for t in touches {
            let p = t.location(in: self)
            if p.y < keysTop {
                // The debug panel and the info line sit right by the keys: a touch there just
                // after typing is a stray keystroke, not a tap on them.
                let nearKeys = p.y < barTop || (p.y >= barTop + Self.suggestionHeight && p.x < gearFrame.minX)
                if nearKeys, t.timestamp - lastKeyTime < Self.strayTouchWindow { continue }
                // Tap = pick a suggestion (on release); hold = offer to block that word.
                barTouch = t
                barStart = p
                barLongPressed = false
                barTimer?.invalidate()
                barTimer = Timer.scheduledTimer(withTimeInterval: 0.6, repeats: false) { [weak self] _ in
                    guard let self, let word = self.word(at: p) else { return }
                    self.barLongPressed = true
                    self.delegate?.keyboardView(self, didLongPressWord: word)
                }
                continue
            }
            lastKeyTime = t.timestamp
            // Fast typists overlap touches: commit the previous one as a tap.
            if activeTouch != nil { finish(commit: true) }
            activeTouch = t
            startPoint = p
            points = [p]
            times = [t.timestamp]
            swiping = false
            startKey = keyIndex(at: p)
            pressed = startKey
            setNeedsDisplay()
            if let i = startKey, keys[i].kind == .backspace {
                UIDevice.current.playInputClick()
                delegate?.keyboardView(self, didTap: .backspace)
                repeatTimer = Timer.scheduledTimer(withTimeInterval: 0.45, repeats: false) { [weak self] _ in
                    self?.repeatTimer = Timer.scheduledTimer(withTimeInterval: 0.08, repeats: true) { [weak self] _ in
                        guard let self else { return }
                        self.delegate?.keyboardView(self, didTap: .backspace)
                    }
                }
            }
        }
    }

    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        if let b = barTouch, touches.contains(b) {
            let p = b.location(in: self)
            // Moving is not holding: no block popup.
            if hypot(p.x - barStart.x, p.y - barStart.y) > 12 { barTimer?.invalidate() }
        }
        guard let t = activeTouch, touches.contains(t) else { return }
        // Coalesced touches: every sample the hardware saw (up to 240 Hz), with timestamps,
        // so the decoder can tell where the finger slowed down or stalled.
        for c in event?.coalescedTouches(for: t) ?? [t] {
            points.append(c.location(in: self))
            times.append(c.timestamp)
        }
        let p = points.last ?? t.location(in: self)
        if !swiping, layer_ == .letters, let i = startKey, case .char = keys[i].kind,
           hypot(p.x - startPoint.x, p.y - startPoint.y) > keys[i].frame.width * 0.6 {
            swiping = true
            pressed = nil
            setNeedsDisplay()
        }
        if swiping {
            let path = UIBezierPath()
            path.move(to: points[0])
            for q in points.dropFirst() { path.addLine(to: q) }
            CATransaction.begin()
            CATransaction.setDisableActions(true)
            trail.path = path.cgPath
            trail.opacity = 1
            CATransaction.commit()
        }
    }

    /// The suggestion or debug-row word under a point in the bar, if any.
    private func word(at p: CGPoint) -> String? {
        if p.y < barTop {
            let row = Int((p.y - Self.debugHeaderHeight) / Self.debugRowHeight)
            guard p.y >= Self.debugHeaderHeight, row >= 0 else { return nil }
            if debugPage == 1 { return row < nextRows.count ? nextRows[row].word : nil }
            return row < debugRows.count ? debugRows[row].word : nil
        }
        guard emojiSearchQuery == nil, p.y < barTop + Self.suggestionHeight,
              let i = suggestionFrames.firstIndex(where: { $0.minX <= p.x && p.x < $0.maxX }), i < suggestions.count
        else { return nil }
        let w = suggestions[i]
        return w.isEmpty || w.hasPrefix("↺") || w.hasPrefix("＋") ? nil : w
    }

    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        if let b = barTouch, touches.contains(b) {
            barTimer?.invalidate()
            barTouch = nil
            let p = b.location(in: self)
            let dx = p.x - barStart.x, dy = p.y - barStart.y
            if !barLongPressed, debugShown, barStart.y < barTop, abs(dx) > 30, abs(dx) > abs(dy) {
                // Sideways swipe on the debug panel: switch page.
                debugPage = dx < 0 ? 1 : 0
            } else if !barLongPressed, hypot(dx, dy) > 12 {
                // Dragged off: not a tap.
            } else if !barLongPressed {
                if p.y < barTop {
                    let row = Int((p.y - Self.debugHeaderHeight) / Self.debugRowHeight)
                    if debugPage == 0, p.y >= Self.debugHeaderHeight, row >= 0, row < debugRows.count {
                        delegate?.keyboardView(self, didPickDebugRow: row)
                    }
                } else if p.y < barTop + Self.suggestionHeight {
                    if emojiSearchQuery != nil {
                        if queryFrame.contains(p) {
                            delegate?.keyboardViewDidCancelEmojiSearch(self)
                        } else if let i = resultFrames.firstIndex(where: { $0.minX <= p.x && p.x < $0.maxX }) {
                            delegate?.keyboardView(self, didPickSearchResult: emojiResults[i])
                        }
                    } else if let i = suggestionFrames.firstIndex(where: { $0.minX <= p.x && p.x < $0.maxX }), i < suggestions.count {
                        delegate?.keyboardView(self, didPickSuggestion: i)
                    }
                } else if p.y < keysTop {
                    if p.x >= gearFrame.minX {
                        delegate?.keyboardViewDidTapSettings(self)
                    } else {
                        delegate?.keyboardViewDidTapInfo(self)
                    }
                }
            }
        }
        guard let t = activeTouch, touches.contains(t) else { return }
        lastKeyTime = t.timestamp
        points.append(t.location(in: self))
        times.append(t.timestamp)
        finish(commit: true)
    }

    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {
        if let b = barTouch, touches.contains(b) { barTimer?.invalidate(); barTouch = nil }
        guard let t = activeTouch, touches.contains(t) else { return }
        finish(commit: false)
    }

    private func finish(commit: Bool) {
        repeatTimer?.invalidate()
        repeatTimer = nil
        defer {
            activeTouch = nil
            pressed = nil
            setNeedsDisplay()
        }
        if swiping {
            let fade = CABasicAnimation(keyPath: "opacity")
            fade.fromValue = 1
            fade.toValue = 0
            fade.duration = 0.25
            trail.add(fade, forKey: "fade")
            trail.opacity = 0
            if commit { delegate?.keyboardView(self, didSwipe: points, times: times) }
            swiping = false
            return
        }
        guard commit, let i = startKey, keys[i].kind != .backspace else { return }
        UIDevice.current.playInputClick()
        lastTapPoint = startPoint
        delegate?.keyboardView(self, didTap: keys[i].kind)
    }
}

import UIKit

/// A card over the settings panel listing the words linked to one word: each, in a bordered
/// chip, can be removed with its small ×, and "Add" types a new one in the bar. Like ConfirmOverlay it
/// covers its host and swallows touches; tapping outside the card closes it.
final class LinkEditor: UIView {
    private var onClose: (() -> Void)?

    /// `group`: every word linked to `word` (including it; just `[word]` if none yet).
    static func show(in host: UIView, dark: Bool, word: String, group: [String],
                     onRemove: @escaping (String) -> Void, onAdd: @escaping () -> Void) {
        host.subviews.compactMap { $0 as? LinkEditor }.forEach { $0.removeFromSuperview() }
        let o = LinkEditor(frame: host.bounds)
        o.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        o.backgroundColor = UIColor.black.withAlphaComponent(dark ? 0.45 : 0.25)
        let ink: UIColor = dark ? .white : .black

        let card = UIView()
        card.backgroundColor = Palette.key(dark)
        card.layer.cornerRadius = 12

        let title = UILabel()
        let others = group.filter { $0 != word }
        title.text = others.isEmpty ? "Nothing linked to “\(word)” yet" : "Linked to “\(word)”:"
        title.font = .systemFont(ofSize: 15, weight: .semibold)
        title.textColor = ink
        title.numberOfLines = 0

        let list = UIStackView()
        list.axis = .vertical
        list.spacing = 6
        list.alignment = .leading
        for w in others {
            // A chip: the word and a small gray × inside one rounded border.
            let l = UILabel()
            l.text = w
            l.font = .systemFont(ofSize: 15)
            l.textColor = ink
            l.lineBreakMode = .byTruncatingTail
            let x = UIButton(type: .system, primaryAction: UIAction { [weak o] _ in
                o?.removeFromSuperview()
                onRemove(w)
            })
            x.setTitle("×", for: .normal)
            x.titleLabel?.font = .systemFont(ofSize: 15, weight: .medium)
            x.setTitleColor(ink.withAlphaComponent(0.4), for: .normal)
            x.setContentHuggingPriority(.required, for: .horizontal)
            x.setContentCompressionResistancePriority(.required, for: .horizontal)
            x.widthAnchor.constraint(equalToConstant: 22).isActive = true
            let chip = UIStackView(arrangedSubviews: [l, x])
            chip.alignment = .center
            chip.spacing = 4
            chip.isLayoutMarginsRelativeArrangement = true
            chip.layoutMargins = UIEdgeInsets(top: 3, left: 10, bottom: 3, right: 4)
            chip.layer.borderWidth = 1
            chip.layer.borderColor = ink.withAlphaComponent(0.25).cgColor
            chip.layer.cornerRadius = 13
            list.addArrangedSubview(chip)
            chip.widthAnchor.constraint(lessThanOrEqualTo: list.widthAnchor).isActive = true
        }
        let scroll = UIScrollView()
        scroll.translatesAutoresizingMaskIntoConstraints = false
        list.translatesAutoresizingMaskIntoConstraints = false
        scroll.addSubview(list)

        let add = UIButton(type: .system, primaryAction: UIAction { [weak o] _ in
            o?.removeFromSuperview()
            onAdd()
        })
        add.setTitle("＋ Add", for: .normal)
        add.titleLabel?.font = .systemFont(ofSize: 17)
        let done = UIButton(type: .system, primaryAction: UIAction { [weak o] _ in o?.removeFromSuperview() })
        done.setTitle("Done", for: .normal)
        done.titleLabel?.font = .systemFont(ofSize: 17, weight: .semibold)
        let buttons = UIStackView(arrangedSubviews: [add, done])
        buttons.distribution = .fillEqually

        let stack = UIStackView(arrangedSubviews: [title, scroll, buttons])
        stack.axis = .vertical
        stack.spacing = 8
        stack.translatesAutoresizingMaskIntoConstraints = false
        card.addSubview(stack)
        card.translatesAutoresizingMaskIntoConstraints = false
        o.addSubview(card)
        // The list scrolls if it's long; otherwise the card fits it.
        let fit = scroll.heightAnchor.constraint(equalTo: list.heightAnchor)
        fit.priority = .defaultHigh
        NSLayoutConstraint.activate([
            list.leadingAnchor.constraint(equalTo: scroll.contentLayoutGuide.leadingAnchor),
            list.trailingAnchor.constraint(equalTo: scroll.contentLayoutGuide.trailingAnchor),
            list.topAnchor.constraint(equalTo: scroll.contentLayoutGuide.topAnchor),
            list.bottomAnchor.constraint(equalTo: scroll.contentLayoutGuide.bottomAnchor),
            list.widthAnchor.constraint(equalTo: scroll.frameLayoutGuide.widthAnchor),
            fit,
            stack.leadingAnchor.constraint(equalTo: card.leadingAnchor, constant: 16),
            stack.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -16),
            stack.topAnchor.constraint(equalTo: card.topAnchor, constant: 14),
            stack.bottomAnchor.constraint(equalTo: card.bottomAnchor, constant: -6),
            card.centerXAnchor.constraint(equalTo: o.centerXAnchor),
            card.centerYAnchor.constraint(equalTo: o.centerYAnchor),
            card.widthAnchor.constraint(equalTo: o.widthAnchor, multiplier: 0.8),
            card.heightAnchor.constraint(lessThanOrEqualTo: o.heightAnchor, multiplier: 0.92),
        ])
        host.addSubview(o)
    }

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {}
    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {}
    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {}
    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard let t = touches.first, let card = subviews.first else { return }
        if !card.frame.contains(t.location(in: self)) { removeFromSuperview() }
    }
}

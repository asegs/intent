import UIKit

/// A small in-keyboard confirmation card (keyboard extensions can't rely on system alerts).
/// Covers its host view and swallows touches; tapping outside the card cancels.
final class ConfirmOverlay: UIView {
    private var onConfirm: (() -> Void)?

    /// Show a card over `host`: `message`, a Cancel button and an action button.
    static func show(in host: UIView, dark: Bool, message: String, action: String, destructive: Bool = true,
                     onConfirm: @escaping () -> Void) {
        host.subviews.compactMap { $0 as? ConfirmOverlay }.forEach { $0.removeFromSuperview() }
        let o = ConfirmOverlay(frame: host.bounds)
        o.autoresizingMask = [.flexibleWidth, .flexibleHeight]
        o.onConfirm = onConfirm
        o.backgroundColor = UIColor.black.withAlphaComponent(dark ? 0.45 : 0.25)

        let card = UIView()
        card.backgroundColor = Palette.key(dark)
        card.layer.cornerRadius = 12
        let label = UILabel()
        label.text = message
        label.numberOfLines = 0
        label.textAlignment = .center
        label.font = .systemFont(ofSize: 15)
        label.textColor = dark ? .white : .black
        let cancel = UIButton(type: .system, primaryAction: UIAction { [weak o] _ in o?.removeFromSuperview() })
        cancel.setTitle("Cancel", for: .normal)
        let ok = UIButton(type: .system, primaryAction: UIAction { [weak o] _ in
            let f = o?.onConfirm
            o?.removeFromSuperview()
            f?()
        })
        ok.setTitle(action, for: .normal)
        ok.titleLabel?.font = .systemFont(ofSize: 17, weight: .semibold)
        cancel.titleLabel?.font = .systemFont(ofSize: 17)
        if destructive { ok.setTitleColor(.systemRed, for: .normal) }
        let buttons = UIStackView(arrangedSubviews: [cancel, ok])
        buttons.distribution = .fillEqually
        let stack = UIStackView(arrangedSubviews: [label, buttons])
        stack.axis = .vertical
        stack.spacing = 12
        stack.translatesAutoresizingMaskIntoConstraints = false
        card.addSubview(stack)
        card.translatesAutoresizingMaskIntoConstraints = false
        o.addSubview(card)
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: card.leadingAnchor, constant: 16),
            stack.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -16),
            stack.topAnchor.constraint(equalTo: card.topAnchor, constant: 16),
            stack.bottomAnchor.constraint(equalTo: card.bottomAnchor, constant: -8),
            card.centerXAnchor.constraint(equalTo: o.centerXAnchor),
            card.centerYAnchor.constraint(equalTo: o.centerYAnchor),
            card.widthAnchor.constraint(equalTo: o.widthAnchor, multiplier: 0.8),
        ])
        host.addSubview(o)
    }

    // Swallow touches so nothing behind the card reacts; a tap outside it cancels.
    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {}
    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {}
    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {}
    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard let t = touches.first, let card = subviews.first else { return }
        if !card.frame.contains(t.location(in: self)) { removeFromSuperview() }
    }
}

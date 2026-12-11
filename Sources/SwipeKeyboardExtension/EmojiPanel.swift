import UIKit

/// Scrollable emoji grid with a category strip; the first section holds recent emoji.
final class EmojiPanel: UIView, UICollectionViewDataSource, UICollectionViewDelegate {
    var onPick: ((String) -> Void)?
    var onSearch: (() -> Void)?
    var dark = false { didSet { applyColors() } }

    private static let recentKey = "intent.emoji.recent"
    private var sections: [(icon: String, emojis: [String])] = []
    private let collection: UICollectionView
    private let strip = UIStackView()
    private var stripButtons: [UIButton] = []

    override init(frame: CGRect) {
        let layout = UICollectionViewFlowLayout()
        layout.scrollDirection = .horizontal
        layout.itemSize = CGSize(width: 40, height: 40)
        layout.minimumInteritemSpacing = 0
        layout.minimumLineSpacing = 0
        layout.sectionInset = UIEdgeInsets(top: 0, left: 6, bottom: 0, right: 10)
        collection = UICollectionView(frame: .zero, collectionViewLayout: layout)
        super.init(frame: frame)
        collection.backgroundColor = .clear
        collection.showsHorizontalScrollIndicator = false
        collection.dataSource = self
        collection.delegate = self
        collection.register(Cell.self, forCellWithReuseIdentifier: "c")
        addSubview(collection)

        strip.axis = .horizontal
        strip.distribution = .fillEqually
        addSubview(strip)
        reload()
    }

    required init?(coder: NSCoder) { fatalError() }

    func reload() {
        let recent = UserDefaults.standard.stringArray(forKey: Self.recentKey) ?? []
        sections = [("🕘", recent.isEmpty ? ["👍", "😂", "❤️", "🙏", "😊", "🎉", "🔥", "😭"] : recent)]
            + EmojiData.categories.map { ($0.icon, $0.emojis) }
        stripButtons.forEach { $0.removeFromSuperview() }
        let search = UIButton(type: .system, primaryAction: UIAction { [weak self] _ in self?.onSearch?() })
        search.setTitle("🔍", for: .normal)
        search.titleLabel?.font = .systemFont(ofSize: 17)
        strip.addArrangedSubview(search)
        stripButtons = [search] + sections.enumerated().map { i, s in
            let b = UIButton(type: .system)
            b.setTitle(s.icon, for: .normal)
            b.titleLabel?.font = .systemFont(ofSize: 18)
            b.tag = i
            b.addTarget(self, action: #selector(jump(_:)), for: .touchUpInside)
            strip.addArrangedSubview(b)
            return b
        }
        collection.reloadData()
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        let stripH: CGFloat = 30
        collection.frame = CGRect(x: 0, y: 0, width: bounds.width, height: bounds.height - stripH)
        strip.frame = CGRect(x: 0, y: bounds.height - stripH, width: bounds.width, height: stripH)
        if let l = collection.collectionViewLayout as? UICollectionViewFlowLayout {
            let rows = max(1, floor(collection.bounds.height / 40))
            l.itemSize = CGSize(width: 40, height: floor(collection.bounds.height / rows))
        }
    }

    private func applyColors() {
        collection.reloadData()
        stripButtons.forEach { $0.tintColor = dark ? .white : .darkGray }
    }

    @objc private func jump(_ b: UIButton) {
        guard b.tag < sections.count, !sections[b.tag].emojis.isEmpty else { return }
        collection.scrollToItem(at: IndexPath(item: 0, section: b.tag), at: .left, animated: false)
    }

    static func remember(_ e: String) {
        var r = UserDefaults.standard.stringArray(forKey: Self.recentKey) ?? []
        r.removeAll { $0 == e }
        r.insert(e, at: 0)
        UserDefaults.standard.set(Array(r.prefix(32)), forKey: Self.recentKey)
    }

    // MARK: Collection view

    func numberOfSections(in collectionView: UICollectionView) -> Int { sections.count }

    func collectionView(_ collectionView: UICollectionView, numberOfItemsInSection section: Int) -> Int {
        sections[section].emojis.count
    }

    func collectionView(_ collectionView: UICollectionView, cellForItemAt indexPath: IndexPath) -> UICollectionViewCell {
        let c = collectionView.dequeueReusableCell(withReuseIdentifier: "c", for: indexPath) as! Cell
        c.label.text = sections[indexPath.section].emojis[indexPath.item]
        return c
    }

    func collectionView(_ collectionView: UICollectionView, didSelectItemAt indexPath: IndexPath) {
        let e = sections[indexPath.section].emojis[indexPath.item]
        UIDevice.current.playInputClick()
        Self.remember(e)
        onPick?(e)
    }

    private final class Cell: UICollectionViewCell {
        let label = UILabel()
        override init(frame: CGRect) {
            super.init(frame: frame)
            label.font = .systemFont(ofSize: 30)
            label.textAlignment = .center
            contentView.addSubview(label)
            let bg = UIView()
            bg.backgroundColor = UIColor.gray.withAlphaComponent(0.3)
            bg.layer.cornerRadius = 6
            selectedBackgroundView = bg
        }
        required init?(coder: NSCoder) { fatalError() }
        override func layoutSubviews() {
            super.layoutSubviews()
            label.frame = contentView.bounds
        }
    }
}

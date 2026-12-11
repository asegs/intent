import SwiftUI
import KeyboardCore

@main
struct SwipeKeyboardApp: App {
    var body: some Scene {
        WindowGroup { ContentView() }
    }
}

struct ContentView: View {
    @State private var text = ""
    @State private var log: LogFile?
    @State private var handoff = false
    @State private var showPicker = false
    @Environment(\.scenePhase) private var phase

    /// The log the keyboard saved to the shared container, copied into this app's Documents
    /// (visible in the Files app under On My iPhone › Intent) so it can be shared as a file.
    struct LogFile { let url: URL; let bytes: Int; let date: Date }

    /// The log as the app last stored it (from either route), newest copy.
    static func storedLog() -> LogFile? {
        let fm = FileManager.default
        guard let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first,
              let items = try? fm.contentsOfDirectory(at: docs, includingPropertiesForKeys: [.contentModificationDateKey, .fileSizeKey])
        else { return nil }
        let logs = items.filter { $0.lastPathComponent.hasPrefix("intent-log-") }
        let dated = logs.map { u -> (URL, Date, Int) in
            let v = try? u.resourceValues(forKeys: [.contentModificationDateKey, .fileSizeKey])
            return (u, v?.contentModificationDate ?? .distantPast, v?.fileSize ?? 0)
        }
        guard let n = dated.max(by: { $0.1 < $1.1 }) else { return nil }
        return LogFile(url: n.0, bytes: n.2, date: n.1)
    }

    /// Store `data` as the current log (replacing older copies).
    static func store(_ data: Data, date: Date) -> LogFile? {
        let fm = FileManager.default
        guard let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first else { return nil }
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd-HHmm"
        for old in (try? fm.contentsOfDirectory(at: docs, includingPropertiesForKeys: nil)) ?? []
        where old.lastPathComponent.hasPrefix("intent-log-") { try? fm.removeItem(at: old) }
        let dst = docs.appendingPathComponent("intent-log-\(f.string(from: date)).txt")
        guard (try? data.write(to: dst, options: .atomic)) != nil else { return nil }
        return LogFile(url: dst, bytes: data.count, date: date)
    }

    /// Whether the keyboard has left a log on the pasteboard (checking doesn't ask to paste).
    static var handoffWaiting: Bool { UIPasteboard.general.contains(pasteboardTypes: [SharedContainer.pasteboardType]) }

    /// Take the log the keyboard put on the pasteboard (iOS asks "Allow Paste" once).
    static func takeHandoff() -> LogFile? {
        guard let data = UIPasteboard.general.data(forPasteboardType: SharedContainer.pasteboardType), !data.isEmpty
        else { return nil }
        UIPasteboard.general.items = []
        return store(data, date: Date())
    }

    static func fetchLog() -> LogFile? {
        let fm = FileManager.default
        guard let src = SharedContainer.url?.appendingPathComponent(SharedContainer.logName),
              let attrs = try? fm.attributesOfItem(atPath: src.path),
              let docs = fm.urls(for: .documentDirectory, in: .userDomainMask).first else { return nil }
        let date = attrs[.modificationDate] as? Date ?? Date()
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd-HHmm"
        let dst = docs.appendingPathComponent("intent-log-\(f.string(from: date)).txt")
        if !fm.fileExists(atPath: dst.path) {
            // Keep only the newest copy around.
            for old in (try? fm.contentsOfDirectory(at: docs, includingPropertiesForKeys: nil)) ?? []
            where old.lastPathComponent.hasPrefix("intent-log-") { try? fm.removeItem(at: old) }
            guard (try? fm.copyItem(at: src, to: dst)) != nil else { return nil }
        }
        return LogFile(url: dst, bytes: (attrs[.size] as? Int) ?? 0, date: date)
    }

    func refresh() {
        handoff = Self.handoffWaiting
        log = Self.fetchLog() ?? Self.storedLog()
    }

    var body: some View {
        NavigationStack {
            Form {
                Section("Enable the keyboard") {
                    Text("1. Open Settings → General → Keyboard → Keyboards")
                    Text("2. Add New Keyboard… → Intent")
                    Text("3. In any text field, long-press 🌐 and pick Intent")
                    Button("Open Settings") {
                        if let url = URL(string: UIApplication.openSettingsURLString) {
                            UIApplication.shared.open(url)
                        }
                    }
                }
                Section("Try it") {
                    TextEditor(text: $text)
                        .frame(minHeight: 160)
                }
                Section("Sharing the decision log") {
                    if handoff {
                        Button {
                            if let l = Self.takeHandoff() { log = l; showPicker = true }
                            handoff = Self.handoffWaiting
                        } label: {
                            Label("Get log from keyboard", systemImage: "arrow.down.doc")
                        }
                    }
                    if let log {
                        NavigationLink {
                            LogPicker(file: log)
                        } label: {
                            Label("Choose what to share…", systemImage: "checklist")
                        }
                        ShareLink(item: log.url) {
                            Label("Share whole log (\(log.bytes / 1000) KB)", systemImage: "square.and.arrow.up")
                        }
                        Text("Saved \(log.date.formatted(date: .abbreviated, time: .shortened)). Choose what to share lists the blocks of text you typed; only the ones you tick are included.")
                            .font(.footnote)
                    } else {
                        Text("No saved log yet.").font(.footnote)
                    }
                    Button("Check again") { refresh() }
                    Text("Every swipe, its candidates and scores, and your corrections are logged on the device. To get it here: in Settings → General → Keyboard → Keyboards → Intent, turn on Allow Full Access (the keyboard still sends nothing anywhere). Then in any text field open ⚙︎ in the keyboard, tap Save log file, come back here, tap Get log from keyboard (allow the paste when iOS asks), and tick the blocks to share. Without Full Access, Export types the whole log into the text field instead, with no choosing.")
                        .font(.footnote)
                }
                Section("How it works") {
                    Text("Swipes are matched against the ideal key path of ~60k English words. The best shape matches are re-ranked by a local 135M-parameter language model (SmolLM2, int8) reading the text before the cursor, combined with a word-frequency prior. The first word appears instantly from shape + frequency; it may be swapped a moment later when the language model weighs in. Tap a suggestion to replace the last swiped word. The small line under the suggestions explains each decision. The keyboard also uses how you swipe (pausing on a letter types it twice), may fix the previous word once the next one makes it clear (↺ in the bar undoes that), and tunes itself to your corrections over time (⚙︎ in the keyboard).")
                        .font(.footnote)
                }
            }
            .navigationTitle("Intent")
            .onAppear { refresh() }
            .onChange(of: phase) { _, p in if p == .active { refresh() } }
            .navigationDestination(isPresented: $showPicker) {
                if let log { LogPicker(file: log) }
            }
        }
    }
}

/// The saved log split into blocks of typed text (one message, note or search each), to
/// tick the ones to share. Key layout, launches, crashes and memory events carry no text
/// and are always included.
struct LogPicker: View {
    let file: ContentView.LogFile
    @State private var blocks: LogBlocks?
    @State private var chosen = Set<Int>()
    @State private var out: URL?

    var body: some View {
        List {
            if let b = blocks {
                Section {
                    if b.blocks.isEmpty { Text("No typed text in this log.") }
                    ForEach(b.blocks.reversed()) { x in
                        Button { toggle(x.id) } label: {
                            HStack(alignment: .top, spacing: 10) {
                                Image(systemName: chosen.contains(x.id) ? "checkmark.circle.fill" : "circle")
                                    .foregroundStyle(chosen.contains(x.id) ? Color.accentColor : .secondary)
                                    .font(.title3)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(x.preview.isEmpty ? "(only deletions)" : x.preview)
                                        .lineLimit(5)
                                        .foregroundStyle(.primary)
                                    Text("\(Date(timeIntervalSince1970: TimeInterval(x.start)).formatted(date: .abbreviated, time: .shortened)) · \(x.swipes) swipes")
                                        .font(.caption).foregroundStyle(.secondary)
                                }
                            }
                        }
                    }
                } header: {
                    Text("\(b.blocks.count) blocks, newest first")
                } footer: {
                    Text("A shared block includes everything logged while you typed it: the text before each swiped word, the candidates, and what you deleted or changed.")
                }
            } else {
                ProgressView()
            }
        }
        .navigationTitle("Choose what to share")
        .toolbar {
            ToolbarItemGroup(placement: .topBarTrailing) {
                Button("None") { chosen = []; write() }
                Button("All") { chosen = Set(blocks?.blocks.map(\.id) ?? []); write() }
            }
            ToolbarItem(placement: .bottomBar) {
                if let out, !chosen.isEmpty {
                    ShareLink(item: out) {
                        Label("Share \(chosen.count) selected", systemImage: "square.and.arrow.up")
                    }
                } else {
                    Text("Tick the blocks to share").foregroundStyle(.secondary)
                }
            }
        }
        .task {
            let url = file.url
            let b = await Task.detached { LogBlocks(log: (try? String(contentsOf: url, encoding: .utf8)) ?? "") }.value
            blocks = b
        }
    }

    private func toggle(_ id: Int) {
        if chosen.contains(id) { chosen.remove(id) } else { chosen.insert(id) }
        write()
    }

    /// Write the filtered log to a temporary file for the share sheet.
    private func write() {
        guard let b = blocks, !chosen.isEmpty else { out = nil; return }
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd-HHmm"
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("intent-log-selected-\(f.string(from: file.date)).txt")
        try? b.filtered(keeping: chosen).write(to: url, atomically: true, encoding: .utf8)
        out = url
    }
}

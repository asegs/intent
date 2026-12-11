import Foundation

/// The app group shared with the Intent app (needs "Allow Full Access" for the keyboard).
/// xtool registers the group under a rewritten id (group.XTL-….dev.swipelm.SwipeKeyboard),
/// so the real id is read from the bundle's provisioning profile.
enum SharedContainer {
    static let baseGroup = "group.dev.swipelm.SwipeKeyboard"

    static let groupID: String = {
        guard let url = Bundle.main.url(forResource: "embedded", withExtension: "mobileprovision"),
              let data = try? Data(contentsOf: url),
              let start = data.range(of: Data("<?xml".utf8)),
              let end = data.range(of: Data("</plist>".utf8), in: start.lowerBound..<data.endIndex),
              let plist = try? PropertyListSerialization.propertyList(from: data[start.lowerBound..<end.upperBound], format: nil) as? [String: Any],
              let ent = plist["Entitlements"] as? [String: Any],
              let groups = ent["com.apple.security.application-groups"] as? [String], !groups.isEmpty
        else { return baseGroup }
        return groups.first { $0.hasSuffix("dev.swipelm.SwipeKeyboard") } ?? groups[0]
    }()

    static var url: URL? { FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: groupID) }
    static let logName = "intent-log.jsonl"
    /// Pasteboard type for handing the log over when the app group isn't available.
    static let pasteboardType = "dev.swipelm.intent.log"
}

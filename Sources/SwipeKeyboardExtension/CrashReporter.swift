import Foundation
import MachO
import UIKit
import os

/// Records why the keyboard died, for the next launch to log.
///
/// - A crash (a Swift error like an out-of-range index, or a signal) runs the signal handler
///   below, which writes the signal and the stack addresses to crash.txt before the process
///   dies. Addresses are logged as offsets into this binary, so they can be looked up
///   against the build later.
/// - Being killed by iOS (too much memory, or too slow to start) can't be caught: that shows
///   up as a crash with no signal, together with the last thing it was doing and its memory.
///
/// Breadcrumbs (what it was doing, memory, time since launch) go to UserDefaults.
enum CrashReporter {
    private static let d = UserDefaults.standard
    static let visibleKey = "intent.visible"
    static let lastMemKey = "intent.lastMem"
    static let lastWhatKey = "intent.lastWhat"
    static let lastUpKey = "intent.lastUp"
    static let lastAvailKey = "intent.lastAvail"
    static let historyKey = "intent.crashes"
    static let launched = Date()

    private static var installed = false
    private static var fileURL: URL {
        (FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first ?? FileManager.default.temporaryDirectory)
            .appendingPathComponent("crash.txt")
    }

    /// The binary's load address and build UUID: needed to turn stack addresses into code.
    static let image: (base: UInt, uuid: String) = {
        for i in 0..<_dyld_image_count() {
            guard let name = _dyld_get_image_name(i), String(cString: name).hasSuffix("/SwipeKeyboardExtension"),
                  let h = _dyld_get_image_header(i) else { continue }
            return (UInt(bitPattern: h), uuid(h))
        }
        return (0, "")
    }()

    private static func uuid(_ h: UnsafePointer<mach_header>) -> String {
        var p = UnsafeRawPointer(h).advanced(by: MemoryLayout<mach_header_64>.size)
        for _ in 0..<h.pointee.ncmds {
            let lc = p.load(as: load_command.self)
            if lc.cmd == UInt32(LC_UUID) {
                let u = p.load(as: uuid_command.self).uuid
                return withUnsafeBytes(of: u) { $0.map { String(format: "%02X", $0) }.joined() }
            }
            p = p.advanced(by: Int(lc.cmdsize))
        }
        return ""
    }

    /// Install the handlers (once per process).
    static func install() {
        guard !installed else { return }
        installed = true
        _ = image
        crashFD = open(fileURL.path, O_WRONLY | O_CREAT | O_APPEND, 0o644)
        for s in [SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGTRAP, SIGFPE] {
            signal(s, crashHandler)
        }
    }

    /// Note what the keyboard is doing now, with its memory use.
    /// How much more memory iOS will allow before killing the keyboard (MB): memory use plus
    /// this is the real limit on this phone, right now.
    static func availableMB() -> Int { Int(os_proc_available_memory() / 1_048_576) }

    static func alive(_ what: String, mem: Int) {
        d.set(mem, forKey: lastMemKey)
        d.set(availableMB(), forKey: lastAvailKey)
        d.set(what, forKey: lastWhatKey)
        d.set(Int(Date().timeIntervalSince(launched)), forKey: lastUpKey)
    }

    static func setVisible(_ v: Bool) { d.set(v, forKey: visibleKey) }

    /// At launch: if the last run ended badly, the event to log (and the crash is added to
    /// the history shown in settings).
    static func previousCrash() -> [String: Any]? {
        defer {
            d.set(false, forKey: visibleKey)
            try? FileManager.default.removeItem(at: fileURL)
        }
        let text = (try? String(contentsOf: fileURL, encoding: .utf8)) ?? ""
        let caught = !text.isEmpty
        guard caught || d.bool(forKey: visibleKey) else { return nil }
        var e: [String: Any] = ["e": "crash", "mem": d.integer(forKey: lastMemKey),
                                "last": d.string(forKey: lastWhatKey) ?? "", "up": d.integer(forKey: lastUpKey),
                                "avail": d.integer(forKey: lastAvailKey)]
        var summary = ""
        if caught {
            // "sig 5", then "base <hex>", "uuid …", then one address per line.
            let lines = text.split(separator: "\n").map(String.init)
            for l in lines where l.hasPrefix("sig ") { e["sig"] = Int(l.dropFirst(4)) ?? 0 }
            for l in lines where l.hasPrefix("base ") { e["base"] = String(l.dropFirst(5)) }
            for l in lines where l.hasPrefix("uuid ") { e["uuid"] = String(l.dropFirst(5)) }
            e["stack"] = Array(lines.filter { $0.hasPrefix("0x") }.prefix(40))
            summary = "crashed (signal \(e["sig"] ?? "?"))"
        } else {
            summary = "killed by iOS (no error: memory or too slow)"
        }
        let f = DateFormatter()
        f.dateFormat = "MMM d HH:mm"
        let mem = d.integer(forKey: lastMemKey), avail = d.integer(forKey: lastAvailKey)
        let line = "\(f.string(from: Date())) · \(summary) · during \(e["last"]!) · \(mem) MB used, \(avail) MB to spare (limit ≈ \(mem + avail) MB) · \(e["up"]!) s after launch"
        var h = d.stringArray(forKey: historyKey) ?? []
        h.append(line)
        d.set(Array(h.suffix(10)), forKey: historyKey)
        return e
    }

    static var history: [String] { d.stringArray(forKey: historyKey) ?? [] }
    static func clearHistory() { d.removeObject(forKey: historyKey) }
}

// Signal handler state: plain globals, since the handler can't capture anything.
private var crashFD: Int32 = -1

private func writeFD(_ s: String) {
    var s = s
    s.withUTF8 { _ = write(crashFD, $0.baseAddress, $0.count) }
}

private let crashHandler: @convention(c) (Int32) -> Void = { sig in
    if crashFD >= 0 {
        // Not strictly async-signal-safe (string formatting), but the process is dying
        // anyway and this works in practice.
        writeFD("sig \(sig)\nbase \(String(CrashReporter.image.base, radix: 16))\nuuid \(CrashReporter.image.uuid)\n")
        var frames = [UnsafeMutableRawPointer?](repeating: nil, count: 64)
        let n = backtrace(&frames, 64)
        for i in 0..<Int(n) {
            let a = UInt(bitPattern: frames[i])
            let base = CrashReporter.image.base
            // Offsets into this binary; other libraries as absolute addresses.
            if base != 0, a >= base, a - base < 0x4000000 {
                writeFD("0x\(String(a - base, radix: 16)) +\n")
            } else {
                writeFD("0x\(String(a, radix: 16))\n")
            }
        }
        close(crashFD)
    }
    signal(sig, SIG_DFL)
    raise(sig)
}

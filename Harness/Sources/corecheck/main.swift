import Foundation
import KeyboardCore

let res = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "../Sources/SwipeKeyboardExtension/Resources"
let mode = CommandLine.arguments.count > 2 ? CommandLine.arguments[2] : "tok"

func now() -> Double { Date().timeIntervalSince1970 }

if mode == "pack" {
    // Write lexicon.bin and tokenizer.bin (mapped from disk on the phone) from the .txt
    // sources. Run after changing lexicon.txt or tokenizer.txt; until then the app notices
    // they're stale and reads the .txt instead.
    try Lexicon.pack(textPath: res + "/lexicon.txt", to: res + "/lexicon.bin")
    try Tokenizer.pack(textPath: res + "/tokenizer.txt", to: res + "/tokenizer.bin")
    let l = try Lexicon(path: res + "/lexicon.txt"), t = try Tokenizer(path: res + "/tokenizer.txt")
    guard l.isMapped, t.isMapped else { print("packed files not picked up"); exit(1) }
    print("packed: lexicon \(l.baseCount) words, tokenizer \(t.count) tokens")
    exit(0)
}
// TXT=1: build the tables from the .txt sources instead of mapping the .bin files.
// OPENING="context|lead": what the LLM reads before the first word of a text (\n = newline).
if let o = ProcessInfo.processInfo.environment["OPENING"] {
    let p = o.replacingOccurrences(of: "\\n", with: "\n").split(separator: "|", omittingEmptySubsequences: false).map(String.init)
    LanguageScorer.opening = (p[0], p.count > 1 ? p[1] : "")
}
if ProcessInfo.processInfo.environment["TXT"] == "1" { Lexicon.usePacked = false; Tokenizer.usePacked = false }
let tok = try Tokenizer(path: res + "/tokenizer.txt")
if let r = ProcessInfo.processInfo.environment["REACH"] {
    TouchModel.reachDefault = r.split(separator: ",").map { Double($0)! }
}
if mode == "blocks" {
    // Split a log into shareable blocks; print each block's preview. KEEP=0,2 writes the
    // filtered log to stdout instead.
    let text = try String(contentsOfFile: CommandLine.arguments[3], encoding: .utf8)
    let b = LogBlocks(log: text)
    if let k = ProcessInfo.processInfo.environment["KEEP"] {
        print(b.filtered(keeping: Set(k.split(separator: ",").map { Int($0)! })), terminator: "")
        exit(0)
    }
    for x in b.blocks {
        print("#\(x.id) \(x.swipes) swipes, \(x.end - x.start)s: \(x.preview.replacingOccurrences(of: "\n", with: "⏎").prefix(300))")
    }
    print("\(b.blocks.count) blocks, \(b.lines.count) lines")
    exit(0)
}
if mode == "tok" {
    // Print token ids for each line of stdin (compared against HF tokenizers in tools/check_tokenizer.py)
    while let line = readLine(strippingNewline: true) {
        let s = line.replacingOccurrences(of: "\\n", with: "\n")
        print(tok.encode(s).map(String.init).joined(separator: " "))
    }
    exit(0)
}

let model = try LlamaModel(path: res + "/model.bin")
if mode == "lm" {
    let text = CommandLine.arguments[3]
    let ids = [0] + tok.encode(text)
    print("ids:", ids.map(String.init).joined(separator: " "))
    var t0 = now()
    let lp = model.forward(ids, logitsAt: [ids.count - 1])[0]
    print(String(format: "prefill %d tokens: %.1f ms", ids.count, (now() - t0) * 1000))
    for i in lp.indices.sorted(by: { lp[$0] > lp[$1] }).prefix(5) {
        print(i, String(format: "%.3f", lp[i]), tok.decode([i]).debugDescription)
    }
    // single-token decode speed
    t0 = now()
    for _ in 0..<10 { _ = model.forward([tok.encode(" the")[0]], logitsAt: [0]) }
    print(String(format: "decode step: %.1f ms", (now() - t0) * 100))
    exit(0)
}

// MARK: synthetic swipe evaluation
struct RNG: RandomNumberGenerator {
    var s: UInt64
    mutating func next() -> UInt64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s }
    mutating func gauss() -> Double {
        let u1 = Double.random(in: 1e-9..<1, using: &self), u2 = Double.random(in: 0..<1, using: &self)
        return (-2 * log(u1)).squareRoot() * cos(2 * .pi * u2)
    }
}

/// A sloppy human-ish swipe: jittered key targets, corners cut, sampled unevenly.
func synthSwipe(_ word: String, _ g: KeyGeometry, _ rng: inout RNG, noise: Double) -> [Pt] {
    var targets: [Pt] = []
    for b in word.lowercased().utf8 where b >= 97 && b <= 122 {
        let c = g.centers[Int(b) - 97]
        let t = Pt(c.x + noise * rng.gauss(), c.y + noise * 1.2 * rng.gauss())
        if let last = targets.last, last.x == c.x { continue }
        targets.append(t)
    }
    if targets.count == 1 { targets.append(Pt(targets[0].x + 0.15, targets[0].y + 0.1)) }
    // Quadratic-Bezier corner cutting through midpoints.
    var ctrl = [targets[0]]
    for i in 1..<targets.count { ctrl.append(targets[i]) }
    var out: [Pt] = []
    for i in 0..<(ctrl.count - 1) {
        let a = ctrl[i], b = ctrl[i + 1]
        let steps = 3 + Int(a.dist(b) * Double.random(in: 3..<7, using: &rng))
        for s in 0..<steps {
            let t = Double(s) / Double(steps)
            let wob = 0.06 * rng.gauss()
            out.append(Pt(a.x + (b.x - a.x) * t + wob, a.y + (b.y - a.y) * t + wob))
        }
    }
    out.append(ctrl.last!)
    // Finger-lift / touch-down hooks.
    if Double.random(in: 0..<1, using: &rng) < 0.25 {
        let a = Double.random(in: 0..<(2 * .pi), using: &rng), r = Double.random(in: 0.3..<0.7, using: &rng)
        let e = out.last!
        for k in 1...3 { out.append(Pt(e.x + cos(a) * r * Double(k) / 3, e.y + sin(a) * r * Double(k) / 3)) }
    }
    if Double.random(in: 0..<1, using: &rng) < 0.2 {
        let a = Double.random(in: 0..<(2 * .pi), using: &rng), r = Double.random(in: 0.2..<0.5, using: &rng)
        out.insert(Pt(out[0].x + cos(a) * r, out[0].y + sin(a) * r), at: 0)
    }
    // Cut corners by smoothing.
    var sm = out
    for _ in 0..<1 {
        for i in 1..<(sm.count - 1) { sm[i] = Pt((sm[i - 1].x + 2 * sm[i].x + sm[i + 1].x) / 4, (sm[i - 1].y + 2 * sm[i].y + sm[i + 1].y) / 4) }
    }
    return sm
}

if mode == "dectime" {
    // Decoder speed: decode every word of sentences.txt (synthetic swipes) three times,
    // with fresh caches each round. TXT=1 compares the tables built from the .txt files.
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    let g = KeyGeometry.qwerty(rowHeight: 1.46)
    var rng = RNG(s: 7)
    let words = try String(contentsOfFile: CommandLine.arguments[3], encoding: .utf8)
        .split(whereSeparator: { $0 == " " || $0 == "\n" }).map(String.init).filter { engine.lexicon.contains($0) }
    let paths = words.map { synthSwipe($0, g, &rng, noise: 0.3) }
    var hits = 0
    for round in 0..<3 {
        engine.decoder.purgeCaches()
        let t0 = now()
        for (w, p) in zip(words, paths) where engine.decoder.decode(p, geometry: g, limit: 16, priorWeight: 0.3).first?.word.lowercased() == w.lowercased() { hits += 1 }
        print("round \(round): \(words.count) swipes, \(String(format: "%.2f", (now() - t0) * 1000 / Double(words.count))) ms each")
    }
    print("top-1 \(hits / 3)/\(words.count)")
    exit(0)
}
if mode == "eval" {
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    try engine.loadModel(modelPath: res + "/model.bin", tokenizerPath: res + "/tokenizer.txt")
    let scorer = engine.scorer!
    let sentences = try String(contentsOfFile: CommandLine.arguments[3], encoding: .utf8).split(separator: "\n").map(String.init)
    let noises = CommandLine.arguments.count > 4 ? CommandLine.arguments[4].split(separator: ",").map { Double($0)! } : [0.25, 0.4]
    let g = KeyGeometry.qwerty(rowHeight: 1.46)
    struct Trial { let truth: String; let path: [Pt]; let before: String; let cap: Bool; let noise: Double }
    var trials: [Trial] = []
    for noise in noises {
        var rng = RNG(s: 0x9E3779B97F4A7C15 &+ UInt64(noise * 1000))
        for s in sentences {
            var before = ""
            for w in s.split(separator: " ").map(String.init) {
                if engine.lexicon.contains(w) {
                    trials.append(Trial(truth: w, path: synthSwipe(w, g, &rng, noise: noise), before: before, cap: before.isEmpty, noise: noise))
                }
                before += w + " "
            }
        }
    }
    func eq(_ a: String, _ b: String) -> Bool { a.lowercased() == b.lowercased() }
    var lmCache: [String: Double] = [:]
    func lm(_ t: Trial, _ w: String) -> Double {
        let word = t.cap ? w.prefix(1).uppercased() + w.dropFirst() : w
        let k = t.before + "|" + word
        if let v = lmCache[k] { return v }
        let v = scorer.score(words: [word], before: t.before)[0]
        lmCache[k] = v
        return v
    }
    struct Config { var tail: Double; var sp: Double; var sl: Double; var lw: Double; var pw: Double }
    var configs: [Config] = []
    for tail in [Double.infinity, 4, 2, 1] {
        for sp in [0.33, 0.45] {
            for lw in [0.6, 1.0] {
                for pw in [0.15, 0.3, 0.5] { configs.append(Config(tail: tail, sp: sp, sl: sp + 0.12, lw: lw, pw: pw)) }
            }
        }
    }
    var results: [(Config, [Double: (Int, Int)], [String])] = []
    for c in configs {
        engine.decoder.params.tail = c.tail
        engine.decoder.params.sigmaPath = c.sp
        engine.decoder.params.sigmaLetter = c.sl
        var stats: [Double: (Int, Int)] = [:]
        var errs: [String] = []
        for t in trials {
            let cands = engine.decoder.decode(t.path, geometry: g, limit: 16, priorWeight: 0.3)
            let best = cands.map(\.shapeScore).max() ?? 0
            let pool = cands.filter { $0.shapeScore > best - 12 }.prefix(12)
            var bw = "", bs = -Double.infinity
            for cd in pool {
                let sc = cd.shapeScore + c.lw * lm(t, cd.word) + c.pw * cd.logPrior - (cd.offensive ? 0.5 : 0) - (cd.abbreviation ? 1.5 : 0)
                if sc > bs { bs = sc; bw = cd.word }
            }
            var st = stats[t.noise] ?? (0, 0)
            if eq(bw, t.truth) { st.0 += 1 } else {
                errs.append("\(t.truth)->\(bw)")
                if let pe = engine.lexicon.entry(for: bw), let te = engine.lexicon.entry(for: t.truth), pe.zipf < te.zipf - 1 { st.1 += 1 }
            }
            stats[t.noise] = st
        }
        results.append((c, stats, errs))
        let line = noises.map { n in
            let st = stats[n]!
            let total = trials.filter { $0.noise == n }.count
            return String(format: "noise %.2f: %5.1f%% (rarer-word errors %d)", n, 100 * Double(st.0) / Double(total), st.1)
        }.joined(separator: "  ")
        print(String(format: "tail %-4@ σp %.2f lm %.1f prior %.2f | ", c.tail.isFinite ? String(format: "%.0f", c.tail) : "inf", c.sp, c.lw, c.pw) + line)
    }
    let best = results.max { a, b in a.1.values.map(\.0).reduce(0, +) < b.1.values.map(\.0).reduce(0, +) }!
    print("best:", best.0, "\nerrors:", best.2.prefix(40).joined(separator: ", "))
    exit(0)
}

if mode == "debug" {
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    let g = KeyGeometry.qwerty()
    var rng = RNG(s: 42)
    let noise = Double(CommandLine.arguments[4])!
    for w in CommandLine.arguments[3].split(separator: ",").map(String.init) {
        let path = synthSwipe(w, g, &rng, noise: noise)
        print("== \(w): \(path.count) pts, start (\(String(format: "%.2f,%.2f", path[0].x, path[0].y))) end (\(String(format: "%.2f,%.2f", path.last!.x, path.last!.y)))")
        let all = engine.decoder.decode(path, geometry: g, limit: 100000, priorWeight: 0)
        if let r = all.firstIndex(where: { $0.word.lowercased() == w.lowercased() }) {
            print("  truth rank by shape: \(r), score \(String(format: "%.2f", all[r].shapeScore))")
        } else { print("  truth NOT in candidate set (\(all.count) cands)") }
        for c in all.prefix(5) { print(String(format: "  %@ %.2f prior %.2f", c.word, c.shapeScore, c.logPrior)) }
    }
    exit(0)
}

func memLine() -> String {
    let s = (try? String(contentsOfFile: "/proc/self/status", encoding: .utf8)) ?? ""
    return s.split(separator: "\n").filter { $0.hasPrefix("RssAnon") || $0.hasPrefix("RssFile") }.joined(separator: "  ")
}

if mode == "demo" {
    print("start:", memLine())
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    if let t = ProcessInfo.processInfo.environment["TRIM"], let v = Double(t) { engine.decoder.params.maxTrim = v }
    print("lexicon:", memLine())
    var t0 = now()
    try engine.loadModel(modelPath: res + "/model.bin", tokenizerPath: res + "/tokenizer.txt")
    print(String(format: "model+tokenizer load %.0f ms; ", (now() - t0) * 1000), memLine())
    let g = KeyGeometry.qwerty()
    var rng = RNG(s: 7)
    let text = "Hey are you coming to the party tonight or should I save you some food"
    var before = ""
    for w in text.split(separator: " ").map(String.init) {
        let cap = before.isEmpty
        let path = synthSwipe(w, g, &rng, noise: 0.3)
        t0 = now()
        let (quick, input) = engine.quickDecode(path, geometry: g, capitalize: cap)
        let tq = now() - t0
        t0 = now()
        let ranked = engine.rerank(input, before: before, capitalize: cap)
        let tr = now() - t0
        t0 = now()
        engine.warm(before: before + ranked[0].word + " ")
        let tw = now() - t0
        print(String(format: "%-8@ quick=%-8@ lm=%-8@ alts=%@  (decode %.0fms, rerank %.0fms, warm %.0fms)", w, quick[0].word, ranked[0].word,
                     ranked.prefix(4).map { String(format: "%@ %.1f/%.1f", $0.word, $0.shape, $0.lm ?? 0) }.joined(separator: ", "), tq * 1000, tr * 1000, tw * 1000))
        before += ranked[0].word + " "
    }
    t0 = now()
    print("next after 'I am going to the':", engine.predictNext(before: "I am going to the ", capitalize: false), String(format: "%.0fms", (now() - t0) * 1000))
    print("next at start:", engine.predictNext(before: "", capitalize: true))
    t0 = now()
    print("complete 'beau' after 'What a':", engine.complete(partial: "beau", before: "What a ", capitalize: false), String(format: "%.0fms", (now() - t0) * 1000))
    print("complete 'th' after 'I think':", engine.complete(partial: "th", before: "I think ", capitalize: false))
    print("end:", memLine())
    exit(0)
}

// MARK: replay real swipes from an exported Intent log
/// EXT=cost,fraction,max,stoppedCost: early-lift extension knobs.
func applyExt(_ d: SwipeDecoder) {
    guard let e = ProcessInfo.processInfo.environment["EXT"] else { return }
    let v = e.split(separator: ",").map { Double($0) ?? 0 }
    if v.count > 0 { d.params.extendCost = v[0] }
    if v.count > 1 { d.params.extendFraction = v[1] }
    if v.count > 2 { d.params.maxExtend = v[2] }
    if v.count > 3 { d.params.extendCostStopped = v[3] }
}

if mode == "userwords" {
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    let g = KeyGeometry.qwerty(rowHeight: 1.46)
    var rng = RNG(s: 99)
    let words = ["Sawyer", "swipelm", "Agway", "zorbly"]
    func check(_ label: String) {
        for w in words {
            let (p, t) = synthTimed(w.lowercased(), g, &rng, noise: 0.25, liftOff: false)
            let (q, _) = engine.quickDecode(p, times: t, geometry: g, capitalize: false)
            let r = q.firstIndex { $0.word.lowercased() == w.lowercased() }
            print(label, w, "in lexicon:", engine.lexicon.contains(w), "swipe rank:", r.map(String.init) ?? "-",
                  "completions of \(w.prefix(3)):", engine.complete(partial: String(w.prefix(3)).lowercased(), before: "the ", capitalize: false, count: 5))
        }
    }
    check("before")
    engine.setUserWords(words)
    check("after ")
    engine.setUserWords(["zorbly"])
    check("removed")
    exit(0)
}

if mode == "fitcv" {
    // Time-ordered split: fit on the first part of the labelled swipes (DUMP files from
    // replay, in order), test on the rest. Feature subsets show what each new feature adds.
    var all: [(t: Int, c: [[Double]], y: Int, corr: Bool)] = []
    for path in CommandLine.arguments[3...] {
        let arr = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as! [[String: Any]]
        for d in arr {
            let c = (d["c"] as! [[NSNumber]]).map { $0.map(\.doubleValue) }
            all.append((d["t"] as? Int ?? 0, c, d["y"] as! Int, d["corr"] as? Bool ?? false))
        }
    }
    let frac = Double(ProcessInfo.processInfo.environment["TRAIN"] ?? "") ?? 0.6
    let cut = Int(Double(all.count) * frac)
    let train = Array(all[..<cut]), test = Array(all[cut...])
    print("labelled swipes: \(all.count) (train \(train.count), test \(test.count); corrections in test: \(test.filter(\.corr).count))")
    let names = ScoreWeights.names
    var phoneW: ScoreWeights?
    func mask(_ keep: Set<Int>, _ c: [[Double]]) -> [[Double]] { c.map { f in f.indices.map { keep.contains($0) ? f[$0] : 0 } } }
    func evaluate(_ label: String, _ keep: Set<Int>, fitIt: Bool) {
        let ex = train.map { TrainingExample(candidates: mask(keep, $0.c), chosen: $0.y, weight: $0.corr ? 1.0 : 0.7, kind: "x") }
        let w = fitIt ? Calibrator.fit(ex).weights : (phoneW ?? .defaults)
        var ok = 0, okCorr = 0
        for e in test {
            let c = mask(keep, e.c)
            let s = c.map { w.dot($0) }
            if s.indices.max(by: { s[$0] < s[$1] }) == e.y { ok += 1; if e.corr { okCorr += 1 } }
        }
        let shown = keep.sorted().filter { $0 != 3 && $0 != 4 }.map { String(format: "%@ %.2f", names[$0], w.v[$0]) }.joined(separator: " ")
        print(String(format: "%-28@ test %d/%d = %.1f%%  corrections %d/%d   [%@]", label, ok, test.count, 100 * Double(ok) / Double(test.count),
                     okCorr, test.filter(\.corr).count, shown))
    }
    let base: Set<Int> = Set(0...7)
    evaluate("defaults", base, fitIt: false)
    if let pw = ProcessInfo.processInfo.environment["PW"] {
        var v = ScoreWeights.defaults.v
        for (i, x) in pw.split(separator: ",").enumerated() { v[i] = Double(x) ?? v[i] }
        phoneW = ScoreWeights(v: v)
        evaluate("phone's weights", base, fitIt: false)
        phoneW = nil
    }
    let cur = base.union([8, 9, 10, 11])
    evaluate("defaults, all", Set(0..<ScoreWeights.count), fitIt: false)
    evaluate("fit, current features", cur, fitIt: true)
    evaluate("fit + llm·few", cur.union([12]), fitIt: true)
    evaluate("fit + slow", cur.union([13]), fitIt: true)
    evaluate("fit + both", cur.union([12, 13]), fitIt: true)
    exit(0)
}

if mode == "replay" {
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    if let t = ProcessInfo.processInfo.environment["TRIM"], let v = Double(t) { engine.decoder.params.maxTrim = v }
    applyExt(engine.decoder)
    // W=1.35,0.57,0.25: the phone's learned weights (first values; the rest stay default).
    if let w = ProcessInfo.processInfo.environment["W"] {
        var v = ScoreWeights.defaults.v
        for (i, x) in w.split(separator: ",").enumerated() where i < v.count { v[i] = Double(x) ?? v[i] }
        engine.weights = ScoreWeights(v: v)
    }
    try engine.loadModel(modelPath: res + "/model.bin", tokenizerPath: res + "/tokenizer.txt")
    let text = try String(contentsOfFile: CommandLine.arguments[3], encoding: .utf8)
    var geo: KeyGeometry?
    var swipes: [[String: Any]] = []
    var corrections: [Int: String] = [:]   // id -> word the user wanted ("" = deleted)
    var s0touch: TouchModel?
    for line in text.split(separator: "\n") {
        guard line.hasPrefix("{"), let d = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else { continue }
        switch d["e"] as? String {
        case "geo":
            let keys = (d["keys"] as? [[Double]]) ?? []
            if keys.count == 26 { geo = KeyGeometry(centers: keys.map { Pt($0[0], $0[1]) }, keyWidth: 1) }
            // The phone's touch offsets at the time (reproduced exactly: huge counts, no shrinkage).
            if ProcessInfo.processInfo.environment["LEARN"] != "1", let t = d["touch"] as? [[Double]], t.count == 26 {
                var m = TouchModel()
                for k in 0..<26 { m.n[k] = 1e6; m.sx[k] = t[k][0] * 1e6; m.sy[k] = t[k][1] * 1e6 }
                m.swipes = 1
                if let r = d["reach"] as? [Double], r.count == 2 { m.reachN = [1e6, 1e6]; m.reachSum = r.map { $0 * 1e6 } }
                s0touch = m
            }
            if ProcessInfo.processInfo.environment["W"] == nil, let w = d["weights"] as? [Double], w.count <= ScoreWeights.count {
                engine.weights = ScoreWeights(v: w + ScoreWeights.defaults.v.suffix(ScoreWeights.count - w.count))
            }
        case "swipe":
            var s = d
            if let g = geo { s["_geo"] = g }
            if let m = s0touch { s["_touch"] = m }
            swipes.append(s)
        case "pick": if let id = d["id"] as? Int, let to = d["to"] as? String { corrections[id] = to }
        case "del": if let id = d["id"] as? Int { corrections[id] = "" }
        default: break
        }
    }
    // A deleted swipe followed by a kept swipe in the same place: the user wanted that word.
    for (i, s) in swipes.enumerated() {
        guard let id = s["id"] as? Int, corrections[id] == "", let ctx = s["ctx"] as? String else { continue }
        for t in swipes[(i + 1)...] {
            guard let tid = t["id"] as? Int, t["ctx"] as? String == ctx else { break }
            if corrections[tid] == nil, let f = t["final"] as? String { corrections[id] = f; break }
        }
    }
    let learnTouch = ProcessInfo.processInfo.environment["LEARN"] == "1"
    // PERS=1: learn the personal word model online (what the phone does from v5 on).
    let learnPersonal = ProcessInfo.processInfo.environment["PERS"] == "1"
    // DUMP=path: write every labelled swipe's candidates' features (for `fitcv`).
    let dumpPath = ProcessInfo.processInfo.environment["DUMP"]
    var dump: [[String: Any]] = []
    var agree = 0, fixed = 0, broke = 0, known = 0
    for s in swipes {
        guard let g = s["_geo"] as? KeyGeometry, let pts = s["pts"] as? [[Double]], let id = s["id"] as? Int else { continue }
        let ctx = s["ctx"] as? String ?? "", cap = s["cap"] as? Bool ?? false
        let path = pts.map { Pt($0[0], $0[1]) }
        if let m = s["_touch"] as? TouchModel { engine.touch = m }
        let ts = (s["ts"] as? [NSNumber])?.map { $0.doubleValue / 1000 }
        let avoid = Set((s["avoid"] as? [String]) ?? [])
        var (_, input) = engine.quickDecode(path, times: ts?.count == path.count ? ts : nil, geometry: g, capitalize: cap, avoid: avoid, before: ctx)
        // LLMC=K: also consider the LLM's top-K next words (LLMGAP: max shape gap to the best).
        if let k = Int(ProcessInfo.processInfo.environment["LLMC"] ?? ""), k > 0, let sc = engine.scorer {
            let lex = engine.lexicon
            let guesses = sc.nextWords(before: ctx, count: k) { w in lex.entry(for: w).map { !$0.offensive && !$0.abbreviation } ?? false }
            let gap = Double(ProcessInfo.processInfo.environment["LLMGAP"] ?? "") ?? 6
            input = engine.addingCandidates(input, words: guesses, path: path, times: ts?.count == path.count ? ts : nil, geometry: g, maxGap: gap)
        }
        let ranked = engine.rerank(input, before: ctx, after: s["after"] as? String ?? "", capitalize: cap)
        if let exp = s["expect"] as? String {
            let tt = ts?.count == path.count ? ts : nil
            let all = engine.decoder.decode(path, times: tt, geometry: g, limit: 100000, priorWeight: 0)
            if let r = all.firstIndex(where: { $0.word.lowercased() == exp }) {
                let pool = engine.decoder.decode(path, times: tt, geometry: g, limit: 24, priorWeight: 0.15)
                print("  expect \(exp): shape rank \(r)/\(all.count) score \(String(format: "%.2f", all[r].shapeScore)); in LLM pool: \(pool.contains { $0.word.lowercased() == exp })")
            } else { print("  expect \(exp): NOT a candidate (\(all.count) cands)") }
        }
        let then = s["final"] as? String ?? "?"
        let now = ranked.first?.word ?? "?"
        let wanted = corrections[id]
        if let w = wanted, !w.isEmpty, !ranked.contains(where: { $0.word.lowercased() == w.lowercased() }),
           let fi = engine.forcedInput(word: w, path: path, times: ts?.count == path.count ? ts : nil, geometry: g,
                                       avoid: avoid, before: ctx, clearness: input.clearness) {
            // What the phone now does with "deleted it and typed/swiped the real word".
            let f = engine.rerank(fi, before: ctx, capitalize: cap)
            if ProcessInfo.processInfo.environment["WHY"] == "1" {
                let gg = engine.touch.apply(to: g)
                let tt = ts?.count == path.count ? ts : nil
                func show(_ word: String) {
                    guard let i = engine.lexicon.entries(forKeys: word.lowercased().filter { $0 >= "a" && $0 <= "z" }).first else { print("    \(word): not in lexicon"); return }
                    let x = engine.decoder.explain(entry: i, path, times: tt, geometry: gg)
                    print("    " + word + ": " + ["dtw","pDtw","worst","pWorst","ds","pS","de","pE","cut","cutCost","userLen","tplLen"].map { String(format: "%@ %.2f", $0, x[$0] ?? 0) }.joined(separator: " "))
                }
                show(w)
                for r in ranked.prefix(2) { show(r.word) }
                let all = engine.decoder.decode(path, times: tt, geometry: gg, limit: 100000, priorWeight: 0)
                if let r = all.firstIndex(where: { $0.word.lowercased() == w.lowercased() }) { print("    shape rank \(r) of \(all.count)") } else { print("    not generated at all") }
            }
            if let r = f.first {
                print(String(format: "  forced %@: shape %.2f lm %.2f total %.2f (top was %.2f) ✂%.1f", r.word, r.shape, r.lm ?? 0, r.total,
                             ranked.first?.total ?? 0, r.trimmed))
            }
        }
        // The word the user ended up with (nil: deleted without replacement / unknown).
        let label: String? = wanted == nil ? then : (wanted!.isEmpty ? nil : wanted)
        if let label, dumpPath != nil {
            var feats = ranked.map(\.features)
            var y = ranked.firstIndex { $0.word.lowercased() == label.lowercased() }
            if y == nil, let fi = engine.forcedInput(word: label, path: path, times: ts?.count == path.count ? ts : nil, geometry: g,
                                                     avoid: avoid, before: ctx, clearness: input.clearness),
               let f = engine.rerank(fi, before: ctx, after: s["after"] as? String ?? "", capitalize: cap).first {
                feats.append(f.features)
                y = feats.count - 1
            }
            if let y, feats.count >= 2 {
                dump.append(["t": s["t"] as? Int ?? 0, "c": feats, "y": y, "corr": wanted != nil, "w": label, "top": now])
            }
        }
        if learnPersonal, let label {
            var pm = engine.personal
            pm.observe(label, before: ctx)
            engine.personal = pm
        }
        if learnTouch {
            // Online: learn from this swipe only after decoding it (what the phone would do).
            let truth = (wanted?.isEmpty == false ? wanted : (wanted == nil ? then : nil))
            if let truth, let e = engine.lexicon.entry(for: truth) {
                let tr = ranked.first { $0.word.lowercased() == truth.lowercased() }?.trimmed ?? 0
                var m = engine.touch
                m.observe(path: path, keys: e.keys, centers: g.centers, trimmed: tr, weight: wanted == nil ? 1 : 0.7)
                engine.touch = m
            }
        }
        var mark = ""
        if let w = wanted, !w.isEmpty {
            known += 1
            if now.lowercased() == w.lowercased() { fixed += 1; mark = "FIXED" } else { mark = "still wrong" }
        } else if wanted == nil {
            if now.lowercased() == then.lowercased() { agree += 1 } else { broke += 1; mark = "CHANGED (was accepted)" }
        } else { mark = "deleted by user" }
        print(String(format: "%@ | then %@ → now %@ %@ | wanted %@ | %@", String(ctx.suffix(30)).debugDescription, then, now, mark, wanted ?? "-",
                     ranked.prefix(4).map { String(format: "%@ s%.1f l%.1f f%.1f", $0.word, $0.shape, $0.lm ?? 0, $0.prior) + (($0.trimmed > 0) ? String(format: " ✂%.1f", $0.trimmed) : "") }.joined(separator: ", ")))
    }
    print("swipes \(swipes.count): unchanged accepted \(agree), changed accepted \(broke), corrections fixed \(fixed)/\(known)")
    if let dumpPath {
        let data = try JSONSerialization.data(withJSONObject: dump)
        try data.write(to: URL(fileURLWithPath: dumpPath))
        print("wrote \(dump.count) labelled swipes to \(dumpPath)")
    }
    if learnTouch {
        print("touch:", engine.touch.summary, "| raw reach obs:", engine.touch.reachN.map { String(format: "%.1f", $0) },
              engine.touch.reachN.indices.map { String(format: "%.2f", engine.touch.reachSum[$0] / max(1e-9, engine.touch.reachN[$0])) })
        let o = engine.touch.offsets()
        print((0..<26).map { String(format: "%@ %+.2f,%+.2f", String(UnicodeScalar(97 + $0)!), o[$0].x, o[$0].y) }.joined(separator: "  "))
    }
    exit(0)
}

if mode == "lmwords" {
    // corecheck <res> lmwords "<text before>" word1,word2,...
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    try engine.loadModel(modelPath: res + "/model.bin", tokenizerPath: res + "/tokenizer.txt")
    let words = CommandLine.arguments[4].split(separator: ",").map(String.init)
    let lp = engine.scorer!.score(words: words, before: CommandLine.arguments[3])
    print(CommandLine.arguments[3].debugDescription, zip(words, lp).map { String(format: "%@ %.2f", $0, $1) }.joined(separator: "  "))
    exit(0)
}

if mode == "treecheck" {
    // Tree-batched scoring must equal plain sequential decoding.
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    try engine.loadModel(modelPath: res + "/model.bin", tokenizerPath: res + "/tokenizer.txt")
    let sc = engine.scorer!, m = sc.model, tk = sc.tokenizer
    let ctx = "I was thinking we could go to the"
    let words = [" store", " beach", " park", " storefront", " st", " beautiful", " be", " parking lot"]
    sc.prepare(context: ctx)
    let base = m.length
    var t0 = now()
    let tree = sc.scoreSequences(words.map { tk.encode($0) }, end: words.map { _ in false })
    let tTree = now() - t0
    t0 = now()
    var seqScores: [Double] = []
    let first = m.forward([], logitsAt: [])
    _ = first
    for w in words {
        let ids = tk.encode(w)
        m.truncate(to: base - 1)
        let lastCtx = tk.encode(ctx).last!
        let outs = m.forward([lastCtx] + ids, logitsAt: Array(0..<ids.count))
        var lp = 0.0
        for (j, id) in ids.enumerated() { lp += Double(outs[j][id]) }
        seqScores.append(lp)
        m.truncate(to: base)
    }
    let tSeq = now() - t0
    for (w, (a, b)) in zip(words, zip(tree, seqScores)) { print(String(format: "%-14@ tree %.4f  seq %.4f  diff %.5f", w.debugDescription, a, b, abs(a - b))) }
    print(String(format: "tree %.0f ms, sequential %.0f ms", tTree * 1000, tSeq * 1000))
    let withEnd = sc.score(words: ["store", "st", "storefront", "be", "beach"], before: ctx + " ")
    print("with word-end:", withEnd.map { String(format: "%.2f", $0) })
    exit(0)
}

if mode == "prof" {
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    try engine.loadModel(modelPath: res + "/model.bin", tokenizerPath: res + "/tokenizer.txt")
    let sc = engine.scorer!, m = sc.model, tk = sc.tokenizer
    sc.prepare(context: "Hey are you coming to the party tonight or should")
    let words = ["save","safe","screw","agree","same","sure","sake","some","sauce","shave","sade","seem","seen","sage","sane","sabe","awe","see","sue","sew","saw","sate","save it","suave"]
    let seqs = words.map { tk.encode(" " + $0) }
    print("tokens:", seqs.map(\.count).reduce(0, +))
    for end in [false, true] {
        let t0 = now()
        for _ in 0..<5 { _ = sc.scoreSequences(seqs, end: seqs.map { _ in end }) }
        print("end=\(end): \(String(format: "%.1f", (now() - t0) * 200)) ms")
    }
    // body only, no heads
    let toks = seqs.flatMap { $0 }
    var parents: [Int] = []
    var off = 0
    for s in seqs { for j in 0..<s.count { parents.append(j == 0 ? -1 : off + j - 1) }; off += s.count }
    var t0 = now()
    for _ in 0..<5 { m.forwardTree(toks, parents: parents, heads: []) { _, _ in } }
    print("body \(toks.count) tokens: \(String(format: "%.1f", (now() - t0) * 200)) ms")
    t0 = now()
    for _ in 0..<5 { m.forwardTree(toks, parents: parents, heads: Array(0..<toks.count)) { _, _ in } }
    print("body+\(toks.count) heads: \(String(format: "%.1f", (now() - t0) * 200)) ms")
    exit(0)
}

/// Human-ish timed swipe at 120 Hz: minimum-jerk motion between letters (slow near each
/// letter, fast between), short dwells on letters, a deliberate stall on doubled letters.
func synthTimed(_ word: String, _ g: KeyGeometry, _ rng: inout RNG, noise: Double, stall: Bool = true,
                letterDwell: ClosedRange<Double> = 0.0...0.04, liftOff: Bool = false,
                reach: [Double]? = nil) -> (pts: [Pt], times: [Double]) {
    let keys = word.lowercased().utf8.filter { $0 >= 97 && $0 <= 122 }.map { Int($0) - 97 }
    // A user who turns short of corner keys aims at these points instead of key centers.
    var collapsed: [Int] = []
    for k in keys where collapsed.last != k { collapsed.append(k) }
    let aims = reach.map { TouchModel.aimPoints(collapsed, centers: g.centers, reach: $0) } ?? collapsed.map { g.centers[$0] }
    var li = -1
    var targets: [(Pt, Double)] = []   // point, dwell
    for (i, k) in keys.enumerated() {
        if i > 0, keys[i - 1] == k {
            if stall { targets[targets.count - 1].1 += Double.random(in: 0.18...0.32, using: &rng) }
            continue
        }
        li += 1
        let c = aims[li]
        targets.append((Pt(c.x + noise * rng.gauss(), c.y + noise * 1.2 * rng.gauss()), Double.random(in: letterDwell, using: &rng)))
    }
    if targets.count == 1 { targets.append((Pt(targets[0].0.x + 0.2, targets[0].0.y + 0.1), 0)) }
    let dt = 1.0 / 120
    var pts: [Pt] = [], times: [Double] = []
    var t = 0.0
    func emit(_ p: Pt) { pts.append(Pt(p.x + 0.02 * rng.gauss(), p.y + 0.02 * rng.gauss())); times.append(t); t += dt }
    // touch-down settle
    for _ in 0..<Int(Double.random(in: 0.02...0.06, using: &rng) / dt) { emit(targets[0].0) }
    for i in 0..<targets.count {
        let (p, dwell) = targets[i]
        if i > 0 {
            let a = targets[i - 1].0
            let dist = a.dist(p)
            let dur = 0.05 + 0.055 * dist   // Fitts-like
            // slight bow so paths are not perfectly straight
            let bow = 0.12 * rng.gauss()
            let steps = max(2, Int(dur / dt))
            for s in 1...steps {
                let u = Double(s) / Double(steps)
                let m = u * u * u * (10 - 15 * u + 6 * u * u)   // minimum-jerk position profile
                let nx = -(p.y - a.y) / max(1e-9, dist), ny = (p.x - a.x) / max(1e-9, dist)
                let b = bow * sin(.pi * m)
                emit(Pt(a.x + (p.x - a.x) * m + nx * b, a.y + (p.y - a.y) * m + ny * b))
            }
        }
        for _ in 0..<Int(dwell / dt) { emit(p) }
    }
    if liftOff, targets.count >= 2 {
        // Real lift-offs (from logs): ~half carry on past the last letter in the direction of
        // travel, some land and then flick off sideways/down, the rest stop on it.
        let r = Double.random(in: 0..<1, using: &rng)
        let a = targets[targets.count - 2].0, p = targets.last!.0
        let d = max(1e-9, a.dist(p))
        var dir = Pt((p.x - a.x) / d, (p.y - a.y) / d)
        var len = 0.0, steps = 0
        if r < 0.5 {
            len = Double.random(in: 0.3...1.6, using: &rng); steps = max(2, Int((0.02 + 0.03 * len) / dt))
        } else if r < 0.7 {
            for _ in 0..<Int(Double.random(in: 0.03...0.1, using: &rng) / dt) { emit(p) }
            let ang = Double.random(in: -1.2...1.2, using: &rng) + atan2(dir.y, dir.x)
            dir = Pt(cos(ang), sin(ang))
            len = Double.random(in: 0.5...1.7, using: &rng); steps = max(2, Int(0.075 / dt))
        }
        if steps > 0 {
            for s in 1...steps {
                let u = Double(s) / Double(steps)
                emit(Pt(p.x + dir.x * len * u, p.y + dir.y * len * u))
            }
        }
    }
    return (pts, times)
}

if mode == "trim" {
    // Lift-off overshoot: full pipeline accuracy with/without end trimming, on swipes that
    // stop cleanly on the last letter and on swipes with realistic lift-offs.
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    try engine.loadModel(modelPath: res + "/model.bin", tokenizerPath: res + "/tokenizer.txt")
    let sentences = try String(contentsOfFile: CommandLine.arguments[3], encoding: .utf8).split(separator: "\n").map(String.init)
    let noise = CommandLine.arguments.count > 4 ? Double(CommandLine.arguments[4])! : 0.3
    let g = KeyGeometry.qwerty(rowHeight: 1.46)
    applyExt(engine.decoder)
    let base = engine.decoder.params
    let only = ProcessInfo.processInfo.environment["ONLY"]
    for lift in [false, true] {
        var rng = RNG(s: 1234)
        struct T { let w: String; let before: String; let cap: Bool; let pts: [Pt]; let ts: [Double] }
        var trials: [T] = []
        for s in sentences {
            var before = ""
            for w in s.split(separator: " ").map(String.init) {
                let bare = w.trimmingCharacters(in: .punctuationCharacters)
                if engine.lexicon.contains(bare) {
                    let (p, t) = synthTimed(bare, g, &rng, noise: noise, liftOff: lift)
                    trials.append(T(w: bare, before: before, cap: before.isEmpty, pts: p, ts: t))
                }
                before += w + " "
            }
        }
        for (name, maxTrim, timed) in [("no trim", 0.0, true), ("trim", base.maxTrim, true), ("trim, no times", base.maxTrim, false)] where only == nil || only == name {
            engine.decoder.params.maxTrim = maxTrim
            var ok = 0
            var errs: [String] = []
            for t in trials {
                let (_, input) = engine.quickDecode(t.pts, times: timed ? t.ts : nil, geometry: g, capitalize: t.cap)
                let r = engine.rerank(input, before: t.before, capitalize: t.cap)
                if r.first?.word.lowercased() == t.w.lowercased() { ok += 1 } else { errs.append("\(t.w)→\(r.first?.word ?? "-")") }
            }
            print(String(format: "%@ | %-15@: %d/%d = %.1f%%", lift ? "lift-offs " : "clean ends", name, ok, trials.count, 100 * Double(ok) / Double(trials.count)))
            print("   errors:", errs.prefix(25).joined(separator: " "))
        }
    }
    engine.decoder.params = base
    exit(0)
}

if mode == "links" {
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    try engine.loadModel(modelPath: res + "/model.bin", tokenizerPath: res + "/tokenizer.txt")
    for ctx in ["sounds good, ", "lol ", "I said "] {
        engine.links = [:]
        let a = engine.completeScored(partial: "ok", before: ctx, capitalize: false, count: 5)
        engine.links = SwipeEngine.linkIndex([["OK", "ok"]])
        let b = engine.completeScored(partial: "ok", before: ctx, capitalize: false, count: 5)
        func show(_ x: [Suggestion]) -> String { x.map { String(format: "%@ lm%.1f", $0.word, $0.lm ?? 0) }.joined(separator: ", ") }
        print(ctx.debugDescription, "\n  plain:  ", show(a), "\n  linked: ", show(b))
    }
    exit(0)
}

if mode == "mem" {
    // MEMCTX=long: a long message before the swipes, so the KV cache fills up as on the phone.
    let memContext = ProcessInfo.processInfo.environment["MEMCTX"] == "long"
        ? String(repeating: "So I was thinking about what you said yesterday and honestly I think that ", count: 8)
        : "I think that "
    // Private (dirty) memory after each stage, roughly what iOS counts against the limit.
    // The mmap'd model file is RssFile, not RssAnon.
    func anon() -> String {
        let s = (try? String(contentsOfFile: "/proc/self/status", encoding: .utf8)) ?? ""
        return s.split(separator: "\n").filter { $0.hasPrefix("RssAnon") || $0.hasPrefix("RssFile") }
            .map { $0.replacingOccurrences(of: "\t", with: "").replacingOccurrences(of: "  ", with: "") }.joined(separator: " ")
    }
    print("start (tokenizer + model mapped):", anon())
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    print("lexicon:", anon())
    try engine.loadModel(modelPath: res + "/model.bin", tokenizerPath: res + "/tokenizer.txt")
    print("engine model:", anon())
    let g = KeyGeometry.qwerty(rowHeight: 1.46)
    var rng = RNG(s: 7)
    for w in ["hello", "keyboard", "something", "the", "because", "tomorrow"] {
        let (pts, ts) = synthTimed(w, g, &rng, noise: 0.3)
        let (_, inp) = engine.quickDecode(pts, times: ts, geometry: g, capitalize: false)
        if w == "hello" { print("  1st decode:", anon()) }
        _ = engine.rerank(inp, before: memContext, capitalize: false)
        if w == "hello" { print("  1st rerank:", anon()) }
    }
    print("after 6 swipes:", anon())
    // The tuning store at its cap: 1500 decisions with ~25 candidates each.
    let nCand = Int(ProcessInfo.processInfo.environment["NCAND"] ?? "25")!
    var ex: [TrainingExample] = []
    for i in 0..<1500 {
        let c = (0..<nCand).map { _ in (0..<ScoreWeights.count).map { _ in Double.random(in: -8...2) } }
        ex.append(TrainingExample(candidates: c, chosen: i % 3, weight: 0.7, kind: "kept"))
    }
    let data = try JSONEncoder().encode(ex)
    ex = []
    print("training.json \(data.count / 1024) KB:", anon())
    var hwm0 = (try? String(contentsOfFile: "/proc/self/status", encoding: .utf8))!.split(separator: "\n").first { $0.hasPrefix("VmHWM") }!
    let back = try JSONDecoder().decode([TrainingExample].self, from: data)
    print("decoded:", anon(), "peak before", hwm0, "after", (try? String(contentsOfFile: "/proc/self/status", encoding: .utf8))!.split(separator: "\n").first { $0.hasPrefix("VmHWM") }!)
    hwm0 = ""
    let f = Calibrator.fit(back)
    print("fit (\(f.examples)):", anon(), (try? String(contentsOfFile: "/proc/self/status", encoding: .utf8))!.split(separator: "\n").first { $0.hasPrefix("VmHWM") }!)
    exit(0)
}

if mode == "timing" {
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    try engine.loadModel(modelPath: res + "/model.bin", tokenizerPath: res + "/tokenizer.txt")
    let g = KeyGeometry.qwerty(rowHeight: 1.46)
    var rng = RNG(s: 1234)
    // Shape-identical pairs that only timing (or context) can separate.
    let cases: [(String, String)] = [
        ("I need a", "tip"), ("I need a", "top"), ("on", "top"), ("a small", "pit"), ("a small", "pot"),
        ("I want", "to"), ("I want", "too"), ("me", "too"), ("a lot", "of"), ("turn it", "off"),
        ("I", "feel"), ("I", "fell"), ("I'll", "see"), ("I", "will"), ("that's", "good"), ("oh my", "god"),
        ("have you", "been"), ("a", "little"), ("it", "looks"), ("I", "need"), ("the", "book"), ("the", "door"),
        ("a", "letter"), ("pretty", "cool"), ("a", "ball"), ("you", "all"), ("the", "hall"), ("I", "agree"),
    ]
    var withT = 0, withoutT = 0, n = 0
    for (ctx, w) in cases {
        for rep in 0..<4 {
            let (pts, ts) = synthTimed(w, g, &rng, noise: 0.25)
            let before = ctx + " "
            let (_, inA) = engine.quickDecode(pts, times: ts, geometry: g, capitalize: false)
            let a = engine.rerank(inA, before: before, capitalize: false)
            let (_, inB) = engine.quickDecode(pts, times: nil, geometry: g, capitalize: false)
            let b = engine.rerank(inB, before: before, capitalize: false)
            n += 1
            let okA = a.first?.word.lowercased() == w, okB = b.first?.word.lowercased() == w
            if okA { withT += 1 }
            if okB { withoutT += 1 }
            if rep == 0 || okA != okB {
                let pz = inA.timing.pauses.map { "\($0.kind.rawValue)@" + String(format: "%.1f,%.1f/%.0fms", $0.p.x, $0.p.y, $0.dwell * 1000) }
                print(String(format: "%-10@ %-6@ timing→%-7@ none→%-7@ %@  | %@", ctx, w, a.first?.word ?? "-", b.first?.word ?? "-",
                             a.prefix(3).map { String(format: "%@ t%.1f d%.0f", $0.word, $0.timing, $0.doubles) }.joined(separator: ", "),
                             pz.joined(separator: " ")))
            }
        }
    }
    print("with timing \(withT)/\(n), without \(withoutT)/\(n)")
    exit(0)
}

if mode == "ab" {
    // Full pipeline accuracy on timed synthetic swipes: word-end on/off x timing on/off.
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    try engine.loadModel(modelPath: res + "/model.bin", tokenizerPath: res + "/tokenizer.txt")
    let sentences = try String(contentsOfFile: CommandLine.arguments[3], encoding: .utf8).split(separator: "\n").map(String.init)
    let stall = CommandLine.arguments.count > 4 ? CommandLine.arguments[4] == "stall" : false
    let g = KeyGeometry.qwerty(rowHeight: 1.46)
    var rng = RNG(s: 99)
    struct T { let w: String; let before: String; let cap: Bool; let pts: [Pt]; let ts: [Double] }
    var trials: [T] = []
    for s in sentences {
        var before = ""
        for w in s.split(separator: " ").map(String.init) {
            let bare = w.trimmingCharacters(in: .punctuationCharacters)
            if engine.lexicon.contains(bare) {
                let (p, t) = synthTimed(bare, g, &rng, noise: 0.3, stall: stall)
                trials.append(T(w: bare, before: before, cap: before.isEmpty, pts: p, ts: t))
            }
            before += w + " "
        }
    }
    var lmMs = 0.0, calls = 0
    for (wordEnd, timing) in [(false, false), (true, false), (false, true), (true, true)] {
        engine.scorer!.useWordEnd = wordEnd
        var ok = 0
        var errs: [String] = []
        for t in trials {
            let (_, input) = engine.quickDecode(t.pts, times: timing ? t.ts : nil, geometry: g, capitalize: t.cap)
            let t0 = now()
            let r = engine.rerank(input, before: t.before, capitalize: t.cap)
            lmMs += (now() - t0) * 1000; calls += 1
            if r.first?.word.lowercased() == t.w.lowercased() { ok += 1 } else { errs.append("\(t.w)→\(r.first?.word ?? "-")") }
        }
        print(String(format: "word-end %@ timing %@: %d/%d = %.1f%%", wordEnd ? "on " : "off", timing ? "on " : "off", ok, trials.count, 100 * Double(ok) / Double(trials.count)))
        print("   errors:", errs.prefix(30).joined(separator: " "))
    }
    print(String(format: "mean rerank %.0f ms", lmMs / Double(calls)))
    exit(0)
}

if mode == "wordend" {
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    try engine.loadModel(modelPath: res + "/model.bin", tokenizerPath: res + "/tokenizer.txt")
    let sc = engine.scorer!
    let cases: [(String, [String])] = [
        ("I really want to", ["go", "goo", "good"]), ("Can you send me the", ["info", "inf", "in"]),
        ("We should", ["meet", "me", "met"]), ("Let's grab some", ["coffee", "cof", "coff"]),
        ("I'm so", ["happy", "hap", "ha"]), ("See you", ["tomorrow", "tom", "to"]),
        ("That was a great", ["movie", "mov", "move"]), ("I'll be there in a", ["minute", "min", "mint"]),
    ]
    for (ctx, ws) in cases {
        sc.useWordEnd = false
        let a = sc.score(words: ws, before: ctx + " ")
        sc.useWordEnd = true
        let b = sc.score(words: ws, before: ctx + " ")
        print(ctx.debugDescription, zip(ws, zip(a, b)).map { String(format: "%@ %.1f→%.1f", $0, $1.0, $1.1) }.joined(separator: "   "))
    }
    exit(0)
}

if mode == "calib" {
    // Fit weights on synthetic "user" decisions and check held-out accuracy.
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    try engine.loadModel(modelPath: res + "/model.bin", tokenizerPath: res + "/tokenizer.txt")
    let sentences = try String(contentsOfFile: CommandLine.arguments[3], encoding: .utf8).split(separator: "\n").map(String.init)
    let noise = Double(CommandLine.arguments.count > 4 ? CommandLine.arguments[4] : "0.45")!
    let shifted = CommandLine.arguments.count > 5 && CommandLine.arguments[5] == "shifted"
    let g = KeyGeometry.qwerty(rowHeight: 1.46)
    var rng = RNG(s: 2024)
    var examples: [(TrainingExample, Bool)] = []   // example, defaultWasRight
    for rep in 0..<3 {
        for s in sentences {
            var before = ""
            for w in s.split(separator: " ").map(String.init) {
                let bare = w.trimmingCharacters(in: .punctuationCharacters)
                if engine.lexicon.contains(bare) {
                    let (p, t) = synthTimed(bare, g, &rng, noise: noise, stall: rep != 1)
                    let (_, input) = engine.quickDecode(p, times: t, geometry: g, capitalize: before.isEmpty)
                    let r = engine.rerank(input, before: before, capitalize: before.isEmpty)
                    if shifted, r.count > 1 {
                        // A different "user": prefers shape and frequency, trusts context less.
                        let truth = ScoreWeights(v: [1.6, 0.25, 0.8, -0.2, -1.0, 0.6, 1.5, 0.3, 0, 0, 0, 0, 0, 0])
                        let noisy = r.map { truth.dot($0.features) + 0.3 * rng.gauss() }
                        let y = noisy.indices.max { noisy[$0] < noisy[$1] }!
                        let right = y == 0
                        examples.append((TrainingExample(candidates: r.map(\.features), chosen: y, weight: right ? 1.0 : 1.0,
                                                         kind: right ? "kept" : "pick"), right))
                    } else if let y = r.firstIndex(where: { $0.word.lowercased() == bare.lowercased() }) {
                        // A correction when the keyboard was wrong, a silent keep when right.
                        let right = y == 0
                        examples.append((TrainingExample(candidates: r.map(\.features), chosen: y, weight: right ? 0.7 : 1.0,
                                                         kind: right ? "kept" : "pick"), right))
                    }
                }
                before += w + " "
            }
        }
    }
    let train = examples.enumerated().filter { $0.offset % 2 == 0 }.map(\.element.0)
    let test = examples.enumerated().filter { $0.offset % 2 == 1 }.map(\.element.0)
    for n in [20, 50, 100, train.count] {
        let t0 = now()
        let fit = Calibrator.fit(Array(train.prefix(n)))
        let ms = (now() - t0) * 1000
        let evalFit = Calibrator.fit(test, from: fit.weights)  // only for its accuracy numbers on test
        _ = evalFit
        func acc(_ w: ScoreWeights) -> Double {
            Double(test.filter { ex in ex.c.indices.max { w.dot(ex.c[$0]) < w.dot(ex.c[$1]) } == ex.y }.count) / Double(test.count)
        }
        print(String(format: "n=%3d  fit %.0f ms  weights %@  test acc %.1f%% (defaults %.1f%%)", n, ms,
                     zip(ScoreWeights.names, fit.weights.v).map { String(format: "%@ %.2f", $0, $1) }.joined(separator: ", "),
                     acc(fit.weights) * 100, acc(.defaults) * 100))
    }
    exit(0)
}

if mode == "retro" {
    // Swipe sentences word by word; after each word, try fixing the previous one.
    // Count fixes that repair an error vs. fixes that break a correct word.
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    try engine.loadModel(modelPath: res + "/model.bin", tokenizerPath: res + "/tokenizer.txt")
    let sentences = try String(contentsOfFile: CommandLine.arguments[3], encoding: .utf8).split(separator: "\n").map(String.init)
    let noise = Double(CommandLine.arguments.count > 4 ? CommandLine.arguments[4] : "0.45")!
    if CommandLine.arguments.count > 6 {
        engine.retroMargin = Double(CommandLine.arguments[5])!
        engine.retroCloseness = Double(CommandLine.arguments[6])!
    }
    let g = KeyGeometry.qwerty(rowHeight: 1.46)
    var rng = RNG(s: 777)
    var repaired = 0, broke = 0, wrongSwap = 0, prevErrors = 0, words = 0
    var ms = 0.0, calls = 0
    for rep in 0..<2 {
        for s in sentences {
            var text = ""
            var prev: (truth: String, word: String, ranked: [RankedWord], before: String)?
            for w in s.split(separator: " ").map(String.init) {
                let bare = w.trimmingCharacters(in: .punctuationCharacters)
                guard engine.lexicon.contains(bare), bare == w else { prev = nil; text += w + " "; continue }
                let (p, t) = synthTimed(bare, g, &rng, noise: noise, stall: rep == 0)
                let cap = text.isEmpty
                let (_, input) = engine.quickDecode(p, times: t, geometry: g, capitalize: cap)
                let r = engine.rerank(input, before: text, capitalize: cap)
                guard let top = r.first else { prev = nil; text += w + " "; continue }
                words += 1
                if let pv = prev {
                    let pvWrong = pv.word.lowercased() != pv.truth.lowercased()
                    if pvWrong { prevErrors += 1 }
                    let t0 = now()
                    let fix = engine.retroFix(prev: pv.ranked, prevWord: pv.word, prevBefore: pv.before, cur: r, curWord: top.word)
                    ms += (now() - t0) * 1000; calls += 1
                    if let fix {
                        let nowRight = fix.prev.lowercased() == pv.truth.lowercased()
                        if pvWrong && nowRight { repaired += 1 } else if !pvWrong { broke += 1 } else { wrongSwap += 1 }
                        print(String(format: "%@ “%@ %@” → “%@ %@” (gain %.1f) truth “%@ %@” %@", String(pv.before.suffix(25)).debugDescription,
                                     pv.word, top.word, fix.prev, fix.cur, fix.gain, pv.truth, bare,
                                     pvWrong && nowRight ? "REPAIRED" : !pvWrong ? "BROKE" : "still wrong"))
                        text = pv.before + fix.prev + " "
                        prev = (bare, fix.cur, r, text)
                        text += fix.cur + " "
                        continue
                    }
                }
                prev = (bare, top.word, r, text)
                text += top.word + " "
            }
        }
    }
    print("words \(words), previous-word errors seen \(prevErrors): repaired \(repaired), broke \(broke), wrong→other wrong \(wrongSwap); mean retro check \(String(format: "%.0f", ms / Double(max(1, calls)))) ms")
    exit(0)
}

if mode == "after" {
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    try engine.loadModel(modelPath: res + "/model.bin", tokenizerPath: res + "/tokenizer.txt")
    let sc = engine.scorer!
    let cases: [(String, String, [String])] = [
        ("Yesterday I", " to the store", ["went", "want", "west"]),
        ("Can you", " me the file?", ["send", "seen", "sand"]),
        ("I think", " should go", ["we", "were", "wee"]),
        ("The", " is barking", ["dog", "fog", "dig"]),
    ]
    for (b, a, ws) in cases {
        let without = sc.score(words: ws, before: b + " ")
        let with = sc.score(words: ws, before: b + " ", after: a)
        print("\(b) ___\(a):", zip(ws, zip(without, with)).map { String(format: "%@ %.1f→%.1f", $0, $1.0, $1.1) }.joined(separator: "  "))
    }
    exit(0)
}

if mode == "touch" {
    // A simulated user who lands off-center (top row low, home row a bit left, edges pulled
    // in): learn the touch model online from the first half, test on the second half.
    let engine = try SwipeEngine(lexiconPath: res + "/lexicon.txt")
    try engine.loadModel(modelPath: res + "/model.bin", tokenizerPath: res + "/tokenizer.txt")
    let sentences = try String(contentsOfFile: CommandLine.arguments[3], encoding: .utf8).split(separator: "\n").map(String.init)
    let noise = CommandLine.arguments.count > 4 ? Double(CommandLine.arguments[4])! : 0.35
    let drawn = KeyGeometry.qwerty(rowHeight: 1.46)
    let rowOff = [Pt(0, 0.4), Pt(-0.15, 0.1), Pt(0.1, -0.1)]
    var aimed = drawn
    for (r, row) in ["qwertyuiop", "asdfghjkl", "zxcvbnm"].enumerated() {
        for b in row.utf8 {
            let k = Int(b) - 97
            var x = rowOff[r].x
            if b == UInt8(ascii: "a") || b == UInt8(ascii: "q") || b == UInt8(ascii: "z") { x += 0.3 }
            if b == UInt8(ascii: "p") || b == UInt8(ascii: "l") { x -= 0.3 }
            aimed.centers[k] = Pt(drawn.centers[k].x + x, drawn.centers[k].y + rowOff[r].y)
        }
    }
    // This user also turns well short of corner keys (env USERREACH="edge,inner").
    let userReach = (ProcessInfo.processInfo.environment["USERREACH"] ?? "0.45,0.3").split(separator: ",").map { Double($0)! }
    var rng = RNG(s: 777)
    struct T { let w: String; let before: String; let cap: Bool; let pts: [Pt]; let ts: [Double] }
    var trials: [T] = []
    for _ in 0..<2 {
        for s in sentences {
            var before = ""
            for w in s.split(separator: " ").map(String.init) {
                let bare = w.trimmingCharacters(in: .punctuationCharacters)
                if engine.lexicon.contains(bare) {
                    let (p, t) = synthTimed(bare, aimed, &rng, noise: noise, liftOff: true, reach: userReach)
                    trials.append(T(w: bare, before: before, cap: before.isEmpty, pts: p, ts: t))
                }
                before += w + " "
            }
        }
    }
    let half = trials.count / 2
    func run(_ ts: ArraySlice<T>, learn: Bool) -> Int {
        var ok = 0
        for t in ts {
            let (_, input) = engine.quickDecode(t.pts, times: t.ts, geometry: drawn, capitalize: t.cap)
            let r = engine.rerank(input, before: t.before, capitalize: t.cap)
            if r.first?.word.lowercased() == t.w.lowercased() { ok += 1 }
            if learn, let e = engine.lexicon.entry(for: t.w) {
                var m = engine.touch
                m.observe(path: t.pts, keys: e.keys, centers: drawn.centers,
                          trimmed: r.first { $0.word.lowercased() == t.w.lowercased() }?.trimmed ?? 0)
                engine.touch = m
            }
        }
        return ok
    }
    let test = trials[half...]
    let saved = engine.touch
    var zero = TouchModel()
    zero.reachN = [1e9, 1e9]   // pins reach at 0: templates through key centers
    engine.touch = zero
    let noReach = run(test, learn: false)
    engine.touch = saved
    let before = run(test, learn: false)
    let learnOK = run(trials[..<half], learn: true)
    print("learned from \(half) swipes (\(learnOK) right while learning):", engine.touch.summary)
    let after = run(test, learn: false)
    print(String(format: "held-out %d swipes: no reach %.1f%%, default reach %.1f%%, learned model %.1f%%", test.count,
                 100 * Double(noReach) / Double(test.count), 100 * Double(before) / Double(test.count), 100 * Double(after) / Double(test.count)))
    print("learned reach:", engine.touch.reach, "true:", userReach)
    let o = engine.touch.offsets()
    print("a", o[0], "l", o[11], "t", o[19], "v", o[21])
    exit(0)
}

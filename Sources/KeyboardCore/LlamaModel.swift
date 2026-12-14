import CKernels
import Foundation

#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

public enum ModelError: Error, CustomStringConvertible {
    case open(String)
    case format(String)

    public var description: String {
        switch self {
        case .open(let s): return "open failed: \(s)"
        case .format(let s): return "bad model file: \(s)"
        }
    }
}

/// An int8 weight matrix living inside the memory-mapped model file.
struct Q8Tensor {
    let weights: UnsafePointer<Int8>
    let scales: UnsafePointer<Float>
    let rows: Int
    let cols: Int
}

struct LayerWeights {
    let attnNorm: UnsafePointer<Float>
    let wq, wk, wv, wo: Q8Tensor
    let ffnNorm: UnsafePointer<Float>
    let wGate, wUp, wDown: Q8Tensor
}

/// Minimal Llama-architecture inference (SmolLM2-135M) with a KV cache.
///
/// The weights are mmap'd read-only: those pages are clean and file-backed, so the
/// kernel can drop and re-read them under pressure, and they are not counted the way
/// heap allocations are. The dirty memory we own is the KV cache (half precision, up to
/// ~6 MB at 256 positions) plus scratch buffers while a pass runs.
///
/// Not thread-safe: use from one queue.
public final class LlamaModel {
    public let dim, hidden, nLayers, nHeads, nKVHeads, vocabSize, headDim: Int
    public let maxSeq: Int
    let ropeTheta: Float
    let eps: Float

    private let base: UnsafeMutableRawPointer
    private let mappedSize: Int
    private let embed: Q8Tensor
    private let layers: [LayerWeights]
    private let finalNorm: UnsafePointer<Float>

    /// Half precision (2 bytes per value), written and read only by the C kernels.
    private var kCache: [UnsafeMutableRawPointer]
    private var vCache: [UnsafeMutableRawPointer]
    /// Number of positions currently held in the KV cache.
    public private(set) var length = 0

    private let threads: Int

    public init(path: String, maxSeq: Int = 256) throws {
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else { throw ModelError.open(path) }
        defer { close(fd) }
        var st = stat()
        guard fstat(fd, &st) == 0 else { throw ModelError.open(path) }
        let size = Int(st.st_size)
        guard let p = mmap(nil, size, PROT_READ, MAP_PRIVATE, fd, 0), p != MAP_FAILED else {
            throw ModelError.open("mmap \(path)")
        }
        base = p
        mappedSize = size

        let hdr = UnsafeRawPointer(p)
        guard size > 64, String(bytes: UnsafeRawBufferPointer(start: hdr, count: 4), encoding: .ascii) == "SLM1"
        else { throw ModelError.format("magic") }
        func u32(_ i: Int) -> Int { Int(hdr.loadUnaligned(fromByteOffset: 4 + 4 * i, as: UInt32.self)) }
        guard u32(0) == 1 else { throw ModelError.format("version") }
        dim = u32(1); hidden = u32(2); nLayers = u32(3); nHeads = u32(4)
        nKVHeads = u32(5); vocabSize = u32(6); headDim = u32(7)
        ropeTheta = hdr.loadUnaligned(fromByteOffset: 36, as: Float.self)
        eps = hdr.loadUnaligned(fromByteOffset: 40, as: Float.self)
        self.maxSeq = maxSeq

        var off = 44
        func align() { off = (off + 63) & ~63 }
        func f32(_ n: Int) throws -> UnsafePointer<Float> {
            align()
            guard off + n * 4 <= size else { throw ModelError.format("truncated") }
            defer { off += n * 4 }
            return UnsafePointer(hdr.advanced(by: off).assumingMemoryBound(to: Float.self))
        }
        func q8(_ rows: Int, _ cols: Int) throws -> Q8Tensor {
            align()
            guard off + rows * cols <= size else { throw ModelError.format("truncated") }
            let w = UnsafePointer(hdr.advanced(by: off).assumingMemoryBound(to: Int8.self))
            off += rows * cols
            let s = try f32(rows)
            return Q8Tensor(weights: w, scales: s, rows: rows, cols: cols)
        }
        let kvDim = nKVHeads * headDim
        embed = try q8(vocabSize, dim)
        var ls: [LayerWeights] = []
        for _ in 0..<nLayers {
            let an = try f32(dim)
            let q = try q8(dim, dim), k = try q8(kvDim, dim), v = try q8(kvDim, dim), o = try q8(dim, dim)
            let fn = try f32(dim)
            let g = try q8(hidden, dim), u = try q8(hidden, dim), d = try q8(dim, hidden)
            ls.append(LayerWeights(attnNorm: an, wq: q, wk: k, wv: v, wo: o, ffnNorm: fn, wGate: g, wUp: u, wDown: d))
        }
        layers = ls
        finalNorm = try f32(dim)

        kCache = (0..<nLayers).map { _ in .allocate(byteCount: maxSeq * kvDim * 2, alignment: 16) }
        vCache = (0..<nLayers).map { _ in .allocate(byteCount: maxSeq * kvDim * 2, alignment: 16) }
        threads = max(1, min(4, ProcessInfo.processInfo.activeProcessorCount))
    }

    deinit {
        munmap(base, mappedSize)
        kCache.forEach { $0.deallocate() }
        vCache.forEach { $0.deallocate() }
    }

    /// Drop cached positions beyond `n` (used to rewind after speculative scoring).
    public func truncate(to n: Int) {
        length = min(length, max(0, n))
    }

    /// Run `tokens` (appended after the cached positions) and return log-probabilities
    /// over the vocabulary at each position listed in `logitsAt` (indices into `tokens`).
    @discardableResult
    public func forward(_ tokens: [Int], logitsAt: [Int]) -> [[Float]] {
        let n = tokens.count
        guard n > 0 else { return [] }
        precondition(length + n <= maxSeq, "context overflow")
        let x = run(tokens, positions: (0..<n).map { length + $0 }, ancestors: nil)
        defer { x.deallocate() }
        length += n
        var out: [[Float]] = []
        heads(x, n: n, at: logitsAt.filter { $0 >= 0 && $0 < n }) { _, row in out.append(Array(row)) }
        return out
    }

    /// Free cache positions after the current length.
    public var room: Int { maxSeq - length }

    /// Speculative tree decoding: node `i` holds `tokens[i]` and continues `parents[i]`
    /// (-1 = the cached prefix, otherwise an earlier node). Each node attends to the cached
    /// prefix plus its own ancestors, so many alternative continuations share one batched
    /// pass. Nothing is kept: the cache length is unchanged afterwards. For each node in
    /// `heads`, `visit(node, logProbs)` receives the next-token log-probabilities (the
    /// buffer is reused: copy what you need).
    public func forwardTree(_ tokens: [Int], parents: [Int], heads wanted: [Int],
                            visit: (Int, UnsafeBufferPointer<Float>) -> Void) {
        let n = tokens.count
        guard n > 0 else { return }
        precondition(parents.count == n && length + n <= maxSeq, "tree overflow")
        var depth = [Int](repeating: 0, count: n)
        var anc: [[Int32]] = []
        anc.reserveCapacity(n)
        for i in 0..<n {
            let p = parents[i]
            precondition(p < i, "parents must come first")
            if p >= 0 {
                depth[i] = depth[p] + 1
                anc.append(anc[p] + [Int32(length + i)])
            } else {
                anc.append([Int32(length + i)])
            }
        }
        let x = run(tokens, positions: depth.map { length + $0 }, ancestors: anc)
        defer { x.deallocate() }
        heads(x, n: n, at: wanted.filter { $0 >= 0 && $0 < n }, visit: visit)
    }

    /// The transformer body. Node t is written to cache slot `length + t` at RoPE position
    /// `positions[t]`. With `ancestors == nil` attention is causal over the contiguous
    /// cache; otherwise node t sees [0, length) plus the slots in `ancestors[t]`.
    /// Returns the final hidden states [n x dim] (caller deallocates).
    private func run(_ tokens: [Int], positions: [Int], ancestors: [[Int32]]?) -> UnsafeMutablePointer<Float> {
        let n = tokens.count
        let kvDim = nKVHeads * headDim
        let group = nHeads / nKVHeads

        func buf(_ c: Int) -> UnsafeMutablePointer<Float> {
            let p = UnsafeMutablePointer<Float>.allocate(capacity: c)
            p.initialize(repeating: 0, count: c)
            return p
        }
        let x = buf(n * dim), xn = buf(n * dim), q = buf(n * dim), att = buf(n * dim), tmp = buf(n * dim)
        let k = buf(n * kvDim), v = buf(n * kvDim)
        let gate = buf(n * hidden), up = buf(n * hidden)
        let scratch = buf(maxSeq)
        defer { [xn, q, att, tmp, k, v, gate, up, scratch].forEach { $0.deallocate() } }

        // Embedding lookup (dequantize the int8 row).
        for (t, tok) in tokens.enumerated() {
            let row = embed.weights + tok * dim
            let s = embed.scales[tok]
            for i in 0..<dim { x[t * dim + i] = Float(row[i]) * s }
        }

        for (l, L) in layers.enumerated() {
            for t in 0..<n { rmsnorm(xn + t * dim, x + t * dim, L.attnNorm, Int32(dim), eps) }
            matmul(L.wq, xn, n, q)
            matmul(L.wk, xn, n, k)
            matmul(L.wv, xn, n, v)
            let kc = kCache[l], vc = vCache[l]
            for t in 0..<n {
                let pos = positions[t], slot = length + t
                rope_apply(q + t * dim, Int32(nHeads), Int32(headDim), Int32(pos), ropeTheta)
                rope_apply(k + t * kvDim, Int32(nKVHeads), Int32(headDim), Int32(pos), ropeTheta)
                kv_store(kc + slot * kvDim * 2, k + t * kvDim, Int32(kvDim))
                kv_store(vc + slot * kvDim * 2, v + t * kvDim, Int32(kvDim))
            }
            for t in 0..<n {
                for h in 0..<nHeads {
                    let kvOff = (h / group) * headDim
                    let o = att + t * dim + h * headDim, qh = q + t * dim + h * headDim
                    if let ancestors {
                        ancestors[t].withUnsafeBufferPointer { e in
                            attend_head_idx(o, qh, kc, vc, Int32(length), e.baseAddress, Int32(e.count),
                                            Int32(kvDim), Int32(kvOff), Int32(headDim), scratch)
                        }
                    } else {
                        attend_head(o, qh, kc, vc, Int32(length + t + 1), Int32(kvDim), Int32(kvOff), Int32(headDim), scratch)
                    }
                }
            }
            matmul(L.wo, att, n, tmp)
            vec_add(x, tmp, Int32(n * dim))

            for t in 0..<n { rmsnorm(xn + t * dim, x + t * dim, L.ffnNorm, Int32(dim), eps) }
            matmul(L.wGate, xn, n, gate)
            matmul(L.wUp, xn, n, up)
            silu_mul(gate, up, Int32(n * hidden))
            matmul(L.wDown, gate, n, tmp)
            vec_add(x, tmp, Int32(n * dim))
        }
        return x
    }

    /// LM head (tied embeddings) for the selected rows of `x`, in chunks to bound memory.
    private func heads(_ x: UnsafeMutablePointer<Float>, n: Int, at sel: [Int],
                       visit: (Int, UnsafeBufferPointer<Float>) -> Void) {
        guard !sel.isEmpty else { return }
        let chunk = 16
        let hs = UnsafeMutablePointer<Float>.allocate(capacity: chunk * dim)
        let logits = UnsafeMutablePointer<Float>.allocate(capacity: chunk * vocabSize)
        defer { hs.deallocate(); logits.deallocate() }
        var i = 0
        while i < sel.count {
            let part = Array(sel[i..<min(sel.count, i + chunk)])
            for (j, t) in part.enumerated() { rmsnorm(hs + j * dim, x + t * dim, finalNorm, Int32(dim), eps) }
            matmul(embed, hs, part.count, logits)
            for (j, t) in part.enumerated() {
                let row = logits + j * vocabSize
                log_softmax(row, Int32(vocabSize))
                visit(t, UnsafeBufferPointer(start: row, count: vocabSize))
            }
            i += chunk
        }
    }

    /// out[n x rows] = x[n x cols] * W^T, split across cores by rows.
    private func matmul(_ w: Q8Tensor, _ x: UnsafePointer<Float>, _ n: Int, _ out: UnsafeMutablePointer<Float>) {
        let rows = w.rows
        let chunks = rows >= 256 ? threads * 2 : 1
        let per = (rows + chunks - 1) / chunks
        if chunks == 1 {
            q8_matmul_rows(w.weights, w.scales, Int32(rows), Int32(w.cols), x, Int32(n), out, 0, Int32(rows))
            return
        }
        DispatchQueue.concurrentPerform(iterations: chunks) { c in
            let r0 = c * per, r1 = min(rows, r0 + per)
            if r0 < r1 {
                q8_matmul_rows(w.weights, w.scales, Int32(rows), Int32(w.cols), x, Int32(n), out, Int32(r0), Int32(r1))
            }
        }
    }
}

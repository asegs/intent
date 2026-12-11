import Foundation

/// Read-only bytes of a packed table (lexicon.bin, tokenizer.bin): either a file mapped
/// from disk, or a buffer built in memory (when packing from the .txt source).
///
/// A mapped file costs almost nothing against the keyboard's memory limit: its pages are
/// clean and file-backed, so iOS can drop them and read them back from disk instead of
/// counting them as the keyboard's own memory. That's what the model already does.
final class PackedBytes {
    let base: UnsafeRawPointer
    let count: Int
    private let mapped: Bool
    var isMapped: Bool { mapped }

    init(mapping path: String) throws {
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else { throw ModelError.open(path) }
        defer { close(fd) }
        var st = stat()
        guard fstat(fd, &st) == 0, st.st_size > 0 else { throw ModelError.open(path) }
        count = Int(st.st_size)
        guard let p = mmap(nil, count, PROT_READ, MAP_PRIVATE, fd, 0), p != MAP_FAILED else {
            throw ModelError.open("mmap \(path)")
        }
        base = UnsafeRawPointer(p)
        mapped = true
    }

    init(_ bytes: [UInt8]) {
        let p = UnsafeMutableRawPointer.allocate(byteCount: max(1, bytes.count), alignment: 8)
        bytes.withUnsafeBytes { p.copyMemory(from: $0.baseAddress!, byteCount: bytes.count) }
        base = UnsafeRawPointer(p)
        count = bytes.count
        mapped = false
    }

    deinit {
        if mapped { munmap(UnsafeMutableRawPointer(mutating: base), count) } else { UnsafeMutableRawPointer(mutating: base).deallocate() }
    }

    func write(to path: String) throws {
        try Data(bytes: base, count: count).write(to: URL(fileURLWithPath: path))
    }

    @inline(__always) func u32(_ off: Int) -> UInt32 { base.loadUnaligned(fromByteOffset: off, as: UInt32.self) }
    @inline(__always) func i32(_ off: Int) -> Int32 { base.loadUnaligned(fromByteOffset: off, as: Int32.self) }
    @inline(__always) func f32(_ off: Int) -> Float { base.loadUnaligned(fromByteOffset: off, as: Float.self) }
    @inline(__always) func u8(_ off: Int) -> UInt8 { base.load(fromByteOffset: off, as: UInt8.self) }
    func bytes(_ off: Int, _ n: Int) -> UnsafeRawBufferPointer { UnsafeRawBufferPointer(start: base + off, count: n) }
    func string(_ off: Int, _ n: Int) -> String { String(decoding: bytes(off, n), as: UTF8.self) }
    func magic() -> String { String(decoding: bytes(0, 4), as: UTF8.self) }
}

/// Builds a packed table: a 4-byte magic, then u32 fields and sections.
struct PackWriter {
    var bytes: [UInt8] = []
    init(magic: String) { bytes += Array(magic.utf8) }
    var offset: Int { bytes.count }
    mutating func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { bytes += $0 } }
    mutating func i32(_ v: Int32) { withUnsafeBytes(of: v.littleEndian) { bytes += $0 } }
    mutating func f32(_ v: Float) { withUnsafeBytes(of: v.bitPattern.littleEndian) { bytes += $0 } }
    mutating func u8(_ v: UInt8) { bytes.append(v) }
    mutating func raw<S: Sequence>(_ s: S) where S.Element == UInt8 { bytes += s }
    mutating func align() { while bytes.count % 4 != 0 { bytes.append(0) } }
    /// Overwrite a u32 written earlier (a section offset).
    mutating func patch(_ at: Int, _ v: UInt32) {
        withUnsafeBytes(of: v.littleEndian) { for i in 0..<4 { bytes[at + i] = $0[i] } }
    }
}

/// FNV-1a: the hash used by the packed lookup tables.
@inline(__always) func fnv1a<C: Collection>(_ b: C) -> UInt32 where C.Element == UInt8 {
    var h: UInt32 = 2166136261
    for x in b { h = (h ^ UInt32(x)) &* 16777619 }
    return h
}

/// Size and hash of a source .txt, kept in the packed file built from it: a packed file
/// whose stamp doesn't match is stale and the .txt is read instead. The source is mapped,
/// not read, so checking costs no memory.
func sourceStamp(_ path: String) -> (size: UInt32, hash: UInt32)? {
    guard let f = try? PackedBytes(mapping: path) else { return nil }
    return (UInt32(truncatingIfNeeded: f.count), fnv1a(f.bytes(0, f.count)))
}

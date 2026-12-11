#!/usr/bin/env python3
"""Turn crash events in an Intent log into function names / source lines.

  tools/symbolize.py archive          save the current release build's debug symbols
                                      (tools/dsyms/<UUID>), so later logs can be decoded
  tools/symbolize.py LOG              print every crash event in LOG, stacks symbolized

The keyboard logs {"e":"crash","sig":…,"uuid":…,"stack":["0x1234 +",…]}: "+" marks an
offset into the keyboard binary; other addresses are in system libraries (not decoded).
"""
import json, os, struct, subprocess, sys, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, ".build/arm64-apple-ios/release/SwipeKeyboardExtension-Extension.dSYM")
DSYMS = os.path.join(ROOT, "tools/dsyms")
SYMBOLIZER = shutil.which("llvm-symbolizer") or "/usr/lib/swift/bin/llvm-symbolizer"
DEMANGLE = shutil.which("swift-demangle") or "/usr/lib/swift/bin/swift-demangle"

def demangle(name):
    try: return subprocess.run([DEMANGLE, "--simplified", name], capture_output=True, text=True).stdout.strip().split("---> ")[-1] or name
    except Exception: return name
BASE = 0x100000000   # __TEXT vmaddr of an arm64 iOS executable

def dwarf(dsym):
    d = os.path.join(dsym, "Contents/Resources/DWARF")
    return os.path.join(d, os.listdir(d)[0])

def uuid_of(path):
    b = open(path, "rb").read(1 << 16)
    magic, _, _, _, ncmds, _, _, _ = struct.unpack_from("<IiiIIIII", b, 0)
    off = 32
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", b, off)
        if cmd == 0x1B:
            return b[off + 8: off + 24].hex().upper()
        off += size
    return ""

def archive():
    u = uuid_of(dwarf(BUILD))
    dst = os.path.join(DSYMS, u)
    if not os.path.exists(dst):
        shutil.copytree(BUILD, dst)
    print("archived", u)

def find(u):
    p = os.path.join(DSYMS, u)
    if os.path.exists(p): return dwarf(p)
    if os.path.exists(BUILD) and uuid_of(dwarf(BUILD)) == u: return dwarf(BUILD)
    return None

def main(log):
    for line in open(log, encoding="utf-8", errors="replace"):
        if '"crash"' not in line: continue
        try: e = json.loads(line)
        except Exception: continue
        if e.get("e") != "crash": continue
        print(f"crash t={e.get('t')} sig={e.get('sig', 'none (killed)')} during={e.get('last')} mem={e.get('mem')}MB up={e.get('up')}s")
        stack = e.get("stack") or []
        obj = find(e.get("uuid", "")) if stack else None
        if stack and not obj: print("  (no debug symbols for build", e.get("uuid"), ")")
        for s in stack:
            if s.endswith("+") and obj:
                a = hex(int(s.split()[0], 16) + BASE)
                out = subprocess.run([SYMBOLIZER, "--demangle", f"--obj={obj}", a], capture_output=True, text=True).stdout.split("\n")
                print("  ", demangle(out[0]), "  ", out[1] if len(out) > 1 else "")
            else:
                print("  ", s)

if __name__ == "__main__":
    archive() if sys.argv[1] == "archive" else main(sys.argv[1])

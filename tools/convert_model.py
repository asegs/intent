"""Convert a HuggingFace Llama-architecture checkpoint (SmolLM2-135M) into the
compact int8 format read by KeyboardCore/LlamaModel.swift.

File layout (little endian, every section 64-byte aligned):
  header (64 bytes): b'SLM1', u32 version=1, u32 dim, hidden, layers, heads,
                     kvHeads, vocab, headDim, f32 ropeTheta, f32 rmsEps
  embed           : Q8 [vocab x dim]   (tied: also used as the LM head)
  per layer       : f32 attnNorm[dim], Q8 wq, wk, wv, wo,
                    f32 ffnNorm[dim], Q8 wGate, wUp, wDown
  final norm      : f32 [dim]
Q8 tensor = int8 weights [rows x cols] row-major, then f32 scale per row
(symmetric: w ~= q * scale).

Usage: python -I convert_model.py <hf_dir> <out_dir>
Writes <out_dir>/model.bin and <out_dir>/tokenizer.txt
"""
import json
import struct
import sys

import numpy as np

ALIGN = 64


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            a, b = info["data_offsets"]
            f.seek(base + a)
            raw = f.read(b - a)
            if info["dtype"] == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
                arr = u16.view(np.float32)
            elif info["dtype"] == "F32":
                arr = np.frombuffer(raw, dtype=np.float32)
            else:
                raise ValueError(info["dtype"])
            out[name] = arr.reshape(info["shape"]).astype(np.float32)
        return out


class Writer:
    def __init__(self, f):
        self.f = f
        self.pos = 0

    def write(self, b):
        self.f.write(b)
        self.pos += len(b)

    def align(self):
        pad = (-self.pos) % ALIGN
        self.write(b"\0" * pad)

    def f32(self, arr):
        self.align()
        self.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())

    def q8(self, w):
        self.align()
        scale = np.abs(w).max(axis=1) / 127.0
        scale[scale == 0] = 1.0
        q = np.clip(np.round(w / scale[:, None]), -127, 127).astype(np.int8)
        self.write(q.tobytes())
        self.align()
        self.write(scale.astype("<f4").tobytes())


def main():
    src, dst = sys.argv[1], sys.argv[2]
    cfg = json.load(open(f"{src}/config.json"))
    assert cfg["tie_word_embeddings"], "converter assumes tied embeddings"
    assert not cfg.get("rope_scaling"), "rope scaling not supported"
    w = load_safetensors(f"{src}/model.safetensors")
    dim = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    hdr = struct.pack(
        "<4s8I2f",
        b"SLM1",
        1,
        dim,
        cfg["intermediate_size"],
        cfg["num_hidden_layers"],
        heads,
        cfg["num_key_value_heads"],
        cfg["vocab_size"],
        dim // heads,
        float(cfg["rope_theta"]),
        float(cfg["rms_norm_eps"]),
    )
    with open(f"{dst}/model.bin", "wb") as f:
        out = Writer(f)
        out.write(hdr)
        out.q8(w["model.embed_tokens.weight"])
        for i in range(cfg["num_hidden_layers"]):
            p = f"model.layers.{i}."
            out.f32(w[p + "input_layernorm.weight"])
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                out.q8(w[p + f"self_attn.{n}.weight"])
            out.f32(w[p + "post_attention_layernorm.weight"])
            for n in ("gate_proj", "up_proj", "down_proj"):
                out.q8(w[p + f"mlp.{n}.weight"])
        out.f32(w["model.norm.weight"])
        out.align()
    print("model.bin bytes:", out.pos)

    tok = json.load(open(f"{src}/tokenizer.json"))
    model = tok["model"]
    assert model["type"] == "BPE"
    vocab = [None] * len(model["vocab"])
    for s, i in model["vocab"].items():
        vocab[i] = s
    for t in tok["added_tokens"]:
        if t["id"] < len(vocab):
            vocab[t["id"]] = t["content"]
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    for s in vocab + merges:
        assert "\n" not in s
    with open(f"{dst}/tokenizer.txt", "w", encoding="utf-8") as f:
        f.write(f"{len(vocab)} {len(merges)}\n")
        f.write("\n".join(vocab) + "\n")
        f.write("\n".join(merges) + "\n")
    print("tokenizer:", len(vocab), "tokens", len(merges), "merges")


if __name__ == "__main__":
    main()

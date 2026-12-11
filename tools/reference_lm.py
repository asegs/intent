"""Full-precision numpy reference forward pass for SmolLM2 (to validate the Swift int8 engine).
Usage: python -I reference_lm.py <hf_dir> <token ids...>   -> prints top-5 next tokens with log-probs"""
import json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from convert_model import load_safetensors

d = sys.argv[1]; toks = [int(t) for t in sys.argv[2:]]
cfg = json.load(open(d + "/config.json")); W = load_safetensors(d + "/model.safetensors")
D = cfg["hidden_size"]; H = cfg["num_attention_heads"]; KV = cfg["num_key_value_heads"]; hd = D // H
eps = cfg["rms_norm_eps"]; theta = cfg["rope_theta"]; n = len(toks)
def rms(x, w): return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w
inv = theta ** (-np.arange(0, hd, 2) / hd); ang = np.arange(n)[:, None] * inv[None]
cos = np.concatenate([np.cos(ang)] * 2, -1); sin = np.concatenate([np.sin(ang)] * 2, -1)
def rope(x):  # x [n, h, hd]
    x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
    return x * cos[:, None] + np.concatenate([-x2, x1], -1) * sin[:, None]
x = W["model.embed_tokens.weight"][toks]
mask = np.triu(np.full((n, n), -np.inf), 1)
for i in range(cfg["num_hidden_layers"]):
    p = f"model.layers.{i}."
    h = rms(x, W[p + "input_layernorm.weight"])
    q = rope((h @ W[p + "self_attn.q_proj.weight"].T).reshape(n, H, hd))
    k = rope((h @ W[p + "self_attn.k_proj.weight"].T).reshape(n, KV, hd))
    v = (h @ W[p + "self_attn.v_proj.weight"].T).reshape(n, KV, hd)
    k = np.repeat(k, H // KV, 1); v = np.repeat(v, H // KV, 1)
    s = np.einsum("thd,shd->hts", q, k) / np.sqrt(hd) + mask
    s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
    o = np.einsum("hts,shd->thd", s, v).reshape(n, D)
    x = x + o @ W[p + "self_attn.o_proj.weight"].T
    h = rms(x, W[p + "post_attention_layernorm.weight"])
    g = h @ W[p + "mlp.gate_proj.weight"].T; u = h @ W[p + "mlp.up_proj.weight"].T
    x = x + ((g / (1 + np.exp(-g))) * u) @ W[p + "mlp.down_proj.weight"].T
logits = rms(x[-1], W["model.norm.weight"]) @ W["model.embed_tokens.weight"].T
lp = logits - logits.max(); lp = lp - np.log(np.exp(lp).sum())
for t in np.argsort(-lp)[:5]: print(t, f"{lp[t]:.3f}")

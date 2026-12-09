#!/usr/bin/env python3
"""Parse GGUF v2/v3 header metadata + tensor infos from a partial download (first ~16 MB).
Usage: python gguf_header.py head.bin   (head.bin = curl -r 0-16777215 of the .gguf)"""
import json, struct, sys
from collections import Counter
f = open(sys.argv[1], "rb"); buf = f.read(); o = 0
def rd(fmt):
    global o; v = struct.unpack_from("<" + fmt, buf, o); o += struct.calcsize("<" + fmt); return v[0]
def rs():
    n = rd("Q"); global o; s = buf[o:o + n].decode("utf-8", "replace"); o += n; return s
T = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
def val(t):
    if t == 8: return rs()
    if t == 9:
        et = rd("I"); n = rd("Q")
        items = [val(et) for _ in range(n)]
        return {"array_len": n, "head": items[:3]} if n > 8 else items
    return rd(T[t])
assert buf[:4] == b"GGUF"; o = 4
ver = rd("I"); nt = rd("Q"); nkv = rd("Q")
kv = {}
for _ in range(nkv):
    k = rs(); t = rd("I"); kv[k] = val(t)
GT = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
      13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 30: "BF16"}
tens = []
for _ in range(nt):
    name = rs(); nd = rd("I"); dims = [rd("Q") for _ in range(nd)]; tt = rd("I"); off = rd("Q")
    tens.append((name, dims, GT.get(tt, tt)))
print(json.dumps({"gguf_version": ver, "n_tensors": nt, "n_kv": nkv,
                  "metadata": {k: v for k, v in kv.items() if not k.startswith("tokenizer.ggml.") or not isinstance(v, dict)},
                  "tokenizer_arrays": {k: v["array_len"] for k, v in kv.items() if isinstance(v, dict)},
                  "tensor_types": dict(Counter(t for _, _, t in tens)),
                  "tensor_types_by_kind": {f"{a}:{b}": c for (a, b), c in Counter((n.split(".")[-2] if n.startswith("blk") else n, t) for n, _, t in tens).most_common()},
                  }, indent=1, default=str))

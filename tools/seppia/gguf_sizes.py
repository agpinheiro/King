"""Lista os tensores de um GGUF com (nome, tipo, dims, bytes). uso: gguf_sizes.py ARQ.gguf [filtro_regex]
Leitor minimo so do cabecalho (GGUF v2/v3), para estimar GB/s por kernel sem depender do gguf-py."""
import re, struct, sys
# tipo -> (elementos por bloco, bytes por bloco)
TY = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 8: ("Q8_0", 32, 34), 12: ("Q4_K", 256, 144),
      13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 23: ("IQ4_XS", 256, 136), 30: ("BF16", 1, 2)}

def read_scalar(f, t):
    fm = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    if t in fm: return struct.unpack("<" + fm[t], f.read(struct.calcsize(fm[t])))[0]
    if t == 8:
        n = struct.unpack("<Q", f.read(8))[0]; return f.read(n).decode("utf-8", "replace")
    if t == 9:
        et, n = struct.unpack("<IQ", f.read(12)); return [read_scalar(f, et) for _ in range(n)]
    raise ValueError(t)

def tensors(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        for _ in range(nkv):
            n = struct.unpack("<Q", f.read(8))[0]; f.read(n)
            t = struct.unpack("<I", f.read(4))[0]; read_scalar(f, t)
        out = []
        for _ in range(nt):
            n = struct.unpack("<Q", f.read(8))[0]; name = f.read(n).decode()
            nd = struct.unpack("<I", f.read(4))[0]; dims = struct.unpack("<%dQ" % nd, f.read(8 * nd))
            ty, off = struct.unpack("<IQ", f.read(12))
            tn, be, bb = TY.get(ty, (f"T{ty}", 1, 0))
            el = 1
            for d in dims: el *= d
            out.append((name, tn, dims, el // be * bb))
        return out

if __name__ == "__main__":
    pat = re.compile(sys.argv[2]) if len(sys.argv) > 2 else None
    for name, tn, dims, b in tensors(sys.argv[1]):
        if pat is None or pat.search(name): print(f"{name:44} {tn:7} {str(dims):28} {b:>12}")

"""GB/s estimado por categoria: bytes de pesos (GGUF) / tempo do kernel (nsys). uso: nsys_bw.py MODELO.gguf SUMMARY_M8.json CASO [SUMMARY_M1.json]
(o m=1 vem do SUMMARY_M1, p. ex. o do --drafter none; sem ele, do mesmo arquivo). SUMMARY.json sai de nsys_rounds.py (<trace>-summary.json). Bytes = tamanho nativo do tensor no GGUF; os tensores BF16 contam
como int8 (o seppia requantiza o denso para int8: o gemv_vec do ple_key daria 1,5 TB/s com BF16, impossivel). Para o MoE com
m > 1 o numero de experts unicos U e desconhecido: a tabela mostra o U que daria 800 GB/s."""
import json, re, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0] if "/" in __file__ else ".")
from gguf_sizes import tensors

T = {n: (ty, b) for n, ty, d, b in tensors(sys.argv[1])}
def tot(rx, bf16_as_int8=True):
    s = 0
    for n, (ty, b) in T.items():
        if re.search(rx, n): s += b // 2 if (bf16_as_int8 and ty == "BF16") else b
    return s
E = 8  # experts por token
ROLES = {  # categoria -> bytes lidos por lancamento de m=1 (todas as camadas)
    "HC pre (silu + mistura)": tot(r"blk\.\d+\.hc_(attn|ffn)_(down_inject|up)\.weight"),
    "GDN: proj. entrada (qkvz)": tot(r"attn_qkv_gate"),
    "GDN: proj. saida": tot(r"ssm_out"),
    "GDN: gates (beta/alpha)": tot(r"ssm_beta_alpha"),
    "Atencao: proj. QKV": tot(r"blk\.\d+\.attn_(q|k|v)\.weight"),
    "Atencao: proj. saida": tot(r"attn_output"),
    "Indexador QSA": tot(r"indexer\.(q|k)_proj"),
    "Expert compartilhado (gate/up + down)": tot(r"ffn_(gate|up|down)_shexp"),
    "MoE: roteador": tot(r"ffn_gate_inp\.weight"),
    "Cabeca: HC final + LM head": tot(r"^output(_hc_down|_hc_up)?\.weight"),
    "PLE / embedding / norma": tot(r"blk\.1\.ple_(key|value)"),
}
n_layers = 40
gu = tot(r"blk\.0\.ffn_(gate|up)_exps") // 256   # bytes de gate+up por expert, uma camada
dn = tot(r"blk\.0\.ffn_down_exps") // 256
S = json.load(open(sys.argv[2])); case = sys.argv[3]
def cats(m): return S[case][str(m)]["cats"] if str(m) in S[case] else {}
c8 = cats(8)
c1 = (json.load(open(sys.argv[4]))[case]["1"]["cats"] if len(sys.argv) > 4 else cats(1))
print(f"| categoria | MB/lancamento | us m=1 | GB/s m=1 | us m=8 | GB/s m=8 (mesmos bytes) | dm=8-1 (us) |\n|---|---|---|---|---|---|---|")
for c, b in ROLES.items():
    t1 = c1.get(c, [0])[0]; t8 = c8.get(c, [0])[0]
    print(f"| {c} | {b/1e6:.0f} | {t1:.0f} | {b/t1/1e3:.0f} | {t8:.0f} | {b/t8/1e3 if t8 else 0:.0f} | {t8-t1:+.0f} |")
for c, per in (("MoE: gate/up", gu), ("MoE: down", dn)):
    t1 = c1.get(c, [0])[0]; t8 = c8.get(c, [0])[0]
    b1 = E * per * n_layers
    u = 800e3 * t8 / (per * n_layers)  # GB/s * us / (bytes por expert) -> experts
    print(f"| {c} (U=8 em m=1) | {b1/1e6:.0f} | {t1:.0f} | {b1/t1/1e3:.0f} | {t8:.0f} | U={u:.0f} a 800 GB/s | {t8-t1:+.0f} |")
print(f"\nbytes por expert por camada: gate+up {gu/1e6:.2f} MB, down {dn/1e6:.2f} MB")

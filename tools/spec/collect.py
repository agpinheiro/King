"""Pedidos ao king-server para o traco da politica (KING_SPEC_TRACE) ou para medir t/s.
Uso: collect.py PORTA TRACO|- SAIDA.json [n_max] [casos]
Cada caso = prompt (os deep-*.txt de 29k tokens, ou um pedido curto) x raciocinio x temperatura. Com o traco, grava o
intervalo de bytes que cada pedido escreveu nele (o King anexa uma linha por continuacao resolvida)."""
import http.client, json, os, re, sys

PORT, TRACE, OUT = int(sys.argv[1]), sys.argv[2], sys.argv[3]
NMAX = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
# KING_PROMPTS: pastas separadas por ';' (a primeira que tiver o arquivo vale)
PROMPTS = os.environ.get("KING_PROMPTS", "E:/DEV/King/logs/at/prompts").split(";")
SHORT = "Plan a 5-day trip to Lisbon for a couple who like food and history: day by day, with a budget estimate."

def user(w):
    if w == "chat": return SHORT
    f = next((f"{d}/{w}.txt" for d in PROMPTS if os.path.exists(f"{d}/{w}.txt")), f"{PROMPTS[0]}/{w}.txt")
    t = open(f, encoding="utf-8").read()
    return re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", t, re.S).group(1)

def post(body):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse(); d = r.read(); assert r.status == 200, (r.status, d[:300]); return json.loads(d)

def size(): return os.path.getsize(TRACE) if TRACE != "-" and os.path.exists(TRACE) else 0

ALL = [(w, e, t) for w in ["deep-new", "deep-explain"] for e in ["off", "high"] for t in [0.0, 0.8]] + \
      [("chat", "high", 0.0), ("chat", "high", 0.8), ("deep-edit", "off", 0.0), ("deep-edit", "off", 0.8)]
# KING_CASES=a,b,...: outros prompts (os de codigo do tools/spec/mk_code.py), raciocinio off, T 0 e 0,8
if os.environ.get("KING_CASES"):
    ALL = [(w, "off", t) for w in os.environ["KING_CASES"].split(",") for t in [0.0, 0.8]]
sel = sys.argv[5].split(",") if len(sys.argv) > 5 else None
res = []
for w, e, t in ALL:
    name = f"{w}/{e}/T{t}"
    if sel and not any(s in name for s in sel): continue
    n = NMAX * 2 if w == "chat" else NMAX
    b = {"messages": [{"role": "user", "content": user(w)}], "max_tokens": n, "reasoning_effort": e, "temperature": t, "king_debug": True}
    if t > 0: b["seed"] = 7
    a = size()
    d = post(b)
    tm = d["timings"]
    r = {"case": name, "tps": tm["predicted_per_second"], "n": tm["predicted_n"], "prompt_n": tm.get("prompt_n"),
         "finish": d["choices"][0]["finish_reason"], "trace": [a, size()], "ids": d["king"]["ids"]}
    res.append(r)
    print(f"{name:26s} {r['n']:5d} tokens {r['tps']:6.1f} t/s fim {r['finish']}", flush=True)
json.dump(res, open(OUT, "w"))
print("ok", OUT)

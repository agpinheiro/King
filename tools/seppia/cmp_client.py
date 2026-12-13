"""Mesmos pedidos para o seppia e o king-server (docs/seppia-estudo.md). Uso: cmp_client.py PORTA SAIDA.json [n_max]
Greedy, raciocinio desligado (reasoning_effort para o King, chat_template_kwargs para o seppia). Grava tokens gerados,
wall do cliente e as timings do King; o decode e a aceitacao do seppia saem das linhas [seppia:perf] do log dele."""
import http.client, json, os, re, sys, time

PORT, OUT = int(sys.argv[1]), sys.argv[2]
NMAX = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
P = os.environ.get("KING_PROMPTS", "E:/DEV/King/logs/at/prompts")
SHORT = "Plan a 5-day trip to Lisbon for a couple who like food and history: day by day, with a budget estimate."
CASES = ["warmup", "new", "edit", "rust", "chat", "deep-new", "deep-explain", "deep-edit"]


def user(w):
    if w == "chat": return SHORT
    if w == "warmup": return "Say hello in five words."
    t = open(f"{P}/{w}.txt", encoding="utf-8").read()
    return re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", t, re.S).group(1)


def post(body):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse(); d = r.read(); assert r.status == 200, (r.status, d[:300]); return json.loads(d)


res = []
for w in CASES:
    b = {"messages": [{"role": "user", "content": user(w)}], "max_tokens": 64 if w == "warmup" else NMAX,
         "temperature": 0.0, "reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time(); d = post(b); wall = time.time() - t0
    u = d.get("usage", {}); tm = d.get("timings", {})
    r = {"case": w, "n": u.get("completion_tokens"), "prompt_n": u.get("prompt_tokens"), "wall": wall,
         "finish": d["choices"][0]["finish_reason"], "king_tps": tm.get("predicted_per_second"),
         "text": d["choices"][0]["message"].get("content", "")}
    res.append(r)
    print(f"{w:14s} prompt {r['prompt_n']} out {r['n']} wall {wall:6.2f}s king_tps {r['king_tps']} fim {r['finish']}", flush=True)
json.dump(res, open(OUT, "w"))
print("ok", OUT)

"""Pedidos para o perfil nsys do seppia: prof_client.py PORTA caso:max_tokens ... (casos de cmp_client.py).
Espera 4 s entre pedidos (o analisador separa os pedidos por vazio > 1 s na GPU). Imprime o texto de cada um."""
import http.client, json, os, re, sys, time
PORT = int(sys.argv[1]); P = os.environ.get("KING_PROMPTS", "E:/DEV/King/logs/at/prompts")
SHORT = "Plan a 5-day trip to Lisbon for a couple who like food and history: day by day, with a budget estimate."
def user(w):
    if w == "chat": return SHORT
    if w == "warmup": return "Say hello in five words."
    t = open(f"{P}/{w}.txt", encoding="utf-8").read()
    return re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", t, re.S).group(1)
for a in sys.argv[2:]:
    w, n = a.split(":")
    b = {"messages": [{"role": "user", "content": user(w)}], "max_tokens": int(n), "temperature": 0.0,
         "chat_template_kwargs": {"enable_thinking": False}}
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3600)
    t0 = time.time(); c.request("POST", "/v1/chat/completions", json.dumps(b), {"Content-Type": "application/json"})
    r = c.getresponse(); d = r.read(); assert r.status == 200, (r.status, d[:300]); d = json.loads(d)
    u = d.get("usage", {})
    print(f"{w} prompt {u.get('prompt_tokens')} out {u.get('completion_tokens')} wall {time.time()-t0:.2f}s", flush=True)
    time.sleep(4)

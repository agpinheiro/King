"""Prefill do king-server: manda o prompt (max_tokens 1) N vezes e imprime prompt_n, prompt_ms e t/s do servidor.
Uso: pfsrv.py PORTA ARQUIVO_DE_PROMPT [rodadas]. Cada rodada muda o primeiro caractere para nao bater no cache de prompt."""
import http.client, json, re, sys, time
port, path = int(sys.argv[1]), sys.argv[2]
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 2
t = open(path, encoding="utf-8").read()
m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", t, re.S)
u = m.group(1) if m else t
for i in range(rounds):
    b = {"messages": [{"role": "user", "content": f"[{i}] " + u}], "max_tokens": 1, "temperature": 0.0,
         "reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False}}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    t0 = time.time(); c.request("POST", "/v1/chat/completions", json.dumps(b), {"Content-Type": "application/json"})
    d = json.loads(c.getresponse().read()); w = time.time() - t0
    tm = d["timings"]
    print(f"rodada {i}: prompt_n {tm['prompt_n']} cache_n {tm['cache_n']} prompt_ms {tm['prompt_ms']:.0f} = {tm['prompt_per_second']:.0f} t/s; wall {w:.2f} s", flush=True)

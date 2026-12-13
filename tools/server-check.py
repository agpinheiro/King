"""Confere o king-server pela API (so stdlib). Uso: python tools/server-check.py [porta] [teste ...]

Testes: basic (OpenAI e Anthropic, stream e nao-stream, temp 0: o texto do stream == o do nao-stream), seed, cache, ckpt,
tools, disconnect, ui (a web UI: arquivos, /props, /v1/models e o pedido de chat como a UI manda, com progresso, timings
por token e o botao de pular o raciocinio), greedy (grava logs/srv-prompt.txt e logs/srv-greedy.json para comparar com `king --prompt`),
speed (300 tokens, passo mediano e custo do sampling), special (`<|im_start|>` literal num arquivo: texto, e o modelo o
cita num Edit). Sem teste: todos menos speed e greedy.
"""
import gzip
import http.client
import json
import re
import sys
import os
import time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8090
ARGS = [a for a in sys.argv[1:] if not a.isdigit()]
# Tolerante por padrao: a verificacao fora do S6 (QR_VPATH=1, o padrao do server) nao e bit a bit e duas execucoes do mesmo pedido podem
# divergir num empate de argmax. Criterio: o prefixo comum cobre >= 12 caracteres e >= 25 % do menor dos textos (sem
# QR_VERIFY_EXACT=1 ou QR_VPATH=0 no server, use KING_CHECK_TOL=0: a conferencia exata de sempre). Contagem de tokens da
# saida so e conferida no modo exato.
TOL = os.environ.get("KING_CHECK_TOL", "1") != "0"


def same(a, b):
    if a == b: return True
    if not TOL: return False
    n = len(os.path.commonprefix([a, b]))
    return n >= 12 and n * 4 >= min(len(a), len(b))


STORY = "Write a short story about a lighthouse keeper who finds a message in a bottle."


def post(path, body, stream=False):
    """Nao-stream: (json, segundos). Stream: (lista de (evento, dados), segundos ate o 1o evento de conteudo, total)."""
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
    t0 = time.time()
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if not stream:
        d = r.read()
        assert r.status == 200, (r.status, d)
        return json.loads(d), time.time() - t0
    assert r.status == 200 and r.getheader("Content-Type") == "text/event-stream", (r.status, r.getheaders())
    evs, ev, ttft = [], None, None
    for line in r:
        line = line.decode().rstrip("\r\n")
        if line.startswith("event: "):
            ev = line[7:]
        elif line.startswith("data: "):
            d = line[6:]
            evs.append((ev, d if d == "[DONE]" else json.loads(d)))
            if ttft is None and len(evs) > 1:
                ttft = time.time() - t0
            ev = None
    return evs, ttft, time.time() - t0


def oa_text(evs):
    """Texto, raciocinio e chunk final de um stream OpenAI."""
    assert evs[-1][1] == "[DONE]", evs[-1]
    text = "".join(d["choices"][0]["delta"].get("content") or "" for _, d in evs[:-1] if d.get("choices"))
    think = "".join(d["choices"][0]["delta"].get("reasoning_content") or "" for _, d in evs[:-1] if d.get("choices"))
    return text, think, evs[-2][1]


def an_blocks(evs):
    """Blocos montados de um stream Anthropic, conferindo a sequencia de eventos."""
    names = [e for e, _ in evs]
    assert names[0] == "message_start" and names[-2:] == ["message_delta", "message_stop"], names
    blocks, open_ = [], None
    for e, d in evs[1:-2]:
        assert e == d["type"], (e, d)
        if e == "content_block_start":
            assert open_ is None and d["index"] == len(blocks), d
            open_ = dict(d["content_block"])
            if open_["type"] == "tool_use":
                open_["json"] = ""
        elif e == "content_block_delta":
            assert open_ is not None and d["index"] == len(blocks), d
            dl = d["delta"]
            key = {"text_delta": "text", "thinking_delta": "thinking", "input_json_delta": "json"}[dl["type"]]
            open_[key] += dl["text" if key == "text" else "thinking" if key == "thinking" else "partial_json"]
        elif e == "content_block_stop":
            assert open_ is not None and d["index"] == len(blocks), d
            if open_["type"] == "tool_use":
                open_["input"] = json.loads(open_.pop("json"))
            blocks.append(open_)
            open_ = None
    assert open_ is None
    return blocks, evs[-2][1]


def basic():
    msgs = [{"role": "user", "content": "Name three primary colors, comma separated."}]
    for effort in ["off", "low"]:
        body = {"messages": msgs, "temperature": 0, "max_tokens": 400, "reasoning_effort": effort}
        r, _ = post("/v1/chat/completions", body)
        m = r["choices"][0]["message"]
        evs, _, _ = post("/v1/chat/completions", dict(body, stream=True), True)
        text, think, last = oa_text(evs)
        assert same(text.strip(), m["content"]), (text, m["content"])
        assert same(think.strip(), m.get("reasoning_content") or ""), (think, m.get("reasoning_content"))
        assert TOL or last["usage"] == r["usage"] | {"prompt_tokens_details": last["usage"]["prompt_tokens_details"]}, (last["usage"], r["usage"])
        print(f"openai effort={effort}: ok; {r['usage']['completion_tokens']} tokens, finish {r['choices'][0]['finish_reason']}, "
              f"think {len(think)} chars; content {m['content']!r}")
    body = {"model": "x", "max_tokens": 600, "temperature": 0, "system": "You are terse.",
            "messages": [{"role": "user", "content": "Name three primary colors."}, {"role": "system", "content": "Answer in lowercase."},
                         {"role": "assistant", "content": "red, yellow, blue"}, {"role": "user", "content": [{"type": "text", "text": "And the secondary ones?"}]}]}
    for th in [None, {"type": "enabled", "budget_tokens": 1024}]:
        b = dict(body, thinking=th) if th else body
        r, _ = post("/v1/messages", b)
        assert r["type"] == "message" and r["role"] == "assistant" and r["stop_reason"] == "end_turn", r
        evs, _, _ = post("/v1/messages", dict(b, stream=True), True)
        blocks, delta = an_blocks(evs)
        got = [(x["type"], (x.get("text") or x.get("thinking") or "").strip()) for x in blocks]
        want = [(x["type"], x.get("text") or x.get("thinking")) for x in r["content"]]
        assert len(got) == len(want) and all(g[0] == w[0] and same(g[1], (w[1] or "").strip()) for g, w in zip(got, want)), (got, want)
        assert delta["delta"]["stop_reason"] == r["stop_reason"] and (TOL or delta["usage"]["output_tokens"] == r["usage"]["output_tokens"])
        print(f"anthropic thinking={th and th['type']}: ok; blocos {[x[0] for x in got]}; texto {got[-1][1]!r}")


def seed():
    body = {"messages": [{"role": "user", "content": "Write one sentence about the sea."}], "temperature": 0.7, "top_p": 0.9,
            "max_tokens": 60, "reasoning_effort": "off"}
    a = [post("/v1/chat/completions", dict(body, seed=s))[0]["choices"][0]["message"]["content"] for s in (42, 42, 43, 44)]
    print("seed 42:", repr(a[0]))
    print("seed 42:", repr(a[1]))
    print("seed 43:", repr(a[2]))
    print("seed 44:", repr(a[3]))
    assert a[0] == a[1], "mesma semente, saidas diferentes"
    assert len({a[0], a[2], a[3]}) > 1, "sementes diferentes, saidas iguais"
    print("seed: ok")


def cache():
    doc = open("README.md", encoding="utf-8").read()[:6000]
    t1 = [{"role": "user", "content": "Here is a document:\n\n" + doc + "\n\nSummarize it in one sentence."}]
    body = {"temperature": 0, "max_tokens": 80, "reasoning_effort": "off"}
    post("/v1/chat/completions", dict(body, messages=[{"role": "user", "content": "hi"}]))  # estado sem relacao
    r1, s1 = post("/v1/chat/completions", dict(body, messages=t1))
    a1 = r1["choices"][0]["message"]["content"]
    t2 = t1 + [{"role": "assistant", "content": a1}, {"role": "user", "content": "Now list three keywords from it."}]
    r2, s2 = post("/v1/chat/completions", dict(body, messages=t2))
    # sem cache: um prompt sem relacao no meio derruba o estado e o retrato; o mesmo turno 2 vai do zero
    post("/v1/chat/completions", dict(body, messages=[{"role": "user", "content": "hello there"}]))
    r3, s3 = post("/v1/chat/completions", dict(body, messages=t2))
    u1, u2, u3 = r1["usage"], r2["usage"], r3["usage"]
    tm = lambda r: r["timings"]["prompt_ms"]
    print(f"turno 1 (frio): prompt {u1['prompt_tokens']} tokens, cache {u1['prompt_tokens_details']['cached_tokens']}, prompt_ms {tm(r1):.1f}")
    print(f"turno 2 (quente): prompt {u2['prompt_tokens']} tokens, cache {u2['prompt_tokens_details']['cached_tokens']}, prompt_ms {tm(r2):.1f}")
    print(f"turno 2 (frio):   prompt {u3['prompt_tokens']} tokens, cache {u3['prompt_tokens_details']['cached_tokens']}, prompt_ms {tm(r3):.1f}")
    c2, c3 = r2["choices"][0]["message"]["content"], r3["choices"][0]["message"]["content"]
    print("com cache == sem cache:", c2 == c3)
    if c2 != c3:
        print("  com:", repr(c2))
        print("  sem:", repr(c3))
    assert u2["prompt_tokens_details"]["cached_tokens"] > 0 and u3["prompt_tokens_details"]["cached_tokens"] == 0


def ckpt():
    """Retratos ao longo do prompt: B muda o documento de A no meio e volta de um retrato (nao do zero); o texto e o mesmo
    do B frio. O mesmo B de novo (regenerar) tambem volta de um retrato."""
    doc = "".join(open(f, encoding="utf-8").read() for f in ["README.md", "PLAN.md", "docs/qwen4exp-forward.md", "docs/prefill-chunks.md"])[:80000]
    cut = len(doc) * 3 // 5
    docb = doc[:cut] + "\n\nNOTE: the release codename is Bluefin.\n\n" + doc[cut:]
    q = "\n\nIn two sentences: what is this project, and what is the release codename if one is given?"
    body = {"temperature": 0, "max_tokens": 60, "reasoning_effort": "off"}
    ask = lambda d: post("/v1/chat/completions", dict(body, messages=[{"role": "user", "content": "Document:\n\n" + d + q}]))[0]
    show = lambda tag, r: print(f"{tag}: prompt {r['usage']['prompt_tokens']} tokens, cache {r['usage']['prompt_tokens_details']['cached_tokens']}, "
                                f"prompt_ms {r['timings']['prompt_ms']:.0f}")
    post("/v1/chat/completions", dict(body, messages=[{"role": "user", "content": "hi"}]))
    ra = ask(doc); show("A frio       ", ra)
    rb = ask(docb); show("B do retrato ", rb)
    post("/v1/chat/completions", dict(body, messages=[{"role": "user", "content": "hello there"}]))
    rc = ask(docb); show("B frio       ", rc)
    rd = ask(docb); show("B de novo    ", rd)
    txt = lambda r: r["choices"][0]["message"]["content"]
    for tag, r in [("do retrato", rb), ("de novo", rd)]:
        print(f"B {tag} == B frio:", same(txt(r), txt(rc)))
        if not same(txt(r), txt(rc)): print("  ", repr(txt(r)), "\n  ", repr(txt(rc)))
    n, cb, cc, cd = rb["usage"]["prompt_tokens"], *(r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in (rb, rc, rd))
    assert cc == 0 and n // 2 < cb < n and n // 2 < cd < n, (cb, cc, cd)
    assert same(txt(rb), txt(rc)) and same(txt(rd), txt(rc))


def tools():
    tl = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}]
    msgs = [{"role": "user", "content": "What's the weather in Paris for the next 2 days? Use the tool."}]
    r, _ = post("/v1/chat/completions", {"messages": msgs, "tools": tl, "temperature": 0, "max_tokens": 600, "reasoning_effort": "off"})
    c = r["choices"][0]
    print("openai:", c["finish_reason"], json.dumps(c["message"].get("tool_calls"), ensure_ascii=False))
    assert c["finish_reason"] == "tool_calls" and c["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
    call = c["message"]["tool_calls"][0]
    msgs2 = msgs + [c["message"], {"role": "tool", "tool_call_id": call["id"], "content": "{\"temp_c\": 18, \"sky\": \"cloudy\"}"}]
    r2, _ = post("/v1/chat/completions", {"messages": msgs2, "tools": tl, "temperature": 0, "max_tokens": 200, "reasoning_effort": "off"})
    print("openai, depois do resultado:", repr(r2["choices"][0]["message"]["content"]))
    at = [{"name": "get_weather", "description": "Current weather for a city",
           "input_schema": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}]
    body = {"model": "x", "max_tokens": 600, "temperature": 0, "tools": at, "messages": msgs}
    r, _ = post("/v1/messages", body)
    tu = [b for b in r["content"] if b["type"] == "tool_use"]
    print("anthropic:", r["stop_reason"], json.dumps(tu, ensure_ascii=False))
    assert r["stop_reason"] == "tool_use" and tu and tu[0]["name"] == "get_weather"
    evs, _, _ = post("/v1/messages", dict(body, stream=True), True)
    blocks, delta = an_blocks(evs)
    assert delta["delta"]["stop_reason"] == "tool_use" and [b["input"] for b in blocks if b["type"] == "tool_use"] == [tu[0]["input"]], blocks
    m2 = msgs + [{"role": "assistant", "content": r["content"]},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu[0]["id"], "content": "{\"temp_c\": 18, \"sky\": \"cloudy\"}"}]}]
    r2, _ = post("/v1/messages", dict(body, messages=m2))
    print("anthropic, depois do resultado:", r2["stop_reason"], repr([b.get("text") for b in r2["content"] if b["type"] == "text"]))
    print("tools: ok")


def disconnect():
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": STORY}], "max_tokens": 3000,
                                                          "stream": True, "temperature": 0, "reasoning_effort": "off"}))
    r = c.getresponse()
    n = 0
    for line in r:
        n += line.startswith(b"data: ")
        if n == 20:
            break
    r.close()  # com `Connection: close` o socket fica com a resposta
    t0 = time.time()
    r, s = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 5, "temperature": 0, "reasoning_effort": "off"})
    print(f"disconnect: proximo pedido respondeu em {s:.2f} s (o motor parou o anterior; ver 'cliente saiu' no log)")


def greedy():
    n = int(next((a.split("=")[1] for a in ARGS if a.startswith("n=")), "200"))
    r, _ = post("/v1/chat/completions", {"messages": [{"role": "user", "content": STORY}], "temperature": 0, "max_tokens": n, "king_debug": True})
    k = r["king"]
    open("logs/srv-prompt.txt", "w", encoding="utf-8", newline="").write(k["prompt"])
    json.dump(k, open("logs/srv-greedy.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"greedy: prompt {len(k['prompt_ids'])} tokens, {len(k['ids'])} gerados -> logs/srv-prompt.txt, logs/srv-greedy.json")


def speed():
    for name, extra in [("greedy", {"temperature": 0}), ("temp 0.7 top_p 0.9", {"temperature": 0.7, "top_p": 0.9, "seed": 1})]:
        r, _ = post("/v1/chat/completions", {"messages": [{"role": "user", "content": STORY + " Make it at least 800 words long."}],
                                             "max_tokens": 300, "reasoning_effort": "off", **extra})
        t = r["timings"]
        print(f"speed {name}: {t['predicted_n']} tokens, {t['predicted_per_second']:.1f} t/s, passo mediano {t['decode_step_ms_median']:.3f} ms")


def get(path, gz=True):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
    c.request("GET", path, headers={"Accept-Encoding": "gzip, deflate, br"} if gz else {})
    r = c.getresponse()
    d = r.read()
    if r.getheader("Content-Encoding") == "gzip":
        d = gzip.decompress(d)
    return r.status, r.getheader("Content-Type"), d


def ui_body(text, **kw):
    """O corpo de `ChatService.sendMessage` da UI do llama.cpp com os padroes dela (stores/chat: stream e timings_per_token)."""
    return {"messages": [{"role": "user", "content": text}], "stream": True, "return_progress": True, "sse_ping_interval": 1,
            "reasoning_format": "auto", "reasoning_control": True, "temperature": 0.8, "max_tokens": -1, "dynatemp_range": 0,
            "dynatemp_exponent": 1, "top_k": 40, "top_p": 0.95, "min_p": 0.05, "xtc_probability": 0, "xtc_threshold": 0.1, "typ_p": 1,
            "repeat_last_n": 64, "repeat_penalty": 1, "presence_penalty": 0, "frequency_penalty": 0, "dry_multiplier": 0, "dry_base": 1.75,
            "dry_allowed_length": 2, "dry_penalty_last_n": -1, "samplers": ["penalties", "dry", "top_n_sigma", "top_k", "typ_p", "top_p",
            "min_p", "xtc", "temperature"], "backend_sampling": False, "timings_per_token": True, **kw}


def ui():
    st, ty, html = get("/")
    assert st == 200 and ty.startswith("text/html"), (st, ty)
    assert get("/", gz=False)[0] == 415
    html = html.decode()
    refs = set(re.findall(r'(?:href|src)="(?:\./)?([^"#?]+)"', html)) | set(re.findall(r'import\("\./([^"]+)"\)', html))
    js = [r for r in refs if r.endswith(".js")]
    assert js, refs
    for r in sorted(refs):
        st, ty, d = get("/" + r)
        assert st == 200, (r, st)
        print(f"  /{r}: {st} {ty} {len(d)} bytes")
    # o que a UI busca sozinha: favicons do tema, o service worker (o sw.js e o nome dos builds anteriores), config.json,
    # build.json e _app/version.json (o pdf.worker.mjs so com anexo de PDF)
    for m in ["favicon-dark.ico", "favicon-dark.svg", "service-worker.js", "sw.js", "config.json", "build.json", "_app/version.json"]:
        st2, ty2, d2 = get("/" + m)
        assert st2 == 200, (m, st2)
        print(f"  /{m}: {st2} {ty2} {len(d2)} bytes")
    assert get("/manifest.webmanifest")[0] == 404
    st, _, d = get("/props?autoload=false")
    p = json.loads(d)
    assert st == 200 and p["total_slots"] == 1 and p["default_generation_settings"]["n_ctx"] > 0 and p["modalities"]["vision"] is False
    assert "<think>" in p["chat_template"], "a UI detecta o raciocinio pelo template"
    assert p["chat_template_caps"]["reasoning_effort_levels"] == ["low", "high", "xhigh"], "o menu de raciocinio da UI"
    print(f"  /props: n_ctx {p['default_generation_settings']['n_ctx']}, alias {p['model_alias']}, build {p['build_info']}, "
          f"template {len(p['chat_template'])} chars")
    st, _, d = get("/v1/models")
    m = json.loads(d)["data"][0]
    assert st == 200 and m["architecture"]["input_modalities"] == ["text"], m
    print(f"  /v1/models: {m['id']}, meta {m['meta']}")
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=60)
    c.request("POST", "/tools", json.dumps({"tool": "file_glob_search", "params": {}}), {"Content-Type": "application/json"})
    assert get("/tools")[0] == 403 and c.getresponse().status == 403, "/tools deve dar 403 (sem ferramentas no servidor)"
    assert post("/v1/streams/lookup", {"conversation_ids": ["x"]})[0] == []

    # o pedido de chat da UI, com raciocinio; um prompt de ~3k tokens para ver o progresso em blocos de 1024
    doc = open("README.md", encoding="utf-8").read()[:9000]
    evs, ttft, total = post("/v1/chat/completions", ui_body("Here is a document:\n\n" + doc + "\n\nIn two sentences, what is it about?"), True)
    assert evs[-1][1] == "[DONE]", evs[-1]
    ds = [d for _, d in evs[:-1]]
    prog = [d["prompt_progress"] for d in ds if "prompt_progress" in d]
    think = "".join(d["choices"][0]["delta"].get("reasoning_content") or "" for d in ds)
    text = "".join(d["choices"][0]["delta"].get("content") or "" for d in ds)
    per_tok = [d["timings"] for d in ds[:-1] if "timings" in d]
    fin = ds[-1]
    assert prog and prog[-1]["processed"] == prog[-1]["total"] and all(a["processed"] < b["processed"] for a, b in zip(prog, prog[1:])), prog
    assert think and text and per_tok and fin["choices"][0]["finish_reason"] == "stop", (think[:80], text[:80], fin)
    t = fin["timings"]
    print(f"  chat: progresso {[x['processed'] for x in prog]} de {prog[-1]['total']}; {len(think)} chars de raciocinio, "
          f"{len(text)} de resposta; timings em {len(per_tok)} pedacos; final prompt_n {t['prompt_n']} cache_n {t['cache_n']} "
          f"prompt_ms {t['prompt_ms']:.0f} predicted_n {t['predicted_n']} {t['predicted_per_second']:.1f} t/s")
    print(f"  resposta: {text.strip()[:200]!r}")

    # botao de pular o raciocinio: control com o id da resposta no primeiro pedaco de raciocinio
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps(ui_body("Prove that there are infinitely many primes, carefully.", temperature=0)),
              {"Content-Type": "application/json"})
    r = c.getresponse()
    nthink, sent, ntext, fin = 0, False, 0, None
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        d = json.loads(line[6:])
        dl = d["choices"][0]["delta"]
        nthink += bool(dl.get("reasoning_content"))
        ntext += bool(dl.get("content"))
        if nthink == 20 and not sent:
            sent = post("/v1/chat/completions/control", {"action": "reasoning_end", "id": d["id"]})[0]["success"]
        if d["choices"][0]["finish_reason"]:
            fin = d
    assert sent and ntext > 0 and nthink < 60, (sent, nthink, ntext)
    print(f"  pular raciocinio: {nthink} pedacos de raciocinio, depois {ntext} de resposta ({fin['timings']['predicted_n']} tokens)")
    print("ui: ok")


def disconnect_prefill():
    """Sai no primeiro bloco de progresso de um prompt longo: o motor para o prefill ('cliente saiu no prefill' no log)."""
    doc = open("PLAN.md", encoding="utf-8").read()[:60000]
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps(ui_body(doc + "\n\nSummarize.")), {"Content-Type": "application/json"})
    r = c.getresponse()
    for line in r:
        if b"prompt_progress" in line:
            print("  primeiro progresso:", json.loads(line[6:])["prompt_progress"])
            break
    r.close()
    _, s = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 5, "temperature": 0, "reasoning_effort": "off"})
    print(f"disconnect_prefill: proximo pedido respondeu em {s:.2f} s")


def special():
    """Tokens especiais literais no conteudo sao texto: os ids especiais do prompt sao os do template (os mesmos de um
    pedido igual sem eles) e o modelo cita o `<|im_start|>` de volta num Edit."""
    f = ('def render(msgs):\n    out = ""\n    for m in msgs:\n        out += "<|im_start|>" + m.role + "\\n" + m.text + "<|im_end|>\\n"\n'
         '    out += "<|im_start|>assistant\\n<think>"\n    return out\n')
    num = lambda t: "".join(f"{i:6}\t{l}\n" for i, l in enumerate(t.splitlines(), 1))
    S = {"type": "string"}
    tl = [{"type": "function", "function": {"name": "Edit", "description": "Performs exact string replacement in a file. old_string must match the file exactly.",
           "parameters": {"type": "object", "properties": {"file_path": S, "old_string": S, "new_string": S}, "required": ["file_path", "old_string", "new_string"]}}}]

    def msgs(text):
        return [{"role": "system", "content": "You are a coding agent. Use the tools. old_string must be copied exactly from the file."},
                {"role": "user", "content": "In tpl.py, change the generation prompt line so that it no longer opens the think tag. Use one Edit call."},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "Read", "arguments": "{\"file_path\": \"tpl.py\"}"}}]},
                {"role": "tool", "tool_call_id": "c0", "content": num(text)}]
    body = {"temperature": 0, "max_tokens": 300, "reasoning_effort": "off", "tools": tl, "king_debug": True}
    r, _ = post("/v1/chat/completions", dict(body, messages=msgs(f)))
    clean = f.replace("<|im_start|>", "[S]").replace("<|im_end|>", "[E]").replace("<think>", "[T]")
    rc, _ = post("/v1/chat/completions", dict(body, messages=msgs(clean), max_tokens=1))
    sp = lambda ids: [i for i in ids if i >= 248044]  # os especiais do vocab do Qwen4 comecam em <|endoftext|> = 248044
    assert sp(r["king"]["prompt_ids"]) == sp(rc["king"]["prompt_ids"]), "especial do conteudo virou token de controle"
    calls = r["choices"][0]["message"].get("tool_calls") or []
    assert calls, r["choices"][0]["message"]
    a = json.loads(calls[0]["function"]["arguments"])
    print(f"  Edit old_string {a.get('old_string')!r}")
    assert "<|im_start|>" in a.get("old_string", ""), a
    print("special: ok")


TESTS = {"basic": basic, "seed": seed, "cache": cache, "ckpt": ckpt, "tools": tools, "disconnect": disconnect, "ui": ui, "disconnect_prefill": disconnect_prefill,
         "greedy": greedy, "speed": speed, "special": special}
for t in [a for a in ARGS if a in TESTS] or ["basic", "seed", "cache", "ckpt", "tools", "disconnect", "ui", "disconnect_prefill", "special"]:
    print(f"== {t}")
    TESTS[t]()

"""Confere o king-server pela API (so stdlib). Uso: python tools/server-check.py [porta] [teste ...]

Testes: basic (OpenAI e Anthropic, stream e nao-stream, temp 0: o texto do stream == o do nao-stream), seed, cache,
tools, disconnect, greedy (grava logs/srv-prompt.txt e logs/srv-greedy.json para comparar com `king --prompt`),
speed (300 tokens, passo mediano e custo do sampling). Sem teste: todos menos speed e greedy.
"""
import http.client
import json
import sys
import time

PORT = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8090
ARGS = [a for a in sys.argv[1:] if not a.isdigit()]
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
        assert text.strip() == m["content"], (text, m["content"])
        assert think.strip() == (m.get("reasoning_content") or ""), (think, m.get("reasoning_content"))
        assert last["usage"] == r["usage"] | {"prompt_tokens_details": last["usage"]["prompt_tokens_details"]}, (last["usage"], r["usage"])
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
        assert got == want, (got, want)
        assert delta["delta"]["stop_reason"] == r["stop_reason"] and delta["usage"]["output_tokens"] == r["usage"]["output_tokens"]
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


TESTS = {"basic": basic, "seed": seed, "cache": cache, "tools": tools, "disconnect": disconnect, "greedy": greedy, "speed": speed}
for t in [a for a in ARGS if a in TESTS] or ["basic", "seed", "cache", "tools", "disconnect"]:
    print(f"== {t}")
    TESTS[t]()

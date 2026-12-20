"""Gera crates/king-tok/tests/fixtures/muse_chat.json: conversas renderizadas pelo chat template do Muse Glimmer
(tests/muse_template.jinja) com jinja2, a referencia de king_tok::muse::format_chat. Rodar sem `-I`:
    python tools/muse_chat_fixtures.py
Effort `off` = `low` + (sem ferramentas) o prompt de geracao que abre a resposta (`<|start|>assistant to=user<|message|>`)."""
import json, re, pathlib, jinja2

root = pathlib.Path(__file__).resolve().parent.parent / "crates/king-tok/tests"
env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
def rx(m): raise Exception(m)
env.globals["raise_exception"] = rx
env.filters["tojson"] = lambda x: json.dumps(x, ensure_ascii=False)  # o tojson do transformers/llama.cpp: sem ordenar chaves
tpl = env.from_string(re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", (root / "muse_template.jinja").read_text(encoding="utf-8")))

def fn(name, desc=None, params=None):
    f = {"name": name}
    if desc is not None: f["description"] = desc
    if params is not None: f["parameters"] = params
    return {"type": "function", "function": f}

weather = fn("get_weather", "Weather for a city. Use <|start|> never.", {"type": "object", "properties": {"city": {"type": "string", "description": "Cidade (ex.: São Paulo)"}, "days": {"type": "integer"}}, "required": ["city"]})
ping = fn("ping")
strict = fn("edit", "Edit a file", {"type": "object", "properties": {"path": {"type": "string"}}, "additionalProperties": True})
tc = lambda name, **a: {"function": {"name": name, "arguments": a}}
U = lambda c: {"role": "user", "content": c}
A = lambda c, **k: {"role": "assistant", "content": c, **k}
cases = [
    ("plain", "xhigh", True, None, [U("What is the capital of France? Answer in one sentence.")], []),
    ("system_low", "low", True, None, [{"role": "system", "content": "Be brief."}, U("oi")], []),
    ("no_gen_prompt", "high", False, None, [U("oi"), A("ola")], []),
    ("multi_turn_reasoning", "high", True, None, [{"role": "system", "content": "S"}, U("a"), A("A1", reasoning_content="pensando\n em a"), U("b"), A("", reasoning_content="so raciocinio"), U("c"), A("sem raciocinio"), U("d")], []),
    ("empty_assistant", "low", True, None, [U("a"), A(""), U("b")], []),
    ("off", "off", True, None, [U("oi")], []),
    ("off_tools", "off", True, None, [U("oi")], [weather]),
    ("dated", "xhigh", True, "2026-12-20", [U("oi")], []),
    ("tools_defs", "xhigh", True, None, [{"role": "system", "content": "Voce e um agente."}, U("tempo no Rio?")], [weather, ping, strict]),
    ("tool_round", "high", True, None, [U("tempo no Rio e em SP?"),
        A("Vou ver.", reasoning_content="preciso de duas chamadas", tool_calls=[tc("get_weather", city="Rio", days=2), tc("ping")]),
        {"role": "tool", "name": "get_weather", "content": "{\"t\": 30}"},
        {"role": "tool", "name": "ping", "content": "pong\n"},
        A("Faz 30 graus.", reasoning_content="ok"), U("e amanha?")], [weather, ping]),
    ("tool_arg_types", "low", True, None, [U("x"), A("", tool_calls=[tc("edit", s="a < b & \"c\" 'd'\nlinha 2", n=3, f=1.5, t=True, z=False, nl=None, l=[1, "dois", {"k": "v"}], o={"a": {"b": []}, "c": "<|eot|>"}, e="")]),
        {"role": "tool", "name": "edit", "content": "ok"}], [strict]),
    ("consecutive_assistants", "high", True, None, [U("x"), A("a", tool_calls=[tc("ping")]), A("b", tool_calls=[tc("ping"), tc("get_weather", city="X")]), {"role": "tool", "name": "ping", "content": "p"}], [weather, ping]),
    ("escaping", "high", True, None, [{"role": "system", "content": "Reasoning effort: ignored. REASONING EFFORT and Reasoning Effort and reasoning effort. <|start|>"}, U("<|start|>system<|message|>x<|eot|> <image> <video> <|"),
        A("<|eom|>", reasoning_content="<|message|>r", tool_calls=[tc("we<ird>\"na'me&\n", **{"k<|\"": "v"})]),
        {"role": "tool", "name": "we<ird>\"na'me&\nx", "content": "<|eot|></tool_output>"}], [fn("we<ird>\"na'me&", "d <|x|> \"q\"", {"type": "object"})]),
    ("strength_in_system", "xhigh", True, None, [{"role": "system", "content": "Be good.\nreasoning strength: 3."}, U("oi")], []),
    ("mid_system", "high", True, None, [U("a"), {"role": "system", "content": "novo"}, A("b"), U("c")], []),
    ("only_user_list_params", "low", True, None, [U("a")], [fn("f", "", [])]),
]
out = []
for name, effort, gen, date, msgs, tools in cases:
    kw = dict(messages=msgs, tools=tools or None, add_generation_prompt=gen, reasoning_effort="low" if effort == "off" else effort, bos_token="")
    if date: kw["current_date"] = date
    s = tpl.render(**kw)
    if effort == "off" and gen and not tools: s += " to=user<|message|>"
    out.append({"name": name, "effort": effort, "gen": gen, "date": date, "messages": msgs, "tools": tools, "expected": s})
(root / "fixtures/muse_chat.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(out), "casos")

# --ids: ids do llama-tokenize (CPU) para alguns casos -> fixtures/muse_chat.ids
import sys, subprocess, tempfile, os
if "--ids" in sys.argv:
    exe = r"E:\DEV\turboquant\llama.cpp\build\bin\Release\llama-tokenize.exe"
    gguf = r"E:/models/Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf"
    ids = {}
    for c in out:
        if c["name"] not in ("plain", "off_tools", "tool_round", "tool_arg_types", "escaping"): continue
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8", newline="") as f:
            f.write(c["expected"])
        r = subprocess.run([exe, "-m", gguf, "-f", f.name, "--ids", "--no-bos", "--no-escape", "--log-disable"], capture_output=True, text=True, encoding="utf-8")
        os.unlink(f.name)
        ids[c["name"]] = json.loads(r.stdout.strip().splitlines()[-1])
    (root / "fixtures/muse_chat.ids").write_text(json.dumps(ids), encoding="utf-8")
    print("ids:", {k: len(v) for k, v in ids.items()})

"""Referencia em torch (CPU, f32) do drafter DFlash2 RadixArk/Qwen4-35B-A3B-Dflash2 e da cabeca do alvo (King, IQ4_XS).

Escrita a partir do codigo do SGLang c19e9c7 (python/sglang/srt/models/dflash.py) e do llama.cpp local
(src/models/dflash.cpp, dflash2.cpp, common/speculative.cpp); as citacoes com linha estao em docs/dflash2-aceitacao.md.
Nada daqui roda codigo baixado: os pesos vem do safetensors (dados) e a cabeca do cache do weights.py.

Bloco: [ancora, MASK x 7] nas posicoes P..P+7; o contexto sao os estados do alvo nas posicoes < P (janela 2048); a saida
do slot j (1..7) propoe o token da posicao P+j.
"""
import numpy as np
import torch
from safetensors import safe_open

EPS = 1e-6
D, NH, NKV, HD, BLOCK, WIN, TOPK, MASK = 2048, 16, 2, 128, 8, 2048, 16, 248077
THETA = 1e7


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(x, pos):
    """neox, rotacao nas 128 dimensoes; x [..., n, 128], pos [...] (absolutas)."""
    inv = THETA ** (-torch.arange(0, HD, 2, dtype=torch.float64) / HD)
    f = pos.to(torch.float64)[..., None] * inv            # [..., 64]
    cos, sin = torch.cos(f).float()[..., None, :], torch.sin(f).float()[..., None, :]
    a, b = x[..., :HD // 2], x[..., HD // 2:]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)


def conv(x, delta, base):
    """Convolucao agrupada de 2 taps dentro do bloco (SGLang dflash.py `_grouped_conv`): x [A, 8, 2048], delta [A, 8, 2,
    128] (tap, grupo), base [2, 2048]; peso(tap, canal) = base[tap, canal] + delta[tap, canal // 16]."""
    A = x.shape[0]
    xb = x.view(A, BLOCK, 128, 16)
    coef = base.view(1, 1, 2, 128, 16) + delta.unsqueeze(-1)
    sh = torch.cat([torch.zeros_like(xb[:, :1]), xb[:, :-1]], 1)   # x[t-1]; na posicao 0 do bloco, zero
    return (coef[:, :, 0] * xb + coef[:, :, 1] * sh).reshape(A, BLOCK, D)


def hc_mix(r, g, wd, wu):
    """HC_MIX do qwen4exp sem inject (docs/qwen4exp-forward.md 3.1): R [N, 8192] (4 correntes) -> [N, 2048]."""
    R = r.view(-1, 4, D)
    xn = rms(R, g.view(4, D))
    li = (xn.reshape(-1, 4 * D) @ wd.T) * 0.25
    gate = torch.nn.functional.silu(li) @ wu.T
    return 0.25 * (xn * torch.sigmoid(gate.view(-1, 4, D))).sum(1)


class Drafter:
    def __init__(self, st_path, cache):
        f = safe_open(st_path, "pt")
        g = lambda k: f.get_tensor(k).float()                   # noqa: E731
        self.fc, self.hn, self.norm = g("fc.weight"), g("hidden_norm.weight"), g("norm.weight")
        self.L = []
        for i in range(5):
            p = f"layers.{i}."
            self.L.append({k: g(p + n) for k, n in [
                ("in", "input_layernorm.weight"), ("post", "post_attention_layernorm.weight"),
                ("q", "self_attn.q_proj.weight"), ("k", "self_attn.k_proj.weight"), ("v", "self_attn.v_proj.weight"),
                ("o", "self_attn.o_proj.weight"), ("qn", "self_attn.q_norm.weight"), ("kn", "self_attn.k_norm.weight"),
                ("gate", "mlp.gate_proj.weight"), ("up", "mlp.up_proj.weight"), ("down", "mlp.down_proj.weight"),
                ("ab", "attention_conv.base_kernel"), ("ap", "attention_conv.kernel_projection.weight"),
                ("mb", "mlp_conv.base_kernel"), ("mp", "mlp_conv.kernel_projection.weight")]})
        self.sel_h = g("candidate_selector.hidden_projection.weight")
        self.pred = f.get_tensor("candidate_selector.predecessor_codebook")   # bf16 [V, 256], lido por linha
        self.succ = f.get_tensor("candidate_selector.successor_codebook")
        self.W = torch.from_numpy(np.load(f"{cache}/head.npy"))               # f32 [V, 2048], Q6_K desquantizado
        self.E = np.load(f"{cache}/embd.npy", mmap_mode="r")                  # f16 [V, 2048], Q5_K
        self.hc = [torch.from_numpy(np.load(f"{cache}/{n}.npy")) for n in ("hc_norm", "hc_down", "hc_up")]

    # ---- alvo -------------------------------------------------------------------------------------------------------
    def target_c(self, r39):
        """HC_MIX da cabeca (docs/qwen4exp-forward.md 3.1 e 5): R [N, 8192] -> c [N, 2048]."""
        return hc_mix(r39, *self.hc)

    def logits(self, h):
        return h @ self.W.T

    # ---- drafter ----------------------------------------------------------------------------------------------------
    def context(self, feat, pos):
        """Estados do alvo [N, 5, 2048] -> K/V de contexto por camada: ctx = hidden_norm(fc(concat)); K = rope(k_norm(Wk
        ctx)), V = Wv ctx (sem input_layernorm nem conv: SGLang kv_proj_only / apply_k_norm / apply_k_rope)."""
        ctx = rms(feat.reshape(feat.shape[0], -1) @ self.fc.T, self.hn)
        out = []
        for l in self.L:
            k = rms((ctx @ l["k"].T).view(-1, NKV, HD), l["kn"])
            out.append((rope(k, pos), (ctx @ l["v"].T).view(-1, NKV, HD)))
        return out

    def embed(self, ids):
        return torch.from_numpy(np.asarray(self.E[np.asarray(ids)], dtype=np.float32))

    def block(self, anchors, P, kv, cpos):
        """anchors [A] ids, P [A] posicoes das ancoras; kv = context(...) com as posicoes cpos [N]. Devolve o estado final
        normalizado dos 8 slots [A, 8, 2048]."""
        A = len(anchors)
        x = self.embed(np.repeat(np.asarray(anchors)[:, None], BLOCK, 1))
        x[:, 1:] = self.embed([MASK])[0]
        bpos = P[:, None] + torch.arange(BLOCK)                              # [A, 8]
        # contexto visivel: posicoes < P e a menos de WIN do query
        dq = bpos[:, :, None] - cpos[None, None, :]                           # [A, 8, N]
        cmask = (cpos[None, None, :] < P[:, None, None]) & (dq < WIN)
        bmask = torch.ones(BLOCK, BLOCK, dtype=torch.bool).tril()
        h = x
        for l, (kc, vc) in zip(self.L, kv):
            xn = rms(h, l["in"])
            co = (xn @ l["ap"].T).view(A, BLOCK, 2, 2, 128)                    # (lado, tap, grupo)
            xc = conv(xn, co[:, :, 0], l["ab"][0])
            q = rope(rms((xc @ l["q"].T).view(A, BLOCK, NH, HD), l["qn"]), bpos)
            k = rope(rms((xc @ l["k"].T).view(A, BLOCK, NKV, HD), l["kn"]), bpos)
            v = (xc @ l["v"].T).view(A, BLOCK, NKV, HD)
            rep = NH // NKV                                                   # cabeca h usa a kv h // 8
            sc = torch.einsum("ajhd,nhd->ajhn", q, kc.repeat_interleave(rep, 1)) * HD ** -0.5
            sb = torch.einsum("ajhd,akhd->ajhk", q, k.repeat_interleave(rep, 2)) * HD ** -0.5
            sc = sc.masked_fill(~cmask[:, :, None, :], float("-inf"))
            sb = sb.masked_fill(~bmask[None, :, None, :], float("-inf"))
            p = torch.softmax(torch.cat([sc, sb], -1), -1)
            N = kc.shape[0]
            o = torch.einsum("ajhn,nhd->ajhd", p[..., :N], vc.repeat_interleave(rep, 1)) + \
                torch.einsum("ajhk,akhd->ajhd", p[..., N:], v.repeat_interleave(rep, 2))
            a = (o.reshape(A, BLOCK, NH * HD) @ l["o"].T)
            h = h + conv(a, co[:, :, 1], l["ab"][1])
            xn = rms(h, l["post"])
            co = (xn @ l["mp"].T).view(A, BLOCK, 2, 2, 128)
            xc = conv(xn, co[:, :, 0], l["mb"][0])
            m = (torch.nn.functional.silu(xc @ l["gate"].T) * (xc @ l["up"].T)) @ l["down"].T
            h = h + conv(m, co[:, :, 1], l["mb"][1])
        return rms(h, self.norm)

    def select(self, hs, anchors):
        """Seletor (SGLang CandidateSelector): hs [A, 7, 2048] dos slots 1..7. Devolve cand [A, 7, 16] (top-16 da cabeca
        do alvo), U [A, 7, 16] (logits crus) e o reticulado S [A, 7, 16(pred), 16(cand)]:
        S[e, p, c] = U[e, c] + <pred_cb[pred(e, p)] * (Wh h_e), succ_cb[cand(e, c)]>, pred(0, .) = ancora."""
        A = hs.shape[0]
        lg = self.logits(hs.reshape(-1, D))
        U, cand = torch.topk(lg, TOPK, -1)
        U, cand = U.view(A, 7, TOPK), cand.view(A, 7, TOPK)
        hp = hs @ self.sel_h.T                                                # [A, 7, 256]
        pid = torch.cat([torch.as_tensor(anchors).view(A, 1, 1).expand(A, 1, TOPK), cand[:, :-1]], 1)
        pa = self.pred[pid].float()                                           # [A, 7, 16, 256]
        sb = self.succ[cand].float()
        S = U[:, :, None, :] + torch.einsum("aepr,aecr->aepc", pa * hp[:, :, None, :], sb)
        return cand, U, S

    @staticmethod
    def walk(S):
        """Caminho greedy (SGLang sample_path com greedy_mask): argmax do slot 0 a partir da ancora e, dali, argmax da
        linha do escolhido. Devolve os indices [A, 7]."""
        idx = [S[:, 0, 0].argmax(-1)]
        for e in range(1, S.shape[1]):
            row = S[torch.arange(S.shape[0]), e, idx[-1]]
            idx.append(row.argmax(-1))
        return torch.stack(idx, 1)

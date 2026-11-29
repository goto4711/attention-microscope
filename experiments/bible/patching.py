"""Activation patching and a frequency-matched control: which heads carry the marker to the verb?

For each construction we build minimal pairs that differ only in the marker word before a
bare verb (clean = the feature, corrupt = a contrasting marker):

  jnt_past          im did go       / im wi go        (Jamaican NT, did/en/ben/neehn)
  jnt_progressive   im a go         / im wi go
  en_past           you did say     / you do say      (World English Bible, frequent marker)
  en_past_rare      thou didst say  / thou dost say   (archaic: about 250x rarer in the Pile)
  en_future         you will say    / you can say
  en_future_rare    thou wilt say   / thou canst say  (archaic: about 1,800x rarer)
  en_past_durst     you durst say   / you dare say    (archaic past of dare, about 2,000 times
                                                       in the Pile with ten common verbs; not a
                                                       spelling variant of a frequent tense marker)

The English pairs are made from WEB verses with "you" + verb, replacing those two words;
the rest of the verse stays. The metric is the projection of the verb's residual stream at
layer 12 on the clean-minus-corrupt direction (difference of means, fitted on half of the
items, evaluated on the other half): 1 = clean, 0 = corrupt.

Per item:
  attribution  for every head below layer 12, (z_clean - z_corrupt) . d metric / d z at the
               verb (attribution patching, a first-order estimate of patching that head's
               output at the verb from the clean into the corrupt run)
  group patch  exact patching at the verb of 20 heads at once: the 20 strongest generic
               previous-word heads, the 20 heads with the largest attribution on the half of
               the items used to fit the direction (so out of sample), and 20 random heads;
               share of the clean-corrupt gap restored on the other half
  separation   the clean sentence with an adverb between marker and verb, and the control
               with the adverb before the marker: share of the gap left

Does a rare English marker route through the generic previous-word heads as the Jamaican
ones do (frequency explains it), or through the same heads as frequent English (it does not)?

  python experiments/bible/patching.py [--n 150]

Writes specimens/bible-pair_<model>_patching.json (numbers only).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HOME", os.path.abspath("data/hf_cache"))

import arch  # noqa: E402
import numpy as np  # noqa: E402
import spacy  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from common import DERIVED, read_jsonl, scale_layer, words_with_spans, write_json  # noqa: E402
from extract import pick_device, word_token_map  # noqa: E402
from separation import items as jnt_items  # noqa: E402

READOUT = 12
K = 20
ADV = {"jnt": ["jos", "stil", "aalwiez"], "en": ["just", "still", "always"]}
EN_SETS = {"en_past": ("did", "do", "you"), "en_past_rare": ("didst", "dost", "thou"),
           "en_future": ("will", "can", "you"), "en_future_rare": ("wilt", "canst", "thou"),
           "en_past_durst": ("durst", "dare", "you")}


def replace_words(text, i, j, new):
    """Replace words i..j-1 of text by the string new; return text, word index of the verb."""
    ws = words_with_spans(text)
    return text[:ws[i][1]] + new + text[ws[j - 1][2]:]


def build_sets(n, seed):
    rng = random.Random(seed)
    sets = {}
    its = jnt_items(n * 2, seed)
    for f in ("past", "progressive"):
        lst = []
        for text, v, m in its[("jnt", f)]:
            ws = words_with_spans(text)
            clean = text
            corrupt = replace_words(text, m, m + 1, "wi")
            lst.append({"clean": clean, "corrupt": corrupt, "verb": v, "marker": m})
        rng.shuffle(lst)
        sets[f"jnt_{f}"] = lst[:n]
    # English: WEB verses with "you" + verb (lower-case "you", any finite verb)
    nlp = spacy.load("en_core_web_sm")
    pairs = read_jsonl(DERIVED / "bible_pairs.jsonl")
    rng.shuffle(pairs)
    base = []
    for p in pairs:
        if len(base) >= n * 2:
            break
        text = p["web"]
        ws = words_with_spans(text)
        start = {s: k for k, (_, s, _) in enumerate(ws)}
        for t in nlp(text):
            k = start.get(t.idx)
            if k is None or k == 0 or t.pos_ != "VERB" or t.tag_ not in ("VBD", "VBP"):
                continue
            if ws[k - 1][0] != "you" or not t.lemma_.isalpha() or t.lemma_ == "be":
                continue
            base.append((text, k - 1, k, t.lemma_.lower()))
            break
    for name, (mk, cor, pron) in EN_SETS.items():
        lst = []
        for text, s, v, lemma in base:
            clean = replace_words(text, s, v + 1, f"{pron} {mk} {lemma}")
            corrupt = replace_words(text, s, v + 1, f"{pron} {cor} {lemma}")
            lst.append({"clean": clean, "corrupt": corrupt, "verb": s + 2, "marker": s + 1})
        sets[name] = lst[:n]
    return sets


SPEECH_PR = r"(?:mi|me|im|him|dem|wi|unu|yu|she|shi|it|i|we|dey|they|he|you)"
SPEECH_V = (r"(?:go|come|kom|say|se|tell|tel|talk|taak|look|luk|work|wok|run|ron|try|get|make|mek|take|tek|eat|"
            r"nyam|do|du|see|si|give|gi|want|waan|know|nuo|think|tink|tingk|send|buy|sell|live|stay|ask|aks|call|"
            r"kaal|walk|waak|play|sing|cry|bawl|sleep|sit|stand|cook|drink|teach|learn|read|write|carry|bring)")


def speech_sets(n, ctx=25):
    """Marker + verb in natural speech: Jamaican Creole in spoken ICE Jamaica, habitual be in
    CORAAL. Each item is the match with up to ctx words of preceding context. Uses
    data/derived/speech_items.jsonl when present (written by --save-speech), so that the raw
    corpora are not needed, e.g. on a GPU server."""
    cached = DERIVED / "speech_items.jsonl"
    if cached.exists():
        out = {}
        for r in read_jsonl(cached):
            out.setdefault(r["set"], []).append(r)
        return {k: v[:n] for k, v in out.items()}
    import re
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parent.parent / "corpora"))
    import tokenisation_profile as tp
    out = {}
    specs = {
        "speech_ja_past": (lambda: tp.ice("ice-jamaica/CORPUS", "S"),
                           rf"\b{SPEECH_PR} (did|en|ben) {SPEECH_V}\b", lambda m: "wi"),
        "speech_ja_progressive": (lambda: tp.ice("ice-jamaica/CORPUS", "S"),
                                  rf"\b{SPEECH_PR} (a) {SPEECH_V}\b", lambda m: "wi"),
        "speech_aae_habitual_be": (tp.coraal, r"\b(he|she|they|it|we|you|I) (be) \w+ing\b",
                                   lambda m: {"he": "is", "she": "is", "it": "is", "i": "am"}.get(m.lower(), "are")),
    }
    for name, (reader, pat, corrupt_for) in specs.items():
        txt = re.sub(r"\s+", " ", " ".join(reader()))
        lst = []
        for mt in re.finditer(pat, txt, re.I):
            ws = words_with_spans(txt[:mt.end()])
            start = max(0, len(ws) - 3 - ctx)
            text = txt[ws[start][1]:mt.end()]
            w = words_with_spans(text)
            v, m = len(w) - 1, len(w) - 2
            subj = w[m - 1][0]
            lst.append({"clean": text, "corrupt": replace_words(text, m, m + 1, corrupt_for(subj)),
                        "verb": v, "marker": m})
        out[name] = lst[:n]
    return out


def insert_word(text, at, word):
    ws = words_with_spans(text)
    return text[:ws[at][1]] + word + " " + text[ws[at][1]:]


class Patcher:
    """Pre-hooks on attention.dense: record z (and its gradient), or overwrite heads at one position."""

    def __init__(self, model, H, hd):
        self.H, self.hd = H, hd
        self.z, self.patch = {}, None  # patch: {layer: (pos, [(head, vector)])}
        self.grad = False
        for l, layer in enumerate(arch.layers(model)):
            arch.out_proj(layer).register_forward_pre_hook(self._hook(l))

    def _hook(self, l):
        def hook(mod, args):
            z = args[0]
            if self.patch and l in self.patch:
                pos, hv = self.patch[l]
                z = z.clone()
                for h, vec in hv:
                    z[0, pos, h * self.hd:(h + 1) * self.hd] = vec
            if self.grad:
                z.retain_grad()
            self.z[l] = z
            return (z,)
        return hook


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--n", type=int, default=150, help="items per set")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sets", nargs="*")
    ap.add_argument("--save-speech", action="store_true", help="write data/derived/speech_items.jsonl and stop")
    a = ap.parse_args()
    if a.save_speech:
        from common import write_jsonl
        rows = [{"set": k, **it} for k, v in speech_sets(10 ** 6).items() for it in v]
        write_jsonl(DERIVED / "speech_items.jsonl", rows)
        print(len(rows), "speech items -> data/derived/speech_items.jsonl")
        return
    tag = a.model.split("/")[-1]
    device = pick_device(a.device)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, attn_implementation="eager",
                                                 dtype=torch.float32).eval().to(device)
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    hd = model.config.hidden_size // H
    global READOUT
    READOUT = scale_layer(12, L)
    pt = Patcher(model, H, hd)
    bos = tok.eos_token_id
    t0 = time.time()

    # generic previous-word heads (step 4 collections run: WEB and JNT averaged)
    ch = json.loads(Path(f"specimens/corpora_heads_{tag}.json").read_text())["collections"]
    prev = (np.array(ch["web"]["prev_word"]) + np.array(ch["jnt"]["prev_word"])) / 2
    prev_order = [tuple(divmod(int(x), H)) for x in np.argsort(-prev[:READOUT].ravel())]
    prev_rank = np.zeros((L, H), int)
    prev_rank.ravel()[np.argsort(-prev.ravel())] = np.arange(1, L * H + 1)
    pool = [(l, h) for l in range(READOUT) for h in range(H)]
    rng = np.random.default_rng(a.seed)

    def encode(text, verb):
        spans = [(s, e) for _, s, e in words_with_spans(text)]
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        ids = [bos] + enc["input_ids"]
        w2t = word_token_map([(0, 0)] + [tuple(o) for o in enc["offset_mapping"]], spans)
        return torch.tensor([ids], device=device), (w2t[verb][-1] if verb < len(w2t) and w2t[verb] else None)

    def forward(ids, t, grad=False, patch=None):
        pt.patch, pt.grad = patch, grad
        with torch.set_grad_enabled(grad):
            o = model(ids, output_hidden_states=True)
        pt.patch, pt.grad = None, False
        return o.hidden_states[READOUT][0, t]

    sets = build_sets(a.n, a.seed) if not (a.sets and all(x.startswith("speech") for x in a.sets)) else {}
    if not a.sets or any(x.startswith("speech") for x in a.sets):
        sets.update(speech_sets(a.n))
    if a.sets:
        sets = {k: v for k, v in sets.items() if k in a.sets}
    print({k: len(v) for k, v in sets.items()}, f"pairs ({time.time() - t0:.0f}s)", flush=True)
    res = {"model": a.model, "readout_layer": READOUT, "k": K, "sets": {}}
    speech_only = bool(a.sets) and all(x.startswith("speech") for x in a.sets)
    out_path = f"specimens/{'speech' if speech_only else 'bible-pair'}_{tag}_patching.json"
    for name, lst in sets.items():
        adv = ADV["jnt" if name.startswith("jnt") else "en"]  # speech sets use just/still/always
        recs = []
        for i, it in enumerate(lst):
            ids_c, tc = encode(it["clean"], it["verb"])
            ids_x, tx = encode(it["corrupt"], it["verb"])
            if tc is None or tx is None:
                continue
            hc = forward(ids_c, tc).detach()
            zc = {l: pt.z[l][0, tc].detach().view(H, hd) for l in range(READOUT)}
            sep = insert_word(it["clean"], it["verb"], adv[i % 3])
            ctl = insert_word(it["clean"], it["marker"], adv[i % 3])
            ids_s, ts = encode(sep, it["verb"] + 1)
            ids_k, tk = encode(ctl, it["verb"] + 1)
            if ts is None or tk is None:
                continue
            hs, hk = forward(ids_s, ts).detach(), forward(ids_k, tk).detach()
            recs.append({"ids_c": ids_c, "tc": tc, "ids_x": ids_x, "tx": tx, "hc": hc, "zc": zc,
                         "hs": hs, "hk": hk, "verse": it["clean"][:40]})
        # direction: difference of means, fitted on half the items
        idx = np.arange(len(recs))
        rng.shuffle(idx)
        fit, ev = idx[: len(idx) // 2], idx[len(idx) // 2:]
        hx_all = {}
        for j in fit:
            hx_all[j] = forward(recs[j]["ids_x"], recs[j]["tx"]).detach()
        d = torch.stack([recs[j]["hc"] for j in fit]).mean(0) - torch.stack([hx_all[j] for j in fit]).mean(0)
        d = d / d.norm()
        def attribution(js):
            attr, rows = np.zeros((READOUT, H)), []
            for j in js:
                r = recs[j]
                hx = forward(r["ids_x"], r["tx"], grad=True)
                m = hx @ d
                m.backward()
                mc, mx = float(r["hc"] @ d), float(m.detach())
                gap = mc - mx
                for l in range(READOUT):
                    g = pt.z[l].grad[0, r["tx"]].view(H, hd)
                    zx = pt.z[l][0, r["tx"]].detach().view(H, hd)
                    attr[l] += ((r["zc"][l] - zx) * g).sum(-1).cpu().numpy() / gap
                model.zero_grad(set_to_none=True)
                rows.append((r, mc, mx, gap))
            return attr / max(len(rows), 1), rows
        attr_fit, _ = attribution(fit)  # heads chosen here ...
        attr, rows = attribution(ev)    # ... and evaluated on the other half
        top_attr = [tuple(divmod(int(x), H)) for x in np.argsort(-attr_fit.ravel())[:K]]

        def group(r, heads):
            byl = defaultdict(list)
            for l, h in heads:
                byl[l].append((h, r["zc"][l][h]))
            return {l: (r["tx"], hv) for l, hv in byl.items()}
        groups = {"prev_word": prev_order[:K], "top_attribution": top_attr}
        out = defaultdict(list)
        for r, mc, mx, gap in rows:
            for gname, heads in groups.items():
                out[gname].append((float(forward(r["ids_x"], r["tx"], patch=group(r, heads)) @ d) - mx) / gap)
            rnd = [pool[k] for k in rng.choice(len(pool), K, replace=False)]
            out["random"].append((float(forward(r["ids_x"], r["tx"], patch=group(r, rnd)) @ d) - mx) / gap)
            out["separated"].append((float(r["hs"] @ d) - mx) / gap)
            out["control"].append((float(r["hk"] @ d) - mx) / gap)

        def ci(v):
            v = np.array(v)
            bs = [v[np.random.default_rng(b).integers(0, len(v), len(v))].mean() for b in range(1000)]
            return [round(float(v.mean()), 3), round(float(np.percentile(bs, 2.5)), 3),
                    round(float(np.percentile(bs, 97.5)), 3)]
        tot = np.abs(attr).sum()
        ent = {"n_eval": len(rows),
               "patch_restored": {g: ci(v) for g, v in out.items() if g not in ("separated", "control")},
               "separation_left": ci(out["separated"]), "control_left": ci(out["control"]),
               "attribution_share_prev20": round(float(sum(abs(attr[l, h]) for l, h in prev_order[:K]) / tot), 3),
               "attribution_sum": round(float(attr.sum()), 3),
               "top_heads": [[l, h, round(float(attr[l, h]), 3), int(prev_rank[l, h])]
                             for l, h in [tuple(divmod(int(x), H)) for x in np.argsort(-attr.ravel())[:10]]],
               "top_heads_fit_half": [list(x) for x in top_attr[:10]],
               "attribution": np.round(attr, 4).tolist()}
        res["sets"][name] = ent
        pr = ent["patch_restored"]
        print(f"{name:16s} n {len(rows)} | restored by patching 20 prev-word heads {pr['prev_word'][0]:.2f}, "
              f"top-attribution {pr['top_attribution'][0]:.2f}, random {pr['random'][0]:.2f} | attribution share in "
              f"prev-word heads {ent['attribution_share_prev20']} | separated {ent['separation_left'][0]:.2f} "
              f"control {ent['control_left'][0]:.2f} | top heads (l,h,attr,prev-rank) {ent['top_heads'][:4]} | "
              f"{time.time() - t0:.0f}s", flush=True)
        write_json(out_path, res)
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()

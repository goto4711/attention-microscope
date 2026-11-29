"""English control for the separated-marker test (separation.py).

English progressive survives an inserted adverb, but it is also marked on the verb itself
(-ing). The fair comparison is an English feature carried ONLY by a separate word before
the verb, as the Jamaican markers are: future with will/shall. The bare verb after
will/shall (will go) has the same form as after to (to go); only the preceding word
tells them apart.

Items (World English Bible, spaCy): bare verbs directly after will/shall (positives) and
directly after to (negatives). A probe is fitted at layers 8 and 12 on the original items
of half the verses and evaluated on the other half, in three conditions for positives
(negatives stay as they are):

  original    he will go
  separated   he will just go     (adverb between marker and verb)
  control     he just will go     (adverb before the marker)

Measures as in separation.py: the share of the positive-negative gap left, the share of
positives still on the positive side, and the attention from the verb to will/shall
through the 5 heads that attend most to it in the original condition.

Second construction (--construction did): past carried only by didn't, against present
don't/doesn't (he didn't go / he doesn't go; the WEB writes these contracted). The adverb
goes between marker and verb (didn't really go); the control puts it before the marker
(he really didn't go). Adverbs: really, just, even ("even didn't" reads oddly, which if
anything lowers the control).

  python experiments/bible/separation_english.py [--construction future|did] [--max-items 400]

Writes specimens/bible-pair_<model>_separation_english[_did].json (numbers only).
"""
from __future__ import annotations

import argparse
import os
import random
import time

os.environ.setdefault("HF_HOME", os.path.abspath("data/hf_cache"))

import numpy as np  # noqa: E402
import spacy  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from common import scale_layer, DERIVED, read_jsonl, words_with_spans, write_json  # noqa: E402
from extract import pick_device  # noqa: E402
from heads import run_verse  # noqa: E402
from separation import boot_retained, insert  # noqa: E402

ADVERBS = {"future": ["just", "still", "always"], "did": ["really", "just", "even"]}
LAYERS = [8, 12]
TOP_HEADS = 5


def items(max_items, seed, construction="future"):
    pairs = read_jsonl(DERIVED / "bible_pairs.jsonl")
    random.Random(seed).shuffle(pairs)
    nlp = spacy.load("en_core_web_sm")
    pos, neg = [], []
    for p in pairs:
        if len(pos) >= max_items and len(neg) >= max_items:
            break
        text = p["web"]
        ws = words_with_spans(text)
        start = {s: i for i, (_, s, _) in enumerate(ws)}
        for t in nlp(text):
            i = start.get(t.idx)
            if i is None or i == 0 or t.tag_ != "VB":
                continue
            prev = ws[i - 1][0].lower()
            if construction == "future":
                if prev in ("will", "shall") and len(pos) < max_items:
                    pos.append((p["ref"], text, i, i - 1))
                elif prev == "to" and len(neg) < max_items:
                    neg.append((p["ref"], text, i, i - 1))
            else:  # didn't V (past) vs don't/doesn't V (present); the WEB contracts these
                prev = prev.replace("'", "’")
                if prev == "didn’t" and len(pos) < max_items:
                    pos.append((p["ref"], text, i, i - 1))
                elif prev in ("don’t", "doesn’t") and len(neg) < max_items:
                    neg.append((p["ref"], text, i, i - 1))
    return pos, neg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--max-items", type=int, default=400)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--construction", choices=["future", "did"], default="future")
    a = ap.parse_args()
    advs = ADVERBS[a.construction]
    tag = a.model.split("/")[-1]
    device = pick_device(a.device)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, attn_implementation="eager",
                                                 dtype=torch.float32).eval().to(device)
    bos = tok.eos_token_id
    global LAYERS
    LAYERS = [scale_layer(x, model.config.num_hidden_layers) for x in (8, 12)]
    t0 = time.time()
    pos, neg = items(a.max_items, a.seed, a.construction)
    print(f"{a.construction}: {len(pos)} positives, {len(neg)} negatives ({time.time() - t0:.0f}s)", flush=True)

    def run(text, verb, marker):
        spans = [(s, e) for _, s, e in words_with_spans(text)]
        o, w2t = run_verse(model, tok, bos, text, spans, device, attn=True)
        if not (w2t[verb] and w2t[marker]):
            return None
        t = w2t[verb][-1]
        A = torch.stack(o.attentions)[:, 0, :, t].float().cpu().numpy()
        return {"h": np.stack([o.hidden_states[l][0, t].cpu().numpy() for l in LAYERS]),
                "to_marker": A[:, :, w2t[marker]].sum(-1)}

    P = []  # per positive item: ref, original, separated (per adverb), control (per adverb)
    for ref, text, v, m in pos:
        rec = {"ref": ref, "original": run(text, v, m)}
        for adv in advs:
            rec[("separated", adv)] = run(insert(text, v, adv)[0], v + 1, m)
            rec[("control", adv)] = run(insert(text, m, adv)[0], v + 1, m + 1)
        if all(x is not None for k, x in rec.items() if k != "ref"):
            P.append(rec)
    N = [(ref, r) for ref, text, v, m in neg if (r := run(text, v, m)) is not None]
    print(f"run {len(P)} positives x 7 conditions, {len(N)} negatives ({time.time() - t0:.0f}s)", flush=True)

    # split by verse: fit on half, evaluate on the other half
    refs = sorted({r["ref"] for r in P} | {ref for ref, _ in N})
    random.Random(a.seed).shuffle(refs)
    train = set(refs[: len(refs) // 2])
    res = {"model": a.model, "construction": a.construction, "layers": LAYERS, "adverbs": advs, "n_pos": len(P), "n_neg": len(N),
           "readout": {}}
    for li, l in enumerate(LAYERS):
        Xtr = np.array([r["original"]["h"][li] for r in P if r["ref"] in train]
                       + [x["h"][li] for ref, x in N if ref in train])
        ytr = np.array([1] * sum(r["ref"] in train for r in P) + [0] * sum(ref in train for ref, _ in N))
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
        d = clf.coef_[0] / sc.scale_
        te = [r for r in P if r["ref"] not in train]
        ng = np.array([x["h"][li] @ d for ref, x in N if ref not in train])
        p0 = np.array([r["original"]["h"][li] @ d for r in te])
        mid, gap0 = (p0.mean() + ng.mean()) / 2, p0.mean() - ng.mean()
        e = {"n_pos_test": len(te), "n_neg_test": len(ng), "detected_original": round(float(np.mean(p0 > mid)), 3)}
        for cond in ("separated", "control"):
            pooled = []
            for adv in advs:
                pc = np.array([r[(cond, adv)]["h"][li] @ d for r in te])
                pooled.append(pc)
                e.setdefault(cond, {})[adv] = {"retained": round(float((pc.mean() - ng.mean()) / gap0), 3),
                                               "detected": round(float(np.mean(pc > mid)), 3)}
            pc = np.concatenate(pooled)
            e[cond]["pooled"] = {"retained": round(float((pc.mean() - ng.mean()) / gap0), 3),
                                 "detected": round(float(np.mean(pc > mid)), 3),
                                 "ci": boot_retained(p0, np.mean(pooled, 0), ng)}
        res["readout"][f"L{l}"] = e
    L, H = P[0]["original"]["to_marker"].shape
    att0 = np.mean([r["original"]["to_marker"] for r in P], 0)
    top = [tuple(divmod(int(x), H)) for x in np.argsort(-att0.ravel())[:TOP_HEADS]]
    tm = lambda rs: round(float(np.mean([sum(r["to_marker"][l, h] for l, h in top) for r in rs])), 3)
    res["top_marker_heads"] = [list(x) for x in top]
    res["attn_to_marker_top"] = {"original": tm([r["original"] for r in P]),
                                 "separated": tm([r[("separated", adv)] for r in P for adv in advs]),
                                 "control": tm([r[("control", adv)] for r in P for adv in advs])}
    for l in LAYERS:
        e = res["readout"][f"L{l}"]
        print(f"L{l}: retained separated {e['separated']['pooled']['retained']} {e['separated']['pooled']['ci']} control "
              f"{e['control']['pooled']['retained']} | detected original {e['detected_original']} separated "
              f"{e['separated']['pooled']['detected']} control {e['control']['pooled']['detected']}", flush=True)
    print("attention to the marker, top heads", res["top_marker_heads"], res["attn_to_marker_top"], flush=True)
    out = f"specimens/bible-pair_{tag}_separation_english{'' if a.construction == 'future' else '_did'}.json"
    write_json(out, res)
    print(f"-> {out}")


if __name__ == "__main__":
    main()

"""Does Pythia read the Jamaican progressive marker "a" as the English article?

The relational reading of steps 4-6: the model routes the Creole markers through generic
previous-word heads because they fit no relation it has built. For "a" there is a stronger
version: English has a frequent relation for "a", article -> noun. If the model applies it,
the verb after Creole "a" should look like a noun to the model, and the attention from that
verb to "a" should resemble article -> noun attention, not be -> -ing attention.

Items (same verse, same verb, only the marker differs; from patching.build_sets):
  jnt a + V      im a go     (progressive)
  jnt wi + V     im wi go    (future; the same verb after a marker that is not English "a")
  jnt did + V    im did go   (past, from the past items, for reference)
and from the World English Bible (spaCy): a + NOUN (article), be + V-ing (progressive).

  noun-ness   a probe for noun vs verb, trained on WEB words (all nouns with a plural label,
              singular or plural, against all verbs with a past label, past or present, step 2)
              at layers 4, 8, 12, applied to the Jamaican verb:
              mean probability "noun" after a vs after wi (paired, same verb and verse),
              with a 95% interval from resampling items
  attention   per head (layers < 12), mean attention from the word after the marker to the
              marker; the head profile of Jamaican a -> verb is compared (cosine) with English
              a -> noun and be -> -ing, and with Jamaican did -> verb; plus the share of the
              Jamaican attention that goes through the 10 strongest English article heads and
              the 10 strongest be -> -ing heads

  python experiments/bible/article.py [--n 200]

Writes specimens/bible-pair_<model>_article.json (numbers only).
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("HF_HOME", os.path.abspath("data/hf_cache"))

import numpy as np  # noqa: E402
import spacy  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from common import DERIVED, OUT, read_jsonl, scale_layer, words_with_spans, write_json  # noqa: E402
from extract import pick_device, word_token_map  # noqa: E402
from patching import build_sets, replace_words  # noqa: E402

BE = {"is", "are", "was", "were", "am", "be", "been"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    tag = a.model.split("/")[-1]
    device = pick_device(a.device)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, attn_implementation="eager",
                                                 dtype=torch.float32).eval().to(device)
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    LAYERS = [scale_layer(x, L) for x in (4, 8, 12)]
    R = scale_layer(12, L)
    bos = tok.eos_token_id
    t0 = time.time()

    @torch.no_grad()
    def run(text, verb, marker):
        spans = [(s, e) for _, s, e in words_with_spans(text)]
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        w2t = word_token_map([(0, 0)] + [tuple(o) for o in enc["offset_mapping"]], spans)
        if verb >= len(w2t) or not (w2t[verb] and w2t[marker]):
            return None
        o = model(torch.tensor([[bos] + enc["input_ids"]], device=device), output_hidden_states=True,
                  output_attentions=True)
        t = w2t[verb][-1]
        att = torch.stack(o.attentions)[:R, 0, :, t][:, :, w2t[marker]].sum(-1).float().cpu().numpy()  # [R, H]
        return {"h": np.stack([o.hidden_states[l][0, t].float().cpu().numpy() for l in LAYERS]), "att": att}

    # --- noun vs verb probe on WEB words: every word with a plural label (singular or plural noun)
    # against every word with a past label (past or present verb, incl. bare forms after modals),
    # so that the probe learns word class rather than the endings -s and -ed
    z = np.load(OUT / tag / "acts_web.npz")
    rows = read_jsonl(DERIVED / "sample_web.jsonl")
    keep, yn = [], []
    for k, (vi, wi) in enumerate(zip(z["verse"], z["word"])):
        lab = rows[vi]["labels"]
        if str(wi) in lab["plural"]:
            keep.append(k); yn.append(1)
        elif str(wi) in lab["past"]:
            keep.append(k); yn.append(0)
    X = z["X"]  # read once: indexing z["X"] inside the loop re-reads the whole array each time
    Xn, yn = X[np.array(keep)][:, LAYERS].astype(np.float32), np.array(yn)
    del X
    probes = []
    for li in range(len(LAYERS)):
        sc = StandardScaler().fit(Xn[:, li])
        probes.append((sc, LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced")
                       .fit(sc.transform(Xn[:, li]), yn)))
    noun_p = lambda h: [float(clf.predict_proba(sc.transform(h[li][None]))[0, 1]) for li, (sc, clf) in enumerate(probes)]
    print(f"noun/verb probe on {len(yn)} WEB words ({yn.sum()} nouns) ({time.time() - t0:.0f}s)", flush=True)

    # --- Jamaican minimal pairs: a + V vs wi + V (and did + V)
    sets = build_sets(a.n, a.seed)
    J = {"a": [], "wi_after_a": [], "did": [], "wi_after_did": []}
    for it in sets["jnt_progressive"]:
        ra = run(it["clean"], it["verb"], it["marker"])
        rw = run(it["corrupt"], it["verb"], it["marker"])
        if ra and rw:
            J["a"].append(ra); J["wi_after_a"].append(rw)
    for it in sets["jnt_past"]:
        rd = run(it["clean"], it["verb"], it["marker"])
        rw = run(it["corrupt"], it["verb"], it["marker"])
        if rd and rw:
            J["did"].append(rd); J["wi_after_did"].append(rw)
    print({k: len(v) for k, v in J.items()}, f"Jamaican items ({time.time() - t0:.0f}s)", flush=True)

    # --- English references from the WEB: a + NOUN, be + V-ing
    nlp = spacy.load("en_core_web_sm")
    pairs = read_jsonl(DERIVED / "bible_pairs.jsonl")
    rng = np.random.default_rng(a.seed)
    E = {"article_noun": [], "be_ing": []}
    for i in rng.permutation(len(pairs)):
        if all(len(v) >= a.n for v in E.values()):
            break
        text = pairs[i]["web"]
        ws = words_with_spans(text)
        start = {s: k for k, (_, s, _) in enumerate(ws)}
        for t in nlp(text):
            k = start.get(t.idx)
            if k is None or k == 0:
                continue
            prev = ws[k - 1][0].lower()
            if prev == "a" and t.pos_ == "NOUN" and len(E["article_noun"]) < a.n:
                r = run(text, k, k - 1)
                if r:
                    E["article_noun"].append(r)
            elif prev in BE and t.tag_ == "VBG" and len(E["be_ing"]) < a.n:
                r = run(text, k, k - 1)
                if r:
                    E["be_ing"].append(r)
    print({k: len(v) for k, v in E.items()}, f"English items ({time.time() - t0:.0f}s)", flush=True)

    res = {"model": a.model, "layers": LAYERS, "attention_layers_below": R,
           "n": {**{k: len(v) for k, v in J.items()}, **{k: len(v) for k, v in E.items()}}}

    # noun-ness, paired
    def ci_mean(d):
        d = np.asarray(d)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)]
        return [round(float(d.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
    nn = {}
    for name, lst in {**J, **E}.items():
        nn[name] = np.array([noun_p(r["h"]) for r in lst])  # [n, layers]
    res["noun_probability"] = {name: {f"L{l}": round(float(v[:, li].mean()), 3) for li, l in enumerate(LAYERS)}
                               for name, v in nn.items()}
    res["noun_probability_a_minus_wi"] = {f"L{l}": ci_mean(nn["a"][:, li] - nn["wi_after_a"][:, li])
                                         for li, l in enumerate(LAYERS)}
    res["noun_probability_did_minus_wi"] = {f"L{l}": ci_mean(nn["did"][:, li] - nn["wi_after_did"][:, li])
                                           for li, l in enumerate(LAYERS)}

    # attention profiles
    prof = {name: np.mean([r["att"] for r in lst], 0) for name, lst in {**J, **E}.items()}
    cos = lambda x, y: round(float((x.ravel() @ y.ravel()) / (np.linalg.norm(x) * np.linalg.norm(y))), 3)
    res["attention_profile_cosine"] = {
        f"{x} ~ {y}": cos(prof[x], prof[y]) for x, y in
        [("a", "article_noun"), ("a", "be_ing"), ("a", "did"), ("did", "article_noun"), ("did", "be_ing"),
         ("article_noun", "be_ing")]}
    top = lambda p, k=10: [tuple(divmod(int(i), H)) for i in np.argsort(-p.ravel())[:k]]
    art_heads, be_heads = top(prof["article_noun"]), top(prof["be_ing"])
    share = lambda p, heads: round(float(sum(p[l, h] for l, h in heads) / p.sum()), 3)
    res["share_of_attention"] = {name: {"article_heads": share(prof[name], art_heads),
                                        "be_ing_heads": share(prof[name], be_heads)}
                                 for name in ("a", "did", "article_noun", "be_ing")}
    res["article_heads"] = [list(x) for x in art_heads]
    res["be_ing_heads"] = [list(x) for x in be_heads]
    res["top_heads_a"] = [list(x) for x in top(prof["a"], 5)]
    write_json(f"specimens/bible-pair_{tag}_article.json", res)
    print("noun probability", res["noun_probability"])
    print("a minus wi (same verb)", res["noun_probability_a_minus_wi"])
    print("did minus wi (same verb)", res["noun_probability_did_minus_wi"])
    print("attention profile cosine", res["attention_profile_cosine"])
    print("share of attention", res["share_of_attention"])
    print("article heads", art_heads[:5], "be->ing heads", be_heads[:5], "Jamaican a heads", res["top_heads_a"])
    print(f"-> specimens/bible-pair_{tag}_article.json ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

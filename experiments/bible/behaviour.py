"""Does the marker change what the model predicts, and does that survive an adverb in between?

The interventions (patching.py, separation.py) look inside the model. This test looks at its
output. Each item is a minimal pair cut off after the verb (past vs future marker):

  jnt_past        ... im did go | ... im wi go          (Jamaican NT)
  en_past         ... you did say | ... you will say    (World English Bible, "you" + verb)
  en_past_rare    ... thou didst say | ... thou wilt say
  en_past_durst   ... you durst say | ... you dare say   (rare past of dare vs present)

The measure is the model's preference for a past over a future time adverb as the next
words: log P(" yesterday") - log P(" tomorrow") (for Jamaican also the Jamaican forms
" yeside" / " tumaro", averaged with the English pair). The marker effect is that preference
after the past marker minus after the future marker. Conditions:

  original     as above
  separated    an adverb between marker and verb in both members (im did jos go / im wi jos go)
  control      the adverb before the marker in both members (im jos did go / im jos wi go)

Reported: the marker effect per condition, the share of it left when separated and in the
control, and the share of items where the past marker still raises the past adverb, with
95% intervals from resampling items.

  python experiments/bible/behaviour.py [--n 300]

Writes specimens/bible-pair_<model>_behaviour.json (numbers only).
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("HF_HOME", os.path.abspath("data/hf_cache"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from common import words_with_spans, write_json  # noqa: E402
from extract import pick_device  # noqa: E402
from patching import build_sets, insert_word, replace_words  # noqa: E402

ADV = {"jnt": ["jos", "stil", "aalwiez"], "en": ["just", "still", "always"]}
CONT = {"jnt": [(" yesterday", " tomorrow"), (" yeside", " tumaro")], "en": [(" yesterday", " tomorrow")]}
SETS = {  # name in patching.build_sets -> corrupt marker to use here (a future marker)
    "jnt_past": "wi", "en_past": "will", "en_past_rare": "wilt", "en_past_durst": "dare",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    tag = a.model.split("/")[-1]
    device = pick_device(a.device)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval().to(device)
    bos = tok.eos_token_id
    t0 = time.time()
    sets = {k: v for k, v in build_sets(a.n, a.seed).items() if k in SETS}

    def cut(text, verb):
        ws = words_with_spans(text)
        return text[:ws[verb][2]]

    @torch.no_grad()
    def pref(prefix, conts):
        """mean over continuation pairs of log P(past) - log P(future) after prefix."""
        ids = [bos] + tok(prefix, add_special_tokens=False)["input_ids"]
        out = []
        for past, fut in conts:
            lp = []
            for c in (past, fut):
                cid = tok(c, add_special_tokens=False)["input_ids"]
                x = torch.tensor([ids + cid], device=device)
                logp = torch.log_softmax(model(x).logits[0].float(), -1)
                lp.append(sum(float(logp[len(ids) - 1 + k, t]) for k, t in enumerate(cid)))
            out.append(lp[0] - lp[1])
        return float(np.mean(out))

    res = {"model": a.model, "measure": "log P(past adverb) - log P(future adverb) after the verb",
           "sets": {}}
    for name, lst in sets.items():
        v = "jnt" if name.startswith("jnt") else "en"
        conts, advs = CONT[v], ADV[v]
        fut_marker = SETS[name]
        eff = {"original": [], "separated": [], "control": []}
        for i, it in enumerate(lst):
            m, vb = it["marker"], it["verb"]
            clean = it["clean"]
            fut = replace_words(clean, m, m + 1, fut_marker)
            adv = advs[i % 3]
            pairs = {"original": (cut(clean, vb), cut(fut, vb)),
                     "separated": (cut(insert_word(clean, vb, adv), vb + 1), cut(insert_word(fut, vb, adv), vb + 1)),
                     "control": (cut(insert_word(clean, m, adv), vb + 1), cut(insert_word(fut, m, adv), vb + 1))}
            for cond, (pp, pf) in pairs.items():
                eff[cond].append(pref(pp, conts) - pref(pf, conts))
        E = {k: np.array(x) for k, x in eff.items()}
        rng = np.random.default_rng(a.seed)

        def ratio_ci(cond):
            vals = []
            for _ in range(1000):
                i = rng.integers(0, len(E["original"]), len(E["original"]))
                vals.append(E[cond][i].mean() / E["original"][i].mean())
            return [round(float(E[cond].mean() / E["original"].mean()), 3),
                    round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]
        ent = {"n": len(E["original"]),
               "effect": {k: round(float(x.mean()), 3) for k, x in E.items()},
               "share_positive": {k: round(float((x > 0).mean()), 3) for k, x in E.items()},
               "left_separated": ratio_ci("separated"), "left_control": ratio_ci("control")}
        res["sets"][name] = ent
        print(f"{name:14s} n {ent['n']} | marker effect (nats) orig {ent['effect']['original']:.2f} "
              f"sep {ent['effect']['separated']:.2f} ctrl {ent['effect']['control']:.2f} | left separated "
              f"{ent['left_separated']} control {ent['left_control']} | past preferred "
              f"{ent['share_positive']} | {time.time() - t0:.0f}s", flush=True)
        write_json(f"specimens/bible-pair_{tag}_behaviour.json", res)
    print(f"-> specimens/bible-pair_{tag}_behaviour.json")


if __name__ == "__main__":
    main()

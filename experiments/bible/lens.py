"""Lens test: what do the three lenses of each head do with a feature?

The toy asks which features W_Q (what a word looks for), W_K (what it is matched against)
and W_V (what is passed on) let through. heads.py measured the same in the large models
("visibility": the norm of the lens applied to the probe direction, as a ratio to random
directions; 1 = no better than random). This script summarises it per model, and runs a
noise control: are the Jamaican directions only less visible because they are noisier?

Per model (from specimens/bible-pair_<model>_heads.json, all heads in layers < readout):
  mean       mean visibility through Q, K, V for each feature and variety
  strong_V   number of heads whose W_V picks out the direction strongly (visibility > 1.5)
  kept       share of the English excess energy over random kept by the Jamaican direction,
             (mean(vis_jnt^2) - 1) / (mean(vis_web^2) - 1), per lens. A direction that is
             only noisier should keep about the same share in all three lenses.

Noise control (--noise MODEL; needs experiments/out/MODEL/{weights,acts_*}.npz):
  subsample  the larger variety cut down to the smaller one's counts per class (10 draws)
  flip       10/20/30% of the English labels flipped
  Each degraded probe is refitted at every layer < readout, and its visibility recomputed.

Writes specimens/bible-pair_lens.json (numbers only). Without --noise, an earlier noise
control in that file is kept.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import FEATURES, OUT, VARIETIES
from export_specimens import MODELS

STRONG = 1.5
OUT_JSON = Path("specimens/bible-pair_lens.json")


def summarise(model):
    p = Path(f"specimens/bible-pair_{model}_heads.json")
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    R = d["readout_layer"]
    feats = {}
    for f in FEATURES:
        e = {}
        vis = {}
        for v in VARIETIES:
            x = d["features"][f].get(v, {})
            if "visibility_V" not in x:
                break
            vis[v] = {X: np.array(x[f"visibility_{X}"], float)[:R].ravel() for X in "QKV"}
            e[v] = {"mean": {X: round(float(vis[v][X].mean()), 3) for X in "QKV"},
                    "strong_V": int((vis[v]["V"] > STRONG).sum())}
        if len(vis) < 2:
            continue
        e["kept"] = {X: round(float((np.mean(vis["jnt"][X] ** 2) - 1) / (np.mean(vis["web"][X] ** 2) - 1)), 2)
                     for X in "QKV"}
        e["jnt_below_web_V"] = round(float((vis["jnt"]["V"] < vis["web"]["V"]).mean()), 2)
        feats[f] = e
    return {"model": model, "readout_layer": R, "n_heads_tested": R * d["n_heads"], "features": feats}


def noise_control(model, draws=10, seed=0):
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold

    from heads import visibility
    from probe import direction, fit, load

    out = OUT / model
    W = dict(np.load(out / "weights.npz"))
    L = W["W_Q"].shape[0]
    R = json.loads(Path(f"specimens/bible-pair_{model}_heads.json").read_text())["readout_layer"]
    data = {v: load(out, v) for v in VARIETIES}
    rng = np.random.default_rng(seed)

    def dirs(X, idx, y):
        D = np.zeros((R, X.shape[-1]), np.float32)
        for l in range(R):
            D[l] = direction(*fit(X[idx, l], y, 0.05))
        return np.vstack([D] + [D[-1:]] * (L + 1 - R))  # layers >= R are not used

    def acc(X, idx, y, g):
        pred = np.zeros_like(y)
        for tr, te in GroupKFold(5).split(idx, y, g):
            sc, clf = fit(X[idx[tr], R], y[tr], 0.05)
            pred[te] = clf.predict(sc.transform(X[idx[te], R]))
        return balanced_accuracy_score(y, pred)

    def vis(D):
        v = visibility(W, D)
        return {X: round(float(v[X][:R].mean()), 3) for X in "QKV"}

    res = {}
    for f in FEATURES:
        sets = {}
        for v in VARIETIES:
            X, verse, lab = data[v]
            idx = np.array([k for k, _, _ in lab[f]])
            y = np.array([y for _, y, _ in lab[f]]).astype(int)
            sets[v] = (X, idx, y, verse[idx])
        rows = []
        for v in VARIETIES:
            X, idx, y, g = sets[v]
            rows.append({"variety": v, "kind": "full", "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
                         "acc": round(acc(X, idx, y, g), 2), **vis(dirs(X, idx, y))})
        npos = min(int(s[2].sum()) for s in sets.values())
        nneg = min(int((1 - s[2]).sum()) for s in sets.values())
        for v in VARIETIES:
            X, idx, y, g = sets[v]
            if y.sum() == npos and (1 - y).sum() == nneg:
                continue
            runs = []
            for _ in range(draws):
                sel = np.concatenate([rng.choice(np.where(y == 1)[0], npos, replace=False),
                                      rng.choice(np.where(y == 0)[0], nneg, replace=False)])
                runs.append({"acc": acc(X, idx[sel], y[sel], g[sel]), **vis(dirs(X, idx[sel], y[sel]))})
            rows.append({"variety": v, "kind": "subsample", "n_pos": npos, "n_neg": nneg,
                         **{k: round(float(np.mean([r[k] for r in runs])), 3) for k in ("acc", "Q", "K", "V")},
                         "V_sd": round(float(np.std([r["V"] for r in runs])), 3)})
        X, idx, y, g = sets["web"]
        for r in (0.1, 0.2, 0.3):
            yy = y.copy()
            flip = rng.random(len(y)) < r
            yy[flip] = 1 - yy[flip]
            rows.append({"variety": "web", "kind": "flip", "share": r,
                         "acc": round(acc(X, idx, yy, g), 2), **vis(dirs(X, idx, yy))})
        for row in rows:
            print(f, row, flush=True)
        res[f] = rows
    return {"model": model, "readout_layer": R, "draws": draws, "features": res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", default=None, help="model folder under experiments/out for the noise control")
    a = ap.parse_args()
    old = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {}
    labels = dict(MODELS)
    models = []
    for m, _ in MODELS:
        s = summarise(m)
        if s:
            s["label"] = labels[m]
            models.append(s)
    data = {"note": "visibility = norm of the lens applied to the probe direction after the input "
                    "LayerNorm, as a ratio to random unit directions; mean over heads below the readout layer",
            "strong": STRONG, "models": models,
            "noise": noise_control(a.noise) if a.noise else old.get("noise")}
    OUT_JSON.write_text(json.dumps(data, indent=1))
    print(f"-> {OUT_JSON}")


if __name__ == "__main__":
    main()

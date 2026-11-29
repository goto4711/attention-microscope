# Experiments: what attention heads see in varieties of English

Do a language model's attention heads see the same grammatical features in varieties
of English as in Standard English, or do they leave some invisible, and does that
change with distance from the standard?

This folder holds the Python pipeline. The page (`index.html`) stays a self-contained
static file; the pipeline only feeds it derived numbers through `specimens/`.

## Layout

```
experiments/
  corpora/tokenisation_profile.py  step 5: tokens per word for every collection in data/
  requirements.txt     pinned versions (tested: Python 3.13, macOS, CPU)
  bible/               controlled core: Jamaican NT x World English Bible, verse by verse
    run.sh             steps 1-3 end to end
    parse_jnt.py       JNT PDF text -> verses
    align.py           JNT <-> WEB by book:chapter:verse
    features.py        step 2: word-level feature labels + annotation sheets
    extract.py         step 1: per-head W_Q/W_K/W_V/W_O, residual stream, attention
    probe.py           step 3: linear probes per layer, cross-variety transfer
    heads.py           step 4: per-head visibility, marker attention, head decoding, ablation
    annotation_report.py gold vs automatic labels (tagger / rule accuracy)
    controls.py        step 5: subtoken position, single-token words, control task, surface
                       baselines, offset-matched attention, previous-word head ablation
    respell.py         step 5: JNT respelled in English-based spelling, grammar kept (jntr)
    orthography.py     step 5: JNT vs respelled JNT vs WEB (tokenisation, probes, ablation)
    export_specimens.py step 7: real specimens for the page (specimens/real-specimens.js)
    annotation_xlsx.py Excel workbooks for hand annotation, and import of the labels
  out/                 (gitignored) arrays: weights, activations, attention, probe directions
data/                  (gitignored) raw corpora, derived text, annotation sheets, HF cache
specimens/             shareable derived outputs only (JSON, no restricted corpus text)
```

## Running the Bible pair

```bash
pip install -r experiments/requirements.txt
bash experiments/bible/run.sh              # 1000 verse pairs, ~10 min on a laptop CPU
bash experiments/bible/run.sh --limit 50   # quick trial
```

`run.sh` expects `data/patois/jnt.txt` and downloads the WEB (public domain, ebible.org)
and `EleutherAI/pythia-410m` (~900 MB, cached in `data/hf_cache`). Other Pythia sizes:
`MODEL=EleutherAI/pythia-1b bash experiments/bible/run.sh`. A training checkpoint:
`python experiments/bible/extract.py --revision step64000`. If the Hugging Face download
fails with a Xet error, set `HF_HUB_DISABLE_XET=1`.

## Features and labels (step 2)

| Feature | WEB marking | JNT marking | Where the label sits |
|---|---|---|---|
| plural | noun -s | postposed *dem* (*di man dem*) | the word that ends the noun phrase: WEB noun, JNT *dem* |
| past | verb inflection | preverbal *did / en / ben / neehn* | the verb |
| progressive | *be* + V-ing | preverbal *a* (*im a go*) | the verb |

Pythia is causal: a word only sees what comes before it. A JNT noun cannot see the
*dem* after it, so the plural label is placed on *dem*, the first position where the
plural is visible.

Label sources are recorded per word (`spacy`, `rule`, `gold`):

- **WEB**: spaCy `en_core_web_sm`. Its accuracy on this text still has to be measured on
  the WEB annotation sheets.
- **JNT**: rules on the overt Creole markers. They label only overt marking, so bare
  plurals and unmarked past (common in JNT narrative) stay unlabelled. Those are what the
  hand annotation adds.
- **gold**: `features.py` writes sheets to `data/annotation/<variety>_<feature>.csv`
  (balanced rule positives, rule negatives and unlabelled content words). Fill `gold`
  with `1`, `0` or `x` (not a candidate) and re-run; gold overrides the automatic label.
- **Workbooks for annotators**: `python experiments/bible/annotation_xlsx.py export` turns
  the sheets into `data/annotation/annotate_jnt.xlsx` (all JNT rows, with the WEB verse
  for orientation) and `annotate_web.xlsx` (100 rows per feature, to measure spaCy). Each
  has an Instructions tab, a yes/no/skip drop-down and a progress count. The automatic
  label is hidden so the annotation is blind. Read the labels back with
  `python experiments/bible/annotation_xlsx.py import data/annotation/annotate_jnt.xlsx`,
  then re-run `run.sh`. The JNT workbook contains copyrighted verse text: share it only
  with collaborators, never publicly.
- **Agreement**: `python experiments/bible/annotation_report.py` compares gold with the
  automatic labels per sampling stratum (auto 1, auto 0, unlabelled) and writes
  `specimens/annotation_report.json` (counts only).

## Outputs of step 1 and 3

- `out/<model>/weights.npz`: per head W_Q, W_K, W_V `[L, H, d_head, d_model]`, biases,
  W_O `[L, H, d_model, d_head]`, and each layer's input LayerNorm gain/bias (the heads
  read LayerNorm(x), so step 4 must fold `ln_g` into the visibility norms).
- `out/<model>/acts_<variety>.npz`: residual stream entering every layer at each labelled
  word (last subtoken), plus tokens per word for the tokenisation control.
- `out/<model>/attn_<variety>.npz`: word-level attention for the first 60 verses
  (to-word summed over subtokens, from-word averaged, as in Clark et al. 2019), plus
  mass on the BOS token.
- `out/<model>/probes.npz`: probe directions `[L+1, d_model]` per feature and variety.
  These are the real counterpart of the toy page's feature rows.
- `specimens/bible-pair_<model>_probes.json`: probe accuracy per layer, cross-variety
  transfer AUC, WEB/JNT direction cosine, label counts and sources, tokens per word.

## Step 4: what each head sees (`heads.py`)

Per layer, head, feature and variety:

- **visibility**: ‖W_Q·d‖, ‖W_K·d‖, ‖W_V·d‖ for the step-3 probe direction d at that
  layer, after the input LayerNorm (centring and gain), as a ratio to random directions
  (1 = as visible as any direction, < 1 = the lens dims the feature).
- **marker attention**: attention from positive words to the word with the overt marker
  (JNT *did/en/ben/neehn/a*/modals before the verb, the noun before plural *dem*; WEB *be*
  before a progressive). WEB plural and past are inflectional and have no marker.
- **head decoding**: cross-validated probe accuracy on each head's output (64 dims).
- **ablation**: the K heads (5 and 20, layers below the readout) with the highest marker
  attention (else head decoding) are ablated, either by removing their contribution along
  the feature direction or by silencing them. The share of the positive/negative gap at
  layer 12 that survives ("retained", 1 = no effect) is compared with K random heads.

Outputs: `out/<model>/heads.npz` and `specimens/bible-pair_<model>_heads.json`. On CPU the
full run takes about an hour.

## Step 5: controls

```bash
python experiments/bible/extract.py --word-pos first      # and --word-pos mean
python experiments/bible/controls.py --dynamic            # ~25 min on CPU
python experiments/bible/respell.py
python experiments/bible/extract.py --varieties jntr
python experiments/bible/orthography.py
python experiments/corpora/tokenisation_profile.py
```

- **Tokenisation across collections** (`specimens/tokenisation_profile.json`): every English
  variety sits at 1.06–1.17 tokens per word, written or spoken; only the JNT (1.52, Cassidy
  spelling) and romanised Hindi in LinCE (1.82) are heavily split. Tokenisation follows
  spelling, not distance.
- **Orthography** (`respell.py`, `orthography.py`): the JNT respelled word for word in
  English-based spelling, with the Creole markers and words without an English cognate
  kept (*When Jesus see the crowd a people dem, im go up upon the mountain*). Respellings
  are base forms only, so no English plural or past marking leaks in. Tokens per word drop
  to 1.14; the dependence of past and progressive on a few heads stays.
- **Subtoken position and single-token words**: probe accuracy hardly changes with first,
  mean or last subtoken, or on single-token words only.
- **Control task** (Hewitt & Liang 2019): selectivity is high for WEB (~0.23 at layer 12)
  but low for the rule-labelled JNT (0.05–0.13), because rule labels are fixed by the
  previous word. The JNT probes must be re-read once hand labels (with unmarked past and
  bare plurals) are in.
- **Offset-matched attention and previous-word heads**: the heads with most attention to
  the JNT markers are the model's generic previous-word heads, and ablating those has the
  same effect. English has a dedicated progressive head (4.5: *-ing* -> *was/were*) that
  barely attends to Jamaican *a*.

## Lens test (`lens.py`)

```bash
python experiments/bible/lens.py --noise pythia-410m   # summary of all models + noise control (~5 min on CPU)
python experiments/bible/export_specimens.py --refresh  # put it on the page
```

The toy's question in the large models: how strongly do W_Q, W_K and W_V pick out each
feature's probe direction (the step-4 visibility), summarised per model over the heads below
the readout layer, with the number of heads whose W_V picks a direction out strongly (> 1.5).
The noise control refits the English probes with as few labels as the Jamaican side
(10 draws) and with 10/20/30% of labels flipped. Noise flattens all three lenses together;
the Jamaican directions stay high on W_Q and low on W_V. Output:
`specimens/bible-pair_lens.json` (numbers only).

## Other collections

```bash
python experiments/corpora/build_samples.py          # 1000 sentences per collection, spaCy labels
python experiments/bible/extract.py --varieties ice-ja-written ice-ja-spoken aapb-howard aapb-eotp \
    ice-in-written ice-in-spoken wpa coraal lince
python experiments/corpora/compare.py               # WEB directions on each collection vs distance
```

spaCy only labels standard marking, so `compare.py` first tests whether the model reads
standard marking in each variety. The variety-specific cases come from hand annotation:

```bash
python experiments/corpora/variety_candidates.py    # candidates across each whole collection
python experiments/corpora/variety_xlsx.py export   # data/annotation/annotate_variety_<collection>.xlsx
python experiments/corpora/variety_xlsx.py import data/annotation/annotate_variety_coraal.xlsx
```

Each workbook has tabs for plural without -s, past without -ed, progressive without be,
habitual be, copula absence and third-person -s absence. Imported labels become gold labels
marked "unmarked" in the sample; re-run `extract.py` for that collection (candidate
sentences were added to the sample) and `compare.py`, which then reports the WEB direction
on unmarked forms next to standard-marked ones. First priority: CORAAL, WPA, ICE Jamaica
spoken. The workbooks contain corpus text: share them only within the licences.

## Real specimens on the page

`python experiments/bible/export_specimens.py` writes `specimens/real-specimens.js` (about
250 KB): 8 verse pairs with word-level attention for 12 selected heads, per-layer probe
readouts at labelled words, head maps (marker attention, head decoding, W_Q/W_K/W_V
visibility), probe curves and ablation results. `index.html` loads it with a plain
`<script>` tag, so it also works opened from disk; when the file is absent the page is
the toy only. The file contains Jamaican NT verses and is gitignored until the licence
allows publishing them.

## Caveats so far

- The JNT is a free, idiomatic translation, so verse pairs are not strict minimal pairs.
  `features.py` keeps pairs whose word-count ratio is at most 2 (6,812 of 7,933).
- Before hand annotation, WEB and JNT labels come from different procedures (a tagger
  and rules), so differences in probe accuracy partly reflect labelling.
- Word positions use the last subtoken. JNT averages ~1.5 tokens per word against ~1.1 for
  WEB; step 5 will compare first, last and mean subtoken.

## Data and licences

| Folder in `data/` | Collection | Licence (as far as known) | May go in `specimens/` |
|---|---|---|---|
| `patois/` | Jamaican New Testament, © 2012 Bible Society of the West Indies | copyright | numbers only, no verse text |
| `web/` | World English Bible (ebible.org) | public domain | yes |
| `ice-jamaica/`, `ice-india/` | International Corpus of English | ICE licence, no redistribution | numbers only |
| `storycorps/` | AAPB, Howard University Television civil-rights oral histories (WHUT) | to check | numbers only until checked |
| `aapb/eotp-interviews/` | AAPB interviews | to check | numbers only until checked |
| `coraal/` | CORAAL (DCA, ROC) | CC BY-NC-SA (to confirm) | short quotes with attribution |
| `wpa_narratives/` | WPA slave narratives (Federal Writers' Project) | public domain | yes |
| `lince_hf/` | LinCE Hindi-English | to check (platform terms) | numbers only until checked |

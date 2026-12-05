"""
Derive the fly-circuit weights from the real FlyWire connectome (Codex download).

Needs two files from https://codex.flywire.ai/api/download?dataset=fafb (free Google sign-in):
  consolidated_cell_types.csv.gz   (root_id -> cell type)
  connections_princeton.csv.gz     (pre_root_id, post_root_id, neuropil, syn_count, nt_type)
  (connections.csv.gz from older releases works too.)

Usage:
  pip install pandas
  python -m flydog.connectome --types consolidated_cell_types.csv.gz \
                              --connections connections_princeton.csv.gz
  -> writes connectome_weights.json, which FlyLoomingDetector loads automatically.

What we take from the connectome (synapse counts, both eyes summed):
  layer_w      T4a+T5a, T4b+T5b, T4c+T5c, T4d+T5d -> LPLC2   (lobula plate layers 1-4),
               normalised to mean 1. Mapped to image directions:
                 a (front-to-back, LP1) -> 'right' quadrant   b (back-to-front, LP2) -> 'left'
                 c (upward, LP3)        -> 'up'               d (downward, LP4)      -> 'down'
               (approximation: true mapping is mirrored between the two eyes)
  inh_w        (LPi -> LPLC2 synapses) / (T4/T5 -> LPLC2 synapses per layer)
  gf_w_lplc2,  LPLC2 -> giant fiber (DNp01) vs LC4 -> giant fiber synapses, normalised to sum 1
  gf_w_lc4
Everything else in the model (time constants, thresholds, receptive field size) is hand-tuned.
"""
import argparse
import json
import re
import sys

GF_NAMES = ("dnp01", "giant fiber", "giant_fiber", "gf")


def _norm(t):
    return str(t).strip().lower()


def classify(cell_type):
    """Return a tag for the cell types we care about, or None."""
    t = _norm(cell_type)
    m = re.fullmatch(r"t([45])([abcd])", t)
    if m:
        return "T4T5_" + m.group(2)
    if t == "lplc2":
        return "LPLC2"
    if t == "lc4":
        return "LC4"
    if t.startswith("lpi"):
        return "LPi"
    if t in GF_NAMES:
        return "GF"
    return None


def _pick(cols, *cands):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c in low:
            return low[c]
    raise KeyError(f"none of {cands} in columns {list(cols)}")


def compute_weights(types_path, connections_path, chunksize=2_000_000):
    import pandas as pd
    types = pd.read_csv(types_path)
    rid = _pick(types.columns, "root_id", "id")
    tcol = _pick(types.columns, "primary_type", "cell_type", "type")
    types["tag"] = types[tcol].map(classify)
    if "additional_type(s)" in types.columns:   # GF is sometimes only an additional type
        extra = types["additional_type(s)"].astype(str).str.lower()
        types.loc[types["tag"].isna() & extra.str.contains("dnp01|giant"), "tag"] = "GF"
    tagged = types.dropna(subset=["tag"])
    tag_of = dict(zip(tagged[rid].astype("int64"), tagged["tag"]))
    counts_by_tag = tagged["tag"].value_counts().to_dict()
    print("cells found:", counts_by_tag, file=sys.stderr)
    if "LPLC2" not in counts_by_tag:
        raise SystemExit("No LPLC2 cells found - check the cell type file/column names")

    ids = set(tag_of)
    syn = {}
    for chunk in pd.read_csv(connections_path, chunksize=chunksize):
        pre = _pick(chunk.columns, "pre_root_id", "pre_pt_root_id", "pre_id")
        post = _pick(chunk.columns, "post_root_id", "post_pt_root_id", "post_id")
        sc = _pick(chunk.columns, "syn_count", "weight", "count")
        c = chunk[chunk[pre].isin(ids) & chunk[post].isin(ids)]
        for a, b, n in zip(c[pre].astype("int64"), c[post].astype("int64"), c[sc]):
            key = (tag_of[a], tag_of[b])
            syn[key] = syn.get(key, 0) + int(n)
    return derive(syn), syn


def derive(syn):
    """syn: {(pre_tag, post_tag): synapse_count} -> model weights dict."""
    layers = [syn.get((f"T4T5_{s}", "LPLC2"), 0) for s in "abcd"]
    total = sum(layers)
    if total == 0:
        raise SystemExit("No T4/T5 -> LPLC2 synapses found")
    mean = total / 4
    layer_w = [round(x / mean, 3) for x in layers]      # right, left, up, down
    lpi = syn.get(("LPi", "LPLC2"), 0)
    inh_w = round(min(1.5, lpi / mean), 3) if lpi else None
    g1, g2 = syn.get(("LPLC2", "GF"), 0), syn.get(("LC4", "GF"), 0)
    out = {"layer_w": layer_w, "source": "FlyWire FAFB connectome (Codex)",
           "synapse_counts": {f"{a}->{b}": n for (a, b), n in sorted(syn.items())}}
    if inh_w is not None:
        out["inh_w"] = inh_w
    if g1 + g2 > 0:
        out["gf_w_lplc2"] = round(g1 / (g1 + g2), 3)
        out["gf_w_lc4"] = round(g2 / (g1 + g2), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", required=True)
    ap.add_argument("--connections", required=True)
    ap.add_argument("--out", default="connectome_weights.json")
    a = ap.parse_args()
    w, _ = compute_weights(a.types, a.connections)
    json.dump(w, open(a.out, "w"), indent=2)
    print(json.dumps(w, indent=2))
    print(f"saved {a.out}  (FlyLoomingDetector loads it automatically)")


if __name__ == "__main__":
    main()

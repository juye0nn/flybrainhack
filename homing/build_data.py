"""Rebuild homing/data/ring_epg.npz from FlyWire v783 (run once; the npz is committed).

  mkdir -p fw && cd fw
  curl -O https://storage.googleapis.com/flywire-data/codex/data/fafb/783/connections.csv.gz
  curl -O https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv
  cd .. && python -m homing.build_data fw

What it stores:
  counts[epg, ring]   ring neuron (ER*) -> EPG synapse counts, all neuropils (EB ~95%)
  epg_kernel[epg, epg] EPG -> EPG recurrence through the connectome: direct EPG->EPG plus the
                       two-synapse loops EPG->PEN->EPG (local excitation) and
                       EPG->Delta7->EPG (inhibition of the opposite side of the ring)
  epg_ring_angle       the starter kit's connectivity-inferred EPG ring angles (same EPGs)
"""
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "data" / "ring_epg.npz"


def main(fw):
    import pandas as pd
    from chase import kit  # noqa: F401  (finds the starter kit)
    import flybrain_data
    fw = Path(fw)
    a = pd.read_csv(fw / "Supplemental_file1_neuron_annotations.tsv", sep="\t", low_memory=False)
    a["cell_type"] = a["cell_type"].astype(str)
    c = pd.read_csv(fw / "connections.csv.gz")
    pk = np.load(Path(flybrain_data.__file__).parent / "packs" / "central_complex.npz", allow_pickle=True)
    ct = pk["cell_type"]
    n = int(pk["n"])
    W = np.zeros((n, n))
    np.add.at(W, (pk["post"], pk["pre"]), pk["count"] * pk["sign"][pk["pre"]])
    e = np.flatnonzero(ct == "EPG")
    d7 = np.flatnonzero(ct == "Delta7")
    pen = np.flatnonzero(np.char.startswith(ct.astype(str), "PEN"))
    K = W[np.ix_(e, e)] + (W[np.ix_(e, pen)] @ W[np.ix_(pen, e)] + W[np.ix_(e, d7)] @ W[np.ix_(d7, e)]) / 100.0
    epg_ids = pk["root_id"][e].astype(np.int64)

    er = a[a.cell_type.str.startswith("ER")][["root_id", "cell_type", "side", "top_nt"]]
    er = er.sort_values(["cell_type", "side", "root_id"])
    ids = er.root_id.values.astype(np.int64)
    sub = c[c.pre_root_id.isin(ids) & c.post_root_id.isin(epg_ids)]
    M = np.zeros((len(epg_ids), len(ids)), int)
    ii = {r: i for i, r in enumerate(ids)}
    jj = {r: j for j, r in enumerate(epg_ids)}
    for p, q, k in sub[["pre_root_id", "post_root_id", "syn_count"]].values:
        M[jj[q], ii[p]] += k
    total_in = c[c.post_root_id.isin(epg_ids)].syn_count.sum()
    meta = {
        "dataset": "FlyWire FAFB v783 (Codex connections.csv.gz: per-neuropil synapse counts, >=5 per neuropil)",
        "matrix": "counts[epg, ring neuron], summed over neuropils",
        "ring_share_of_epg_input": float(M.sum() / total_in),
        "epg_order": "same EPGs and connectivity-inferred ring angles as the starter kit central_complex pack",
        "epg_kernel": "W_EE + (W_E<-PEN W_PEN<-E + W_E<-D7 W_D7<-E)/100, signed synapse counts",
        "license": "CC BY 4.0",
        "attribution": "FlyWire connectome v783: Dorkenwald et al. 2024 Nature 634:124; Schlegel et al. 2024 "
                       "Nature 634:139; neurotransmitters: Eckstein et al. 2024 Cell 187:2574",
    }
    np.savez_compressed(OUT, counts=M, er_root_id=ids, er_type=np.array(er.cell_type.tolist(), dtype="U16"),
                        er_side=np.array(er.side.astype(str).tolist(), dtype="U8"), er_nt=np.array(er.top_nt.astype(str).tolist(), dtype="U8"),
                        epg_root_id=epg_ids, epg_ring_angle=pk["ring_angle"][e].astype(float),
                        epg_kernel=K, metadata=json.dumps(meta))
    print("wrote", OUT, "ring share of EPG input %.2f" % meta["ring_share_of_epg_input"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "fw")

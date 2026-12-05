"""Summarise the real-dog trials in logs/trials.csv, one row per prey brain x hunter brain.

  python -m chase.live_report            # prints a markdown table, also writes logs/REAL_RESULTS.md
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

LOGS = Path(__file__).resolve().parent.parent / "logs"


def _f(rows, k):
    return [float(r[k]) for r in rows if r.get(k) not in (None, "", "None")]


def main():
    rows = list(csv.DictReader((LOGS / "trials.csv").open()))
    groups = defaultdict(list)
    for r in rows:
        groups[(r["prey_brain"], r["hunter_brain"])].append(r)
    L = ["| Prey brain | Hunter | Trials | Caught | Survival (s, mean) | Reaction latency (s, median) | "
         "Detect->send (ms) | Send->robot echo (ms) | False alarms / trial |",
         "|---|---|---|---|---|---|---|---|---|"]
    for (p, h), g in sorted(groups.items()):
        med = lambda k: f"{np.median(_f(g, k)):.2f}" if _f(g, k) else "-"   # noqa: E731
        L.append(f"| {p} | {h} | {len(g)} | {100 * np.mean(_f(g, 'captured')):.0f}% | "
                 f"{np.mean(_f(g, 'survival_s')):.1f} | {med('reaction_latency_s')} | "
                 f"{med('detect_to_send_ms_median')} | {med('send_to_echo_ms_median')} | "
                 f"{np.mean(_f(g, 'false_alarms')):.1f} |")
    text = "# Real-dog trials\n\n" + "\n".join(L) + "\n"
    (LOGS / "REAL_RESULTS.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

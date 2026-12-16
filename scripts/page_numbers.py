"""Recompute the headline numbers from results/results.jsonl (standard library only, no model or data).

Usage: python3 scripts/page_numbers.py

Each condition is the mean success rate over evaluation seeds 42, 43 and 44 (50 episodes each).
The run names are the ones written by src/eval_q.py.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows = {}
for line in open(ROOT / "results" / "results.jsonl"):
    try:
        r = json.loads(line)
    except json.JSONDecodeError:
        continue
    rows[r["name"]] = r


def mean(names):
    vals = [rows[n]["success_rate"] for n in names]
    assert all(rows[n]["episodes"] == 50 for n in names), names
    return sum(vals) / len(vals)


def seeds(base, first_has_suffix=True):
    return [base + "_s42" if first_has_suffix else base, base + "_s43", base + "_s44"]


TABLES = {
    "PushT predictor W4A4: remove and restore the negatives at the adaLN input": [
        ("Unquantized model", seeds("pusht_fp", first_has_suffix=False)),
        ("Working range", ["pusht_pred_w4a4_ro_s42", "pusht_pred_w4a4_ri_s43", "pusht_pred_w4a4_ri_s44"]),
        ("  ... with this input's negatives set to 0", seeds("pusht_pred_negzero")),
        ("Collapsed range", seeds("pusht_pcal4_c7")),
        ("  ... with the negatives kept at full precision", seeds("pusht_pcal_c4_7_fpneg")),
        ("  ... with this input at 8 bits", seeds("pusht_pcalfix_a8_c4_7")),
        ("  ... with bias correction", seeds("pusht_pcal_c4_7_bc")),
    ],
    "PushT whole model W4A4, by range rule": [
        ("min/max", seeds("pusht_allrng_minmax")),
        ("99.9th percentile", seeds("pusht_allrng_p999")),
        ("MSE-optimal", seeds("pusht_allrng_mse")),
    ],
    "TwoRoom predictor W4A4, CEM 30, upper bound 7.12": [
        ("With the negatives", seeds("pred_fixclip_n30")),
        ("Negatives set to 0", seeds("pred_fixclip_negzero_n30")),
    ],
    "Reacher image encoder": [
        ("Unquantized", seeds("reacher_fp")),
        ("Encoder W4A4", ["reacher_enc_w4a4_ro_s42", "reacher_enc_w4a4_ri_s43", "reacher_enc_w4a4_ri_s44"]),
        ("Encoder W4A4, rounding and ranges learned", seeds("reacher_ecal_enc_w4a4")),
    ],
}

for title, items in TABLES.items():
    print(title)
    for label, names in items:
        print(f"  {label:<50} {mean(names):5.1f}")
    print()

print("PushT step-size sweep at the adaLN input (rest of the predictor W4A4)")
sweep = {}
for n in rows:
    m = re.match(r"pusht_dlaw_b(\d)_d(\d{3})(_fpneg)?_s4[234]$", n)
    if m:
        sweep.setdefault((int(m[1]), int(m[2]) / 100, bool(m[3])), []).append(n)
print("  step   " + "  ".join(f"{b}-bit" for b in (4, 5, 6, 8)))
for d in sorted({k[1] for k in sweep}):
    cells = []
    for b in (4, 5, 6, 8):
        names = sweep.get((b, d, False))
        cells.append(f"{mean(names):5.1f}" if names and len(names) == 3 else "    -")
    extra = "".join(f"   negatives kept, {b}-bit: {mean(sweep[(b, d, True)]):.1f}"
                    for b in (4, 6) if (b, d, True) in sweep)
    print(f"  {d:.2f}  " + "  ".join(cells) + extra)

"""Four-part safety verification: rescue REPORT.json vs REPORT.baseline.json.

(1) no work's pct_aligned may DECREASE          (monotonic alignment)
(2) per-work `none` may only drop; total strictly down
(3) every work still invariant_ok == True       (hard restored-text gate)
(4) report retained recovery + biggest movers
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out" / "all"
base = json.load(open(OUT / "REPORT.baseline.json"))
now = json.load(open(OUT / "REPORT.json"))

ok = [p for p in now if now[p].get("status") == "ok"]
fail = []

# (1) + (2)
pct_regress, none_up = [], []
for p in ok:
    if p not in base or base[p].get("status") != "ok":
        continue
    if now[p]["pct_aligned"] < base[p]["pct_aligned"] - 1e-9:
        pct_regress.append((p, base[p]["pct_aligned"], now[p]["pct_aligned"]))
    if now[p]["none"] > base[p]["none"]:
        none_up.append((p, base[p]["none"], now[p]["none"]))

# (3)
inv_fail = [p for p in ok if not now[p].get("invariant_ok")]

# (4)
b_none = sum(base[p]["none"] for p in ok if base[p].get("status") == "ok")
n_none = sum(now[p]["none"] for p in ok)
b_ret = sum(base[p].get("retained_v4review", 0) for p in ok if base[p].get("status") == "ok")
n_ret = sum(now[p].get("retained_v4review", 0) for p in ok)
b_var = sum(base[p].get("variant", 0) for p in ok if base[p].get("status") == "ok")
n_var = sum(now[p].get("variant", 0) for p in ok)

print("=" * 60)
print("(1) pct_aligned regressions :", "NONE ✓" if not pct_regress else pct_regress)
print("(2) per-work none increases :", "NONE ✓" if not none_up else none_up)
print(f"    total none  {b_none:6d} -> {n_none:6d}  (Δ {n_none-b_none:+d})",
      "✓ strictly down" if n_none < b_none else "✗")
print("(3) invariant failures      :", "NONE ✓" if not inv_fail else inv_fail)
print("=" * 60)
print(f"(4) retained(v4) {b_ret:6d} -> {n_ret:6d}  (recovered {b_ret-n_ret}, "
      f"{100*(b_ret-n_ret)/max(1,b_ret):.1f}%)")
print(f"    variant loci {b_var:6d} -> {n_var:6d}  (Δ {n_var-b_var:+d})")
print("\n    biggest retained-sentence drops:")
movers = sorted(((p, base[p].get("retained_v4review", 0) - now[p].get("retained_v4review", 0))
                 for p in ok if base.get(p, {}).get("status") == "ok"),
                key=lambda x: -x[1])
for p, d in movers[:15]:
    print(f"      {p:10s} -{d:4d}   ({base[p]['retained_v4review']:4d} -> "
          f"{now[p]['retained_v4review']:4d})   none {base[p]['none']:4d}->{now[p]['none']:<4d} "
          f"pct {base[p]['pct_aligned']:.1f}->{now[p]['pct_aligned']:.1f}")

verdict = not pct_regress and not none_up and not inv_fail and n_none < b_none
print("\n", "ALL FOUR CHECKS PASS ✓" if verdict else "VERIFICATION FAILED ✗")

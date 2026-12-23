"""Recompute every number in README.md's "Angka utama" table from results/ and check README shows exactly that.
Standard library only. Run from the repository root:  python3 tools/check_readme_numbers.py"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
S8 = ROOT / "results" / "step8"
readme = (ROOT / "README.md").read_text(encoding="utf-8")

def rows(name):
    with open(S8 / name, newline="") as f:
        return list(csv.reader(f))

# per_set.csv has a 3-line header (pandas MultiIndex): column names, mean/std, index name.
ps = rows("per_set.csv")
col = ps[0].index("macro_auc")                       # first macro_auc column = mean
macro = {r[0]: float(r[col]) for r in ps[3:]}
ci = {r[0]: (float(r[2]), float(r[3])) for r in rows("ci95.csv")[1:] if r[1] == "macro"}
diff = [r for r in rows("diff_vs_12leads.csv")[1:] if r[1] == "macro"]

def id4(x): return f"{x:.4f}".replace(".", ",")      # book style: 4 decimals, decimal comma
def id3(x): return f"{x:.3f}".replace(".", ",")

expected = {
    "12 lead, mean of 5 seeds": f"{id4(macro['12leads'])} (selang 95% {id3(ci['12leads'][0])}-{id3(ci['12leads'][1])})",
    "I+II+V2": id4(macro["I_II_V2"]),
    "I+II": id4(macro["I_II"]),
    "6 limb": id4(macro["6limb"]),
    "V6 (best single lead)": id4(macro["V6"]),
    "III (lowest single lead)": id4(macro["III"]),
    "I+II -> I+II+V2": id3(macro["I_II_V2"] - macro["I_II"]),
    "lower than 12 leads": f"{sum(r[5] == 'True' and float(r[2]) < 0 for r in diff)} dari {len(diff)}",
}
singles = [k for k in macro if k in ("I II III aVR aVL aVF V1 V2 V3 V4 V5 V6".split())]
assert max(singles, key=macro.get) == "V6" and min(singles, key=macro.get) == "III"
bad = 0
for what, text in expected.items():
    ok = f"| {text} |" in readme
    bad += not ok
    print("OK  " if ok else "MISSING", what, "->", text)
print("all numbers match" if bad == 0 else f"{bad} number(s) do not match README")
raise SystemExit(bad)

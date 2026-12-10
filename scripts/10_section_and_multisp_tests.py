"""Extra statistics reported in the paper (run after 08_analyse_all.py).
Usage: python scripts/10_section_and_multisp_tests.py
Reads results/ccc/*_metrics*.jsonl and writes results/section_and_multisp_tests.tsv with, for each
comparison (A minus B) and metric:
  * unit-level paired two-sided Wilcoxon test over section x dropout level x replicate units
    (63 units for the seven sections; 18 units for MultiSP, which was run on MouseBrain_20um and
    MouseBrain_20um_repATAC), number of units where A is strictly better, ties;
  * section-level exact two-sided Wilcoxon test over the per-section mean differences (7 sections).
Pipeline codes: RAW=Raw, SPA_KNN=Spatial-kNN, FUSED=Fusion (SpatialGlue), ATAC_SPA=ATAC-gated,
MSP_FUSED=Fusion (MultiSP). Reference SELF = stability, RAWFULL = faithfulness.
"""
import glob, json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

rows = []
for f in sorted(glob.glob("results/ccc/*_metrics*.jsonl")):
    rows += [json.loads(l) for l in open(f)]
df = pd.DataFrame(rows)
pert = df[df.keep < 1]
METRICS = ["spearman_global", "jaccard_top25", "local_r_mean"]
STUDY1, STUDY2 = ["M1", "REP", "M2", "HUM"], ["P21S1", "LPC5S1", "LPC5S2"]

def table(ref, cond, labels):
    d = pert[(pert.reference == ref) & (pert.condition == cond) & pert.label.isin(labels)]
    return d.set_index(["label", "keep", "rep"])[METRICS].sort_index()

out = []
def compare(a, b, ref, labels, scope):
    A, B = table(ref, a, labels).align(table(ref, b, labels), join="inner")
    for m in METRICS:
        d = A[m] - B[m]
        sec = d.groupby(level="label").mean()
        out.append(dict(scope=scope, reference=ref, comparison=f"{a} - {b}", metric=m, units=len(d),
                        mean_diff=round(d.mean(), 4), a_better=int((d > 0).sum()), ties=int((d == 0).sum()),
                        p_units=wilcoxon(A[m], B[m]).pvalue,
                        sections=len(sec), a_better_sections=int((sec > 0).sum()),
                        p_sections=wilcoxon(sec, method="exact").pvalue if len(sec) > 2 else np.nan))

for ref in ["SELF", "RAWFULL"]:
    for a, b in [("FUSED", "RAW"), ("FUSED", "SPA_KNN"), ("ATAC_SPA", "SPA_KNN"), ("ATAC_SPA", "FUSED")]:
        compare(a, b, ref, STUDY1 + STUDY2, "all 7 sections")
for scope, labels in [("study 1", STUDY1), ("study 2", STUDY2)]:
    for a, b in [("FUSED", "SPA_KNN"), ("ATAC_SPA", "SPA_KNN")]:
        compare(a, b, "SELF", labels, scope)
for ref in ["SELF", "RAWFULL"]:
    for a, b in [("MSP_FUSED", "SPA_KNN"), ("ATAC_SPA", "MSP_FUSED"), ("MSP_FUSED", "FUSED")]:
        compare(a, b, ref, ["M1", "REP"], "MultiSP (2 sections)")

res = pd.DataFrame(out)
res.to_csv("results/section_and_multisp_tests.tsv", sep="\t", index=False, float_format="%.4g")
print(res.to_string(index=False))

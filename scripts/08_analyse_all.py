"""Step 3 analysis: summarise CCC robustness across sections, conditions and dropout levels.

Usage: python scripts/08_analyse_all.py
Reads results/ccc/<label>_metrics.jsonl and <label>_metrics_atacspa.jsonl for all seven sections
(M1, REP, M2, HUM from study 1; P21S1, LPC5S1, LPC5S2 from study 2).
Writes:
  results/ccc_summary_all.tsv            mean +/- sd over 3 replicates (per section/keep/condition/reference)
  results/ccc_paired_tests_all.tsv       FUSED vs each other condition, paired by replicate (Wilcoxon over all
                                     section x keep x replicate units) for SELF stability metrics
  figures/fig_ccc_stability_all.png      stability (SELF) vs dropout, per section and metric
  figures/fig_ccc_vs_rawfull_all.png     agreement with RAW full data vs dropout
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

LABELS = {"M1": "MouseBrain_20um", "REP": "MouseBrain_20um_repATAC",
          "M2": "MouseBrain_20um_100barcodes", "HUM": "HumanBrain_50um",
          "P21S1": "P21 mouse (study 2)", "LPC5S1": "LPC lesion 1 (study 2)", "LPC5S2": "LPC lesion 2 (study 2)"}
STUDY = {"M1": 1, "REP": 1, "M2": 1, "HUM": 1, "P21S1": 2, "LPC5S1": 2, "LPC5S2": 2}
CONDS = ["RAW", "RNA_KNN", "SPA_KNN", "ATAC_KNN", "FUSED", "ATAC_SPA"]
COLORS = {"RAW": "#7f7f7f", "RNA_KNN": "#1f77b4", "SPA_KNN": "#2ca02c", "ATAC_KNN": "#9467bd", "FUSED": "#d62728", "ATAC_SPA": "#ff7f0e"}
METRICS = ["spearman_global", "jaccard_top25", "local_r_mean"]
NAMES = {"RAW": "RAW (no smoothing)", "RNA_KNN": "RNA-kNN", "SPA_KNN": "Spatial-kNN (control)",
         "ATAC_KNN": "ATAC-kNN", "FUSED": "RNA+ATAC fused (SpatialGlue)",
         "ATAC_SPA": "ATAC-gated spatial"}

d = pd.concat([pd.read_json(f"results/ccc/{l}_metrics.jsonl", lines=True) for l in LABELS]
              + [pd.read_json(f"results/ccc/{l}_metrics_atacspa.jsonl", lines=True) for l in LABELS], ignore_index=True)
pert = d[d.keep < 1.0]
# completeness check: 3 keeps x 3 reps x 5 conditions x 2 references per section
cnt = pert.groupby("label").size()
assert (cnt == 108).all(), cnt   # 3 keeps x 3 reps x 6 conditions x 2 references

summ = (pert.groupby(["label", "keep", "condition", "reference"])[METRICS]
        .agg(["mean", "std"]).round(3))
summ.to_csv("results/ccc_summary_all.tsv", sep="\t")

# paired tests: FUSED vs others on SELF stability, units = section x keep x rep
rows = []
for ref in ["SELF", "RAWFULL"]:
    sub = pert[pert.reference == ref].pivot_table(index=["label", "keep", "rep"], columns="condition", values=METRICS)
    for focal in ["FUSED", "ATAC_SPA"]:
        for m in METRICS:
            for c in [x for x in CONDS if x != focal]:
                a, b = sub[(m, focal)], sub[(m, c)]
                diff = (a - b)
                p = wilcoxon(a, b).pvalue if (diff != 0).any() else 1.0
                rows.append(dict(reference=ref, metric=m, comparison=f"{focal} - {c}", n_units=len(diff),
                                 mean_diff=round(diff.mean(), 4), focal_better_units=int((diff > 0).sum()),
                                 wilcoxon_p=float(p)))
tests = pd.DataFrame(rows)
# per-study breakdown of the two focal comparisons
srows = []
for st in [1, 2]:
    for ref in ["SELF", "RAWFULL"]:
        sub = pert[(pert.reference == ref) & (pert.label.map(STUDY) == st)].pivot_table(
            index=["label", "keep", "rep"], columns="condition", values=METRICS)
        for a_, b_ in [("FUSED", "SPA_KNN"), ("ATAC_SPA", "SPA_KNN"), ("ATAC_SPA", "FUSED")]:
            for m in METRICS:
                d_ = sub[(m, a_)] - sub[(m, b_)]
                p_ = wilcoxon(sub[(m, a_)], sub[(m, b_)]).pvalue if (d_ != 0).any() else 1.0
                srows.append(dict(study=st, reference=ref, metric=m, comparison=f"{a_} - {b_}", n_units=len(d_),
                                  mean_diff=round(d_.mean(), 4), better_units=int((d_ > 0).sum()), wilcoxon_p=float(p_)))
pd.DataFrame(srows).to_csv("results/ccc_paired_tests_by_study.tsv", sep="\t", index=False)
print(pd.DataFrame(srows).to_string(index=False))
tests.to_csv("results/ccc_paired_tests_all.tsv", sep="\t", index=False)

def plot(ref, fname, title):
    fig, axs = plt.subplots(len(METRICS), len(LABELS), figsize=(26, 10), sharey="row")
    for j, (lab, name) in enumerate(LABELS.items()):
        for i, m in enumerate(METRICS):
            ax = axs[i, j]
            for c in CONDS:
                s = pert[(pert.label == lab) & (pert.condition == c) & (pert.reference == ref)]
                g = s.groupby("keep")[m].agg(["mean", "std"]).sort_index(ascending=False)
                x = 1 - g.index.values   # fraction of reads removed
                ax.errorbar(x, g["mean"], yerr=g["std"], marker="o", ms=4, capsize=2,
                            color=COLORS[c], label=NAMES[c] if (i == 0 and j == 0) else None)
            if i == 0: ax.set_title(name, fontsize=10)
            if j == 0: ax.set_ylabel(m)
            if i == len(METRICS) - 1: ax.set_xlabel("fraction of RNA reads removed")
            ax.set_xticks([0.2, 0.4, 0.6])
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.suptitle(title, y=0.995)
    fig.legend(loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(fname, dpi=150, bbox_inches="tight")

plot("SELF", "figures/fig_ccc_stability_all.png",
     "CCC stability under RNA dropout (agreement with the same pipeline on full data)")
plot("RAWFULL", "figures/fig_ccc_vs_rawfull_all.png",
     "Agreement with unsmoothed full-data CCC (RAW, no dropout)")

pd.set_option("display.width", 200)
print(pert[pert.reference == "SELF"].groupby(["condition"])[METRICS].mean().round(3).loc[CONDS].to_string())
print()
print(tests.to_string(index=False))
unp = d[d.keep == 1.0]
print("\nUnperturbed: each condition vs RAW full data / FUSED seed-vs-seed")
print(unp.groupby(["condition", "reference"])[METRICS].mean().round(3).to_string())

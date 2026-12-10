"""Sanity check of fused vs single-modality embeddings for one section.

Usage: python 04_check_fusion.py <label> [n_clusters]
Clusters each embedding (RNA PCA, ATAC LSI, SpatialGlue) with KMeans (same k, fixed seed),
reports spatial coherence (share of each spot's 6 nearest spatial neighbours with the same
label; higher = smoother anatomical domains), adjusted Rand index between embeddings,
and saves a side-by-side tissue plot.
"""
import sys, json
import numpy as np
import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

label = sys.argv[1]
K = int(sys.argv[2]) if len(sys.argv) > 2 else 10
a = ad.read_h5ad(f"processed/{label}_fused.h5ad")
xy = a.obsm["spatial"].astype(float)
nn = NearestNeighbors(n_neighbors=7).fit(xy)
idx = nn.kneighbors(xy, return_distance=False)[:, 1:]

embs = {"RNA only": "X_rna_pca", "ATAC only": "X_atac_lsi", "RNA+ATAC (SpatialGlue)": "X_spatialglue"}
labs, res = {}, {}
for name, key in embs.items():
    l = KMeans(n_clusters=K, n_init=20, random_state=2022).fit_predict(a.obsm[key])
    labs[name] = l
    res[name] = {"spatial_coherence": round(float((l[idx] == l[:, None]).mean()), 3)}
names = list(embs)
ari = {f"{x} vs {y}": round(adjusted_rand_score(labs[x], labs[y]), 3)
       for i, x in enumerate(names) for y in names[i + 1:]}
print(json.dumps({"label": label, "k": K, "coherence": res, "ARI": ari}, indent=1))

fig, axs = plt.subplots(1, 3, figsize=(15, 5))
for ax, name in zip(axs, names):
    ax.scatter(xy[:, 0], -xy[:, 1], c=labs[name], cmap="tab20", s=8, linewidths=0)
    ax.set_title(f"{name}\ncoherence = {res[name]['spatial_coherence']}")
    ax.set_aspect("equal"); ax.axis("off")
fig.suptitle(f"{label}: KMeans domains (k={K}) from each embedding")
fig.tight_layout()
fig.savefig(f"figures/{label}_domains_check.png", dpi=130)

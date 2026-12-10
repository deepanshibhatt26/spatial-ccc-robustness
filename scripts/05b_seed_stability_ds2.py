"""Seed stability of SpatialGlue embeddings (3 seeds) + determinism check.

Usage: python scripts/05b_seed_stability_ds2.py <label> [<label> ...]   (study 2 sections)
Needs processed/<label>_fused_seed{2022,7,42}.h5ad (and <label>_fused.h5ad for the
same-seed determinism check). Reports, per pair of seeds: KMeans(k=10) domain ARI and
15-nearest-neighbour overlap in embedding space; plus RNA-PCA vs fused 15-NN overlap
as a reference scale. Writes results/seed_stability_ds2.tsv.
"""
import sys, os
import numpy as np
import pandas as pd
import anndata as ad
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

SEEDS = [2022, 7, 42]
K_NN = 15

def knn(X):
    return NearestNeighbors(n_neighbors=K_NN + 1).fit(X).kneighbors(X, return_distance=False)[:, 1:]

def overlap(a, b):
    return float(np.mean([len(set(x) & set(y)) / K_NN for x, y in zip(a, b)]))

rows = []
for label in sys.argv[1:]:
    ads = {s: ad.read_h5ad(f"processed/{label}_fused_seed{s}.h5ad") for s in SEEDS}
    ref = ad.read_h5ad(f"processed/{label}_fused.h5ad")
    same = bool(np.allclose(ref.obsm["X_spatialglue"], ads[2022].obsm["X_spatialglue"], atol=1e-6)) \
        if ref.n_obs == ads[2022].n_obs else None
    E = {s: ads[s].obsm["X_spatialglue"] for s in SEEDS}
    lab = {s: KMeans(10, n_init=20, random_state=2022).fit_predict(E[s]) for s in SEEDS}
    nn = {s: knn(E[s]) for s in SEEDS}
    nn_rna = knn(ads[2022].obsm["X_rna_pca"])
    for i in range(len(SEEDS)):
        for j in range(i + 1, len(SEEDS)):
            a, b = SEEDS[i], SEEDS[j]
            rows.append(dict(section=label, seed_a=a, seed_b=b,
                             domain_ARI=round(adjusted_rand_score(lab[a], lab[b]), 3),
                             knn15_overlap=round(overlap(nn[a], nn[b]), 3),
                             rna_vs_fused_knn15_overlap=round(overlap(nn_rna, nn[2022]), 3),
                             same_seed_rerun_identical=same))
df = pd.DataFrame(rows)
os.makedirs("results", exist_ok=True)
df.to_csv("results/seed_stability_ds2.tsv", sep="\t", index=False)
print(df.to_string(index=False))
print(df.groupby("section")[["domain_ARI", "knn15_overlap"]].mean().round(3).to_string())

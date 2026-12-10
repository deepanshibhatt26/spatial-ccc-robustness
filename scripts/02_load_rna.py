"""Step 2a: load a spatial RNA matrix (genes x spots TSV) + positions into AnnData.

Usage: python 02_load_rna.py <matrix.tsv.gz> <tissue_positions_list.csv> <out.h5ad> <label>
The GEO matrix header holds spot barcodes only; each data row = gene + counts.
"""
import sys
import numpy as np
import pandas as pd
import scipy.sparse as sp
import anndata as ad

mat, pos_csv, out, label = sys.argv[1:5]
# read in gene chunks -> sparse, to keep memory low on large sections
blocks, genes = [], []
for ch in pd.read_csv(mat, sep="\t", index_col=0, chunksize=2000, dtype={0: str}):
    v = ch.to_numpy(dtype=np.float32)
    assert (v >= 0).all() and np.array_equal(v, np.round(v)), "non-integer counts"
    blocks.append(sp.csr_matrix(v))
    genes.extend(ch.index.tolist())
    barcodes = ch.columns
G = sp.vstack(blocks).tocsr()          # genes x spots
genes = pd.Index(genes)
print(f"[{label}] raw table: {G.shape[0]} genes x {G.shape[1]} spots")
assert genes.is_unique, "duplicate gene names"
assert barcodes.is_unique, "duplicate barcodes"

class _DF:  # minimal stand-in used below
    columns = barcodes
    index = genes
df = _DF()

pos = pd.read_csv(pos_csv, header=None,
                  names=["barcode", "in_tissue", "row", "col", "px_row", "px_col"]).set_index("barcode")
missing = set(df.columns) - set(pos.index)
assert not missing, f"{len(missing)} RNA barcodes missing from positions"

adata = ad.AnnData(G.T.tocsr(),
                   obs=pd.DataFrame(index=df.columns), var=pd.DataFrame(index=df.index))
adata.obs["array_row"] = pos.loc[adata.obs_names, "row"].values
adata.obs["array_col"] = pos.loc[adata.obs_names, "col"].values
adata.obs["in_tissue"] = pos.loc[adata.obs_names, "in_tissue"].values
adata.obsm["spatial"] = pos.loc[adata.obs_names, ["px_col", "px_row"]].values

X = adata.X
adata.obs["total_counts"] = np.asarray(X.sum(1)).ravel()
adata.obs["n_genes"] = np.asarray((X > 0).sum(1)).ravel()
mt = adata.var_names.str.lower().str.startswith("mt-")  # mouse mt-, human MT-
adata.obs["pct_mt"] = 100 * np.asarray(X[:, mt].sum(1)).ravel() / np.maximum(adata.obs["total_counts"], 1)
o = adata.obs
print(f"[{label}] spots in tissue: {(o.in_tissue==1).sum()}/{adata.n_obs}; mito genes: {mt.sum()}")
for c in ["total_counts", "n_genes", "pct_mt"]:
    q = o[c].quantile([0, .05, .5, .95, 1]).round(1).tolist()
    print(f"[{label}] {c}: min/5%/median/95%/max = {q}")
print(f"[{label}] spots with <100 genes: {(o.n_genes<100).sum()}")
adata.write_h5ad(out, compression="gzip")
print(f"[{label}] saved {out}")

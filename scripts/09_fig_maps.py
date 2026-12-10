"""Fig. 4 of the paper: example local communication map (top-ranked L-R pair in LPC5S1) on full data and
after removing 60% of RNA reads (keep 0.4, replicate seed 2022), for Raw, Spatial-kNN, Fusion (SpatialGlue)
and ATAC-gated. Usage: python scripts/09_fig_maps.py   Output: figures/fig_maps.pdf/.png
"""
import sys; sys.path.insert(0,"scripts")
import numpy as np, pandas as pd, anndata as ad, ccc_lib as L
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
lab="LPC5S1"; s=2022; keep=0.4
f0=ad.read_h5ad(f"processed/{lab}_fused_seed2022.h5ad"); xy=f0.obsm["spatial"].astype(float)
genes,counts,atac=f0.var_names,f0.X,f0.obsm["X_atac_lsi"]
C=L.spatial_connectivity(xy); res=L.RESOURCE[lab]
inter=L.fixed_interactions(f0.layers["lognorm"],genes,C,res); names=[f"{a}^{b}" for a,b in inter]
lrg=sorted({x for p in inter for g in p for x in g.split("_")}); gi=genes.get_indexer(lrg)
def ccc(X): g,loc=L.run_bivariate(X,pd.Index(lrg),C,inter,res); return g.reindex(names), loc[names]
ex=lambda ln,W=None: (ln[:,gi].toarray() if W is None else np.asarray(W@ln[:,gi].toarray()))
g0,l0=ccc(ex(f0.layers["lognorm"]))
pair=g0.sort_values(ascending=False).index[0]; print("pair",pair, round(g0[pair],3))
thin=L.thin_counts(counts,keep,seed=s+int(keep*1000)); ln,pcs=L.rna_features(thin,genes,s)
emb=L.spatialglue(pcs,atac,xy,s)
W={"Raw":None,"Spatial-kNN":L.knn_smoother(xy),"Fusion (SpatialGlue)":L.knn_smoother(emb),"ATAC-gated":L.atac_gated_smoother(xy,atac)}
W0={"Raw":None,"Spatial-kNN":W["Spatial-kNN"],"Fusion (SpatialGlue)":L.knn_smoother(f0.obsm["X_spatialglue"]),"ATAC-gated":W["ATAC-gated"]}
fig,axs=plt.subplots(2,4,figsize=(7.2,4.0))
for j,k in enumerate(W):
    _,lf=ccc(ex(f0.layers["lognorm"],W0[k])); _,lp=ccc(ex(ln,W[k]))
    a,b=lf[pair].values,lp[pair].values; r=np.corrcoef(a,b)[0,1]
    vmin,vmax=np.nanpercentile(np.r_[a,b],[5,95])
    for i,(v,t) in enumerate([(a,"full data"),(b,f"60% reads removed\nr = {r:.2f}")]):
        ax=axs[i,j]; ax.scatter(xy[:,0],xy[:,1],c=v,cmap="viridis",s=0.8,vmin=vmin,vmax=vmax,linewidths=0)
        ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{k}\n{t}" if i==0 else t,fontsize=7.5)
fig.suptitle(f"Local communication score for {pair.replace('^',' → ')} (LPC lesion, LPC5S1)",fontsize=8)
fig.tight_layout(); fig.savefig("figures/fig_maps.pdf"); fig.savefig("figures/fig_maps.png",dpi=250)

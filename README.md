# Does AI-based multi-omics fusion make brain cell–cell communication maps robust to missing data?

Code, settings and results for the paper:

> D. Bhatt and Y. Hasija, "Does AI-Based Multi-omics Fusion Make Brain Cell–Cell Communication Maps
> Robust to Missing Data? A Study in Healthy and Demyelinated Brain."
> Department of Biotechnology, Delhi Technological University, New Delhi, India.

## What this study does

Spatial ATAC–RNA-seq measures RNA and chromatin accessibility (ATAC) in the same tissue spots.
Cell–cell communication (CCC) maps are inferred from RNA, which loses many molecules (dropout).
We removed 20–60% of RNA reads in a controlled way (binomial thinning) and measured how **stable**
each pipeline's communication output stayed (compared with the same pipeline on full data) and how
**faithful** it stayed (compared with unsmoothed full data). Seven brain sections from two public studies
were analysed, including healthy mouse brain, human brain and lysolecithin (LPC)-induced demyelinating lesions.

Pipelines compared (each replaces a spot's expression by the average over 15 spots, except Raw):

| Name in paper | Code | Neighbourhood |
|---|---|---|
| Raw | `RAW` | no smoothing |
| RNA-kNN | `RNA_KNN` | nearest spots in RNA PCA space |
| Spatial-kNN | `SPA_KNN` | physically nearest spots |
| ATAC-kNN | `ATAC_KNN` | nearest spots in ATAC LSI space |
| Fusion (SpatialGlue) | `FUSED` | nearest spots in the SpatialGlue embedding |
| Fusion (MultiSP) | `MSP_FUSED` | nearest spots in the MultiSP embedding (2 sections) |
| ATAC-gated | `ATAC_SPA` | of the 30 physically nearest spots, the spot itself + 14 most ATAC-similar |

Communication was scored with LIANA+ bivariate statistics (local cosine similarity, global Moran's R).
Metrics: **S** = Spearman correlation of global scores, **J** = Jaccard overlap of the top-25 pairs,
**R** = mean per-pair Pearson correlation of local (spot-level) scores.
References: `SELF` = stability, `RAWFULL` = faithfulness.

## Repository structure

```
run_all.sh                     full pipeline in the order it was run
requirements.txt               software versions used
data/README.md                 which GEO files to download and where to put them
scripts/
  01_build_atac_matrix.py      ATAC fragments -> 5 kb tile matrix (SnapATAC2), QC metrics incl. TSSE
  02_load_rna.py               study 1 RNA matrix + positions -> AnnData
  02b_prep_ds2.py              study 2 RNA matrix + positions -> AnnData (and cleaned positions)
  03_qc_fusion.py              QC, RNA PCA, exact ATAC LSI, SpatialGlue fusion (one seed per run)
  04_check_fusion.py           tissue domains (k-means, k = 10), spatial coherence, ARI
  05_seed_stability.py         SpatialGlue seed stability, study 1
  05b_seed_stability_ds2.py    SpatialGlue seed stability, study 2
  06_test_lib.py               checks that the experiment code reproduces step 03 and thinning works
  07_run_ccc_experiment.py     dropout experiment: Raw, RNA-kNN, Spatial-kNN, ATAC-kNN, Fusion
  07b_add_atac_gated.py        same experiment for ATAC-gated (identical thinned data)
  07d_add_multisp.py           same experiment for MultiSP (MouseBrain_20um and its replicate)
  08_analyse_all.py            summary tables and unit-level paired tests
  09_fig_maps.py               Fig. 4 (example communication maps)
  10_section_and_multisp_tests.py  section-level tests and MultiSP comparisons
  ccc_lib.py                   shared functions (thinning, smoothers, SpatialGlue, LIANA+ scoring)
  msp_lib.py                   MultiSP wrapper
third_party/multisp/           MultiSP 1.1.1 (MIT licence) with two compatibility edits, see README_multisp_patch.txt
results/                       all results reported in the paper (see below)
```

## How to reproduce

1. Install Python 3.13 and the packages in `requirements.txt` (CPU only).
2. Download the input files as described in `data/README.md`.
3. Run `bash run_all.sh` from the repository root.

All thresholds, neighbourhood sizes and ligand–receptor lists were fixed before the dropout
experiments. Seeds: replicate *r* uses seed 2022, 7 or 42 for the RNA embedding and both fusion models,
and that seed plus 1,000 × the retained fraction for thinning. PCA and LSI use exact (deterministic) SVD.

## Results (where each number in the paper comes from)

| File | Content | Paper |
|---|---|---|
| `results/ccc/<section>_metrics*.jsonl` | one record per section × dropout level × replicate × pipeline × reference | all |
| `results/ccc/<section>_global*.tsv` | global communication scores per L–R pair and run | — |
| `results/ccc_summary_all.tsv` | mean ± s.d. per section, level, pipeline and reference | Tables II, IV; Fig. 3 |
| `results/ccc_paired_tests_all.tsv`, `ccc_paired_tests_by_study.tsv` | paired Wilcoxon tests over units | Table III |
| `results/section_and_multisp_tests.tsv` | section-level tests and MultiSP comparisons | Sections V-B, V-C, V-F |
| `results/multisp_pilot_summary.txt` | MultiSP summary (18 units) | Section V-F |
| `results/seed_stability.tsv`, `seed_stability_ds2.tsv` | SpatialGlue seed stability (ARI, neighbour overlap) | Section V-A |

Section codes: M1 = MouseBrain_20um, REP = MouseBrain_20um_repATAC, M2 = MouseBrain_20um_100barcodes,
HUM = HumanBrain_50um (study 1, GSE205055); P21S1, LPC5S1, LPC5S2 (study 2, GSE308623).

## Data sources

- Study 1: GEO [GSE205055](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE205055) — D. Zhang *et al.*, "Spatial epigenome–transcriptome co-profiling of mammalian tissues," *Nature* 616, 113–122 (2023).
- Study 2: GEO [GSE308623](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE308623) — D. Zhang *et al.*, "Spatial dynamics of brain development and neuroinflammation," *Nature* 647, 213–227 (2025).

## Contact

Deepanshi Bhatt — deepanshibhatt18@gmail.com
Yasha Hasija (corresponding author) — yashahasija@dtu.ac.in
Department of Biotechnology, Delhi Technological University, New Delhi 110042, India

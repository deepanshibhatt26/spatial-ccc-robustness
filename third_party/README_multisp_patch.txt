MultiSP 1.1.1 (github.com/jinworks/MultiSP; MIT licence, see multisp/LICENSE.txt), included here with two
compatibility edits so that it runs in the same environment as the rest of the pipeline
(Python 3.13, PyTorch 2.15, scanpy 1.12.5) instead of its own pinned versions:
 1. preprocess.py line 4: the top-level `import episcanpy` is commented out. episcanpy is only needed by the
    ZIP/Bernoulli ATAC decoders; this study uses the MSE ATAC decoder on the exact LSI computed in 03_qc_fusion.py.
 2. preprocess.py, RNA_preprocess: the boolean highly-variable-gene mask is passed as `.values`
    (a pandas Series cannot index a scipy sparse matrix in current scipy/pandas). Same genes are selected.
No other file was changed.

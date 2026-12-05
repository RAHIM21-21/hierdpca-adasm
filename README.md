# HierDPCA in Python — ADASM 2026-27

Python implementation of Cavicchia, Vichi & Zaccaria (2022), *Hierarchical disjoint principal component analysis*, AStA.

| File | What it is |
|---|---|
| `HierDPCA_analysis.ipynb` / `.html` | Full analysis with outputs (open the .html if you don't have Jupyter) |
| `hierdpca.py` | The library: `dpca`, `vichi_hdpca` (port of Prof. Vichi's `HDPCA.m`), `hierdpca` (full paper algorithm), CZZ test, comparisons, plots |
| `simulation.py` | Reduced replication of Sect. 4 (`python simulation.py 200`, ~5 min) |
| `simulation_results.csv` | Results used in the notebook |
| `qol_composite_indicators.csv` | Composite indicators per country (single / set / hierarchy) |
| `data/` | Course data: Wholesale (`PresentationDatasetCDPCA.m`), Quality of Life of Countries 2026 |
| `figures/` | PNGs for the slides |

Setup: `pip install numpy scipy pandas matplotlib scikit-learn factor_analyzer jupyter`

Quick use:
```python
from hierdpca import *
X = load_matlab_matrix("data/PresentationDatasetCDPCA.m")[:, 2:]
res = hierdpca(X, var_names=["Fresh","Milk","Grocery","Frozen","Detergents_Paper","Delicassen"])
print(summary(res)); print(res.M, res.beta_std)
v = vichi_hdpca(X, 2)          # same output tables as HDPCA(X,2) in MATLAB
```

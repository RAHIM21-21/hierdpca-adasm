# HierDPCA in Python

Code for our ADASM presentation (Sapienza, 2026-27) on the paper by Cavicchia, Vichi and Zaccaria (2022), *Hierarchical disjoint principal component analysis*, AStA Advances in Statistical Analysis.

We didn't have MATLAB, so we rewrote the method in Python. `hierdpca.py` has the DPCA step, a port of Prof. Vichi's `HDPCA.m` from the course, and the full hierarchical algorithm from the paper (including the Chen-Zhang-Zhong test). The notebook runs everything on two datasets from the course: Wholesale Customers and Quality of Life of Countries 2026.

## Files

- `HierDPCA_analysis.ipynb`: the full analysis. If you don't have Jupyter, download `HierDPCA_analysis.html` and open it in your browser to see the same results.
- `hierdpca.py`: all the functions used in the notebook.
- `simulation.py`: our smaller version of the simulation study in Section 4 of the paper. Takes about 5 minutes (`python simulation.py 200`). Results are saved in `simulation_results.csv`.
- `qol_composite_indicators.csv`: the composite indicators we get for each country.
- `data/`: the datasets, taken from the course Classroom.
- `figures/`: the plots made by the notebook.

## Running it

```
pip install numpy scipy pandas matplotlib scikit-learn factor_analyzer jupyter
jupyter notebook HierDPCA_analysis.ipynb
```

Then Kernel > Restart & Run All. If Jupyter crashes with a `jinja2` / `markupsafe` error, run `pip install --upgrade jinja2` and try again.

Small example:

```python
from hierdpca import *
X = load_matlab_matrix("data/PresentationDatasetCDPCA.m")[:, 2:]
res = hierdpca(X, var_names=["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"])
print(summary(res))
v = vichi_hdpca(X, 2)   # same tables as HDPCA(X, 2) in MATLAB
```

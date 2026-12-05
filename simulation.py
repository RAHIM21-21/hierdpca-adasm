"""Reduced replication of the paper's simulation study (Sect. 4): Scenarios 1 and 2, n=200, J=60, Q=6."""
import sys, time
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
from hierdpca import (ultrametric_RB, simulate, hierdpca, hclust_variables, standardize,
                      adjusted_rand, pca_oblique_sequence)

Q = 6
# Scenario 1 (reflective, Mth = 1): R_B off-diagonal values {0.9, 0.85, 0.78, 0.65, 0.37}
RB1 = ultrametric_RB(Q, [((0,), (1,)), ((2,), (3,)), ((2, 3), (4,)), ((0, 1), (5,)), ((0, 1, 5), (2, 3, 4))],
                     [0.9, 0.85, 0.78, 0.65, 0.37])
# Scenario 2 (reflective/formative, Mth = 3): {0.9, 0.85, 0.7, 0, 0}
RB2 = ultrametric_RB(Q, [((0,), (1,)), ((2,), (3,)), ((2, 3), (4,)), ((0, 1), (5,)), ((0, 1, 5), (2, 3, 4))],
                     [0.9, 0.85, 0.7, 0.0, 0.0])
# true nested partitions implied by the merge order
true = {6: np.arange(6), 5: np.array([0, 0, 1, 2, 3, 4]), 4: np.array([0, 0, 1, 1, 2, 3]),
        3: np.array([0, 0, 1, 1, 1, 2]), 2: np.array([0, 0, 1, 1, 1, 0])}

def run(scen, RB, Mth, sigma, reps, n=200, J=60, starts=10):
    rows = []
    for r in range(reps):
        X, lab, _ = simulate(n, J, Q, RB, sigma, seed=1000 * r + int(sigma * 100) + Mth)
        Xs = standardize(X)
        res = hierdpca(X, Q=Q, seed=r, n_starts=starts)
        orm = pca_oblique_sequence(Xs, Q, max(Mth, 2))
        for L in res.levels:
            if L.q < max(Mth, 2):
                continue
            tl = true[L.q][lab]
            rows.append({"scenario": scen, "sigma": sigma, "q": L.q, "rep": r,
                         "HierDPCA": adjusted_rand(tl, L.labels),
                         "PCA+oblimin": adjusted_rand(tl, orm[L.q]) if L.q in orm else np.nan,
                         "Average link.": adjusted_rand(tl, hclust_variables(Xs, L.q, "average")),
                         "Ward": adjusted_rand(tl, hclust_variables(Xs, L.q, "ward")),
                         "M_hat": res.M, "Mth": Mth})
    return rows

if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    t = time.time()
    rows = []
    for sigma in (0.66, 1.33):
        rows += run("S1 reflective (Mth=1)", RB1, 1, sigma, reps)
        rows += run("S2 refl./formative (Mth=3)", RB2, 3, sigma, reps)
    df = pd.DataFrame(rows)
    df.to_csv("simulation_results.csv", index=False)
    print(f"done in {time.time()-t:.0f}s")

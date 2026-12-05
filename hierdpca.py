"""
Hierarchical Disjoint Principal Component Analysis (HierDPCA) in Python.

Implements:
  * DPCA (Ferrara, Martella & Vichi 2016; Vichi & Saporta 2009) by coordinate descent,
  * a faithful port of Prof. Vichi's MATLAB function HDPCA.m (two-level version:
    K disjoint components + one general component),
  * the full HierDPCA of Cavicchia, Vichi & Zaccaria (2022, AStA):
      - choice of Q by unidimensionality,
      - Chen-Zhang-Zhong (2010) nonparametric test  H0: R_Yq = I  at each level,
      - pairwise merging of groups that minimises the loss of explained variance,
      - switch from reflective to formative (multiple regression on g_PC) at level M.

Notation follows the paper: X (n x J), V_q (J x q) membership, B_q diagonal loadings,
A_q = B_q V_q, Y_q = X A_q.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from scipy import stats


# ----------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------

def load_matlab_matrix(path: str) -> np.ndarray:
    """Read a matrix written as `X = [ ... ];` in a MATLAB .m file."""
    txt = open(path, encoding="utf-8", errors="ignore").read()
    body = txt[txt.index("[") + 1: txt.rindex("]")]
    rows = [r for r in re.split(r"[;\n]", body) if r.strip()]
    return np.array([[float(v) for v in re.split(r"[,\s]+", r.strip()) if v] for r in rows])


def standardize(X: np.ndarray) -> np.ndarray:
    """z-scores with population std (MATLAB zscore(X,1), as in HDPCA.m)."""
    return (X - X.mean(0)) / X.std(0, ddof=0)


def labels_to_V(labels: np.ndarray, q: int | None = None) -> np.ndarray:
    q = int(labels.max()) + 1 if q is None else q
    V = np.zeros((labels.size, q))
    V[np.arange(labels.size), labels] = 1
    return V


def first_pc(S: np.ndarray):
    """Largest eigenvalue / eigenvector of a covariance (sub)matrix, sign: sum >= 0."""
    if S.shape[0] == 1:
        return float(S[0, 0]), np.ones(1)
    w, U = np.linalg.eigh(S)
    a = U[:, -1]
    if a.sum() < 0:
        a = -a
    return float(w[-1]), a


def lambda1(S: np.ndarray) -> float:
    if S.shape[0] == 1:
        return float(S[0, 0])
    return float(np.linalg.eigvalsh(S)[-1])


def nonneg_pc(Xr: np.ndarray, maxit: int = 300, tol: float = 1e-9, rng=None):
    """Port of the ACP sub-function of HDPCA.m (alternating LS, optional non-negativity)."""
    rng = np.random.default_rng(rng)
    n, Q = Xr.shape
    a = rng.random(Q)
    err, last, it = np.inf, np.inf, 0
    while not (abs(last - err) < err * tol) and it <= maxit:
        it += 1
        y = Xr @ a / (a @ a)
        a = Xr.T @ y / (y @ y)
        a[a < 0] = 0
        if not a.any():
            a = np.ones(Q)
        last = err
        e = y - Xr @ a
        err = e @ e / n
    a = a / np.linalg.norm(a)
    return a


def cronbach_alpha(Xg: np.ndarray) -> float:
    """Standardized Cronbach's alpha (same formula as CronbachAlpha in HDPCA.m)."""
    k = Xg.shape[1]
    if k < 2:
        return 1.0
    R = np.corrcoef(Xg, rowvar=False)
    rbar = R[np.triu_indices(k, 1)].mean()
    return k * rbar / (1 + (k - 1) * rbar)


def second_eigenvalue(S: np.ndarray) -> float:
    if S.shape[0] < 2:
        return 0.0
    return float(np.sort(np.linalg.eigvalsh(S))[-2])


def is_unidimensional(S: np.ndarray) -> bool:
    """Paper, Sect. 3: second eigenvalue lower than the mean of the eigenvalues."""
    if S.shape[0] < 2:
        return True
    w = np.linalg.eigvalsh(S)
    return np.sort(w)[-2] < w.mean()


def r2pv(r: float, n: int) -> float:
    """Two-sided p-value of a correlation via Student's t (r2pv in HDPCA.m; Cramer p.400)."""
    if abs(r) >= 1:
        return 0.0
    t = abs(np.sqrt(n - 2) * r / np.sqrt(1 - r * r))
    return 2 * (1 - stats.t.cdf(t, n - 2))


def adjusted_rand(a, b) -> float:
    from sklearn.metrics import adjusted_rand_score
    return adjusted_rand_score(a, b)


# ----------------------------------------------------------------------------
# DPCA
# ----------------------------------------------------------------------------

@dataclass
class DPCAResult:
    labels: np.ndarray          # (J,) group of each variable, 0..Q-1
    A: np.ndarray               # (J x Q) loading matrix  A = B V
    Y: np.ndarray               # (n x Q) component scores
    f: float                    # explained variance  tr(Y'Y)/n
    explained: float            # f / total variance
    n_found: int = 1            # how many random starts reached the best f


def _loadings(S: np.ndarray, labels: np.ndarray, Q: int, Xs=None, nonneg=False):
    J = S.shape[0]
    A = np.zeros((J, Q))
    for g in range(Q):
        idx = np.flatnonzero(labels == g)
        if nonneg and idx.size > 1:
            A[idx, g] = nonneg_pc(Xs[:, idx])
        else:
            A[idx, g] = first_pc(S[np.ix_(idx, idx)])[1]
    return A


def dpca(Xs: np.ndarray, Q: int, n_starts: int = 30, max_iter: int = 100,
         tol: float = 1e-9, constr=None, nonneg: bool = False, seed=None) -> DPCAResult:
    """
    Disjoint PCA: maximise sum_g lambda_1(S_gg) over partitions of the J variables in Q groups.
    Same coordinate-descent scheme as HDPCA.m: each variable is moved to the group that
    gives the largest explained variance, until no improvement. Best of `n_starts` random starts.

    constr: optional (J,) array, constr[j] = g (1..Q) fixes variable j in group g; 0 = free.
    """
    rng = np.random.default_rng(seed)
    n, J = Xs.shape
    if not 1 <= Q <= J:
        raise ValueError("Q must be in 1..J")
    S = np.cov(Xs, rowvar=False, ddof=0)
    st = np.trace(S)
    constr = np.zeros(J, int) if constr is None else np.asarray(constr, int)

    best, n_found = None, 0
    for _ in range(n_starts):
        # random partition with no empty group (randPU in HDPCA.m)
        labels = np.concatenate([np.arange(Q), rng.integers(0, Q, J - Q)])
        rng.shuffle(labels)
        labels[constr > 0] = constr[constr > 0] - 1
        if len(np.unique(labels)) < Q:
            labels[:Q] = np.arange(Q)
            labels[constr > 0] = constr[constr > 0] - 1
        lam = np.array([lambda1(S[np.ix_(labels == g, labels == g)]) for g in range(Q)])
        f0 = lam.sum()
        for _it in range(max_iter):
            for j in rng.permutation(J):
                if constr[j] > 0:
                    continue
                old = labels[j]
                if (labels == old).sum() == 1:      # do not empty a group
                    continue
                idx_old = np.flatnonzero((labels == old) & (np.arange(J) != j))
                lam_old_new = lambda1(S[np.ix_(idx_old, idx_old)])
                gains = np.full(Q, -np.inf)
                cand = {}
                for g in range(Q):
                    if g == old:
                        gains[g] = 0.0
                        continue
                    idx_g = np.append(np.flatnonzero(labels == g), j)
                    lam_g = lambda1(S[np.ix_(idx_g, idx_g)])
                    cand[g] = lam_g
                    gains[g] = (lam_g + lam_old_new) - (lam[g] + lam[old])
                g = int(np.argmax(gains))
                if g != old and gains[g] > 1e-12:
                    labels[j] = g
                    lam[g], lam[old] = cand[g], lam_old_new
            f = lam.sum()
            if f - f0 <= tol:
                break
            f0 = f
        f = lam.sum()
        if best is None or f > best[0] + 1e-10:
            best, n_found = (f, labels.copy()), 1
        elif abs(f - best[0]) <= 1e-8:
            n_found += 1

    f, labels = best
    # relabel groups in decreasing order of variance (as HDPCA.m does)
    lam = np.array([lambda1(S[np.ix_(labels == g, labels == g)]) for g in range(Q)])
    order = np.argsort(-lam)
    remap = np.empty(Q, int)
    remap[order] = np.arange(Q)
    labels = remap[labels]
    A = _loadings(S, labels, Q, Xs, nonneg)
    Y = Xs @ A
    f = np.trace(Y.T @ Y) / n
    return DPCAResult(labels, A, Y, f, f / st, n_found)


# ----------------------------------------------------------------------------
# Port of Vichi's HDPCA.m (two-level: K specific + 1 general composite indicator)
# ----------------------------------------------------------------------------

@dataclass
class VichiHDPCAResult:
    V: np.ndarray
    A: np.ndarray
    c: np.ndarray            # loadings of the general CI on the specific CIs
    Y: np.ndarray            # specific composite indicators (n x K)
    g: np.ndarray            # general composite indicator  g = Y c
    f: float
    st: float
    tables: dict = field(default_factory=dict)


def vichi_hdpca(X: np.ndarray, K: int, stand: bool = True, n_starts: int = 30,
                constr=None, nonneg: bool = False, seed=None, var_names=None) -> VichiHDPCAResult:
    """
    Python equivalent of  [V,A,c,Y,g,f,in] = HDPCA(X,K, 'Stand','on', 'Rndst',30, ...).
    The general indicator is g = Y c with c the first eigenvector of corr(Y).
    Returns the same statistics HDPCA.m prints, as pandas DataFrames in `.tables`.
    """
    import pandas as pd

    n, J = X.shape
    Xs = standardize(X) if stand else X - X.mean(0)
    names = var_names or [f"X{j+1}" for j in range(J)]
    res = dpca(Xs, K, n_starts=n_starts, constr=constr, nonneg=nonneg, seed=seed)
    S = np.cov(Xs, rowvar=False, ddof=0)
    st = np.trace(S)

    Ry = np.corrcoef(res.Y, rowvar=False) if K > 1 else np.ones((1, 1))
    w, C = np.linalg.eigh(Ry)
    c = C[:, -1]
    if c.sum() < 0:
        c = -c
    g = res.Y @ c

    var_y = res.Y.var(0)
    t_var = pd.DataFrame({
        "Variance": var_y,
        "% Expl. Var.": var_y / st * 100,
        "Cumulated Var.": np.cumsum(var_y),
        "Cum. % Expl. Var.": np.cumsum(var_y) / st * 100,
    }, index=[f"factor({k+1})" for k in range(K)])

    groups = [np.flatnonzero(res.labels == k) for k in range(K)]
    e2k = [second_eigenvalue(S[np.ix_(ix, ix)]) for ix in groups]
    cro = [cronbach_alpha(Xs[:, ix]) for ix in groups]
    # alpha after aligning signs with the loadings (HDPCA.m does not align; with mixed-sign
    # loadings its alpha can be negative even for a reliable block)
    cro_al = [cronbach_alpha(Xs[:, ix] * np.sign(res.A[ix, k])) for k, ix in enumerate(groups)]
    t_groups = pd.DataFrame({
        "variables": [", ".join(names[i] for i in ix) for ix in groups],
        "2nd eigenvalue (unidim.)": e2k,
        "unidimensional": [is_unidimensional(S[np.ix_(ix, ix)]) for ix in groups],
        "Cronbach alpha": cro,
        "Cronbach alpha (sign-aligned)": cro_al,
    }, index=[f"class({k+1})" for k in range(K)])

    t_general = pd.DataFrame({
        "c (loading)": c,
        "corr(g, Y_k)": [np.corrcoef(g, res.Y[:, k])[0, 1] for k in range(K)],
        "p-value": [r2pv(np.corrcoef(g, res.Y[:, k])[0, 1], n) for k in range(K)],
    }, index=[f"SCI({k+1}) <- General CI" for k in range(K)])

    # residual variance as in HDPCA.m: s2 = sum of non-first eigenvalues / (J-K)
    s2 = sum(np.sort(np.linalg.eigvalsh(S[np.ix_(ix, ix)]))[:-1].sum() for ix in groups if ix.size > 1)
    s2 = s2 / (J - K) if J > K else np.nan
    rows = []
    for j in range(J):
        k = res.labels[j]
        r = np.corrcoef(Xs[:, j], res.Y[:, k])[0, 1]
        rows.append({"variable": names[j], "specific CI": k + 1, "loading": res.A[j, k],
                     "corr": r, "Std Error": np.sqrt(s2) / np.sqrt(n),
                     "p-value": r2pv(r, n), "Var Error": s2, "Communality": r ** 2})
    t_paths = pd.DataFrame(rows).set_index("variable")

    A_df = pd.DataFrame(res.A, index=names, columns=[f"SCI{k+1}" for k in range(K)])
    return VichiHDPCAResult(labels_to_V(res.labels, K), res.A, c, res.Y, g, res.f, st,
                            {"variance": t_var, "groups": t_groups, "general": t_general,
                             "paths": t_paths, "loadings": A_df,
                             "R2 (%)": res.f / st * 100})


# ----------------------------------------------------------------------------
# Chen, Zhang & Zhong (2010) test of  H0: Sigma = I
# ----------------------------------------------------------------------------

def czz_identity_test(Y: np.ndarray, standardize_cols: bool = True):
    """
    Nonparametric test of H0: Sigma = I_p (Chen, Zhang & Zhong 2010, JASA, Sect. 2).
    Applied, as in HierDPCA, to the (standardised) component scores, i.e. it tests R_Y = I.

    U_n = p^-1 * Y1n - 2 p^-1 * Y2n + 1  estimates  p^-1 tr{(Sigma - I)^2},
    and under H0  (n/2) U_n  ->  N(0,1).  Reject for large values.
    Y1n, Y2n are U-statistics over distinct indices (computed in O(n^2) via the Gram matrix).
    """
    Z = standardize(Y) if standardize_cols else np.asarray(Y, float)
    n, p = Z.shape
    G = Z @ Z.T
    d = np.diag(G).copy()
    G0 = G - np.diag(d)
    S2 = np.sum(G0 ** 2)                       # sum_{i!=j} (Xi'Xj)^2
    r = G0.sum(1)
    S3 = np.sum(r ** 2) - S2                   # sum_{i,j,k distinct} Xi'Xj Xj'Xk
    T = G0.sum()                               # sum_{i!=j} Xi'Xj
    S4 = T ** 2 - 4 * S3 - 2 * S2              # sum_{i,j,k,l distinct} Xi'Xj Xk'Xl
    P2 = n * (n - 1)
    P3 = P2 * (n - 2)
    P4 = P3 * (n - 3)
    Y1n = S2 / P2 - 2 * S3 / P3 + S4 / P4      # unbiased for tr(Sigma^2)
    Y2n = d.sum() / n - T / P2                 # unbiased for tr(Sigma)
    Un = Y1n / p - 2 * Y2n / p + 1
    stat = n * Un / 2
    pval = 1 - stats.norm.cdf(stat)
    return {"U_n": Un, "statistic": stat, "p_value": pval}


def czz_permutation_test(Y: np.ndarray, n_perm: int = 999, seed=None):
    """
    CZZ statistic with a permutation null: each column of Y is permuted independently,
    which keeps the (possibly heavy-tailed) marginals and destroys any correlation.
    Useful when p (= number of components) is small and the scores are far from normal,
    where the N(0,1) reference of CZZ (asymptotic in n AND p) is not reliable.
    """
    rng = np.random.default_rng(seed)
    obs = czz_identity_test(Y)
    null = np.empty(n_perm)
    for b in range(n_perm):
        Yp = np.column_stack([rng.permutation(Y[:, k]) for k in range(Y.shape[1])])
        null[b] = czz_identity_test(Yp)["statistic"]
    p = (1 + np.sum(null >= obs["statistic"])) / (n_perm + 1)
    return {**obs, "p_value_asymptotic": obs["p_value"], "p_value": p,
            "null_mean": null.mean(), "null_sd": null.std()}


def pairwise_t_tests(Y: np.ndarray):
    """The parametric alternative mentioned in the paper (PDPCA): t-test on each pair of components."""
    n, q = Y.shape
    R = np.corrcoef(Y, rowvar=False)
    out = []
    for i in range(q):
        for j in range(i + 1, q):
            out.append((i, j, R[i, j], r2pv(R[i, j], n)))
    return out


# ----------------------------------------------------------------------------
# Full HierDPCA (Cavicchia, Vichi & Zaccaria 2022)
# ----------------------------------------------------------------------------

def choose_Q(Xs: np.ndarray, n_starts: int = 30, seed=None, verbose=False):
    """
    Smallest Q such that every disjoint group is unidimensional
    (second eigenvalue of the group covariance < mean eigenvalue of that group).
    """
    S = np.cov(Xs, rowvar=False, ddof=0)
    J = Xs.shape[1]
    log = []
    for Q in range(1, J + 1):
        res = dpca(Xs, Q, n_starts=n_starts, seed=seed)
        ok = [is_unidimensional(S[np.ix_(res.labels == g, res.labels == g)]) for g in range(Q)]
        log.append({"Q": Q, "explained %": res.explained * 100, "all unidimensional": all(ok)})
        if verbose:
            print(f"Q={Q}: explained={res.explained*100:.2f}%  unidimensional={ok}")
        if all(ok):
            return Q, log
    return J, log


@dataclass
class Level:
    q: int
    labels: np.ndarray
    A: np.ndarray
    Y: np.ndarray
    explained: float                  # tr(Y'Y)/n over total variance
    test: dict | None = None          # CZZ test on R_Yq
    merged: tuple | None = None       # (s, p) groups of level q+1 merged to obtain this level
    loss: float = 0.0                 # Id(V_{q+1}, V_q) / total variance


@dataclass
class HierDPCAResult:
    levels: list                      # Level objects, from q=Q down to q=M (and q=1 if reflective)
    M: int
    alpha: float
    general: np.ndarray               # g
    beta: np.ndarray | None           # formative regression coefficients (M > 1)
    beta_std: np.ndarray | None
    r2_formative: float | None
    gamma: np.ndarray | None          # loadings of g on Y_2 when M = 1 (reflective)
    total_var: float
    var_names: list
    tree: list                        # merges: (child_a_id, child_b_id, new_id, height, q)
    node_members: dict                # node id -> variable indices

    @property
    def Q(self):
        return self.levels[0].q

    def level(self, q):
        return next(L for L in self.levels if L.q == q)


def hierdpca(X: np.ndarray, Q: int | None = None, alpha: float = 0.05, stand: bool = True,
             n_starts: int = 30, seed=None, constr=None, var_names=None,
             test: str = "czz") -> HierDPCAResult:
    """
    HierDPCA (Algorithm 1 of the paper).
      test: 'czz' (asymptotic N(0,1), as in the paper), 'czz_perm' (same statistic,
            permutation null), or 'ttest' (smallest pairwise t-test p-value, PDPCA style).
      Step 0  DPCA with Q groups (Q chosen by unidimensionality if None).
      (a)     test H0: R_Yq = I  (CZZ, or 'ttest' = all pairwise t-tests, Bonferroni-free as in PDPCA)
      (b)-(d) if rejected, merge the two groups whose union loses the least explained variance,
              Id = lambda1(s) + lambda1(p) - lambda1(s u p); recompute B and Y.
      (e)     if not rejected at level q, M = q: g = first PC of X (g_PC) regressed on Y_M.
      If rejected down to q = 2, M = 1 and g is the first PC of Y_2 (reflective all the way).
    """
    n, J = X.shape
    Xs = standardize(X) if stand else X - X.mean(0)
    names = list(var_names) if var_names is not None else [f"X{j+1}" for j in range(J)]
    S = np.cov(Xs, rowvar=False, ddof=0)
    st = np.trace(S)
    if Q is None:
        Q, _ = choose_Q(Xs, n_starts=n_starts, seed=seed)

    base = dpca(Xs, Q, n_starts=n_starts, constr=constr, seed=seed)
    labels = base.labels.copy()

    # tree bookkeeping: leaves 0..J-1, level-Q groups get ids J..J+Q-1
    node_members = {j: [j] for j in range(J)}
    group_node = {}
    for g in range(Q):
        nid = J + g
        node_members[nid] = list(np.flatnonzero(labels == g))
        group_node[g] = nid
    next_id = J + Q
    tree = []

    def make_level(lbl, q, merged=None, loss=0.0):
        A = _loadings(S, lbl, q)
        Y = Xs @ A
        return Level(q, lbl.copy(), A, Y, np.trace(Y.T @ Y) / n / st, None, merged, loss)

    def run_test(Y):
        if test == "czz":
            return czz_identity_test(Y)
        if test == "czz_perm":
            return czz_permutation_test(Y, seed=seed)
        tt = pairwise_t_tests(Y)
        pmin = min(t[3] for t in tt)
        return {"statistic": np.nan, "p_value": pmin, "pairs": tt}

    levels = [make_level(labels, Q)]
    cum_loss = 0.0
    q, M = Q, None
    while q >= 2:
        L = levels[-1]
        L.test = run_test(L.Y)
        if L.test["p_value"] > alpha:
            M = q
            break
        if q == 2:
            M = 1
            break
        # (b) best pair to merge
        lam = {g: lambda1(S[np.ix_(labels == g, labels == g)]) for g in range(q)}
        best = None
        for s in range(q):
            for p in range(s + 1, q):
                idx = np.flatnonzero((labels == s) | (labels == p))
                Id = lam[s] + lam[p] - lambda1(S[np.ix_(idx, idx)])
                if best is None or Id < best[0]:
                    best = (Id, s, p)
        Id, s, p = best
        cum_loss += Id / st
        nid = next_id
        next_id += 1
        node_members[nid] = node_members[group_node[s]] + node_members[group_node[p]]
        tree.append((group_node[s], group_node[p], nid, cum_loss, q - 1))
        # relabel: merged group becomes the last one, keep the order of the others
        keep = [g for g in range(q) if g not in (s, p)]
        new_labels = np.empty_like(labels)
        new_gn = {}
        for new, old in enumerate(keep):
            new_labels[labels == old] = new
            new_gn[new] = group_node[old]
        new_labels[(labels == s) | (labels == p)] = q - 2
        new_gn[q - 2] = nid
        labels, group_node = new_labels, new_gn
        q -= 1
        levels.append(make_level(labels, q, merged=(s, p), loss=Id / st))

    beta = beta_std = r2 = gamma = None
    if M >= 2:
        # formative: g = first standard PC of X, regressed on Y_M
        YM = levels[-1].Y
        lam1, u = first_pc(S)
        g = Xs @ u
        beta, *_ = np.linalg.lstsq(YM, g, rcond=None)
        fitted = YM @ beta
        r2 = 1 - np.sum((g - fitted) ** 2) / np.sum((g - g.mean()) ** 2)
        beta_std = beta * YM.std(0) / g.std()
        general = g
    else:
        # reflective up to the top: g = first PC of Y_2  (X replaced by Y_2)
        M = 1
        Y2 = levels[-1].Y
        Sy = np.cov(Y2, rowvar=False, ddof=0)
        _, gamma = first_pc(Sy)
        general = Y2 @ gamma
        # close the tree: merge the last two nodes
        lam_all = lambda1(S)
        Id = sum(lambda1(S[np.ix_(labels == g, labels == g)]) for g in range(2)) - lam_all
        cum_loss += Id / st
        node_members[next_id] = list(range(J))
        tree.append((group_node[0], group_node[1], next_id, cum_loss, 1))

    return HierDPCAResult(levels, M, alpha, general, beta, beta_std, r2, gamma, st, names,
                          tree, node_members)


def summary(res: HierDPCAResult):
    """Tables for a HierDPCA solution."""
    import pandas as pd
    rows = []
    for L in res.levels:
        groups = [[res.var_names[j] for j in np.flatnonzero(L.labels == g)] for g in range(L.q)]
        rows.append({
            "q": L.q,
            "explained var %": L.explained * 100,
            "loss from merge %": L.loss * 100,
            "CZZ stat": None if L.test is None else L.test["statistic"],
            "CZZ p-value": None if L.test is None else L.test["p_value"],
            "groups": " | ".join("{" + ", ".join(g) + "}" for g in groups),
        })
    return pd.DataFrame(rows).set_index("q")


# ----------------------------------------------------------------------------
# Simulation design of the paper (Sect. 4, eq. 14)
# ----------------------------------------------------------------------------

def ultrametric_RB(Q: int, merges: list, values: list) -> np.ndarray:
    """
    Build a Q x Q ultrametric correlation matrix R_B.
    merges: list of (cluster_a, cluster_b) as tuples of group indices, applied in order,
    values: correlation assigned between the two clusters at each merge.
    """
    RB = np.eye(Q)
    for (a, b), v in zip(merges, values):
        for i in a:
            for j in b:
                RB[i, j] = RB[j, i] = v
    return RB


def simulate(n: int, J: int, Q: int, RB: np.ndarray, sigma: float, seed=None):
    """X = X_t + E, X_t ~ MVN(0, R_u) with R_u from eq. (14) (R_W = I), E ~ sigma * MVN(0, I)."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(Q), J // Q)
    rng.shuffle(labels)
    VQ = labels_to_V(labels, Q)
    RW = np.eye(Q)
    Ru = VQ @ (RB - np.eye(Q)) @ VQ.T + VQ @ RW @ VQ.T - np.diag(np.diag(VQ @ RW @ VQ.T)) + np.eye(J)
    w, U = np.linalg.eigh(Ru)
    w = np.clip(w, 0, None)
    Xt = rng.standard_normal((n, J)) @ (U * np.sqrt(w)).T
    E = sigma * rng.standard_normal((n, J))
    return Xt + E, labels, Ru


# ----------------------------------------------------------------------------
# Competing methods (Sect. 4 of the paper)
# ----------------------------------------------------------------------------

def disjoint_explained(Xs: np.ndarray, labels: np.ndarray) -> float:
    """Share of total variance explained by the first PC of each group of a given partition."""
    S = np.cov(Xs, rowvar=False, ddof=0)
    return sum(lambda1(S[np.ix_(labels == g, labels == g)]) for g in np.unique(labels)) / np.trace(S)


def pca_explained(Xs: np.ndarray, q: int) -> float:
    S = np.cov(Xs, rowvar=False, ddof=0)
    w = np.sort(np.linalg.eigvalsh(S))[::-1]
    return w[:q].sum() / w.sum()


def hclust_variables(Xs: np.ndarray, q: int, method: str = "average", absolute: bool = True) -> np.ndarray:
    """Hierarchical clustering of variables on d = 1 - |r| (or 1 - r); Ward on sqrt(2 d)."""
    from scipy.cluster.hierarchy import linkage, fcluster
    from scipy.spatial.distance import squareform
    R = np.corrcoef(Xs, rowvar=False)
    if absolute:
        R = np.abs(R)
    if method == "ward":
        D = np.sqrt(np.clip(2 * (1 - R), 0, None))
    else:
        D = 1 - R
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), method=method)
    return fcluster(Z, q, criterion="maxclust") - 1


def pca_oblique_sequence(Xs: np.ndarray, Q: int, M: int, rotation: str = "oblimin"):
    """
    PCA + Oblique Rotation Method, applied sequentially as in the paper's comparison:
    Q rotated components on R_X, then q-1 components on the correlation of the previous
    component scores, ... Each variable / component goes to the one it loads most on (|loading|).
    Returns {q: labels of the J variables}.
    """
    from factor_analyzer.rotator import Rotator

    def rotated_pca(R, k):
        w, U = np.linalg.eigh(R)
        idx = np.argsort(w)[::-1][:k]
        L = U[:, idx] * np.sqrt(w[idx])
        if k > 1:
            L = Rotator(method=rotation).fit_transform(L)
        return L

    R = np.corrcoef(Xs, rowvar=False)
    L = rotated_pca(R, Q)
    labels = np.argmax(np.abs(L), axis=1)
    out = {Q: labels.copy()}
    # component scores (regression-free: weighted sums of the standardised variables)
    scores = Xs @ np.linalg.pinv(L).T
    cur = labels
    for q in range(Q - 1, M - 1, -1):
        if q < 1:
            break
        Rc = np.corrcoef(scores, rowvar=False)
        Lc = rotated_pca(Rc, q)
        comp_to_new = np.argmax(np.abs(Lc), axis=1)
        cur = comp_to_new[cur]
        out[q] = cur.copy()
        scores = scores @ np.linalg.pinv(Lc).T
    return out


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------

def plot_corr(Xs, names, order=None, ax=None, title=None):
    import matplotlib.pyplot as plt
    R = np.corrcoef(Xs, rowvar=False)
    order = np.arange(len(names)) if order is None else np.asarray(order)
    R = R[np.ix_(order, order)]
    ax = ax or plt.gca()
    im = ax.imshow(R, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(order)))
    ax.set_yticks(range(len(order)))
    ax.set_xticklabels([names[i] for i in order], rotation=45, ha="right")
    ax.set_yticklabels([names[i] for i in order])
    for i in range(len(order)):
        for j in range(len(order)):
            ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(R[i, j]) > 0.6 else "black")
    if title:
        ax.set_title(title)
    return im


def plot_hierarchy(res: HierDPCAResult, Xs: np.ndarray | None = None, ax=None, title=None):
    """
    Path diagram of the HierDPCA tree. Leaves = observed variables, level-Q nodes = disjoint PCs,
    internal nodes = merged ("higher-order") components, heights = cumulated loss of explained
    variance (% of total). Solid edges = reflective, dashed edges with arrows into g = formative.
    Edges variable->component are dashed grey when |corr| < 0.7 (as in the paper's Fig. 3/4).
    """
    import matplotlib.pyplot as plt
    ax = ax or plt.gca()
    J = len(res.var_names)
    top = res.levels[0]

    # leaf order from the tree
    def leaves(nid):
        for a, b, c, h, q in res.tree:
            if c == nid:
                return leaves(a) + leaves(b)
        return list(res.node_members[nid])

    root_nodes = [n for n in res.node_members if n >= J and not any(n in (a, b) for a, b, *_ in res.tree)]
    order = []
    for rn in sorted(root_nodes):
        order += leaves(rn)
    xpos = {j: i for i, j in enumerate(order)}
    ypos = {j: -1.0 for j in range(J)}
    for nid, mem in res.node_members.items():
        if nid >= J:
            xpos[nid] = np.mean([xpos[m] for m in mem])
    for g in range(top.q):
        ypos[J + g] = 0.0
    heights = {c: h * 100 for a, b, c, h, q in res.tree}
    ypos.update(heights)
    hmax = max(heights.values()) if heights else 5.0

    corr = {}
    if Xs is not None:
        for j in range(J):
            g = top.labels[j]
            corr[j] = np.corrcoef(Xs[:, j], top.Y[:, g])[0, 1]

    # variables -> level-Q components
    for j in range(J):
        nid = J + top.labels[j]
        weak = j in corr and abs(corr[j]) < 0.7
        ax.plot([xpos[j], xpos[nid]], [ypos[j], ypos[nid]], ls="--" if weak else "-",
                color="grey" if weak else "black", lw=1)
        ax.text(xpos[j], ypos[j] - 0.08 * max(hmax, 5), res.var_names[j], rotation=45,
                ha="right", va="top", fontsize=9)
    # merges (reflective)
    for a, b, c, h, q in res.tree:
        for child in (a, b):
            ax.plot([xpos[child], xpos[child], xpos[c]], [ypos[child], ypos[c], ypos[c]],
                    color="tab:blue", lw=2)
    # nodes
    for nid in xpos:
        if nid >= J:
            ax.plot(xpos[nid], ypos[nid], "o", ms=10, color="tab:blue", zorder=3)
    # formative top
    if res.M >= 2:
        gy = hmax + max(hmax, 5) * 0.6 if heights else 6.0
        gx = np.mean(list(xpos[j] for j in range(J)))
        top_nodes = [n for n in root_nodes]
        for k, n in enumerate(sorted(top_nodes, key=lambda n: xpos[n])):
            ax.annotate("", xy=(gx, gy), xytext=(xpos[n], ypos[n]),
                        arrowprops=dict(arrowstyle="->", ls="--", color="tab:red", lw=1.5))
        ax.plot(gx, gy, "s", ms=14, color="tab:red", zorder=3)
        ax.text(gx + 0.25, gy, "g (formative general index)", ha="left", va="center", color="tab:red")
    ax.set_xlim(-1, J)
    ax.set_xticks([])
    ax.set_ylabel("cumulated loss of explained variance (%)")
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    if not heights:                      # no reflective merges: the y axis carries no information
        ax.set_yticks([])
        ax.set_ylabel("")
        ax.spines["left"].set_visible(False)
    ax.plot([], [], ls="--", color="grey", label="|corr(variable, component)| < 0.7")
    ax.legend(loc="lower right", fontsize=8, frameon=False, bbox_to_anchor=(1, -0.32))
    if title:
        ax.set_title(title, pad=14)
    return order

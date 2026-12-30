import math
import os
import numpy as np
import pandas as pd
from scipy.stats import norm, chi2
Z95 = 1.959963984540054

def ivw_fit(be, bo, se_bo, re=True):
    be = np.asarray(be, dtype=float)
    bo = np.asarray(bo, dtype=float)
    se_bo = np.asarray(se_bo, dtype=float)
    w = 1.0 / se_bo ** 2
    b_fe = float(np.sum(w * be * bo) / np.sum(w * be * be))
    q = float(np.sum(w * (bo - b_fe * be) ** 2))
    df = len(be) - 1
    qp = float(chi2.sf(q, df)) if df > 0 else 1.0
    se_fe = math.sqrt(1.0 / np.sum(w * be * be))
    phi = max(1.0, q / df) if df > 0 else 1.0
    se = se_fe * math.sqrt(phi) if re else se_fe
    return {'b': b_fe, 'se': se, 'lo': b_fe - Z95 * se, 'hi': b_fe + Z95 * se, 'p': float(2 * norm.sf(abs(b_fe / se))), 'Q': q, 'Qp': qp, 'k': int(len(be))}

def gls_ivw_fit(be, bo, se_bo, R):
    be = np.asarray(be, dtype=float)
    bo = np.asarray(bo, dtype=float)
    se_bo = np.asarray(se_bo, dtype=float)
    S = np.diag(se_bo) @ R @ np.diag(se_bo)
    Si = np.linalg.inv(S)
    A = float(be @ Si @ be)
    b = float(be @ Si @ bo / A)
    se = math.sqrt(1.0 / A)
    q = float((bo - b * be) @ Si @ (bo - b * be))
    df = len(be) - 1
    qp = float(chi2.sf(q, df)) if df > 0 else 1.0
    phi = max(1.0, q / df) if df > 0 else 1.0
    se_h = se * math.sqrt(phi)
    return {'b_gls': b, 'se_gls': se, 'lo_gls': b - Z95 * se, 'hi_gls': b + Z95 * se, 'p_gls': float(2 * norm.sf(abs(b / se))), 'b_gls_phi': b, 'se_gls_phi': se_h, 'lo_gls_phi': b - Z95 * se_h, 'hi_gls_phi': b + Z95 * se_h, 'p_gls_phi': float(2 * norm.sf(abs(b / se_h))), 'Q_gls': q, 'Qp_gls': qp, 'k': int(len(be))}

def ld_clump_py(pvals, pos, R, r2_thresh=0.01, window_bp=1000000):
    idx = np.argsort(np.asarray(pvals, dtype=float), kind='stable')
    kept = []
    for i in idx:
        p_i = int(pos[i])
        conflict = False
        for k in kept:
            if abs(p_i - int(pos[k])) <= window_bp:
                if abs(float(R[i, k])) ** 2 > r2_thresh:
                    conflict = True
                    break
        if not conflict:
            kept.append(int(i))
    return sorted(kept, key=lambda j: int(pos[j]))

def ld_clump_from_genotypes(D_mat, pos, pvals, r2_thresh=0.01, window_bp=1000000):
    Gz = D_mat - D_mat.mean(axis=0)
    sd = np.sqrt(np.sum(Gz * Gz, axis=0))
    R = np.zeros((D_mat.shape[1], D_mat.shape[1]))
    ok = sd > 0
    Gn = Gz[:, ok] / sd[ok]
    R[np.ix_(ok, ok)] = Gn.T @ Gn
    order = np.argsort(np.asarray(pvals, dtype=float), kind='stable')
    alive = np.ones(len(pos), dtype=bool)
    pos_arr = np.asarray(pos)
    kept = []
    for i in order:
        if not alive[i]:
            continue
        kept.append(int(i))
        mask = (np.abs(pos_arr - pos_arr[i]) <= window_bp) & (np.abs(R[i]) ** 2 > r2_thresh)
        mask[i] = False
        alive[mask] = False
        alive[i] = False
    return sorted(kept, key=lambda j: int(pos_arr[j]))

def conditional_gls_native(b_obs, se_obs, eaf_aligned, n_eff, R, target_idx, cond_idx):
    b_obs = np.asarray(b_obs, dtype=float)
    se_obs = np.asarray(se_obs, dtype=float)
    eaf_aligned = np.asarray(eaf_aligned, dtype=float)
    n_eff = np.asarray(n_eff, dtype=float)
    sd_g = np.sqrt(2.0 * eaf_aligned * (1.0 - eaf_aligned))
    u = b_obs * sd_g
    se_u = se_obs * sd_g
    S = list(dict.fromkeys(list(cond_idx) + list(target_idx)))
    pos_map = {g: i for i, g in enumerate(S)}
    t_local = [pos_map[g] for g in target_idx]
    Rs = np.asarray(R)[np.ix_(S, S)]
    n_sub = n_eff[S]
    Cov_u = np.outer(se_u[S], se_u[S]) * Rs * (np.minimum.outer(n_sub, n_sub) / np.sqrt(np.outer(n_sub, n_sub)))
    for i in range(len(S)):
        Cov_u[i, i] = se_u[S[i]] ** 2
    Ci = np.linalg.inv(Cov_u)
    Vth = np.linalg.inv(Rs.T @ Ci @ Rs)
    th = Vth @ (Rs.T @ Ci @ u[S])
    se_th = np.sqrt(np.diag(Vth))
    out = []
    for j in t_local:
        b_c = float(th[j] / sd_g[S[j]])
        se_c = float(se_th[j] / sd_g[S[j]])
        out.append({'b_cond': b_c, 'se_cond': se_c, 'lo_cond': b_c - Z95 * se_c, 'hi_cond': b_c + Z95 * se_c, 'z_cond': b_c / se_c, 'p_cond': float(2 * norm.sf(abs(b_c / se_c)))})
    return out


def q_between(b1, se1, b2, se2):
    d = b1 - b2
    se_d = math.sqrt(se1 * se1 + se2 * se2)
    q_b = (d / se_d) ** 2
    return {'diff': d, 'se_diff': se_d, 'z': d / se_d, 'Q_between': q_b, 'p': float(chi2.sf(q_b, 1))}

def wald_per_protup(be_ea, bo_ea, se_o):
    assert be_ea != 0
    return bo_ea / be_ea, se_o / abs(be_ea)

def run_mc_gate(m=10000, seed=20261230, batch=200):
    rng = np.random.default_rng(seed)
    R_true = np.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.45], [0.3, 0.45, 1.0]])
    L = np.linalg.cholesky(R_true)
    maf_base = np.array([0.45, 0.38, 0.31])
    sd_g_true = np.sqrt(2.0 * maf_base * (1.0 - maf_base))
    theta_std = np.array([0.0, 0.25, 0.0])
    theta_native = theta_std / sd_g_true
    resid_var = 1.0 - theta_std @ R_true @ theta_std
    idx_sets = [np.arange(0, 10000), np.arange(2000, 6000), np.arange(1000, 4000)]
    n_obs = np.array([len(s) for s in idx_sets], dtype=float)
    pvals = np.empty(m)
    cov_ok = np.empty(m, dtype=bool)
    done = 0
    while done < m:
        b_sz = min(batch, m - done)
        done += b_sz
        Z = rng.standard_normal((b_sz, 10000, 3)) @ L.T
        X = Z * sd_g_true
        Y = X @ theta_native + rng.normal(0, math.sqrt(resid_var), size=(b_sz, 10000))
        b_obs = np.empty((b_sz, 3))
        se_obs = np.empty((b_sz, 3))
        for j in range(3):
            Xj = X[:, idx_sets[j], j]
            Yj = Y[:, idx_sets[j]]
            xm = Xj - Xj.mean(axis=1, keepdims=True)
            ym = Yj - Yj.mean(axis=1, keepdims=True)
            bj = np.sum(xm * ym, axis=1) / np.sum(xm * xm, axis=1)
            rj = ym - bj[:, None] * xm
            b_obs[:, j] = bj
            se_obs[:, j] = np.sqrt(np.sum(rj * rj, axis=1) / (len(idx_sets[j]) - 2) / np.sum(xm * xm, axis=1))
        R_est = np.empty((b_sz, 3, 3))
        for a in range(3):
            for bb in range(3):
                if a == bb:
                    R_est[:, a, bb] = 1.0
                else:
                    common = np.intersect1d(idx_sets[a], idx_sets[bb])
                    xa = X[:, common, a]
                    xb = X[:, common, bb]
                    xa = xa - xa.mean(axis=1, keepdims=True)
                    xb = xb - xb.mean(axis=1, keepdims=True)
                    r = np.sum(xa * xb, axis=1) / np.sqrt(np.sum(xa * xa, axis=1) * np.sum(xb * xb, axis=1))
                    R_est[:, a, bb] = r
        S = [0, 1]
        u = b_obs[:, S] * sd_g_true[S]
        se_u = se_obs[:, S] * sd_g_true[S]
        Rs = R_est[:, :2, :2]
        ns = n_obs[S]
        Cov_u = se_u[:, :, None] * se_u[:, None, :] * Rs * (np.minimum.outer(ns, ns) / np.sqrt(np.outer(ns, ns)))[None, :, :]
        Cov_u[:, 0, 0] = se_u[:, 0] ** 2
        Cov_u[:, 1, 1] = se_u[:, 1] ** 2
        Ci = np.linalg.inv(Cov_u)
        Vth = np.linalg.inv(np.einsum('bij,bjk,bkl->bil', Rs.transpose(0, 2, 1), Ci, Rs))
        th = np.einsum('bij,bjk,bk->bi', Vth, np.einsum('bij,bjk->bik', Rs.transpose(0, 2, 1), Ci), u)
        b0 = th[:, 0] / sd_g_true[0]
        se0 = np.sqrt(Vth[:, 0, 0]) / sd_g_true[0]
        pv = 2 * norm.sf(np.abs(b0 / se0))
        pvals[done - b_sz:done] = pv
        cov_ok[done - b_sz:done] = np.abs(b0) <= Z95 * se0
    rate = float(np.mean(pvals < 0.05))
    cov = float(np.mean(cov_ok))
    lo = 0.05 - 1.96 * math.sqrt(0.05 * 0.95 / m)
    hi = 0.05 + 1.96 * math.sqrt(0.05 * 0.95 / m)
    return {'M': m, 'seed': seed, 'type1_error_rate': rate, 'nominal_95_bounds': [lo, hi], 'ci95_coverage': cov, 'pass': bool(0.045 <= rate <= 0.056 and 0.935 <= cov <= 0.96)}

def run_all_math_checks(inputs_dir):
    report = {}
    be = np.array([0.1, -0.2, 0.15, -0.08])
    bo = np.array([0.02, -0.04, 0.03, -0.01])
    se = np.array([0.01, 0.02, 0.015, 0.012])
    r1 = ivw_fit(be, bo, se)
    r2 = ivw_fit(-be, -bo, se)
    assert abs(r1['b'] - r2['b']) < 1e-14 and abs(r1['se'] - r2['se']) < 1e-14
    report['ivw_allele_flip_invariance'] = True
    g1 = gls_ivw_fit(be, bo, se, np.eye(4))
    assert abs(g1['b_gls'] - r1['b']) < 1e-12
    report['gls_equals_ivw_under_identity_ld_maxdiff'] = abs(g1['b_gls'] - r1['b'])
    raw = pd.read_csv(os.path.join(inputs_dir, 'ld_ref', 'eur_sub.raw.gz'), sep='\\s+')
    bim = pd.read_csv(os.path.join(inputs_dir, 'ld_ref', 'eur_sub.bim'), sep='\t', header=None)
    assert raw.shape[1] - 6 == len(bim)
    geno = raw.iloc[:, 6:].values.astype(float)
    pos37_list = bim[3].astype(int).tolist()
    pos_to_indices = {}
    for i, p in enumerate(pos37_list):
        pos_to_indices.setdefault(p, []).append(i)
    chosen_pos, chosen_cols = ([], [])
    for p, inds in sorted(pos_to_indices.items()):
        i = inds[0]
        if np.std(geno[:, i]) > 0 and len(chosen_pos) < 1200:
            chosen_pos.append(p)
            chosen_cols.append(i)
    D_ref = geno[:, chosen_cols]
    R_emp = np.corrcoef(D_ref, rowvar=False)
    rng = np.random.default_rng(123)
    signs = rng.choice(np.array([1.0, -1.0]), size=R_emp.shape[0])
    Sg = np.diag(signs)
    max_diff = float(np.max(np.abs(Sg @ R_emp @ Sg - np.corrcoef(D_ref * signs, rowvar=False))))
    assert max_diff < 1e-12
    report['ld_congruence_max_abs_diff'] = max_diff
    pvals_test = np.array([1.0 / (1.0 + math.exp(-5.0 * math.sin(i * 0.271))) for i in range(len(chosen_pos))])
    pvals_test[:50] = 1e-25 / np.arange(1, 51)
    report['cross_implementation_ld_clumping'] = {}
    for r2t in [0.001, 0.01, 0.05]:
        set_a = set(ld_clump_py(pvals_test, np.array(chosen_pos), R_emp, r2_thresh=r2t, window_bp=1000000))
        set_b = set(ld_clump_from_genotypes(D_ref, np.array(chosen_pos), pvals_test, r2_thresh=r2t, window_bp=1000000))
        assert set_a == set_b, f'clumping implementations disagree at r2={r2t}'
        report['cross_implementation_ld_clumping'][f'r2_{r2t}'] = {'n_kept': len(set_a), 'identical_sets': True}
    report['external_plink_note'] = 'PATH plink resolves to an unrelated Python GUI package, not PLINK genetics; two independent clumping implementations were cross-validated instead.'

    qb = q_between(0.2, 0.05, -0.1, 0.05)
    assert abs(qb['Q_between'] - ((0.3 / math.sqrt(0.005)) ** 2)) < 1e-12
    assert abs(qb['p'] - float(chi2.sf((0.3 / math.sqrt(0.005)) ** 2, 1))) < 1e-15
    report['q_between_closed_form_verified'] = True
    b_a, se_a = wald_per_protup(-0.1, 0.02, 0.004)
    b_b, se_b = wald_per_protup(0.1, -0.02, 0.004)
    assert abs(b_a - b_b) < 1e-14 and abs(se_a - se_b) < 1e-14 and b_a < 0
    report['wald_allele_symmetry_verified'] = True
    mc = run_mc_gate(m=10000, seed=20261230)
    report['monte_carlo_conditional_gls'] = mc
    assert mc['pass'], f'MC gate failed: {mc}'
    report['overall_math_gate_pass'] = True
    return report
if __name__ == '__main__':
    import sys
    import json
    res = run_all_math_checks(sys.argv[1])
    json.dump(res, open(sys.argv[2], 'w'), indent=2, sort_keys=True)
    print(json.dumps(res, indent=2, sort_keys=True))

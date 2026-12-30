import os
for _v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_v] = '1'
import gzip
import json
import math
import numpy as np
import pandas as pd
from scipy.stats import norm, chi2
from validate_math import ivw_fit, gls_ivw_fit

Z_CRIT = 1.959963984540054
AC = set('ACGT')
PAL = {'AT', 'TA', 'CG', 'GC'}
FOCAL_POS38 = {'rs838131': 48757420, 'rs739320': 48758111, 'rs838133': 48756272, 'rs4801773': 48759809, 'rs838145': 48745473}

def canon(obj):
    if isinstance(obj, dict):
        return {str(k): canon(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [canon(x) for x in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)) and (not isinstance(obj, bool)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        if not math.isfinite(f):
            return None
        return float(f'{f:.12g}')
    return obj


def save_json(obj, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(canon(obj), f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write('\n')


def save_tsv(df, path, sort_cols=None, cols=None):
    d = df.copy()
    if cols is not None:
        d = d[cols]
    if sort_cols:
        d = d.sort_values(sort_cols, kind='mergesort')
    d.to_csv(path, sep='\t', index=False, float_format='%.12g', lineterminator='\n', na_rep='NA')


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    ok = np.isfinite(p)
    out = np.full(len(p), np.nan)
    pv = p[ok]
    n = len(pv)
    if n == 0:
        return out
    order = np.argsort(pv, kind='mergesort')
    ranked = pv[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    tmp = np.empty(n)
    tmp[order] = q
    out[ok] = tmp
    return out


def weighted_median(be, bo, se_bo, seed=20261230, nboot=1000):
    be = np.asarray(be, float)
    bo = np.asarray(bo, float)
    se_bo = np.asarray(se_bo, float)
    if len(be) == 1:
        bw = float(bo[0] / be[0])
        sw = float(se_bo[0] / abs(be[0]))
        return (bw, sw, float(2 * norm.sf(abs(bw / sw))) if sw > 0 else 1.0)
    theta = bo / be
    w = be ** 2 / se_bo ** 2
    order = np.argsort(theta, kind='mergesort')
    theta = theta[order]
    w = w[order]
    cw = np.cumsum(w) / np.sum(w)
    k = int(np.searchsorted(cw, 0.5))
    med = float(theta[min(k, len(theta) - 1)])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(theta), size=(nboot, len(theta)))
    th_b = theta[idx]
    w_b = w[idx]
    o2 = np.argsort(th_b, axis=1, kind='mergesort')
    th_s = np.take_along_axis(th_b, o2, axis=1)
    w_s = np.take_along_axis(w_b, o2, axis=1)
    cb = np.cumsum(w_s, axis=1) / np.sum(w_s, axis=1, keepdims=True)
    kb = np.argmax(cb >= 0.5, axis=1)
    boots = th_s[np.arange(nboot), np.minimum(kb, len(theta) - 1)].tolist()
    se = float(np.std(boots, ddof=1))
    if not np.isfinite(se) or se <= 0:
        se = float(se_bo[0] / max(abs(be[0]), 1e-12))
    return (med, se, float(2 * norm.sf(abs(med / se))) if se > 0 else 1.0)


def mr_egger_fit(be, bo, se_bo):
    k = len(be)
    if k < 3:
        return None
    slope_sign = np.where(be >= 0, 1.0, -1.0)
    bx = be * slope_sign
    by = bo * slope_sign
    w = 1.0 / se_bo ** 2
    X = np.column_stack([np.ones(k), bx])
    XtW = X.T * w
    beta_cov = np.linalg.inv(XtW @ X)
    coef = beta_cov @ (XtW @ by)
    resid = by - X @ coef
    Q = float(np.sum(w * resid ** 2))
    df = k - 2
    phi = max(1.0, Q / df)
    se = np.sqrt(np.diag(beta_cov) * phi)
    b_int, b_slp = (float(coef[0]), float(coef[1]))
    se_int, se_slp = (float(se[0]), float(se[1]))
    return {'b_egger': b_slp, 'se_egger': se_slp, 'p_egger': float(2 * norm.sf(abs(b_slp / se_slp))), 'egger_intercept': b_int, 'egger_int_se': se_int, 'egger_int_p': float(2 * norm.sf(abs(b_int / se_int))), 'Q_egger': Q, 'Qp_egger': float(chi2.sf(Q, df)) if df > 0 else 1.0}


def parse_chain_forward_exact(chain_path, chrom_num=19):
    op = gzip.open if str(chain_path).endswith('.gz') else open
    t0 = 48700000
    t1 = 50000000
    arr = np.full(t1 - t0, -1, dtype=np.int64)
    cur = None
    tsize_expected = {19: 58617616}
    with op(chain_path, 'rt') as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith('chain'):
                p = s.split()
                t_name = p[2]
                t_size = int(p[3])
                t_start = int(p[5])
                q_name = p[7]
                q_strand = p[9]
                q_start = int(p[10])
                q_end = int(p[11])
                t_clean = t_name[3:] if t_name.startswith('chr') else t_name
                q_clean = q_name[3:] if q_name.startswith('chr') else q_name
                cur = {'t_clean': t_clean, 't_size': t_size, 'q_clean': q_clean, 'q_strand': q_strand, 't': t_start, 'q': q_start, 'q_end': q_end}
            else:
                p = s.split()
                size = int(p[0])
                dt = int(p[1]) if len(p) >= 3 else 0
                dq = int(p[2]) if len(p) >= 3 else 0
                if cur is not None and cur['t_clean'] == str(chrom_num) and (cur['q_clean'] == str(chrom_num)) and (cur['q_strand'] == '+'):
                    assert cur['t_size'] == tsize_expected.get(chrom_num, cur['t_size']), f"unexpected tSize {cur['t_size']} not GRCh38"
                    tp, qp = (cur['t'], cur['q'])
                    aa = max(t0, qp)
                    bb = min(t1, qp + size)
                    if bb > aa:
                        arr[aa - t0:bb - t0] = tp + (aa - qp) + np.arange(bb - aa)
                cur['t'] += size + dt
                cur['q'] += size + dq
    return (arr, t0)


def load_bim_raw(inputs_dir):
    bim = pd.read_csv(inputs_dir / 'ld_ref' / 'eur_sub.bim', sep='\t', header=None, names=['chr', 'snp', 'cm', 'pos37', 'a1', 'a2'])
    raw = pd.read_csv(inputs_dir / 'ld_ref' / 'eur_sub.raw.gz', sep='\\s+')
    geno = raw.iloc[:, 6:].values.astype(float)
    assert geno.shape[1] == len(bim)
    assert np.nanmin(geno) >= 0.0 and np.nanmax(geno) <= 2.0
    raw_cols = list(raw.columns[6:])
    return (bim, geno, raw_cols)


class LDReference:

    def __init__(self, bim, geno, raw_cols):
        self.geno = geno
        self.bim = bim
        self.pos_to_rows = {}
        for i, r in bim.iterrows():
            self.pos_to_rows.setdefault(int(r['pos37']), []).append(i)
        self.col_alleles = []
        for c in raw_cols:
            parts = c.split('_')
            self.col_alleles.append(parts[-1].upper())
        self.col_alleles = np.array(self.col_alleles)
        for i_c, c_raw in enumerate(raw_cols):
            assert c_raw.rsplit('_', 1)[0] == str(self.bim.iloc[i_c]['snp']), f'raw/bim column identity mismatch at {i_c}'
        self.cache = {}

    def available(self, pos37_arr, ea_arr, oa_arr):
        out = np.zeros(len(pos37_arr), dtype=bool)
        for i_k in range(len(pos37_arr)):
            d = self.dosage(int(pos37_arr[i_k]), str(ea_arr[i_k]), str(oa_arr[i_k]))
            out[i_k] = d is not None and np.std(d) > 1e-12
        return out

    def dosage(self, pos37, ea, oa):
        key = (int(pos37), str(ea), str(oa))
        if key in self.cache:
            return self.cache[key]
        ea_u, oa_u = (key[1], key[2])
        found = None
        for row_idx in self.pos_to_rows.get(key[0], []):
            b = self.bim.iloc[row_idx]
            a1, a2 = (str(b['a1']).upper(), str(b['a2']).upper())
            coded = self.col_alleles[row_idx]
            if coded not in (a1, a2):
                continue
            other = a2 if coded == a1 else a1
            if (coded, other) == (ea_u, oa_u):
                found = self.geno[:, row_idx].copy()
                break
            if (coded, other) == (oa_u, ea_u):
                found = 2.0 - self.geno[:, row_idx].copy()
                break
            comp_map = {'A': 'T', 'T': 'A', 'C': 'G', 'G': 'C'}
            cea, coa = comp_map.get(ea_u, ea_u), comp_map.get(oa_u, oa_u)
            if (coded, other) == (cea, coa):
                found = self.geno[:, row_idx].copy()
                break
            if (coded, other) == (coa, cea):
                found = 2.0 - self.geno[:, row_idx].copy()
                break
        if found is not None and np.isnan(found).any():
            found[np.isnan(found)] = np.nanmean(found)
        self.cache[key] = found
        return found

    def ld_for(self, pos37_arr, ea_arr, oa_arr):
        cols = []
        for p, ea, oa in zip(pos37_arr, ea_arr, oa_arr):
            d = self.dosage(int(p), str(ea), str(oa))
            if d is None or np.std(d) == 0:
                return None
            cols.append(d)
        if len(cols) == 1:
            return np.array([[1.0]], dtype=float)
        D = np.column_stack(cols)
        R = np.corrcoef(D, rowvar=False)
        R = 0.5 * (R + R.T)
        np.fill_diagonal(R, 1.0)
        return R


def clean_olink(raw_o, lo, pos38_map_arr, t0):
    d = raw_o.copy()
    d = d[(d['effectAllele'].astype(str).str.len() == 1) & (d['otherAllele'].astype(str).str.len() == 1)].copy()
    d['ea'] = d['effectAllele'].astype(str).str.upper()
    d['oa'] = d['otherAllele'].astype(str).str.upper()
    d = d[d['ea'].isin(AC) & d['oa'].isin(AC) & (d['ea'] != d['oa'])].copy()
    maf_o = np.minimum(d['ImpMAF'].astype(float), 1.0 - d['ImpMAF'].astype(float))
    d = d[(~(d['ea'] + d['oa']).isin(PAL)) | (maf_o < 0.30)].copy()
    d = d[(d['ImpMAF'] >= 0.01) & (d['SE'] > 0)].copy()
    d = d.sort_values(['Pval', 'Pos'], kind='mergesort').drop_duplicates('Pos', keep='first')
    d = d.sort_values('Pos', kind='mergesort').reset_index(drop=True)
    d['pos37'] = [int(round(lo.convert_coordinate('chr19', int(p))[0][1])) for p in d['Pos']]
    p37arr = d['pos37'].values
    d['pos38'] = [int(pos38_map_arr[p - t0]) if t0 <= p < t0 + len(pos38_map_arr) and pos38_map_arr[p - t0] > 0 else int(np.round(0)) for p in p37arr]
    d['pos38'] = d['Pos'].astype(int)
    assert d['pos37'].min() >= t0 and d['pos37'].max() < t0 + len(pos38_map_arr)
    d['maf'] = np.minimum(d['ImpMAF'].astype(float), 1.0 - d['ImpMAF'].astype(float))
    d['rs_label'] = [str(x).split(',')[0] for x in d['rsids']]
    d['be'] = d['Beta'].astype(float)
    d['se_e'] = d['SE'].astype(float)
    d['pe'] = 2.0 * norm.sf(np.abs(d['be'] / d['se_e']))
    d['n_prot'] = d['N'].astype(float)
    out = pd.DataFrame({'pos38': d['pos38'], 'pos37': d['pos37'], 'ea': d['ea'], 'oa': d['oa'], 'be': d['be'], 'se_e': d['se_e'], 'pe': d['pe'], 'maf': d['maf'], 'eaf_ea': d['ImpMAF'].astype(float), 'n_prot': d['n_prot'], 'rs_label': d['rs_label']})
    out = out.drop_duplicates('pos38').reset_index(drop=True)
    assert not out['pos38'].duplicated().any()
    return out


def clean_qd(raw_q, pos38_map_arr, t0):
    d = raw_q.copy()
    d['ea'] = d['effect_allele'].astype(str).str.upper()
    d['oa'] = d['other_allele'].astype(str).str.upper()
    d = d[(d['ea'].str.len() == 1) & (d['oa'].str.len() == 1) & d['ea'].isin(AC) & d['oa'].isin(AC)].copy()
    d = d[(~(d['ea'] + d['oa']).isin(PAL)) | (np.minimum(d['effect_allele_frequency'].astype(float), 1.0 - d['effect_allele_frequency'].astype(float)) < 0.30)].copy()
    maf = np.minimum(d['effect_allele_frequency'].astype(float), 1.0 - d['effect_allele_frequency'].astype(float))
    d['maf'] = maf
    d = d[(d['maf'] >= 0.01) & (d['standard_error'] > 0)].copy()
    d['pos37'] = d['base_pair_location'].astype(int)
    d['p'] = 2.0 * norm.sf(np.abs(d['beta'] / d['standard_error']))
    d = d.sort_values(['p', 'pos37'], kind='mergesort').drop_duplicates('pos37', keep='first').sort_values('pos37').reset_index(drop=True)
    p37 = d['pos37'].values
    p38 = [int(pos38_map_arr[p - t0]) if t0 <= p < t0 + len(pos38_map_arr) and pos38_map_arr[p - t0] > 0 else -1 for p in p37]
    d['pos38'] = p38
    d = d[(d['pos38'] >= 48255548) & (d['pos38'] <= 49255441) & (d['pos38'] > 0)].reset_index(drop=True)
    d = d.drop_duplicates('pos38', keep='first').reset_index(drop=True)
    rs = [str(x) for x in d['rs_id']]
    rs_lab = [r if r.startswith('rs') else f'{p37[i]}' for i, r in enumerate(rs)]
    out = pd.DataFrame({'pos38': d['pos38'].astype(int), 'pos37': d['pos37'], 'ea': d['ea'], 'oa': d['oa'], 'be': d['beta'].astype(float), 'se_e': d['standard_error'].astype(float), 'pe': d['p'].astype(float), 'maf': d['maf'].astype(float), 'n_prot': d['n'].astype(float), 'rs_label': rs_lab})
    return out


def build_outcome_lookup(kind, raw, manifest_row=None):
    rows = []
    if kind == 'zhou':
        d = raw.copy()
        assert float((d['EA'].astype(str) == d['Allele1'].astype(str)).mean()) == 1.0
        z1 = np.abs(d['Effect'] / d['SE'])
        z2 = norm.isf(np.clip(d['PValue'].astype(float), 1e-300, 1.0) / 2.0)
        msk = d['PValue'].astype(float) > 1e-200
        zerr = float(np.max(np.abs(z1[msk] - z2[msk])))
        assert zerr < 0.05
        neff_id = d['SE'] ** 2 * 2.0 * d['SampleSize'] * np.minimum(d['EAF'], 1 - d['EAF']) * (1 - np.minimum(d['EAF'], 1 - d['EAF']))
        id_med = float(np.median(neff_id))
        for r in d.itertuples():
            a1 = str(r.EA).upper()
            a2 = str(r.Allele2).upper()
            if len(a1) != 1 or len(a2) != 1 or a1 not in AC or (a2 not in AC):
                continue
            rec_p = (float(r.Effect), float(r.SE), float(r.PValue), float(r.EAF), float(r.SampleSize))
            rows.append((int(r.Position), a1, a2, rec_p))
            rows.append((int(r.Position), a2, a1, (-rec_p[0], rec_p[1], rec_p[2], 1.0 - rec_p[3], rec_p[4])))
        meta = {'neff_identity_median': id_med, 'zp_max_abs_diff': zerr, 'scale_type': 'logOR_cc', 'n_med_used': float(np.median([x[3][4] for x in rows[::2]])) if rows else 1.0}
        return (rows, meta)
    if kind == 'opengwas':
        d = raw.copy()
        for r in d.itertuples():
            a1 = str(r.ea).upper()
            a2 = str(r.nea).upper()
            if len(a1) != 1 or len(a2) != 1 or a1 not in AC or (a2 not in AC):
                continue
            n_eff = float(r.n)
            rec_p = (float(r.beta), float(r.se), float(r.p), float(r.eaf), n_eff)
            rows.append((int(r.position), a1, a2, rec_p))
            rows.append((int(r.position), a2, a1, (-rec_p[0], rec_p[1], rec_p[2], 1.0 - rec_p[3], n_eff)))
        meta = {'scale_type': 'logOR_cc' if 'AUD' in str(kind) else 'quant_std', 'n_med_used': float(np.median([r[3][4] for r in rows[::2]]))}
        return (rows, meta)
    if kind == 'r13':
        d = raw.copy()
        ncase = float(manifest_row['num_cases']) if float(manifest_row['num_cases']) > 0 else float(manifest_row['num_controls'])
        nctrl = float(manifest_row['num_controls'])
        is_quant = manifest_row['phenotype'].lower().find('inverse-rank') >= 0 or ph_is_bmi(manifest_row)
        n_eff_default = 4.0 * ncase * nctrl / (ncase + nctrl) if not is_quant else ncase if ncase > nctrl else float(nctrl + ncase)
        n_tot = float(ncase + nctrl) if is_quant else 4.0 * ncase * nctrl / (ncase + nctrl)
        rows = []
        for r in d.itertuples():
            a1 = str(r.alt).upper()
            a2 = str(r.ref).upper()
            if len(a1) != 1 or len(a2) != 1 or a1 not in AC or (a2 not in AC):
                continue
            eaf_alt = float(r.af_alt)
            rec_p = (float(r.beta), float(r.sebeta), float(r.pval), eaf_alt, n_eff_default)
            rows.append((int(r.pos), a1, a2, rec_p))
            rows.append((int(r.pos), a2, a1, (-rec_p[0], rec_p[1], rec_p[2], 1.0 - eaf_alt, n_eff_default)))
        meta = {'scale_type': 'quant_irn' if is_quant else 'logOR_cc', 'n_med_used': n_eff_default, 'ncase': int(ncase), 'nctrl': int(nctrl), 'n_manifest_total': int(n_tot)}
        return (rows, meta)
    raise ValueError(kind)


def ph_is_bmi(mrow):
    return str(mrow['phenotype']).startswith('Body mass index')


def harmonize_pair(prot_df, out_rows, kind, pos_is_38=False):
    omap = {}
    for pos, a1, a2, rec in out_rows:
        key_pos = pos
        omap[key_pos, a1, a2] = rec
    matched = []
    for r in prot_df.itertuples():
        p_key = int(r.pos38) if pos_is_38 else int(r.pos37)
        hit = omap.get((p_key, r.ea, r.oa))
        if hit is None:
            continue
        bo, se_o, p_o, eaf_al, n_eff = hit
        if se_o <= 0 or not np.isfinite(bo):
            continue
        m = np.minimum(eaf_al, 1.0 - eaf_al)
        if m < 0.01:
            continue
        matched.append({'pos38': int(r.pos38), 'pos37': int(r.pos37), 'ea': r.ea, 'oa': r.oa, 'be': float(r.be), 'se_e': float(r.se_e), 'pe': float(r.pe), 'maf1': float(r.maf), 'n1': float(r.n_prot), 'rs_label': str(r.rs_label), 'bo': float(bo), 'se_o': float(se_o), 'po': float(p_o), 'eaf2': float(eaf_al), 'n2': float(n_eff), 'maf2': float(m)})
    df = pd.DataFrame(matched)
    if len(df) == 0:
        return df
    df = df.sort_values(['pe', 'pos38'], kind='mergesort').drop_duplicates('pos38', keep='first').sort_values('pos38').reset_index(drop=True)
    return df


def summarize_mr_set(be, bo, se_bo, R_emp_sub, n_case_info=None, is_logor=False):
    k = len(be)
    res = {'k': int(k)}
    if k == 0:
        return res
    w_ivw = ivw_fit(be, bo, se_bo, re=True)
    w_fe = ivw_fit(be, bo, se_bo, re=False)
    mde_b = (norm.isf(0.025) + norm.isf(0.2)) * w_ivw['se']
    res.update({'ivw_b': w_ivw['b'], 'ivw_se_re': w_ivw['se'], 'ivw_lo_re': w_ivw['lo'], 'ivw_hi_re': w_ivw['hi'], 'ivw_p_re': w_ivw['p'], 'ivw_se_fe': w_fe['se'], 'ivw_p_fe': w_fe['p'], 'Q': w_ivw['Q'], 'Qp': w_ivw['Qp'], 'ivw_mde80_b': mde_b, 'ivw_mde80_or': math.exp(mde_b) if is_logor else None, 'ivw_mde80_or_protective': math.exp(-mde_b) if is_logor else None})
    if is_logor:
        res.update({'ivw_or': math.exp(w_ivw['b']), 'ivw_or_lo': math.exp(w_ivw['lo']), 'ivw_or_hi': math.exp(w_ivw['hi'])})
    if k >= 2:
        R_use = 0.5 * (R_emp_sub + R_emp_sub.T)
        eigmin = float(np.min(np.linalg.eigvalsh(R_use)))
        if eigmin < 0.0001:
            R_use = (R_use + (0.0001 - eigmin) * np.eye(k)) / (1.0 + 0.0001 - eigmin)
        g = gls_ivw_fit(be, bo, se_bo, R_use)
        g_mde = (norm.isf(0.025) + norm.isf(0.2)) * g['se_gls']
        res.update(g)
        res['gls_mde80_b'] = g_mde
        if is_logor:
            res.update({'gls_or': math.exp(g['b_gls']), 'gls_or_lo': math.exp(g['lo_gls']), 'gls_or_hi': math.exp(g['hi_gls']), 'gls_phi_or': math.exp(g['b_gls_phi']), 'gls_phi_or_lo': math.exp(g['lo_gls_phi']), 'gls_phi_or_hi': math.exp(g['hi_gls_phi']), 'gls_mde80_or': math.exp(g_mde), 'gls_mde80_or_protective': math.exp(-g_mde)})
    else:
        b_w = float(bo[0] / be[0])
        se_w = float(se_bo[0] / abs(be[0]))
        w_mde = (norm.isf(0.025) + norm.isf(0.2)) * se_w
        res.update({'b_gls': b_w, 'b_gls_gls': b_w, 'se_gls': se_w, 'gls_se_gls': se_w, 'lo_gls': b_w - Z_CRIT * se_w, 'hi_gls': b_w + Z_CRIT * se_w, 'p_gls': float(2 * norm.sf(abs(b_w / se_w))), 'Q_gls': 0.0, 'Qp_gls': 1.0, 'b_gls_phi': b_w, 'se_gls_phi': se_w, 'lo_gls_phi': b_w - Z_CRIT * se_w, 'hi_gls_phi': b_w + Z_CRIT * se_w, 'p_gls_phi': float(2 * norm.sf(abs(b_w / se_w))), 'gls_mde80_b': w_mde})
        if is_logor:
            res.update({'gls_or': math.exp(b_w), 'gls_or_lo': math.exp(b_w - Z_CRIT * se_w), 'gls_or_hi': math.exp(b_w + Z_CRIT * se_w), 'gls_mde80_or': math.exp(w_mde), 'gls_mde80_or_protective': math.exp(-w_mde)})
    b_wald_lead = float(bo[0] / be[0])
    se_wald_lead = float(se_bo[0] / abs(be[0]))
    res.update({'lead_b': b_wald_lead, 'lead_se': se_wald_lead, 'lead_lo': b_wald_lead - Z_CRIT * se_wald_lead, 'lead_hi': b_wald_lead + Z_CRIT * se_wald_lead, 'lead_p': float(2 * norm.sf(abs(b_wald_lead / se_wald_lead)))})
    if is_logor:
        res.update({'lead_or': math.exp(b_wald_lead), 'lead_or_lo': math.exp(b_wald_lead - Z_CRIT * se_wald_lead), 'lead_or_hi': math.exp(b_wald_lead + Z_CRIT * se_wald_lead)})
    wm_b, wm_se, wm_p = weighted_median(be, bo, se_bo)
    res.update({'wm_b': wm_b, 'wm_se': wm_se, 'wm_p': wm_p})
    eg = mr_egger_fit(be, bo, se_bo)
    if eg:
        res.update(eg)
    return res


def harmonize_pair_pos(prot_df, out_rows, pos_is_38):
    omap = {}
    for pos, a1, a2, rec in out_rows:
        omap[int(pos), a1, a2] = rec
    matched = []
    for r in prot_df.itertuples():
        p_key = int(r.pos38) if pos_is_38 else int(r.pos37)
        hit = omap.get((p_key, r.ea, r.oa))
        if hit is None:
            continue
        bo, se_o, p_o, eaf_al, n_eff = hit
        if se_o <= 0 or not np.isfinite(bo):
            continue
        m = min(eaf_al, 1.0 - eaf_al)
        if m < 0.01:
            continue
        matched.append({'pos38': int(r.pos38), 'pos37': int(r.pos37), 'ea': r.ea, 'oa': r.oa, 'be': float(r.be), 'se_e': float(r.se_e), 'pe': float(r.pe), 'maf1': float(r.maf), 'n1': float(r.n_prot), 'rs_label': str(r.rs_label), 'bo': float(bo), 'se_o': float(se_o), 'po': float(p_o), 'eaf2': float(eaf_al), 'n2': float(n_eff), 'maf2': float(m)})
    df = pd.DataFrame(matched)
    if len(df) == 0:
        return df
    return df.sort_values(['pe', 'pos38'], kind='mergesort').drop_duplicates('pos38', keep='first').sort_values('pos38').reset_index(drop=True)


def harmonize_mr_selected(iv_exp, out_rows, kind):
    return harmonize_pair_pos(iv_exp, out_rows, pos_is_38=kind == 'r13')


def summarize_mr_clean(be, bo, se_o, se_e, R_iv_sh, is_logor):
    summ = summarize_mr_set(be, bo, se_o, R_iv_sh, is_logor=is_logor)
    summ.pop('mean_F', None)
    return summ


def compute_focal_ld(ld_ref, prots):
    out = {}
    p_ref = prots['Olink_Eldjarn_UKBBI']
    for rs1, p1 in FOCAL_POS38.items():
        r1 = p_ref[p_ref['pos38'] == p1]
        if r1.empty:
            continue
        for rs2, p2 in FOCAL_POS38.items():
            if rs1 >= rs2:
                continue
            r2 = p_ref[p_ref['pos38'] == p2]
            if r2.empty:
                continue
            ea1, oa1 = (r1['ea'].iloc[0], r1['oa'].iloc[0])
            ea2, oa2 = (r2['ea'].iloc[0], r2['oa'].iloc[0])
            R = ld_ref.ld_for([int(r1['pos37'].iloc[0]), int(r2['pos37'].iloc[0])], [ea1, ea2], [oa1, oa2])
            r = float(R[0, 1])
            s1 = 1 if r1['be'].iloc[0] >= 0 else -1
            s2 = 1 if r2['be'].iloc[0] >= 0 else -1
            out[f'{rs1}__{rs2}'] = {'r_as_coded': r, 'r_on_protup_orientation': r * s1 * s2, 'r2': r * r}
    return out


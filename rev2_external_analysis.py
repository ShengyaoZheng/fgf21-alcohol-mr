import hashlib
import json
import math
import numpy as np
import pandas as pd
from scipy.stats import norm, t as t_dist
from pathlib import Path
Z95 = 1.959963984540054
PRIMARY_AUD = ('R13_AUD', 'R13_AUD_SWEDISH', 'R13_F5_ALCOHOL_DEPENDENCE')
def bh_fdr_local(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(n, dtype=float)
    out[order] = q
    return out
def run_rev2_external(here, out_dir):
    import run_all as ra
    import analysis_lib as al
    from validate_math import conditional_gls_native
    here = Path(here)
    out_dir = Path(out_dir)
    inputs_dir = here / 'inputs'
    ext_dir = here / 'inputs_r13_trans_ext'
    dest = out_dir / 'rev2_external'
    dest.mkdir(parents=True, exist_ok=True)
    man = json.loads((ext_dir / 'manifest_r13_trans_ext.json').read_text(encoding='utf-8'))
    for rel, info in sorted(man['files'].items()):
        fp = ext_dir / rel
        assert fp.exists(), f'missing rev2 input {rel}'
        b = fp.read_bytes()
        assert len(b) == info['size_bytes'] and hashlib.sha256(b).hexdigest() == info['sha256'], f'rev2 input hash mismatch {rel}'
    prov = json.loads((inputs_dir / 'input_provenance.json').read_text(encoding='utf-8'))
    r13_prov = prov['finngen_r13_manifest_metadata']
    off_s3 = ra.load_official_s3(inputs_dir)
    tr_s3 = {s['snp']: s for s in off_s3 if int(s['chr']) != 19}
    assert len(tr_s3) == 10
    gs_tr10 = pd.read_csv(inputs_dir / 'gscan_trans10_tableS3_aligned.tsv', sep='	').set_index('snp')
    eaf_ref_s3ea = {}
    for snp_k, s_k in tr_s3.items():
        gr = gs_tr10.loc[snp_k]
        eaf_ref_s3ea[snp_k] = float(gr['eaf_gwas']) if str(gr['EA_gwas_raw']).upper() == s_k['s3_EA'].upper() else 1.0 - float(gr['eaf_gwas'])
    chain_arr, t0_map = ra.parse_chain_forward_exact(inputs_dir / 'chain' / 'GRCh38_to_GRCh37.chain.gz')
    lo = ra.LiftOver(str(inputs_dir / 'chain' / 'GRCh38_to_GRCh37.chain.gz'))
    olink_df = al.clean_olink(pd.read_csv(inputs_dir / 'olink_fgf21_cis_raw.tsv', sep='\t'), lo, chain_arr, t0_map)
    qd_df = al.clean_qd(pd.read_csv(inputs_dir / 'quickdraws_fgf21_region_official_extract.tsv', sep='\t'), chain_arr, t0_map)
    pos38_to_pos37 = {}
    for i_idx in range(len(chain_arr)):
        v38 = int(chain_arr[i_idx])
        if v38 > 0:
            pos38_to_pos37[v38] = int(t0_map + i_idx)
    if len(ra.CURRENT_LD_REF) > 0:
        ld_ref = ra.CURRENT_LD_REF[-1]
    else:
        bim, geno, raw_cols = al.load_bim_raw(inputs_dir)
        ld_ref = ra.LDReference(bim, geno, raw_cols)
        ra.CURRENT_LD_REF.append(ld_ref)
    bim_pos = {}
    for rs in ['rs838131', 'rs2231861', 'rs439523', 'rs838145', 'rs2548957', 'rs4801773']:
        sub = olink_df[olink_df['rs_label'] == rs]
        bim_pos[rs] = int(sub['pos37'].iloc[0]) if len(sub) else int(ra.load_bim_raw(inputs_dir)[0].query('snp == @rs')['pos37'].iloc[0])
    all_tr = []
    tsmr_in_rows = []
    set_lookup = {}
    all_phenos = sorted(r13_prov.keys())
    for ph in all_phenos:
        out_id = f'R13_{ph}'
        m = r13_prov[ph]
        ncase, nctrl = float(m['num_cases_manifest']), float(m['num_controls_manifest'])
        is_q = m['phenotype'].lower().find('inverse-rank') >= 0 or ph == 'BMI_IRN'
        n_eff = (ncase if ncase > nctrl else ncase + nctrl) if is_q else 4.0 * ncase * nctrl / (ncase + nctrl)
        d = pd.read_csv(ext_dir / f'{ph}.tsv' if False else ext_dir / f'R13_{ph}_trans10_extracted.tsv', sep='\t')
        assert len(d) == 10
        recs = []
        for r in d.itertuples():
            toks = str(r.rsids).split(',')
            hits = [t for t in toks if t in tr_s3]
            assert len(hits) == 1, f'ambiguous rsID match in {ph}: {r.rsids}'
            s = tr_s3[hits[0]]
            ea, oa = s['s3_EA'].upper(), s['s3_OA'].upper()
            r_ref, r_alt = str(r.ref).upper(), str(r.alt).upper()
            if r_alt == ea and r_ref == oa:
                by_s3ea, eaf_ea = float(r.beta), float(r.af_alt)
            elif r_ref == ea and r_alt == oa:
                by_s3ea, eaf_ea = -float(r.beta), 1.0 - float(r.af_alt)
            else:
                raise RuntimeError(f'allele mismatch {ph} {s["snp"]}')
            assert abs(float(r.mlogp) - (-math.log10(float(r.pval)))) < 1e-2
            assert abs(eaf_ea - eaf_ref_s3ea[s['snp']]) < 0.10, f'EAF orientation mismatch {ph} {s["snp"]}: {eaf_ea} vs {eaf_ref_s3ea[s["snp"]]}'
            rec = {
                'out_id': out_id, 'out_role': 'primary_AUD_endpoint' if out_id in PRIMARY_AUD else 'extended_metabolic_liver_panel',
                'phenotype_label': m['phenotype'], 'snp': s['snp'], 'locus_gene': str(r.nearest_genes), 'chr': int(s['chr']),
                'pos38': int(r.pos), 'pos37': int(s['pos37']), 'ref': r_ref, 'alt': r_alt, 's3_EA': ea, 's3_OA': oa,
                'bx': float(s['bx_per_S3EA']), 'se_x': float(s['bx_se']), 'by': by_s3ea, 'se_y': float(r.sebeta),
                'p_y': float(r.pval), 'eaf': eaf_ea, 'n_eff': n_eff, 'ncase': ncase, 'nctrl': nctrl, 'n_total': ncase + nctrl,
                'is_quant': bool(is_q)
            }
            recs.append(rec)
            all_tr.append(rec)
        g0 = pd.DataFrame(recs)
        sets_here = {'Trans_only_10': g0, 'Trans_excl_GCKR': g0[g0['snp'] != 'rs1260326'], 'Trans_excl_rs72555385': g0[g0['snp'] != 'rs72555385']}
        if out_id in PRIMARY_AUD:
            for sx in sorted(g0['snp'].unique()):
                sets_here[f'LOO_excl_{sx}'] = g0[g0['snp'] != sx]
        for gname, sub in sets_here.items():
            sid = f'{out_id}__{gname}'
            set_lookup[sid] = (out_id, gname, sub, is_q, m['phenotype'], ncase, nctrl)
            bx, by = sub['bx'].values, sub['by'].values
            se_x, se_y = sub['se_x'].values, sub['se_y'].values
            tsmr_in_rows.append(pd.DataFrame({
                'snp': sub['snp'].values, 'beta.exposure': bx, 'beta.outcome': by, 'se.exposure': se_x, 'se.outcome': se_y,
                'pval.exposure': 2 * norm.sf(np.abs(bx / se_x)), 'pval.outcome': 2 * norm.sf(np.abs(by / se_y)),
                'samplesize.exposure': [47745.0] * len(bx), 'samplesize.outcome': sub['n_eff'].values,
                'prot_id': 'Official_FGF21_pQTL_12', 'out_id': out_id, 'group_label': gname, 'out_quant': int(is_q),
                'set_id': [sid] * len(bx)
            }))
    full_tr_df = pd.DataFrame(all_tr)
    snp_rows = []
    for r in all_tr:
        sgn = 1.0 if r['bx'] >= 0 else -1.0
        be_up = abs(r['bx'])
        by_up = r['by'] * sgn
        wb = by_up / be_up
        wse = r['se_y'] / be_up
        wlo, whi = wb - Z95 * wse, wb + Z95 * wse
        snp_rows.append({
            'out_id': r['out_id'], 'out_role': r['out_role'], 'snp': r['snp'], 'locus_gene': r['locus_gene'], 'chr': r['chr'],
            'pos38': r['pos38'], 'pos37': r['pos37'], 'up_ea_prot': r['s3_EA'] if sgn > 0 else r['s3_OA'],
            'up_oa_prot': r['s3_OA'] if sgn > 0 else r['s3_EA'], 'eaf_up': r['eaf'] if sgn > 0 else 1.0 - r['eaf'],
            'be_up': be_up, 'se_x': r['se_x'], 'by_up': by_up, 'se_o': r['se_y'], 'p_o_allele': r['p_y'],
            'wald_b_qdscale': wb, 'wald_se_qdscale': wse, 'wald_lo_qdscale': wlo, 'wald_hi_qdscale': whi,
            'wald_p': float(2 * norm.sf(abs(wb / wse))), 'wald_or_qdscale': math.exp(wb),
            'wald_or_qd_lo': math.exp(wlo), 'wald_or_qd_hi': math.exp(whi),
            'n_cases_manifest': r['ncase'], 'n_controls_manifest': r['nctrl'], 'n_total_manifest': r['n_total']
        })
    snp_df = pd.DataFrame(snp_rows).sort_values(['out_id', 'snp']).reset_index(drop=True)
    snp_df.to_csv(dest / 'r13_rev2_trans_per_snp.tsv', sep='\t', index=False)
    work = dest / '_tsmr_work'
    work.mkdir(parents=True, exist_ok=True)
    in_p = work / 'mr_input.tsv'
    pd.concat(tsmr_in_rows, ignore_index=True).to_csv(in_p, sep='\t', index=False)
    ra.run_rscript(here / 'mr_tsmr_core.R', [in_p, work])
    mr = pd.read_csv(work / 'tsmr_mr.tsv', sep='\t')
    het = pd.read_csv(work / 'tsmr_heterogeneity.tsv', sep='\t')
    ple = pd.read_csv(work / 'tsmr_pleiotropy.tsv', sep='\t')
    mr_sum_rows = []
    max_py_tsmr_diff = 0.0
    max_py_tsmr_phi_se_diff = 0.0
    max_py_tsmr_phi_p_diff = 0.0
    max_eg_t_p_diff = 0.0
    max_mo_t_p_diff = 0.0
    for sid, (okey, gname, sub, is_q, plabel, ncase, nctrl) in sorted(set_lookup.items()):
        ms = mr[mr['set_id'] == sid].set_index('method')
        hs = het[(het['set_id'] == sid) & (het['method'] == 'Inverse variance weighted')].iloc[0]
        ps = ple[ple['set_id'] == sid].iloc[0]
        be_up = np.abs(sub['bx'].values)
        by_up = sub['by'].values * np.where(sub['bx'].values >= 0, 1.0, -1.0)
        se_y = sub['se_y'].values
        py_ivw = al.ivw_fit(be_up, by_up, se_y, re=True)
        iv = ms.loc['Inverse variance weighted (multiplicative random effects)']
        tsmr_b = float(iv['b'])
        diff = abs(py_ivw['b'] - tsmr_b)
        max_py_tsmr_diff = max(max_py_tsmr_diff, diff)
        assert diff < 1e-10, f'IVW MRE mismatch {sid}: {py_ivw["b"]} vs {tsmr_b}'
        q_tsmr = float(hs['Q'])
        df_tsmr = int(hs['Q_df'])
        q_ratio_tsmr = q_tsmr / df_tsmr
        phi_mre = max(1.0, q_ratio_tsmr)
        if q_ratio_tsmr < 1.0:
            se_mre_phi = float(py_ivw['se'])
            lo_mre_phi = float(py_ivw['lo'])
            hi_mre_phi = float(py_ivw['hi'])
            p_mre_phi = float(py_ivw['p'])
        else:
            se_mre_phi = float(iv['se'])
            lo_mre_phi = float(iv['lo'])
            hi_mre_phi = float(iv['hi'])
            p_mre_phi = float(iv['pval'])
        se_phi_from_tsmr = float(iv['se']) * math.sqrt(phi_mre / q_ratio_tsmr)
        diff_se_phi = abs(se_mre_phi - se_phi_from_tsmr)
        p_phi_from_tsmr = float(2 * norm.sf(abs(tsmr_b / se_phi_from_tsmr)))
        diff_p_phi = abs(p_mre_phi - p_phi_from_tsmr)
        assert diff_se_phi < 1e-12, f'IVW MRE phi SE mismatch {sid}: {se_mre_phi} vs {se_phi_from_tsmr}'
        assert diff_p_phi < 1e-12, f'IVW MRE phi P mismatch {sid}: {p_mre_phi} vs {p_phi_from_tsmr}'
        assert abs(q_tsmr - float(py_ivw['Q'])) < 1e-8, f'IVW Q mismatch {sid}: {q_tsmr} vs {py_ivw["Q"]}'
        max_py_tsmr_phi_se_diff = max(max_py_tsmr_phi_se_diff, diff_se_phi)
        max_py_tsmr_phi_p_diff = max(max_py_tsmr_phi_p_diff, diff_p_phi)
        wm = ms.loc['Weighted median']
        eg = ms.loc['MR Egger']
        mo = ms.loc['Weighted mode']
        k_n = int(len(sub))
        eg_b, eg_se, eg_p = float(eg['b']), float(eg['se']), float(eg['pval'])
        mo_b, mo_se, mo_p = float(mo['b']), float(mo['se']), float(mo['pval'])
        eg_p_t = float(2 * t_dist.sf(abs(eg_b / eg_se), k_n - 2))
        mo_p_t = float(2 * t_dist.sf(abs(mo_b / mo_se), k_n - 1))
        assert abs(eg_p - eg_p_t) < 1e-12, f'Egger t pval mismatch {sid}: {eg_p} vs {eg_p_t}'
        assert abs(mo_p - mo_p_t) < 1e-12, f'Mode t pval mismatch {sid}: {mo_p} vs {mo_p_t}'
        max_eg_t_p_diff = max(max_eg_t_p_diff, abs(eg_p - eg_p_t))
        max_mo_t_p_diff = max(max_mo_t_p_diff, abs(mo_p - mo_p_t))
        tc_eg = float(t_dist.ppf(0.975, k_n - 2))
        tc_mo = float(t_dist.ppf(0.975, k_n - 1))
        eg_lo_t, eg_hi_t = eg_b - tc_eg * eg_se, eg_b + tc_eg * eg_se
        mo_lo_t, mo_hi_t = mo_b - tc_mo * mo_se, mo_b + tc_mo * mo_se
        assert ((eg_lo_t > 0 or eg_hi_t < 0) == (eg_p < 0.05)), f'Egger CI/P inconsistency {sid}'
        assert ((mo_lo_t > 0 or mo_hi_t < 0) == (mo_p < 0.05)), f'Mode CI/P inconsistency {sid}'
        mr_sum_rows.append({
            'out_id': okey, 'out_role': 'primary_AUD_endpoint' if okey in PRIMARY_AUD else 'extended_metabolic_liver_panel',
            'phenotype_label': plabel, 'group_label': gname, 'n_cases_manifest': ncase, 'n_controls_manifest': nctrl,
            'k': int(len(sub)), 'ivw_b_protup': tsmr_b, 'ivw_se_mre': se_mre_phi, 'ivw_lo_mre': lo_mre_phi,
            'ivw_hi_mre': hi_mre_phi, 'ivw_p_mre': p_mre_phi,
            'ivw_or_protup': math.exp(tsmr_b), 'ivw_or_lo': math.exp(lo_mre_phi), 'ivw_or_hi': math.exp(hi_mre_phi),
            'Q_ivw': q_tsmr, 'Q_ivw_df': df_tsmr, 'Q_ivw_p': float(hs['Q_pval']),
            'wm_b_protup': float(wm['b']), 'wm_lo': float(wm['lo']), 'wm_hi': float(wm['hi']), 'wm_p': float(wm['pval']),
            'wm_or_protup': math.exp(float(wm['b'])), 'wm_or_lo': math.exp(float(wm['lo'])), 'wm_or_hi': math.exp(float(wm['hi'])),
            'egger_b_protup': eg_b, 'egger_se': eg_se, 'egger_lo_t': eg_lo_t, 'egger_hi_t': eg_hi_t, 'egger_p': eg_p,
            'mode_b_protup': mo_b, 'mode_se': mo_se, 'mode_lo_t': mo_lo_t, 'mode_hi_t': mo_hi_t, 'mode_p': mo_p,
            'mode_or_protup': math.exp(mo_b), 'mode_or_lo_t': math.exp(mo_lo_t), 'mode_or_hi_t': math.exp(mo_hi_t),
            'egger_intercept': float(ps['egger_intercept']),
            'egger_int_se': float(ps['se']), 'egger_int_p': float(ps['pval']),
            'max_abs_py_tsmr_ivw_diff': diff, 'ivw_phi_mre': phi_mre, 'ivw_se_tsmr_raw_untruncated': float(iv['se'])
        })
    mr_sum_df = pd.DataFrame(mr_sum_rows)
    prim_mask = mr_sum_df['out_role'] == 'primary_AUD_endpoint'
    base_mask = mr_sum_df['group_label'] == 'Trans_only_10'
    mr_sum_df['p_bonf3_primary_AUD'] = np.where(prim_mask & base_mask, np.minimum(1.0, 3.0 * mr_sum_df['ivw_p_mre']), 1.0)
    ext_base_mask = (~prim_mask) & base_mask
    q_ext = bh_fdr_local(mr_sum_df.loc[ext_base_mask, 'ivw_p_mre'].values)
    q_col = np.ones(len(mr_sum_df), dtype=float)
    q_col[np.where(ext_base_mask.values)[0]] = q_ext
    mr_sum_df['q_bh_extended6_ivw'] = q_col
    mr_sum_df = mr_sum_df.sort_values(['out_role', 'out_id', 'group_label']).reset_index(drop=True)
    mr_sum_df.to_csv(dest / 'r13_rev2_trans_mr_summary.tsv', sep='\t', index=False)
    qd_by_okey, ol_by_okey = {}, {}
    cg_rows = []
    marg_rows = []
    focal_order = ['rs838131', 'rs2231861', 'rs2548957', 'rs4801773', 'rs439523', 'rs838145']
    pair_list = [('rs838131', 'rs439523'), ('rs838131', 'rs838145'), ('rs439523', 'rs838131'), ('rs838145', 'rs838131'), ('rs2231861', 'rs439523'), ('rs2231861', 'rs838145')]
    fw_exist = out_dir / 'cis_focal_wald_proteinup.tsv'
    fw_ref = pd.read_csv(fw_exist, sep='\t') if fw_exist.exists() else None
    for ph_short in ['F5_ALCOHOL_DEPENDENCE', 'AUD', 'AUD_SWEDISH']:
        out_id = f'R13_{ph_short}'
        m = r13_prov[ph_short]
        ncase, nctrl = float(m['num_cases_manifest']), float(m['num_controls_manifest'])
        n2_val = ncase + nctrl
        raw = pd.read_csv(inputs_dir / m['file'], sep='\t')
        lut, _ = ra.lookup_from_outcome('r13', raw, {'num_cases': m['num_cases_manifest'], 'num_controls': m['num_controls_manifest'], 'phenotype': m['phenotype']}, pos38_to_pos37=pos38_to_pos37)
        h_qd = ra.harmonise_protup(qd_df, lut, ld_ref, out_id, False, n_total_cc=n2_val)
        h_ol = ra.harmonise_protup(olink_df, lut, ld_ref, out_id, False, n_total_cc=n2_val)
        qd_by_okey[out_id] = h_qd
        ol_by_okey[out_id] = h_ol
        pq = {int(p): i for i, p in enumerate(h_qd['pos37'].values)}
        for rs in focal_order:
            p = bim_pos[rs]
            i = pq[p]
            rq = h_qd.iloc[i]
            io = {int(p2): j for j, p2 in enumerate(h_ol['pos37'].values)}[p]
            ro = h_ol.iloc[io]
            b, se = float(rq['by_up']), float(rq['se_o'])
            lo_b, hi_b = b - Z95 * se, b + Z95 * se
            rec = {
                'out_id': out_id, 'phenotype_label': m['phenotype'], 'n_cases': ncase, 'n_controls': nctrl,
                'snp': rs, 'pos37': p, 'up_ea': rq['up_ea'], 'up_oa': rq['up_oa'], 'eaf_up': float(rq['eaf_up_prot']),
                'b_allele': b, 'se_allele': se, 'lo_allele': lo_b, 'hi_allele': hi_b, 'p_allele': float(2 * norm.sf(abs(b / se))),
                'allele_or': math.exp(b), 'allele_or_lo': math.exp(lo_b), 'allele_or_hi': math.exp(hi_b)
            }
            for tag, row_r in [('qd', rq), ('ol', ro)]:
                be_u, se_u = float(row_r['be_up']), float(row_r['se_e'])
                by_u, se_o = float(row_r['by_up']), float(row_r['se_o'])
                wb, wse = by_u / be_u, se_o / abs(be_u)
                wlo, whi = wb - Z95 * wse, wb + Z95 * wse
                rec[f'be_{tag}'] = be_u
                rec[f'wald_b_{tag}'] = wb
                rec[f'wald_lo_{tag}'] = wlo
                rec[f'wald_hi_{tag}'] = whi
                rec[f'wald_or_{tag}'] = math.exp(wb)
                rec[f'wald_or_lo_{tag}'] = math.exp(wlo)
                rec[f'wald_or_hi_{tag}'] = math.exp(whi)
                rec[f'wald_p_{tag}'] = float(2 * norm.sf(abs(wb / wse)))
            marg_rows.append(rec)
            if fw_ref is not None and rs in ('rs838131', 'rs2231861', 'rs2548957', 'rs4801773', 'rs838145'):
                suffix_map = {'rs838131': 'rs838131_exact', 'rs2231861': 'rs2231861_exact', 'rs2548957': 'rs2548957_bestPAUproxy', 'rs4801773': 'rs4801773_secondPAUproxy', 'rs838145': 'rs838145_DPWpeak'}
                rr = fw_ref[(fw_ref['out_id'] == out_id) & (fw_ref['focal_label'] == suffix_map[rs])]
                if len(rr) == 1:
                    rr = rr.iloc[0]
                    ref_b = float(rr['b'])
                    this_b = rec['wald_b_qd'] if str(rr['prot_id']).startswith('Quickdraws') else rec['wald_b_ol']
                    assert abs(ref_b - this_b) < 1e-12, f'focal wald cross-check failed {out_id} {rs}: {ref_b} vs {this_b}'
        for t_rs, c_rs in pair_list:
            ti, ci = pq[bim_pos[t_rs]], pq[bim_pos[c_rs]]
            pair_idx = [ti, ci]
            R_pair = ld_ref.ld_for(h_qd['pos37'].values[pair_idx], h_qd['up_ea'].values[pair_idx], h_qd['up_oa'].values[pair_idx])
            assert R_pair is not None
            bsub = h_qd.iloc[pair_idx]
            cg = conditional_gls_native(bsub['by_up'].values, bsub['se_o'].values, bsub['maf2'].values, bsub['n2'].values, R_pair, [0], [1])[0]
            mb, mse = float(bsub.iloc[0]['by_up']), float(bsub.iloc[0]['se_o'])
            cb, cse = float(cg['b_cond']), float(cg['se_cond'])
            same_sign = (mb * cb > 0)
            att = float(1.0 - cb / mb) if same_sign and mb != 0 else 0.0
            be_qd_t = float(bsub.iloc[0]['be_up'])
            marg_rows_flag = True
            cg_rows.append({
                'out_id': out_id, 'phenotype_label': m['phenotype'], 'n_cases': ncase, 'n_controls': nctrl,
                'target_snp': t_rs, 'target_pos37': int(bim_pos[t_rs]), 'conditioned_on_snp': c_rs, 'conditioned_on_pos37': int(bim_pos[c_rs]),
                'up_ea_target': bsub.iloc[0]['up_ea'], 'up_oa_target': bsub.iloc[0]['up_oa'],
                'r_ld': float(R_pair[0, 1]), 'r2_ld': float(R_pair[0, 1] ** 2),
                'marg_b_allele': mb, 'marg_se_allele': mse, 'marg_lo_allele': mb - Z95 * mse, 'marg_hi_allele': mb + Z95 * mse, 'marg_p_allele': float(2 * norm.sf(abs(mb / mse))),
                'cond_b_allele': cb, 'cond_se_allele': cse, 'cond_lo_allele': cb - Z95 * cse, 'cond_hi_allele': cb + Z95 * cse, 'cond_p_allele': float(cg['p_cond']),
                'attenuation_frac_same_sign': att, 'same_sign_flag': int(same_sign),
                'change_label': f'{att * 100:.1f}% attenuation' if same_sign else 'sign reversal (attenuation % n/a)',
                'cond_wald_b_qdscale': cb / be_qd_t, 'cond_wald_or_qdscale': math.exp(cb / be_qd_t)
            })
    cg_df = pd.DataFrame(cg_rows).sort_values(['out_id', 'target_snp', 'conditioned_on_snp']).reset_index(drop=True)
    cg_df.to_csv(dest / 'r13_rev2_cis_conditional_gls.tsv', sep='\t', index=False)
    marg_df = pd.DataFrame(marg_rows).sort_values(['out_id', 'snp']).reset_index(drop=True)
    marg_df.to_csv(dest / 'r13_rev2_cis_focal_marginal.tsv', sep='\t', index=False)
    summary_meta = {
        'max_abs_py_tsmr_ivw_diff_all57_sets': float(max_py_tsmr_diff),
        'n_trans_extracted_rows': int(len(snp_df)),
        'n_mr_sets': int(len(mr_sum_df)),
        'n_cg_rows': int(len(cg_df)),
        'n_marginal_rows': int(len(marg_df)),
        'input_sha256_verified_count': len(man['files']),
        'n_weighted_mode_sets': int(mr_sum_df['mode_p'].notna().sum()),
        'max_abs_mode_t_pval_diff': float(max_mo_t_p_diff),
        'max_abs_egger_t_pval_diff': float(max_eg_t_p_diff),
        'max_abs_py_tsmr_ivw_phi_se_diff': float(max_py_tsmr_phi_se_diff),
        'max_abs_py_tsmr_ivw_phi_p_diff': float(max_py_tsmr_phi_p_diff),
        'n_ivw_sets_Q_lt_df': int((mr_sum_df['Q_ivw'] < mr_sum_df['Q_ivw_df']).sum())
    }
    (dest / 'rev2_math_gate.json').write_text(json.dumps(summary_meta, indent=2), encoding='utf-8')
    digest = {}
    for fn in sorted(dest.glob('*.tsv')):
        d = pd.read_csv(fn, sep='\t')
        ncols = d.select_dtypes(include=[np.number]).columns.tolist()
        digest[fn.name] = {'n_rows': int(len(d)), 'col_means': {c: float(d[c].mean()) for c in ncols if d[c].notna().any()}}
    return digest
def verify_rev2_results(digest, exp_path):
    exp = json.loads(Path(exp_path).read_text(encoding='utf-8'))
    assert set(digest.keys()) == set(exp['file_digest'].keys()), 'rev2 file set mismatch'
    n_cols = 0
    max_rel = 0.0
    for fn, dinfo in digest.items():
        einfo = exp['file_digest'][fn]
        assert dinfo['n_rows'] == einfo['n_rows'], f'rev2 row mismatch {fn}'
        for col, v in dinfo['col_means'].items():
            ev = einfo['col_means'][col]
            rel = abs(v - ev) / max(1.0, abs(ev))
            max_rel = max(max_rel, rel)
            assert abs(v - ev) <= 1e-8 * max(1.0, abs(ev)), f'rev2 col mean mismatch {fn}.{col}'
            n_cols += 1
    return {'passed': True, 'n_files_compared': len(digest), 'n_numeric_column_means_compared': n_cols, 'max_relative_difference_column_means': max_rel}

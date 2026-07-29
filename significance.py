"""
Significance testing of main results (against baselines and respective permuted runs)
"""
import argparse
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
from time import time
from datetime import timedelta


np.seterr(all='ignore')

LANG_NAMES = 'English Greek Hebrew Russian Turkish'.split()
duration_measures = "First_Fixation_Duration Gaze_duration Total_Reading_Time".split()
sq_err_col = "sq_error"

def difference_of_means(x, y, axis):
    return np.mean(x, axis) - np.mean(y, axis)


def get_significance(target, base):
    result = stats.permutation_test(
        (target, base), difference_of_means, vectorized=True,
        n_resamples=1000, alternative='less', permutation_type='samples', random_state=0
    )
    return round(result.statistic, 6), round(result.pvalue ,6)


def get_featuresets(n_layers):
    layers = list(range(1, n_layers+1))
    featuresets = 'baseline surprisal'.split()
    other_featuresets = 'infoval logitlens embedding mix mix_infoval mix_logitlens'.split()
    for featureset in other_featuresets:
        for layer in layers:
            featuresets.append(f'{featureset}_layer_{layer:02}')
    return featuresets


def vs_permuted(sq_err_col, measure, featuresets, res_path, permuted_path):
    statistics = []
    pvalues = []
    lessthan_0_001 = []
    lessthan_0_05 = []
    mpath = res_path / measure
    mpath_perm = permuted_path / measure
    for featureset in featuresets:
        sq_error = pd.read_csv(mpath / featureset / "predictions.csv", keep_default_na=False)[sq_err_col]
        base_sq_error = pd.read_csv(mpath_perm / featureset / "predictions.csv", keep_default_na=False)[sq_err_col]
        statistic, pvalue = get_significance(sq_error, base_sq_error)
        statistics.append(statistic)
        pvalues.append(pvalue)
        lessthan_0_001.append(pvalue < 0.001)
        lessthan_0_05.append(pvalue < 0.05)
    return pd.DataFrame({
        'featureset': featuresets, "statistic": statistics, "pvalue": pvalues, "<_0.001":lessthan_0_001, "<_0.05":lessthan_0_05
    })


def vs_baseline(sq_err_col, measure, featuresets, res_path):
    statistics = []
    pvalues = []
    lessthan_0_001 = []
    lessthan_0_05 = []
    mpath = res_path / measure
    base_sq_error = pd.read_csv(mpath / "baseline" / "predictions.csv", keep_default_na=False)[sq_err_col]
    for featureset in featuresets[1:]:
        sq_error = pd.read_csv(mpath / featureset / "predictions.csv", keep_default_na=False)[sq_err_col]
        statistic, pvalue = get_significance(sq_error, base_sq_error)
        statistics.append(statistic)
        pvalues.append(pvalue)
        lessthan_0_001.append(pvalue < 0.001)
        lessthan_0_05.append(pvalue < 0.05)
    return pd.DataFrame({
        'featureset': featuresets[1:], "statistic": statistics, "pvalue": pvalues, "<_0.001":lessthan_0_001, "<_0.05":lessthan_0_05
    })


def mix_vs_scalar(sq_err_col, measure, all_featuresets, res_path):
    featuresets = [fs for fs in all_featuresets if fs.__contains__('mix')]
    statistics = []
    pvalues = []
    lessthan_0_001 = []
    lessthan_0_05 = []
    mpath = res_path / measure
    surp_sq_error = pd.read_csv(mpath / "surprisal" / "predictions.csv", keep_default_na=False)[sq_err_col]
    for featureset in featuresets:
        if featureset.__contains__('infoval') or featureset.__contains__('logitlens'):
            base_sq_error = pd.read_csv(mpath / featureset[4:] / "predictions.csv", keep_default_na=False)[sq_err_col]
        else:
            base_sq_error = surp_sq_error
        sq_error = pd.read_csv(mpath / featureset / "predictions.csv", keep_default_na=False)[sq_err_col]
        base_sq_error = pd.read_csv(mpath / featureset / "predictions.csv", keep_default_na=False)[sq_err_col]
        statistic, pvalue = get_significance(sq_error, base_sq_error)
        statistics.append(statistic)
        pvalues.append(pvalue)
        lessthan_0_001.append(pvalue < 0.001)
        lessthan_0_05.append(pvalue < 0.05)
    return pd.DataFrame({
        'featureset': featuresets, "statistic": statistics, "pvalue": pvalues, "<_0.001":lessthan_0_001, "<_0.05":lessthan_0_05
    })


def mix_vs_emb(sq_err_col, measure, all_featuresets, res_path):
    featuresets = [fs for fs in all_featuresets if fs.__contains__('mix')]
    statistics = []
    pvalues = []
    lessthan_0_001 = []
    lessthan_0_05 = []
    mpath = res_path / measure
    for featureset in featuresets:
        layer = featureset[-2:]
        base_sq_error = pd.read_csv(mpath / f'embedding_layer_{layer}' / "predictions.csv", keep_default_na=False)[sq_err_col]
        sq_error = pd.read_csv(mpath / featureset / "predictions.csv", keep_default_na=False)[sq_err_col]
        statistic, pvalue = get_significance(sq_error, base_sq_error)
        statistics.append(statistic)
        pvalues.append(pvalue)
        lessthan_0_001.append(pvalue < 0.001)
        lessthan_0_05.append(pvalue < 0.05)
    return pd.DataFrame({
        'featureset': featuresets, "statistic": statistics, "pvalue": pvalues, "<_0.001":lessthan_0_001, "<_0.05":lessthan_0_05
    })


def compute_per_measure(sq_err_col, duration_measures, featuresets, out_path, res_path, permuted_path):
    for measure in duration_measures:
        print(f'\t{measure}')
        out_measure = out_path / measure
        out_measure.mkdir(parents=True, exist_ok=True)
        perm = vs_permuted(sq_err_col, measure, featuresets, res_path, permuted_path)
        perm.to_csv(out_measure / "all_vs_permuted.csv", index=False)
        base = vs_baseline(sq_err_col, measure, featuresets, res_path)
        base.to_csv(out_measure / "all_vs_baseline.csv", index=False)
        scalar = mix_vs_scalar(sq_err_col, measure, featuresets, res_path)
        scalar.to_csv(out_measure / "mix_vs_scalar.csv", index=False)
        emb = mix_vs_emb(sq_err_col, measure, featuresets, res_path)
        emb.to_csv(out_measure / "mix_vs_embedding.csv", index=False)


def compute_significance(duration_measures, LANG_NAMES, sq_err_col, base_path):
    out_base = base_path / 'significance'

    n_layers = 12
    featuresets = get_featuresets(n_layers)
    in_results = base_path / 'gpt2_results'
    print("English GPT-2 Provo")
    lang = LANG_NAMES[0]
    out_path = out_base / 'gpt2'  / 'provo'
    res_path = in_results / 'provo_out' / lang / 'outputs'
    permuted_path = in_results / 'provo_out_permuted' / lang / 'outputs_permuted'
    compute_per_measure(sq_err_col, duration_measures, featuresets, out_path, res_path, permuted_path)

    print("English GPT-2 MECO")
    out_path = out_base / 'gpt2' / 'meco' / lang
    res_path = in_results / 'meco_out' / lang / 'outputs'
    permuted_path = in_results / 'meco_out_permuted' / lang / 'outputs_permuted'
    compute_per_measure(sq_err_col, duration_measures, featuresets, out_path, res_path, permuted_path)
    
    in_results = base_path / 'turkish_gpt2_results'
    print("Turkish GPT-2 MECO")
    lang = LANG_NAMES[-1]
    out_path = out_base / 'turkish_gpt2' / 'meco' / lang
    res_path = in_results / 'meco_out' / lang / 'outputs'
    permuted_path = in_results / 'meco_out_permuted' / lang / 'outputs_permuted'
    compute_per_measure(sq_err_col, duration_measures, featuresets, out_path, res_path, permuted_path)

    n_layers = 24
    featuresets = get_featuresets(n_layers)
    in_results = base_path / 'mgpt_results'
    print("English MGPT Provo")
    lang = LANG_NAMES[0]
    out_path = out_base / 'mgpt' / 'provo'
    res_path = in_results / 'provo_out'  / lang / 'outputs'
    permuted_path = in_results / 'provo_out_permuted' / lang / 'outputs_permuted'
    compute_per_measure(sq_err_col, duration_measures, featuresets, out_path, res_path, permuted_path)

    for lang in LANG_NAMES:
        print(f"{lang} MGPT MECO")
        out_path = out_base / 'mgpt' / 'meco' / lang
        res_path = in_results / 'meco_out' / lang / 'outputs'
        permuted_path = in_results / 'meco_out_permuted' / lang / 'outputs_permuted'
        compute_per_measure(sq_err_col, duration_measures, featuresets, out_path, res_path, permuted_path)
    print("Done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, help="Directory for input files")

    args = parser.parse_args()
    start = time()
    fpath = Path(args.input)
    compute_significance(duration_measures, LANG_NAMES, sq_err_col, fpath)
    print("Time:", timedelta(seconds=time()-start))

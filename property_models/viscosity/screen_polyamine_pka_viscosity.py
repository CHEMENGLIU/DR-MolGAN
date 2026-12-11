"""Rank polyamines by maximum site pKa and predicted viscosity."""

# Allow direct execution from any working directory.
from pathlib import Path as _Path
import sys as _sys
_sys.dont_write_bytecode = True
_repository = next(p for p in _Path(__file__).resolve().parents if (p / 'runtime.py').is_file())
_sys.path.insert(0, str(_repository))
from runtime import ROOT as REPO, output_path

from pathlib import Path

# Editable settings: exploratory prioritization, not validated performance cutoffs.
ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / 'outputs/nitrogen_pka/molecules.csv'
OUT = ROOT / 'outputs/pareto'
PKA_MIN = 9.0  # Strictly greater than this value.
PRIORITY_LAYERS = 3  # Retain the first N Pareto layers; 5 gives a broader shortlist.
SENSITIVITY_LAYERS = [1, 2, 3, 4, 5]
FIGURE_SIZE = (14, 10)
DPI = 600
FIGURE_FORMATS = ['png', 'pdf', 'svg']
FONT_FAMILY = 'Arial'
FONT_SIZE = 11
TITLE_SIZE = 13
POINT_SIZE = 40
POINT_ALPHA = 0.75
MAX_DETAIL_MOLECULES = 25
COLORMAP = 'viridis'

import hashlib
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rdkit import Chem


def pareto_layers(pka, viscosity):
    # Each layer contains points not dominated by any remaining point.
    remaining = np.arange(len(pka))
    layers = np.zeros(len(pka), dtype=int)
    layer = 0
    while len(remaining):
        layer += 1
        p, v = pka[remaining], viscosity[remaining]
        front = np.array([not np.any((p >= x) & (v <= y) & ((p > x) | (v < y)))
                          for x, y in zip(p, v)], dtype=bool)
        layers[remaining[front]] = layer
        remaining = remaining[~front]
    return layers


def main():
    if not INPUT_FILE.exists():
        from predict_nitrogen_pka import main as predict
        predict()
    d = pd.read_csv(INPUT_FILE)
    if d.empty or PRIORITY_LAYERS < 1:
        raise ValueError('Input must be nonempty and PRIORITY_LAYERS positive.')
    sites = sorted([c[:-4] for c in d if re.fullmatch(r'N\d+_pka', c)],
                   key=lambda s: int(s[1:]))
    mean = d[[f'{s}_pka' for s in sites]].to_numpy(float)
    std = d[[f'{s}_ensemble_std' for s in sites]].to_numpy(float)
    valid = np.isfinite(mean)
    if not np.array_equal(valid, np.isfinite(std)) or np.any(std[valid] < 0):
        raise ValueError('Check site pKa and ensemble SD values.')
    if not np.array_equal(valid.sum(axis=1), d.n_N_atoms.to_numpy()):
        raise ValueError('Complete predictions for every N are required.')
    np.testing.assert_allclose(np.nanmax(mean, axis=1), d.N_pka_max, atol=1e-7)
    if not np.isfinite(d.predicted_viscosity).all() or (d.predicted_viscosity <= 0).any():
        raise ValueError('Viscosity must be finite and positive.')
    d['canonical_smiles'] = d.smiles.map(lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s)))
    # Use SD of the site with the largest mean, not the largest SD of all sites.
    strongest = np.nanargmax(mean, axis=1)
    d['max_site_ensemble_std'] = std[np.arange(len(d)), strongest]
    d['max_site_label'] = [sites[j] for j in strongest]
    d['strong_site_count'] = (mean > PKA_MIN).sum(axis=1)
    eligible = d.N_pka_max > PKA_MIN
    d['pareto_layer'] = 0  # Zero denotes failure of the initial pKa requirement.
    d.loc[eligible, 'pareto_layer'] = pareto_layers(
        d.loc[eligible, 'N_pka_max'].to_numpy(),
        d.loc[eligible, 'predicted_viscosity'].to_numpy())
    groups = ['First Pareto layer', 'Additional priority', 'Reserve']
    d['priority_candidate'] = eligible & (d.pareto_layer <= PRIORITY_LAYERS)
    d['screening_group'] = np.select([d.pareto_layer == 1, d.priority_candidate],
                                    groups[:2], default=groups[2])
    ranked = d.assign(sort_layer=d.pareto_layer.where(eligible, np.inf)).sort_values(
        ['sort_layer', 'N_pka_max', 'predicted_viscosity'],
        ascending=[True, False, True], kind='stable').drop(columns='sort_layer')
    priority = ranked.loc[ranked.priority_candidate]
    front = ranked.loc[ranked.pareto_layer == 1]
    OUT.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(OUT / 'all_candidates_screened.csv', index=False)
    priority.to_csv(OUT / 'priority_candidates.csv', index=False)
    ranked.loc[~ranked.priority_candidate].to_csv(OUT / 'reserve_candidates.csv', index=False)
    counts = d.screening_group.value_counts().reindex(groups, fill_value=0)
    counts.rename_axis('group').rename('count').to_csv(OUT / 'screening_counts.csv')
    pd.DataFrame([dict(priority_layers=k,
        priority_count=int((eligible & (d.pareto_layer <= k)).sum()))
        for k in SENSITIVITY_LAYERS]).to_csv(OUT / 'layer_sensitivity.csv', index=False)
    d[['N_pka_max', 'predicted_viscosity']].quantile([0, .25, .5, .75, 1]).to_csv(
        OUT / 'distribution_quantiles.csv')
    detail = priority.head(MAX_DETAIL_MOLECULES)
    detail.to_csv(OUT / 'detail_plot_data.csv', index=False)

    plt.rcParams.update({'font.family': FONT_FAMILY, 'font.size': FONT_SIZE,
        'axes.labelweight': 'bold', 'axes.titleweight': 'bold', 'axes.titlesize': TITLE_SIZE,
        'axes.spines.top': False, 'axes.spines.right': False,
        'pdf.fonttype': 42, 'ps.fonttype': 42})
    colors = dict(zip(groups, plt.get_cmap(COLORMAP)([.8, .5, .15])))
    fig, axes = plt.subplots(2, 2, figsize=FIGURE_SIZE, layout='constrained')
    ax = axes[0, 0]
    for g in reversed(groups):
        f = d.loc[d.screening_group == g]
        ax.scatter(f.predicted_viscosity, f.N_pka_max, s=POINT_SIZE,
                   color=colors[g], alpha=POINT_ALPHA, label=f'{g} (n={len(f)})')
    for _, r in front.iterrows():
        ax.annotate(str(r['No.']), (r.predicted_viscosity, r.N_pka_max),
                    xytext=(5, 7), textcoords='offset points', fontsize=10)
    ax.axhline(PKA_MIN, color='gray', ls='--', lw=1)
    ax.set(xlabel='Predicted viscosity (mPa s)', ylabel='Maximum predicted site pKa',
           title='a  Joint basicity-viscosity prioritization')
    ax.legend(fontsize=9, frameon=False)
    ax = axes[0, 1]
    layer_counts = d.loc[eligible].groupby('pareto_layer').size()
    bars = ax.bar(layer_counts.index, layer_counts,
                  color=[colors[groups[1]] if k <= PRIORITY_LAYERS else colors[groups[2]]
                         for k in layer_counts.index])
    ax.bar_label(bars, padding=2, fontsize=8)
    ax.set(xlabel='Pareto layer', ylabel='Number of candidate records',
           title=f'b  First {PRIORITY_LAYERS} layers: {len(priority)} candidates')
    ax.set_xticks(layer_counts.index)
    ax = axes[1, 0]
    bars = ax.barh(groups, counts, color=[colors[g] for g in groups])
    ax.bar_label(bars, padding=5)
    ax.invert_yaxis()
    ax.set(xlabel='Number of candidate records', title='c  Screening groups',
           xlim=(0, max(counts) * 1.18 + 1))
    ax = axes[1, 1]
    ax.errorbar(detail.N_pka_max, np.arange(len(detail)),
                xerr=detail.max_site_ensemble_std, fmt='o', ms=4,
                capsize=2, elinewidth=.8, color=colors[groups[1]])
    ax.set_yticks(range(len(detail)), detail['No.'].astype(str))
    ax.invert_yaxis()
    ax.axvline(PKA_MIN, color='gray', ls='--', lw=1)
    ax.set(xlabel='Maximum site pKa (mean +/- 1 ensemble SD)', ylabel='Molecule ID',
           title=f'd  Priority detail (showing {len(detail)} of {len(priority)})')
    for ax in axes.flat:
        ax.grid(alpha=.12)
        ax.set_axisbelow(True)
    for ext in FIGURE_FORMATS:
        fig.savefig(OUT / f'polyamine_screening.{ext}', dpi=DPI, facecolor='white')
    plt.close(fig)
    audit = dict(input=str(INPUT_FILE), input_sha256=hashlib.sha256(INPUT_FILE.read_bytes()).hexdigest(),
        pka_min=PKA_MIN, priority_layers=PRIORITY_LAYERS,
        objectives=['maximize N_pka_max', 'minimize predicted_viscosity'],
        ad_used=False, sd_used_for_selection=False, viscosity_cutoff=None,
        n_rows=len(d), n_unique_structures=d.canonical_smiles.nunique(),
        priority_count=len(priority), first_layer_ids=front['No.'].tolist())
    (OUT / 'screening_config.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps(audit, indent=2))
    print(f'Outputs saved to: {OUT}')


if __name__ == '__main__':
    main()

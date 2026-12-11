"""Remove molecules with LogWS/LD50 at or below their cutoffs or AD below its cutoff."""

# Allow direct execution from any working directory.
from pathlib import Path as _Path
import sys as _sys
_sys.dont_write_bytecode = True
_repository = next(p for p in _Path(__file__).resolve().parents if (p / 'runtime.py').is_file())
_sys.path.insert(0, str(_repository))
from runtime import ROOT as REPO, output_path

from pathlib import Path

# Editable settings
ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / '2690-smi_OPERA2.9Pred.csv'
OUT = ROOT / 'outputs'
CSV_ENCODING = 'utf-8-sig'
LOGWS_COLUMN = 'LogWS_pred'
CATMOS_COLUMN = 'CATMoS_LD50_pred'
LOGWS_THRESHOLD = 0.4
CATMOS_THRESHOLD = 300.0  # LD50 in mg/kg.
AD_COLUMNS = ['AD_index_WS', 'AD_index_CATMoS']
AD_THRESHOLD = 0.4  # Reject if either endpoint index is below this value; equality passes.
FONT_FAMILY = 'Arial'
FONT_SIZE = 11
TITLE_SIZE = 13
FIGURE_SIZE = (13, 5)
DPI = 600
FIGURE_FORMATS = ['png', 'pdf', 'svg']
COLORMAP = 'viridis'

import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    data = pd.read_csv(INPUT_FILE, encoding=CSV_ENCODING)
    values = data[[LOGWS_COLUMN, CATMOS_COLUMN] + AD_COLUMNS].apply(pd.to_numeric, errors='raise')
    if data.empty or not np.isfinite(values.to_numpy()).all():
        raise ValueError('Input is empty or screening properties contain missing/nonfinite values.')
    fail_ws = values[LOGWS_COLUMN] <= LOGWS_THRESHOLD
    fail_catmos = values[CATMOS_COLUMN] <= CATMOS_THRESHOLD
    fail_ad = (values[AD_COLUMNS] < AD_THRESHOLD).any(axis=1)
    property_removed = fail_ws | fail_catmos
    ad_additional = ~property_removed & fail_ad
    removed = property_removed | fail_ad
    retained = ~removed
    both = fail_ws & fail_catmos
    ws_only = fail_ws & ~fail_catmos
    catmos_only = fail_catmos & ~fail_ws
    result = data.copy()
    result['excluded_logws'] = fail_ws
    result['excluded_catmos'] = fail_catmos
    result['excluded_ad'] = fail_ad
    result['excluded_ad_after_properties'] = ad_additional
    result['retained'] = retained
    result['filter_reason'] = np.select(
        [both, ws_only, catmos_only, ad_additional], ['Both property exclusion rules matched',
        'LogWS at or below threshold', 'CATMoS LD50 at or below threshold',
        'AD index below threshold after property screening'], default='Retained')
    counts = {
        'Input': len(data), 'LogWS rule (including overlap)': int(fail_ws.sum()),
        'CATMoS rule (including overlap)': int(fail_catmos.sum()),
        'AD rule (including overlap)': int(fail_ad.sum()),
        'Retained after properties': int((~property_removed).sum()),
        'Additional AD removals': int(ad_additional.sum()),
        'Both rules': int(both.sum()), 'LogWS only': int(ws_only.sum()),
        'CATMoS only': int(catmos_only.sum()), 'Total removed': int(removed.sum()),
        'Retained': int(retained.sum()),
    }
    assert counts['Total removed'] + counts['Retained'] == len(data)
    assert (counts['LogWS only'] + counts['CATMoS only'] + counts['Both rules']
            + counts['Additional AD removals']) == counts['Total removed']
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / 'all_molecules_with_flags.csv', index=False)
    data.loc[retained].to_csv(OUT / 'retained_molecules.csv', index=False)
    result.loc[removed].to_csv(OUT / 'removed_molecules.csv', index=False)
    summary = pd.DataFrame({'category': list(counts), 'count': list(counts.values())})
    summary['percent_of_input'] = summary['count'] / len(data) * 100
    summary.to_csv(OUT / 'screening_counts.csv', index=False)

    plt.rcParams.update({'font.family': FONT_FAMILY, 'font.size': FONT_SIZE,
        'font.weight': 'bold', 'axes.labelweight': 'bold',
        'axes.titleweight': 'bold', 'axes.titlesize': TITLE_SIZE,
        'axes.spines.top': False, 'axes.spines.right': False,
        'pdf.fonttype': 42, 'ps.fonttype': 42})
    cmap = plt.get_cmap(COLORMAP)
    fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, layout='constrained')
    labels = ['LogWS only', 'CATMoS only', 'Both rules', 'Additional AD removals', 'Retained']
    nums = [counts[label] for label in labels]
    bars = axes[0].barh(labels, nums, color=cmap(np.linspace(0.15, 0.85, len(labels))))
    axes[0].bar_label(bars, labels=[f'{n:,} ({n / len(data):.1%})' for n in nums], padding=5)
    axes[0].set_xlim(0, max(nums) * 1.4 + 1)
    axes[0].invert_yaxis()
    axes[0].set_xlabel('Number of molecules')
    axes[0].set_title('a  Mutually exclusive screening outcomes', pad=14)

    # The second step counts only additional removals, preventing double counting.
    step_labels = ['Input', f'After LogWS\n> {LOGWS_THRESHOLD:g}',
                   f'After CATMoS LD50\n> {CATMOS_THRESHOLD:g} mg/kg',
                   f'After both AD indices\n>= {AD_THRESHOLD:g}']
    remaining = [len(data), int((~fail_ws).sum()), int((~property_removed).sum()), int(retained.sum())]
    bars = axes[1].bar(step_labels, remaining, color=cmap([0.15, 0.4, 0.65, 0.85]), width=0.6)
    axes[1].bar_label(bars, padding=4, fmt='%d')
    for index, number in [(1, int(fail_ws.sum())), (2, int(catmos_only.sum())),
                           (3, int(ad_additional.sum()))]:
        axes[1].text(index, len(data) * 1.15, f'Removed: {number:,}', ha='center', fontsize=10)
    axes[1].set_ylim(0, len(data) * 1.3)
    axes[1].set_ylabel('Remaining molecules')
    axes[1].set_title('b  Sequential screening counts', pad=14)
    for ax in axes:
        ax.set_axisbelow(True)
    for extension in FIGURE_FORMATS:
        fig.savefig(OUT / f'screening_counts.{extension}', dpi=DPI, facecolor='white')
    plt.close(fig)
    config = {'input_file': str(INPUT_FILE),
        'input_sha256': hashlib.sha256(INPUT_FILE.read_bytes()).hexdigest(),
        'logws_column': LOGWS_COLUMN, 'catmos_column': CATMOS_COLUMN,
        'logws_threshold': LOGWS_THRESHOLD, 'catmos_threshold': CATMOS_THRESHOLD,
        'ad_columns': AD_COLUMNS, 'ad_threshold': AD_THRESHOLD,
        'remove_rule': 'LogWS <= threshold OR CATMoS LD50 <= threshold OR any selected AD index < threshold',
        'counts': counts}
    (OUT / 'screening_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    (OUT / 'README.md').write_text(
        '# Threshold filtering\n\n'
        'Remove a molecule if LogWS is at or below its threshold OR CATMoS LD50 is at or below its '
        'threshold. Equality fails both the LogWS and LD50 rules. CATMoS refers '
        'to CATMoS_LD50_pred (mg/kg). Reject if either AD_index_WS or AD_index_CATMoS '
        'is below AD_THRESHOLD; equality passes. '
        'Rows are counted without deduplication. Missing/nonfinite screening values '
        'raise an error rather than being silently retained.\n\n'
        'Individual rule counts overlap. The mutually exclusive plot separates both-rule '
        'property failures, additional AD removals, and final retained rows. Property '
        'failures may also fail AD; the per-rule flags preserve all reasons. The sequential '
        'plot applies LogWS, CATMoS, then AD. Each step reports only additional removals. '
        'These are the requested numerical filters, '
        'not a validated environmental safety classification.\n', encoding='utf-8')
    print(summary.to_string(index=False))
    print(f'Outputs saved to: {OUT}')


if __name__ == '__main__':
    main()

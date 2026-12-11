"""Train a viscosity GBDT using the capacity nested-CV workflow.

Run: python train_viscosity_gbdt.py
Input descriptors are read from CSV; they are not recalculated here.
"""

# Allow direct execution from any working directory.
from pathlib import Path as _Path
import sys as _sys
_sys.dont_write_bytecode = True
_repository = next(p for p in _Path(__file__).resolve().parents if (p / 'runtime.py').is_file())
_sys.path.insert(0, str(_repository))
from runtime import ROOT as REPO, output_path

from pathlib import Path

# --------------------------- User settings ---------------------------
ROOT = Path(__file__).resolve().parent
TRAIN_FILE = ROOT / 'data/viscosity_single_only_with_descriptors_expanded.csv'
CANDIDATE_FILE = ROOT / 'data/class_3_poly_amine_with_descriptors_expanded.csv'
OUTPUT = ROOT / 'outputs/training'
SMILES_COLUMN = 'smiles'
TARGET_COLUMN = 'viscosity (mPa·s)'
TARGET_UNIT = 'mPa s'
CSV_ENCODING = 'auto'

RANDOM_STATE = 18
OUTER_SPLITS = 5

OUTER_REPEATS = 1
INNER_SPLITS = 5
SEARCH_ITERATIONS = 20
N_JOBS = 1
CORRELATION_THRESHOLD = 0.9
SCORING = 'neg_root_mean_squared_error'  # Also: 'neg_root_mean_squared_error', 'r2'.
# Training loss differs from SCORING, the inner-CV model selection metric.
GBDT_PARAMETERS = {
    'model__loss': ['squared_error'],
    'model__n_estimators': [100, 200],
    'model__learning_rate': [0.03, 0.06],
    'model__max_depth': [4, 5],
    'model__min_samples_split': [3, 4],
    'model__min_samples_leaf': [3, 4],
    'model__max_features': [0.6, 0.7],
    'model__subsample': [0.3, 0.4],
}

FEATURES = [
    'MW', 'TPSA', 'LogP', 'HBD', 'HBA', 'n_primary_amine',
    'n_secondary_amine', 'n_tertiary_amine', 'n_alcohol_OH', 'n_ether_O',
    'RotatableBonds', 'RingCount', 'n_cyclic_amine_N',
    'mean_alpha_C_degree', 'max_alpha_C_degree', 'n_NH_amine',
    'mean_beta_C_degree', 'max_beta_C_degree', 'min_amine_ring_size',
    'max_amine_ring_size', 'HeavyAtomCount', 'min_NN_distance',
    'mean_NN_distance', 'min_N_OH_distance', 'mean_N_OH_distance',
    # Topology, molecular shape and surface area
    'BertzCT', 'BalabanJ', 'Chi0', 'Chi1', 'Chi0n', 'Chi1n', 'Chi2n',
    'Chi3n', 'Chi4n', 'Chi0v', 'Chi1v', 'Chi2v', 'Chi3v', 'Chi4v',
    'Kappa1', 'Kappa2', 'Kappa3', 'LabuteASA', 'MolMR', 'FractionCSP3',
    # Surface-area bins
    *[f'SlogP_VSA{i}' for i in range(1, 13)],
    *[f'SMR_VSA{i}' for i in range(1, 11)],
    *[f'PEOE_VSA{i}' for i in range(1, 15)],
    # Partial-charge summaries and site density
    'Gasteiger_heavy_min', 'Gasteiger_heavy_max', 'Gasteiger_heavy_std',
    'Gasteiger_heavy_abs_mean', 'Gasteiger_amine_N_min',
    'Gasteiger_amine_N_max', 'Gasteiger_amine_N_mean',
    'n_N_atoms', 'n_O_atoms', 'amine_sites_per_kg', 'NH_amine_sites_per_kg',
]


AD_NEIGHBORS = 5
AD_QUANTILE = 0.95
FIGURE_SIZE = (12, 8)
FIGURE_DPI = 300
FONT = 'DejaVu Sans'
TRAIN_COLOR = '#2686a5'
TEST_COLOR = '#dd8436'
# ---------------------------------------------------------------------

import hashlib
import json
import platform
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from rdkit import Chem
from scipy.stats import spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, RepeatedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from viscosity_preprocessing import CorrelationFilter


def read_table(path):
    """Keep original columns and text when exporting candidate predictions."""
    encodings = ['utf-8-sig', 'gb18030'] if CSV_ENCODING == 'auto' else [CSV_ENCODING]
    for encoding in encodings:
        try:
            return pd.read_csv(path, encoding=encoding, dtype=str, keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f'Cannot decode {path.name}')


def feature_matrix(frame):
    missing = set(FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f'Missing descriptor columns: {sorted(missing)}')
    numeric = frame[FEATURES].replace('', np.nan).apply(pd.to_numeric, errors='raise')
    if np.isinf(numeric.to_numpy(float)).any():
        raise ValueError('Descriptors contain infinite values.')
    return numeric.to_numpy(float)


def scores(observed, predicted):
    if not len(observed):
        return dict(n=0, R2=np.nan, RMSE=np.nan, MAE=np.nan, Spearman=np.nan)
    nonconstant = len(observed) > 1 and np.ptp(observed) > 0
    rank_ok = nonconstant and np.ptp(predicted) > 0
    return dict(
        n=len(observed),
        R2=r2_score(observed, predicted) if nonconstant else np.nan,
        RMSE=mean_squared_error(observed, predicted) ** 0.5,
        MAE=mean_absolute_error(observed, predicted),
        Spearman=spearmanr(observed, predicted).statistic if rank_ok else np.nan,
    )


def tune(X, y, cv, seed):
    pipeline = Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('variance', VarianceThreshold()),
        ('correlation', CorrelationFilter(CORRELATION_THRESHOLD)),
        ('model', GradientBoostingRegressor(random_state=RANDOM_STATE)),
    ])
    trials = min(SEARCH_ITERATIONS, int(np.prod([len(v) for v in GBDT_PARAMETERS.values()])))
    return RandomizedSearchCV(
        pipeline, GBDT_PARAMETERS, n_iter=trials, scoring=SCORING,
        cv=cv, refit=True, random_state=seed, n_jobs=N_JOBS, error_score='raise',
    ).fit(X, y)


def selected_features(model):
    names = model['impute'].get_feature_names_out(FEATURES)
    names = names[model['variance'].get_support()]
    return names[model['correlation'].keep_].tolist()


def plot_results(folds, parity):
    """Show all outer test folds and both training/test fold metrics."""
    plt.rcParams.update({'font.family': FONT, 'savefig.dpi': FIGURE_DPI})
    fig, axes = plt.subplots(2, 2, figsize=FIGURE_SIZE, constrained_layout=True,
                             gridspec_kw={'height_ratios': [3, 2]})
    test = folds[folds.split == 'test']
    ax = axes[0, 0]
    ax.boxplot(test.R2.dropna(), widths=0.4)
    ax.scatter(np.ones(len(test)), test.R2, color=TEST_COLOR, s=25, zorder=3)
    ax.axhline(0, color='gray', linestyle='--', linewidth=1)
    ax.set(xticks=[], ylabel=r'Test $R^2$', title='Random nested cross-validation')
    ax.text(.03, .03, f'Median test R2: {test.R2.median():.3f}\n'
            f'Median test RMSE: {test.RMSE.median():.4f} {TARGET_UNIT}',
            transform=ax.transAxes, fontsize=9,
            bbox=dict(facecolor='white', alpha=.85, edgecolor='lightgray'))
    ax = axes[0, 1]
    ax.scatter(parity.observed, parity.predicted_mean, s=30, color=TRAIN_COLOR, alpha=.75)
    low = min(parity.observed.min(), parity.predicted_mean.min())
    high = max(parity.observed.max(), parity.predicted_mean.max())
    ax.plot([low, high], [low, high], '--', color='gray')
    ax.set(xlabel=f'Observed viscosity ({TARGET_UNIT})',
           ylabel=f'Mean OOF prediction ({TARGET_UNIT})', title='Out-of-fold predictions')
    for ax, split in zip(axes[1], ['train', 'test']):
        values = folds[folds.split == split]
        cells = [[f'{r.repeat}/{r.outer_fold}', r.n, f'{r.R2:.4f}', f'{r.RMSE:.4f}']
                 for r in values.itertuples()]
        ax.axis('off')
        table = ax.table(cellText=cells,
                         colLabels=['Repeat/Fold', 'n', 'R2', f'RMSE ({TARGET_UNIT})'],
                         cellLoc='center', bbox=[0, 0, 1, .9])
        table.auto_set_font_size(False)
        table.set_fontsize(max(5, min(9, 65 / (len(cells) + 1))))
        ax.set_title(f'{split.title()} scores by outer fold', fontsize=11)
    fig.suptitle('Molecular descriptors + GBDT: viscosity')
    fig.savefig(OUTPUT / 'GBDT_Descriptors_viscosity_performance.png')
    fig.savefig(OUTPUT / 'GBDT_Descriptors_viscosity_performance.svg')
    plt.close(fig)


def main():
    data, candidates = read_table(TRAIN_FILE), read_table(CANDIDATE_FILE)
    X, Xc = feature_matrix(data), feature_matrix(candidates)
    y = pd.to_numeric(data[TARGET_COLUMN], errors='raise').to_numpy(float)
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError('Viscosity labels must be positive and finite.')
    canonical = []
    for text in data[SMILES_COLUMN]:
        mol = Chem.MolFromSmiles(text)
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(f'Invalid training SMILES: {text}')
        canonical.append(Chem.MolToSmiles(mol))
    if len(set(canonical)) != len(data):
        raise ValueError('Resolve duplicate training structures before random CV.')
    if not 2 <= OUTER_SPLITS <= len(data) or OUTER_REPEATS < 1 or INNER_SPLITS < 2:
        raise ValueError('Invalid cross-validation settings.')
    if SEARCH_ITERATIONS < 1 or not 0 < CORRELATION_THRESHOLD <= 1:
        raise ValueError('Invalid search or correlation settings.')
    if not 0 < AD_QUANTILE <= 1 or AD_NEIGHBORS < 1:
        raise ValueError('Invalid applicability-domain settings.')
    outer = list(RepeatedKFold(n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS,
                              random_state=RANDOM_STATE).split(X))
    if min(len(tr) for tr, _ in outer) < INNER_SPLITS:
        raise ValueError('Too few outer-training samples for inner CV.')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fold_metrics, prediction_tables, choices = [], [], []
    for fold, (train, test) in enumerate(outer, 1):
        inner = KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE + fold)
        fitted = tune(X[train], y[train], inner, RANDOM_STATE + fold)
        repeat, outer_fold = (fold - 1) // OUTER_SPLITS + 1, (fold - 1) % OUTER_SPLITS + 1
        names = selected_features(fitted.best_estimator_)
        choices.append(dict(fold=fold, selected_features=names, best_parameters=fitted.best_params_,
                            inner_best_score=fitted.best_score_))
        for split, indices in [('train', train), ('test', test)]:
            predicted = fitted.predict(X[indices])
            fold_metrics.append(dict(fold=fold, repeat=repeat, outer_fold=outer_fold,
                                     split=split, **scores(y[indices], predicted)))
            frame = pd.DataFrame(dict(
                fold=fold, repeat=repeat, outer_fold=outer_fold, split=split,
                row_index=indices, source_csv_row=indices + 2,
                smiles=data[SMILES_COLUMN].iloc[indices].to_numpy(),
                observed=y[indices], predicted=predicted, residual=y[indices] - predicted,
            ))
            prediction_tables.append(frame)
            frame.to_csv(OUTPUT / f'fold_{fold}_{split}_predictions.csv', index=False)
        print(f'Outer fold {fold}/{len(outer)} complete; {len(names)} features retained.', flush=True)

    folds = pd.DataFrame(fold_metrics)
    predictions = pd.concat(prediction_tables, ignore_index=True)
    test_predictions = predictions[predictions.split == 'test'].copy()
    assert test_predictions.groupby('row_index').size().eq(OUTER_REPEATS).all()
    folds.to_csv(OUTPUT / 'fold_metrics.csv', index=False)
    folds[folds.split == 'test'].to_csv(OUTPUT / 'nested_cv_fold_metrics.csv', index=False)
    predictions.to_csv(OUTPUT / 'fold_observed_predicted_viscosity.csv', index=False)
    test_predictions.to_csv(OUTPUT / 'nested_cv_predictions.csv', index=False)
    parity = test_predictions.groupby('row_index', as_index=False).agg(
        observed=('observed', 'first'), predicted_mean=('predicted', 'mean'),
        predicted_std=('predicted', 'std'), n_predictions=('predicted', 'size'))
    parity['smiles'] = data[SMILES_COLUMN].iloc[parity.row_index].to_numpy()
    parity['residual'] = parity.observed - parity.predicted_mean
    parity.to_csv(OUTPUT / 'plot_data_parity_and_residuals.csv', index=False)
    summary = folds[folds.split == 'test'][['R2', 'RMSE', 'MAE', 'Spearman']].agg(['median', 'mean', 'std']).T
    summary.to_csv(OUTPUT / 'model_summary.csv', index_label='metric')
    poly = data[['n_primary_amine', 'n_secondary_amine', 'n_tertiary_amine']].astype(float).sum(axis=1).to_numpy() >= 2
    pooled = []
    for scope, mask in [('all', np.ones(len(parity), bool)), ('polyamines', poly[parity.row_index])]:
        pooled.append(dict(scope=scope, **scores(parity.observed.to_numpy()[mask], parity.predicted_mean.to_numpy()[mask])))
    pd.DataFrame(pooled).to_csv(OUTPUT / 'averaged_oof_metrics.csv', index=False)
    (OUTPUT / 'fold_parameters.json').write_text(json.dumps(choices, indent=2), encoding='utf-8')

    final_cv = KFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    final_search = tune(X, y, final_cv, RANDOM_STATE)
    model = final_search.best_estimator_
    joblib.dump(model, OUTPUT / 'GBDT_Descriptors_viscosity.joblib')
    np.testing.assert_allclose(joblib.load(OUTPUT / 'GBDT_Descriptors_viscosity.joblib').predict(X), model.predict(X))
    names = selected_features(model)
    pd.DataFrame(dict(feature=names, impurity_importance=model['model'].feature_importances_)).to_csv(
        OUTPUT / 'selected_features.csv', index=False)
    pd.DataFrame(model[:-1].transform(X), columns=names).to_csv(OUTPUT / 'filtered_training_features.csv', index=False)
    pd.DataFrame(model[:-1].transform(Xc), columns=names).to_csv(OUTPUT / 'filtered_candidate_features.csv', index=False)

    # Match capacity AD exactly: all input descriptors, independently imputed/scaled.
    # Training kth-neighbor distances include self; candidates use k training neighbors.
    imputer = SimpleImputer(strategy='median').fit(X)
    scaler = StandardScaler().fit(imputer.transform(X))
    train_scaled = scaler.transform(imputer.transform(X))
    candidate_scaled = scaler.transform(imputer.transform(Xc))
    neighbors = NearestNeighbors(n_neighbors=min(AD_NEIGHBORS, len(X))).fit(train_scaled)
    train_distance = neighbors.kneighbors(train_scaled)[0][:, -1]
    threshold = float(np.quantile(train_distance, AD_QUANTILE))
    candidate_output = candidates.copy()
    candidate_output['predicted_viscosity'] = model.predict(Xc)
    candidate_output['prediction_unit'] = TARGET_UNIT
    candidate_output['AD_distance'] = neighbors.kneighbors(candidate_scaled)[0][:, -1]
    candidate_output['AD_threshold'] = threshold
    candidate_output['AD_in_domain'] = (candidate_output.AD_distance <= threshold).astype(int)
    candidate_output.to_csv(OUTPUT / 'candidate_predictions.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(dict(source_csv_row=np.arange(len(X)) + 2, AD_distance=train_distance)).to_csv(
        OUTPUT / 'training_ad_distances.csv', index=False)
    joblib.dump(dict(imputer=imputer, scaler=scaler, neighbors=neighbors, threshold=threshold,
                     features=FEATURES), OUTPUT / 'applicability_domain.joblib')
    metadata = dict(
        features=FEATURES, selected_features=names, target_column=TARGET_COLUMN, target_unit=TARGET_UNIT,
        seed=RANDOM_STATE, outer_splits=OUTER_SPLITS, outer_repeats=OUTER_REPEATS,
        inner_splits=INNER_SPLITS, search_iterations=SEARCH_ITERATIONS, scoring=SCORING,
        gbdt_parameters=GBDT_PARAMETERS, best_parameters=final_search.best_params_,
        correlation_threshold=CORRELATION_THRESHOLD, ad_neighbors=AD_NEIGHBORS,
        ad_quantile=AD_QUANTILE, ad_threshold=threshold, ad_training_includes_self=True,
        versions=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                      numpy=np.__version__, pandas=pd.__version__),
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [TRAIN_FILE, CANDIDATE_FILE, Path(__file__), ROOT / 'viscosity_preprocessing.py']},
    )
    (OUTPUT / 'model_config.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    plot_results(folds, parity)
    report = '# Viscosity GBDT results\n\n'
    report += f'Training rows: {len(data)}. Candidate rows: {len(candidates)}. Initial features: {len(FEATURES)}. Retained final features: {len(names)}.\n\n'
    report += 'Preprocessing and nested CV follow the RF workflow; the estimator is GBDT: median imputation, variance filter, absolute-correlation filter, GBDT; preprocessing and search are fitted inside training folds. All targets use their original scale.\n\n'
    report += summary.to_string() + '\n\nAveraged OOF metrics:\n\n' + pd.DataFrame(pooled).to_string(index=False)
    report += '\n\nRepeated OOF predictions are averaged per molecule before pooled metrics. Fold summaries use individual outer test scores. Train scores are in-sample diagnostics.\n\n'
    report += f'Candidates inside the reference-style AD: {int(candidate_output.AD_in_domain.sum())}/{len(candidates)}. AD is computed on all input features, not the GBDT-selected subset. Training distances include self, exactly as in capacity. This asymmetric convention is a heuristic, not a calibrated prediction interval or guarantee of accuracy.\n\n'
    report += 'Temperature, pressure, composition, and label provenance must be documented. Candidate predictions are exploratory; independent validation remains necessary. No samples were removed because of prediction errors.\n'
    (OUTPUT / 'results_report.md').write_text(report, encoding='utf-8')
    print(summary.round(4).to_string())
    print(pd.DataFrame(pooled).round(4).to_string(index=False))
    print(f'Candidate predictions: {len(candidates)}; inside AD: {int(candidate_output.AD_in_domain.sum())}')
    print(f'Outputs: {OUTPUT}')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args()
    main()

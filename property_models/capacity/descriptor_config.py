"""Editable settings for descriptor-based random-forest models."""
RANDOM_STATE = 42
OUTER_SPLITS = 5
OUTER_REPEATS = 1
INNER_SPLITS = 4
SEARCH_ITERATIONS = 16
N_JOBS = 1
CORRELATION_THRESHOLD = 0.9
QA_RF_PARAMETERS = {
    "model__n_estimators": [100, 200, 300, 400, 500],
    "model__max_depth": [None, 4, 6, 8, 12, 15],
    "model__min_samples_split": [2, 5, 10, 15],
    "model__min_samples_leaf": [1, 2, 4, 6, 8],
    "model__max_features": ["sqrt", 0.1, 0.2, 0.3, 0.4, 0.7, 1.0],
    "model__bootstrap": [True],
}
QC_RF_PARAMETERS = QA_RF_PARAMETERS.copy()

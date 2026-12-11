"""Reusable, import-safe preprocessing components."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CorrelationFilter(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.90):
        self.threshold = threshold

    def fit(self, X, y=None):
        frame = pd.DataFrame(np.asarray(X, dtype=float))
        corr = frame.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool))
        self.keep_ = np.array([
            i for i in range(frame.shape[1])
            if not (upper.iloc[:, i] > self.threshold).any()
        ])
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.keep_]

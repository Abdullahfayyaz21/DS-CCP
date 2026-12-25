"""Baselines and candidate models behind one small interface."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from .config import SEED
from .features import SKEWED


class MeanBaseline(BaseEstimator, RegressorMixin):
    """Mean training PM2.5 of the city."""
    def fit(self, X, y):
        self.m_ = y.groupby(X["city"]).mean()
        return self

    def predict(self, X):
        return X["city"].map(self.m_).to_numpy(float)


class Persistence(BaseEstimator, RegressorMixin):
    """Tomorrow at this hour equals today at this hour."""
    def fit(self, X, y):
        return self

    def predict(self, X):
        return X["pm2_5_lag0"].to_numpy(float)


class PM25Model(BaseEstimator, RegressorMixin):
    """Ridge or gradient boosting on log1p(PM2.5).

    target='level'  : learn log1p(y)                      (Assignment 4 formulation)
    target='change' : learn log1p(y) - log1p(PM2.5 now)   (a correction to persistence)
    """
    def __init__(self, cols, kind="ridge", target="level", alpha=100.0, learning_rate=0.05,
                 max_leaf_nodes=15, min_samples_leaf=50, l2=1.0, max_iter=300):
        self.cols, self.kind, self.target, self.alpha = cols, kind, target, alpha
        self.learning_rate, self.max_leaf_nodes = learning_rate, max_leaf_nodes
        self.min_samples_leaf, self.l2, self.max_iter = min_samples_leaf, l2, max_iter

    def _pipe(self):
        num = [c for c in self.cols if c != "city"]
        skew = [c for c in num if c in SKEWED]
        rest = [c for c in num if c not in SKEWED]
        logt = Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                         ("sc", StandardScaler())])
        steps = [("skew", logt, skew), ("num", StandardScaler(), rest)]
        if "city" in self.cols:
            steps.append(("city", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["city"]))
        if self.kind == "ridge":
            est = Ridge(alpha=self.alpha)
        else:
            est = HistGradientBoostingRegressor(
                learning_rate=self.learning_rate, max_leaf_nodes=self.max_leaf_nodes,
                min_samples_leaf=self.min_samples_leaf, l2_regularization=self.l2,
                max_iter=self.max_iter, early_stopping=False, random_state=SEED)
        return Pipeline([("prep", ColumnTransformer(steps)), ("model", est)])

    def fit(self, X, y):
        t = np.log1p(np.asarray(y, float))
        if self.target == "change":
            t = t - np.log1p(X["pm2_5_lag0"].to_numpy(float))
        self.pipe_ = self._pipe().fit(X[self.cols], t)
        return self

    def predict(self, X):
        p = self.pipe_.predict(X[self.cols])
        if self.target == "change":
            p = p + np.log1p(X["pm2_5_lag0"].to_numpy(float))
        return np.clip(np.expm1(p), 0, None)


GRIDS = {
    "ridge": [dict(alpha=a) for a in (0.1, 1, 10, 100, 1000, 10000)],
    "hgb": [dict(learning_rate=lr, max_leaf_nodes=l, min_samples_leaf=m, max_iter=it)
            for lr, it in ((0.03, 300), (0.03, 600), (0.1, 200)) for l in (8, 15, 31) for m in (50, 200)],
}

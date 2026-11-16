"""Seed-averaged LightGBM model on a (possibly pruned) feature subset.

Lives in its own module so joblib can always unpickle it, whichever script trained it.
It answers the two calls predict.py makes, so nothing downstream changes:
    model.predict(X)                        -> averaged prediction
    model.predict(X, pred_contrib=True)     -> averaged SHAP contributions, expanded back to every column of X
                                               (pruned features get 0), with the base value in the last column
"""
import lightgbm as lgb
import numpy as np


class SeedEnsemble:
    def __init__(self, features, params, n_estimators, seeds=5):
        self.features = list(features)
        self.params = dict(params)
        self.n_estimators = int(n_estimators)
        self.seeds = int(seeds)
        self.models = []

    def fit(self, X, y):
        self.models = [
            lgb.LGBMRegressor(n_estimators=self.n_estimators, random_state=s, **self.params).fit(X[self.features], y)
            for s in range(self.seeds)
        ]
        return self

    def predict(self, X, pred_contrib=False, **kw):
        Xs = X[self.features]
        if not pred_contrib:
            return np.mean([m.predict(Xs) for m in self.models], axis=0)
        sub = np.mean([m.predict(Xs, pred_contrib=True) for m in self.models], axis=0)
        full = np.zeros((len(X), X.shape[1] + 1))
        where = {c: i for i, c in enumerate(X.columns)}
        for j, f in enumerate(self.features):
            full[:, where[f]] = sub[:, j]
        full[:, -1] = sub[:, -1]
        return full
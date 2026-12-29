"""Validate surrogates on held-out configurations, never shuffled fit rows."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold


def validate_surrogate(X, y, configuration_ids, min_configurations=12, seed=42):
    X, y = np.asarray(X, float), np.asarray(y, float)
    groups = np.asarray(configuration_ids)
    unique = np.unique(groups)
    if len(unique) < min_configurations:
        return dict(status="INSUFFICIENT_CONFIGURATIONS", n_configurations=len(unique),
                    required=min_configurations, model=None)
    predictions = np.full(len(y), np.nan)
    baseline = predictions.copy()
    for train, test in GroupKFold(n_splits=min(5, len(unique))).split(X, y, groups):
        model = RandomForestRegressor(n_estimators=128, min_samples_leaf=1, random_state=seed)
        model.fit(X[train], y[train])
        predictions[test] = model.predict(X[test])
        baseline[test] = y[train].mean()
    variance = float(np.var(y))
    if variance <= 1e-15:
        return dict(status="NO_IDENTIFIABLE_VARIATION", model=None)
    r2 = float(r2_score(y, predictions))
    rmse = float(np.sqrt(mean_squared_error(y, predictions)))
    naive = float(np.sqrt(mean_squared_error(y, baseline)))
    correlation = float(spearmanr(y, predictions).statistic)
    accepted = r2 >= .75 and rmse < naive and np.isfinite(correlation)
    final = None
    if accepted:
        final = RandomForestRegressor(n_estimators=128, random_state=seed).fit(X, y)
    return dict(status="VALIDATED_DIAGNOSTIC" if accepted else "POOR_SURROGATE",
                n_configurations=len(unique), r2=r2, rmse=rmse, baseline_rmse=naive,
                spearman=correlation if np.isfinite(correlation) else None, model=final,
                caution="Predictive validation alone does not establish independent sampling or an estimable domain")

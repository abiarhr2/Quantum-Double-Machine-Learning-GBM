"""Complete-case Experiment 10 input validation with training-only learned transforms."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.utils.validation import check_is_fitted


class Finite(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        arr = self.transform_input(X)
        self.n_features_in_ = arr.shape[1]
        return self

    def transform_input(self, X):
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or not np.isfinite(arr).all():
            raise ValueError("Complete finite two-dimensional inputs are required")
        return arr

    def transform(self, X):
        check_is_fitted(self)
        arr = self.transform_input(X)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError("Changed feature dimensions")
        return arr


class RealTrainingPipeline:
    def __init__(self, pipeline, real_rows):
        self.pipeline = pipeline
        self.real_rows = real_rows

    def fit_transform(self, X):
        self.pipeline.fit(X[:self.real_rows])
        return self.pipeline.transform(X)

    def transform(self, X):
        return self.pipeline.transform(X)


def preprocessing(model="pca", real_rows=None):
    if model == "mlp":
        return make_pipeline(Finite(), StandardScaler(), Finite())
    pipeline = make_pipeline(Finite(), StandardScaler(), PCA(n_components=4, svd_solver="full"),
                         MinMaxScaler(feature_range=(-np.pi, np.pi), clip=True), Finite())
    return pipeline if real_rows is None else RealTrainingPipeline(pipeline, real_rows)

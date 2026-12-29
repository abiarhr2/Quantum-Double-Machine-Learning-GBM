"""Historical target definitions and fold-local transformations."""
import ast
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .storage import HOME, fingerprint

PROJECT = HOME.parent
SOURCE = (PROJECT / "Projet_qdml_bootstrap" / "05_QNN_Optimized_Paired_Bootstrap"
          / "05_QNN_Optimized_Paired_Bootstrap.py")
WORKBOOK = PROJECT / "data" / "GBM_GBS.xlsx"


@dataclass
class Data:
    X: np.ndarray
    y: np.ndarray
    d: np.ndarray
    patients: np.ndarray

    def target(self, name):
        return {"g": self.y, "m": self.d}[name]

    def sample(self, idx):
        return Data(self.X[idx], self.y[idx], self.d[idx], self.patients[idx])

    def identity(self):
        import hashlib
        return fingerprint([hashlib.sha256(a.tobytes()).hexdigest()
                            for a in (self.X, self.y, self.d)] + [self.patients.tolist()])


def from_frame(frame, columns):
    frame = frame.rename(columns=str.strip).dropna(subset=["name"])
    patients = frame["name"].astype(str).str.strip()
    if patients.eq("").any() or patients.duplicated().any():
        raise ValueError("Patient names must be nonempty and unique in the source workbook")
    if not frame["Edema"].isin(["Y", "N"]).all():
        raise ValueError("Unexpected edema label")
    return Data(frame[columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float),
                frame["name"].astype(str).str.endswith("GSM").to_numpy(dtype=int),
                (frame["Edema"] == "Y").to_numpy(dtype=int), patients.to_numpy())


def load(path):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8-sig"))
    columns = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "SELECTED_RADIO" for t in n.targets))
    return from_frame(pd.read_excel(path, header=3), columns)


def preprocessing(model):
    if model == "mlp":
        # Experiment 04: the historical MLP expects complete input.
        return StandardScaler()
    if model == "qnn12":
        return make_pipeline(SimpleImputer(strategy="median"),
                             MinMaxScaler(feature_range=(-np.pi, np.pi)))
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         PCA(n_components=4, svd_solver="full"),
                         MinMaxScaler(feature_range=(-np.pi, np.pi), clip=True))

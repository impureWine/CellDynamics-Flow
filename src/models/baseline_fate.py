"""Linear pseudotime and random forest fate baselines."""

from pathlib import Path
from typing import Self

import anndata as ad
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge

from . import FATES, atomic_output, expression, targets


class BaselineFateModel:
    """Predict DPT and four ordered fate probabilities from expression."""

    def __init__(self) -> None:
        """Initialize both estimators."""
        self.time = Ridge(alpha=1.0)
        self.fate = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=2)
        self.genes: list[str] = []

    def fit(self, adata: ad.AnnData) -> Self:
        """Fit both estimators on the supplied training cohort.

        Args:
            adata: Labeled training cells.

        Returns:
            Fitted model.
        """
        self.genes = adata.var_names.tolist()
        x = expression(adata, self.genes)
        t, y = targets(adata)
        self.time.fit(x, t)
        self.fate.fit(x, y)
        return self

    def predict(self, adata: ad.AnnData) -> ad.AnnData:
        """Annotate cells with baseline predictions.

        Args:
            adata: Cohort containing the training genes.

        Returns:
            Input cohort with ordered probabilities and bounded times.
        """
        x = expression(adata, self.genes)
        probs = np.zeros((len(x), len(FATES)), dtype=np.float32)
        probs[:, self.fate.classes_] = self.fate.predict_proba(x)
        adata.obs["pseudotime_pred_baseline"] = self.time.predict(x).clip(0, 1)
        adata.obsm["fate_probs_pred_baseline"] = probs
        return adata

    def save(self, path: Path) -> None:
        """Persist fitted estimators and gene order.

        Args:
            path: Model destination.
        """
        with atomic_output(path) as staged:
            joblib.dump(self, staged)

    @classmethod
    def load(cls, path: Path) -> Self:
        """Restore a trusted local baseline checkpoint.

        Args:
            path: Saved joblib file.

        Returns:
            Fitted model.
        """
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise ValueError("Unexpected baseline checkpoint type.")
        return model

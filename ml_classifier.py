"""
ml_classifier.py — LightGBM (preferred) or XGBoost multiclass classifier.

Training:   IFCClassifier.train(features_df, labels, model_path)
Inference:  IFCClassifier.predict_batch(features_df, indices)
            → list of (predicted_class, confidence, reason)

One vectorised predict_proba() call handles all residuals — no per-element loop.
The top-3 features by (importance × |value|) form the explanation string.
"""
from __future__ import annotations
import os
import pickle
import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.metrics import classification_report, confusion_matrix

log = logging.getLogger(__name__)

try:
    import lightgbm as lgb
    _BACKEND = "lightgbm"
except ImportError:
    try:
        import xgboost as xgb
        _BACKEND = "xgboost"
    except ImportError:
        _BACKEND = None

try:
    from .features import FEATURE_COLUMNS
except ImportError:
    from features import FEATURE_COLUMNS

ML_CONFIDENCE_THRESHOLD = 0.65


class IFCClassifier:

    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.label_encoder = LabelEncoder()
        if model_path and os.path.exists(model_path):
            self.load(model_path)

    # ── Training ──────────────────────────────────────────────────────────────

    def train(
        self,
        features_df: pd.DataFrame,
        labels: list[str],
        model_path: Optional[str] = None,
        groups: Optional[list[str]] = None,
    ) -> dict:
        if _BACKEND is None:
            raise ImportError("pip install lightgbm  # or xgboost")

        X = features_df[FEATURE_COLUMNS].astype(np.float32)
        y = self.label_encoder.fit_transform(labels)

        split_name = "random"
        X_tr = X_val = None
        y_tr = y_val = None
        if groups and len(set(groups)) > 1:
            for seed in range(42, 52):
                splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                tr_idx, val_idx = next(splitter.split(X, y, groups=groups))
                y_tr_cand, y_val_cand = y[tr_idx], y[val_idx]
                if set(np.unique(y_val_cand)).issubset(set(np.unique(y_tr_cand))):
                    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
                    y_tr, y_val = y_tr_cand, y_val_cand
                    split_name = "grouped"
                    break

        if X_tr is None:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            split_name = "random"

        if _BACKEND == "lightgbm":
            self.model = lgb.LGBMClassifier(
                n_estimators=250,
                num_leaves=31,
                max_depth=8,
                learning_rate=0.05,
                min_child_samples=25,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=0.5,
                reg_lambda=2.0,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42,
            )
            self.model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_val, y_val)],
                eval_metric="multi_logloss",
                callbacks=[lgb.early_stopping(30, verbose=False)],
            )
        else:
            self.model = xgb.XGBClassifier(
                n_estimators=250,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.5,
                reg_lambda=2.0,
                use_label_encoder=False,
                eval_metric="mlogloss",
                n_jobs=-1,
                random_state=42,
            )
            self.model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

        y_pred = self.model.predict(X_val)
        report = classification_report(
            y_val,
            y_pred,
            labels=np.arange(len(self.label_encoder.classes_)),
            target_names=self.label_encoder.classes_,
            zero_division=0,
            output_dict=True,
        )
        cm = confusion_matrix(y_val, y_pred, labels=np.arange(len(self.label_encoder.classes_)))
        log.info("ML %s-val accuracy: %.3f", split_name, report.get("accuracy", 0))

        if model_path:
            self.save(model_path)

        return {"report": report, "confusion_matrix": cm.tolist(), "split": split_name}

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_batch(
        self,
        features_df: pd.DataFrame,
        indices: list[int],
    ) -> list[tuple[str, float, str]]:
        if self.model is None:
            raise RuntimeError("Model not loaded.")

        X_df = features_df.iloc[indices][FEATURE_COLUMNS].astype(np.float32)
        proba    = self.model.predict_proba(X_df)
        top_idx  = np.argmax(proba, axis=1)
        top_conf = proba[np.arange(len(proba)), top_idx]
        top_cls  = self.label_encoder.inverse_transform(top_idx)

        try:
            importances = self.model.feature_importances_
        except AttributeError:
            importances = None

        results = []
        for cls, conf, row_x in zip(top_cls, top_conf, X_df.values):
            reason = self._explain(row_x, importances, conf)
            results.append((cls, float(conf), reason))
        return results

    def _explain(self, row_x, importances, confidence: float) -> str:
        if importances is None:
            return f"ML [{_BACKEND}] conf={confidence:.2f}"
        weighted = importances * np.abs(row_x)
        top3 = np.argsort(weighted)[::-1][:3]
        parts = [
            f"{FEATURE_COLUMNS[i]}={row_x[i]:.2g}"
            for i in top3 if weighted[i] > 0
        ]
        sig = ", ".join(parts) or "no dominant feature"
        return f"ML [{_BACKEND}] conf={confidence:.2f}; signals: {sig}"

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "le": self.label_encoder}, f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            d = pickle.load(f)
        self.model         = d["model"]
        self.label_encoder = d["le"]

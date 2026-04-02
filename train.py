"""
train.py - Build benchmark data, train models, and evaluate the pipeline.
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Optional

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit

try:
    from .embedding_knn import EmbeddingKNN
    from .features import extract_features
    from .ml_classifier import IFCClassifier, ML_CONFIDENCE_THRESHOLD
    from .parser import extract_labelled_records
    from .rules import CONFIDENCE_THRESHOLD, apply_rules
except ImportError:
    from embedding_knn import EmbeddingKNN
    from features import extract_features
    from ml_classifier import IFCClassifier, ML_CONFIDENCE_THRESHOLD
    from parser import extract_labelled_records
    from rules import CONFIDENCE_THRESHOLD, apply_rules


log = logging.getLogger(__name__)

DEFAULT_TRAIN_IFC_DIR = "data"
DEFAULT_MODEL_PATH = "models/ifc_lgbm.pkl"
DEFAULT_LIBRARY_PATH = "models/embed_library.pkl"
DEFAULT_REPORT_PATH = "reports/eval.json"


BENCHMARK_CLASS_MAP = {
    "IfcWall": "IfcWall",
    "IfcWallStandardCase": "IfcWall",
    "IfcDoor": "IfcDoor",
    "IfcWindow": "IfcWindow",
    "IfcSlab": "IfcSlab",
    "IfcRoof": "IfcRoof",
    "IfcRamp": "IfcRamp",
    "IfcRampFlight": "IfcRamp",
    "IfcStair": "IfcStair",
    "IfcStairFlight": "IfcStair",
    "IfcRailing": "IfcRailing",
    "IfcMember": "IfcMember",
    "IfcFlowTerminal": "IfcFlowTerminal",
    "IfcFurnishingElement": "IfcFurnishingElement",
}


def _group_key(rec: dict) -> str:
    """
    Use coarse family-style grouping so evaluation holds out related families
    instead of leaking near-duplicates from the same file into train and test.
    """
    raw = (rec.get("type_name") or rec.get("name") or "").lower()
    raw = re.sub(r":\d+$", "", raw)
    raw = re.sub(r"\d+", " ", raw)
    raw = re.sub(r"[_:/,-]+", " ", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw or rec["true_class"]


def build_benchmark(ifc_dir: str) -> tuple[list[dict], list[str], list[str], list[str]]:
    records, labels, groups, source_files = [], [], [], []
    for path in sorted(Path(ifc_dir).glob("**/*.ifc")):
        recs = extract_labelled_records(str(path), BENCHMARK_CLASS_MAP)
        for rec in recs:
            rec["_group_key"] = _group_key(rec)
            rec["_source_file"] = str(path.name)
            records.append(rec)
            labels.append(rec["true_class"])
            groups.append(rec["_group_key"])
            source_files.append(str(path.name))
    log.info("Benchmark: %d elements, %d classes", len(records), len(set(labels)))
    log.info("Class counts: %s", dict(sorted(Counter(labels).items())))
    return records, labels, groups, source_files


def _group_split_indices(
    groups: list[str], test_size: float = 0.2
) -> tuple[list[int], list[int]]:
    idxs = list(range(len(groups)))
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=42)
    tr_idx, te_idx = next(splitter.split(idxs, groups=groups))
    return list(tr_idx), list(te_idx)


def evaluate_pipeline(
    records: list[dict],
    labels: list[str],
    groups: list[str],
    model_path: str,
    source_files: list[str],
) -> dict:
    _, te_idx = _group_split_indices(groups, test_size=0.2)
    test_recs = [records[i] for i in te_idx]
    test_labels = [labels[i] for i in te_idx]
    feats = extract_features(test_recs)

    preds = [None] * len(test_recs)
    unresolved = []

    for i, rr in enumerate(apply_rules(test_recs, feats)):
        if rr and rr.confidence >= CONFIDENCE_THRESHOLD:
            preds[i] = rr.predicted_class
        else:
            unresolved.append(i)

    if unresolved and Path(model_path).exists():
        clf = IFCClassifier(model_path=model_path)
        ml_preds = clf.predict_batch(feats, unresolved)
        still = []
        for idx, (cls, conf, _) in zip(unresolved, ml_preds):
            if conf >= ML_CONFIDENCE_THRESHOLD:
                preds[idx] = cls
            else:
                still.append(idx)
        unresolved = still

    for i in unresolved:
        preds[i] = "IfcBuildingElementProxy"

    ordered_labels = sorted(set(test_labels) | set(preds))
    report = classification_report(
        test_labels,
        preds,
        labels=ordered_labels,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(test_labels, preds, labels=ordered_labels)

    return {
        "evaluation_split": "GroupShuffleSplit by normalized type/name family",
        "accuracy": round(report.get("accuracy", 0), 4),
        "macro_f1": round(report.get("macro avg", {}).get("f1-score", 0), 4),
        "per_class": {
            k: v
            for k, v in report.items()
            if k not in ("accuracy", "macro avg", "weighted avg")
        },
        "confusion_matrix": cm.tolist(),
        "cm_labels": ordered_labels,
        "n_test": len(test_recs),
        "n_source_files": len(set(source_files)),
        "overfitting_warning": (
            "Evaluation uses a single IFC source file; metrics can still be optimistic."
            if len(set(source_files)) < 2
            else None
        ),
    }


def run_training(
    ifc_dir: str,
    model_path: str,
    library_path: str,
    report_path: Optional[str] = None,
) -> None:
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    Path(library_path).parent.mkdir(parents=True, exist_ok=True)

    records, labels, groups, source_files = build_benchmark(ifc_dir)
    if not records:
        log.error("No records found in %s", ifc_dir)
        return

    feats = extract_features(records)

    log.info("Training LightGBM ...")
    clf = IFCClassifier()
    metrics = clf.train(feats, labels, model_path=model_path, groups=groups)
    log.info(
        "  train/val accuracy (%s split): %.3f",
        metrics.get("split", "unknown"),
        metrics["report"].get("accuracy", 0),
    )

    log.info("Building embedding library ...")
    try:
        knn = EmbeddingKNN()
        texts = [r["text_combined"] for r in records]
        knn.build_library(texts, labels, save_path=library_path)
    except Exception as exc:
        log.warning("  embedding library skipped: %s", exc)

    log.info("Evaluating pipeline with grouped holdout ...")
    eval_res = evaluate_pipeline(records, labels, groups, model_path, source_files)
    log.info(
        "  grouped accuracy=%.3f  macro-F1=%.3f",
        eval_res["accuracy"],
        eval_res["macro_f1"],
    )

    if report_path:
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as file:
            json.dump(eval_res, file, indent=2)
        log.info("Report -> %s", report_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run_training(
        DEFAULT_TRAIN_IFC_DIR,
        DEFAULT_MODEL_PATH,
        DEFAULT_LIBRARY_PATH,
        DEFAULT_REPORT_PATH,
    )

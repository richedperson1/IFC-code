"""
orchestrator.py - Main IFC proxy classification pipeline.
"""
from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Optional

try:
    from .parser import parse_ifc_proxies
    from .features import extract_features
    from .rules import apply_rules
    from .ml_classifier import IFCClassifier, ML_CONFIDENCE_THRESHOLD
    from .embedding_knn import EmbeddingKNN, KNN_CONFIDENCE_THRESHOLD
    from .llm_batch import classify_with_llm
except ImportError:
    from parser import parse_ifc_proxies
    from features import extract_features
    from rules import apply_rules
    from ml_classifier import IFCClassifier, ML_CONFIDENCE_THRESHOLD
    from embedding_knn import EmbeddingKNN, KNN_CONFIDENCE_THRESHOLD
    from llm_batch import classify_with_llm

log = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = "models/ifc_lgbm.pkl"
DEFAULT_LIBRARY_PATH = "models/embed_library.pkl"
DEFAULT_IFC_PATH = "data/AdvancedProject.ifc"


def run_pipeline(
    ifc_path: str,
    model_path: str = DEFAULT_MODEL_PATH,
    library_path: str = DEFAULT_LIBRARY_PATH,
    use_llm: bool = True,
    verbose: bool = True,
) -> list[dict]:
    t0 = time.perf_counter()

    log.info("Stage 1: Parsing ...")
    records = parse_ifc_proxies(ifc_path)
    n = len(records)
    if n == 0:
        log.warning("No IfcElementProxy elements found.")
        return []

    log.info("Stage 2: Feature extraction ...")
    features_df = extract_features(records)

    results: list[Optional[dict]] = [None] * n

    log.info("Stage 3: Rule engine ...")
    rule_out = apply_rules(records, features_df)
    rule_res = 0
    for i, rr in enumerate(rule_out):
        if rr:
            results[i] = _make_result(
                records[i], rr.predicted_class, rr.confidence, rr.reason, "rule"
            )
            rule_res += 1
    log.info("  rules resolved %d / %d (%.0f%%)", rule_res, n, 100 * rule_res / n)

    unresolved = [i for i, r in enumerate(results) if r is None]

    if unresolved and Path(model_path).exists():
        log.info("Stage 4: ML on %d ...", len(unresolved))
        clf = IFCClassifier(model_path=model_path)
        ml_preds = clf.predict_batch(features_df, unresolved)
        still, ml_res = [], 0
        for idx, (cls, conf, reason) in zip(unresolved, ml_preds):
            if conf >= ML_CONFIDENCE_THRESHOLD:
                results[idx] = _make_result(records[idx], cls, conf, reason, "ml")
                ml_res += 1
            else:
                still.append(idx)
        log.info("  ML resolved %d, %d remain", ml_res, len(still))
        unresolved = still
    elif unresolved:
        log.warning("  ML model not found at %s; skipping", model_path)

    knn_residual = unresolved
    if unresolved and Path(library_path).exists():
        log.info("Stage 5: Embedding kNN on %d ...", len(unresolved))
        knn = EmbeddingKNN(library_path=library_path)
        texts = [records[i]["text_combined"] for i in unresolved]
        knn_preds = knn.classify_batch(texts)
        knn_residual, knn_res = [], 0
        for idx, (cls, conf, reason) in zip(unresolved, knn_preds):
            if conf >= KNN_CONFIDENCE_THRESHOLD:
                results[idx] = _make_result(records[idx], cls, conf, reason, "knn")
                knn_res += 1
            else:
                knn_residual.append(idx)
        log.info("  kNN resolved %d, %d remain", knn_res, len(knn_residual))

    llm_cap = max(1, int(0.05 * n))
    llm_targets = knn_residual[:llm_cap]
    if llm_targets and use_llm:
        log.info("Stage 6: LLM on %d elements ...", len(llm_targets))
        llm_recs = [records[i] for i in llm_targets]
        llm_map = classify_with_llm(llm_recs)
        for idx in llm_targets:
            eid = records[idx]["element_id"]
            cls, conf, reason = llm_map.get(
                eid, ("IfcBuildingElementProxy", 0.30, "LLM fallback")
            )
            results[idx] = _make_result(records[idx], cls, conf, reason, "llm")

    for i, result in enumerate(results):
        if result is None:
            results[i] = _make_result(
                records[i],
                "IfcBuildingElementProxy",
                0.25,
                "No signal sufficient for classification",
                "fallback",
            )

    elapsed = time.perf_counter() - t0
    log.info("Done: %d elements in %.1fs (%.0f el/s)", n, elapsed, n / elapsed)
    if verbose:
        _print_summary(results, elapsed)  # type: ignore[arg-type]

    return results  # type: ignore[return-value]


def _make_result(rec, cls, conf, reason, tier) -> dict:
    return {
        "element_id": rec["element_id"],
        "name": rec.get("name", ""),
        "predicted_class": cls,
        "confidence": round(float(conf), 4),
        "reason": reason,
        "tier": tier,
    }


def _print_summary(results: list[dict], elapsed: float) -> None:
    from collections import Counter

    tiers = Counter(r["tier"] for r in results)
    classes = Counter(r["predicted_class"] for r in results)
    print(f"\n{'-' * 55}")
    print(f"  IFC Proxy Classifier - {len(results)} elements in {elapsed:.1f}s")
    print("\n  Tier breakdown:")
    for tier, count in sorted(tiers.items()):
        print(f"    {tier:<12} {count:>6}  ({100 * count / len(results):.1f}%)")
    print("\n  Top predicted classes:")
    for cls, count in classes.most_common(10):
        print(f"    {cls:<42} {count:>6}  ({100 * count / len(results):.1f}%)")
    print(f"{'-' * 55}\n")


def save_results(results: list[dict], out_path: str) -> None:
    path = Path(out_path)
    if path.suffix == ".json":
        with open(path, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=2, ensure_ascii=False)
        log.info("Saved %d rows to %s", len(results), out_path)
        return

    if not results:
        log.warning("No results to save to %s", out_path)
        return

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    log.info("Saved %d rows to %s", len(results), out_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    res = run_pipeline(
        ifc_path=DEFAULT_IFC_PATH,
        model_path=DEFAULT_MODEL_PATH,
        library_path=DEFAULT_LIBRARY_PATH,
        use_llm=True,
    )
    save_results(res, "output.csv")

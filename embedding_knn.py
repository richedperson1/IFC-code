"""
embedding_knn.py — Sentence-transformer embedding + cosine kNN (Stage 5).

For elements that rules + ML cannot confidently classify, embed text_combined
with all-MiniLM-L6-v2 (22 MB, CPU) and search a pre-built reference library.

Build library once:
    knn = EmbeddingKNN()
    knn.build_library(texts, labels, save_path="models/embed_library.pkl")

Inference:
    knn = EmbeddingKNN(library_path="models/embed_library.pkl")
    results = knn.classify_batch(texts)   # [(class, conf, reason), ...]
"""
from __future__ import annotations
import os
import pickle
import logging
from typing import Optional

import numpy as np

log = logging.getLogger(__name__)

try:
    from sentence_transformers import SentenceTransformer
    _ST_OK = True
except ImportError:
    _ST_OK = False

try:
    import faiss
    _FAISS_OK = True
except ImportError:
    _FAISS_OK = False

EMBED_MODEL = "all-MiniLM-L6-v2"
KNN_K = 5
KNN_CONFIDENCE_THRESHOLD = 0.50


class EmbeddingKNN:

    def __init__(self, library_path: Optional[str] = None):
        self.model = None
        self.index = None
        self.library_labels: list[str] = []

        if library_path and os.path.exists(library_path):
            self.load(library_path)

    def _ensure_model(self) -> None:
        if self.model is None:
            if not _ST_OK:
                raise ImportError("pip install sentence-transformers")
            self.model = SentenceTransformer(EMBED_MODEL)

    # ── Library ───────────────────────────────────────────────────────────────

    def build_library(
        self,
        texts: list[str],
        labels: list[str],
        save_path: Optional[str] = None,
    ) -> None:
        self._ensure_model()
        embs = self.model.encode(
            texts, batch_size=256,
            show_progress_bar=True,
            normalize_embeddings=True,
        ).astype(np.float32)
        self.library_labels = labels
        self._build_index(embs)
        if save_path:
            self.save(save_path, embs)

    def _build_index(self, embs: np.ndarray) -> None:
        if _FAISS_OK:
            idx = faiss.IndexFlatIP(embs.shape[1])
            idx.add(embs)
            self.index = ("faiss", idx)
        else:
            self.index = ("numpy", embs)

    # ── Inference ─────────────────────────────────────────────────────────────

    def classify_batch(self, texts: list[str]) -> list[tuple[str, float, str]]:
        self._ensure_model()
        if self.index is None:
            raise RuntimeError("Library not built. Call build_library() or load().")

        qembs = self.model.encode(
            texts, batch_size=128, normalize_embeddings=True
        ).astype(np.float32)

        sims, neighbor_labels = self._search(qembs, KNN_K)
        results = []
        for text, row_sims, row_labels in zip(texts, sims, neighbor_labels):
            from collections import Counter
            vote = Counter(row_labels)
            best_cls, best_cnt = vote.most_common(1)[0]
            win_sims = [s for s, l in zip(row_sims, row_labels) if l == best_cls]
            conf = float(np.mean(win_sims)) * (best_cnt / KNN_K)
            reason = (
                f"kNN({KNN_K}) vote={best_cnt}/{KNN_K} "
                f"mean_cos={float(np.mean(win_sims)):.3f} "
                f"text='{text[:50]}'"
            )
            results.append((best_cls, conf, reason))
        return results

    def _search(self, q: np.ndarray, k: int):
        kind, idx = self.index
        if kind == "faiss":
            sims_np, idxs_np = idx.search(q, k)
        else:
            dots = q @ idx.T
            idxs_np = np.argsort(-dots, axis=1)[:, :k]
            sims_np = np.take_along_axis(dots, idxs_np, axis=1)

        all_sims, all_labels = [], []
        for row_idx, row_sim in zip(idxs_np.tolist(), sims_np.tolist()):
            all_labels.append([self.library_labels[i] for i in row_idx])
            all_sims.append(row_sim)
        return all_sims, all_labels

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str, embs: np.ndarray) -> None:
        with open(path, "wb") as f:
            pickle.dump({"labels": self.library_labels, "embeddings": embs}, f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            d = pickle.load(f)
        self.library_labels = d["labels"]
        self._build_index(d["embeddings"])

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    BANK_MATRIX_PATH,
    CATALOG_PATH,
    RETRIEVAL_DUP_COSINE,
    DENSE_EMBEDDINGS_PATH,
    DENSE_MODEL_NAME,
    RETRIEVAL_BM25_TF_PATH,
    RETRIEVAL_BM25_VECTORIZER_PATH,
    RETRIEVAL_TFIDF_MATRIX_PATH,
    RETRIEVAL_TFIDF_VECTORIZER_PATH,
    VECTORIZER_PATH,
)
from src.features import load_tfidf_artifacts


class QuestionRetriever:

    def __init__(
        self,
        tfidf_matrix: csr_matrix,
        vectorizer: TfidfVectorizer,
        metadata_df: pd.DataFrame,
        retrieval_tfidf_matrix: csr_matrix | None = None,
        retrieval_vectorizer: TfidfVectorizer | None = None,
        bm25_tf_matrix: csr_matrix | None = None,
        bm25_vectorizer: CountVectorizer | None = None,
        dense_embeddings: np.ndarray | None = None,
        dense_model=None,
    ) -> None:
        self.tfidf_matrix = tfidf_matrix.tocsr()
        self.vectorizer = vectorizer
        self.metadata_df = metadata_df.reset_index(drop=True)

        if self.tfidf_matrix.shape[0] != len(self.metadata_df):
            raise ValueError(
                f"Jumlah baris matriks TF-IDF ({self.tfidf_matrix.shape[0]}) "
                f"tidak cocok dengan metadata ({len(self.metadata_df)})."
            )

        self.retrieval_tfidf_matrix = (
            retrieval_tfidf_matrix.tocsr() if retrieval_tfidf_matrix is not None else self.tfidf_matrix
        )
        self.retrieval_vectorizer = (
            retrieval_vectorizer if retrieval_vectorizer is not None else self.vectorizer
        )

        self.bm25_tf_matrix = bm25_tf_matrix.tocsr() if bm25_tf_matrix is not None else None
        self.bm25_vectorizer = bm25_vectorizer
        self.dense_embeddings = (
            np.asarray(dense_embeddings, dtype=np.float32) if dense_embeddings is not None else None
        )
        self.dense_model = dense_model

        self._course_labels = self.metadata_df["course_label"].to_numpy()
        self._rumpun_labels = self.metadata_df["rumpun"].to_numpy() if "rumpun" in self.metadata_df else None
        self._ids = self.metadata_df["sample_id"].to_numpy()

        if self.bm25_tf_matrix is not None and self.bm25_vectorizer is not None:
            self._bm25_dl = np.asarray(self.bm25_tf_matrix.sum(axis=1)).ravel().astype(np.float64)
            self._bm25_avgdl = float(np.mean(self._bm25_dl)) if self._bm25_dl.size > 0 else 1.0
            df = np.bincount(
                self.bm25_tf_matrix.indices,
                minlength=self.bm25_tf_matrix.shape[1],
            ).astype(np.float64)
            n_docs = float(self.bm25_tf_matrix.shape[0])
            self._bm25_idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            self._bm25_vocab = self.bm25_vectorizer.vocabulary_
            self._bm25_analyzer = self.bm25_vectorizer.build_analyzer()
        else:
            self._bm25_dl = None
            self._bm25_avgdl = 1.0
            self._bm25_idf = None
            self._bm25_vocab = {}
            self._bm25_analyzer = None

    @classmethod
    def from_artifacts(
        cls,
        matrix_path: Path = BANK_MATRIX_PATH,
        vectorizer_path: Path = VECTORIZER_PATH,
        metadata_path: Path = CATALOG_PATH,
        load_v2_indices: bool = True,
        load_dense: bool = False,
        dense_model_name: str = DENSE_MODEL_NAME,
        device: str | None = None,
    ) -> "QuestionRetriever":
        vectorizer, tfidf_matrix = load_tfidf_artifacts(
            vectorizer_path=vectorizer_path,
            matrix_path=matrix_path,
        )
        metadata_df = pd.read_parquet(metadata_path)

        ret_mat, ret_vec = None, None
        bm25_mat, bm25_vec = None, None
        dense_emb, dense_model = None, None

        if load_v2_indices:
            if RETRIEVAL_TFIDF_MATRIX_PATH.exists() and RETRIEVAL_TFIDF_VECTORIZER_PATH.exists():
                ret_vec, ret_mat = load_tfidf_artifacts(
                    vectorizer_path=RETRIEVAL_TFIDF_VECTORIZER_PATH,
                    matrix_path=RETRIEVAL_TFIDF_MATRIX_PATH,
                )
            if RETRIEVAL_BM25_TF_PATH.exists() and RETRIEVAL_BM25_VECTORIZER_PATH.exists():
                bm25_vec = joblib.load(RETRIEVAL_BM25_VECTORIZER_PATH)
                bm25_mat = load_npz(RETRIEVAL_BM25_TF_PATH).tocsr()

        if load_dense and DENSE_EMBEDDINGS_PATH.exists():
            # Dense E5 is an ablation only; imported lazily so the app never needs torch.
            import torch
            from sentence_transformers import SentenceTransformer

            dense_emb = np.load(DENSE_EMBEDDINGS_PATH).astype(np.float32)
            target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            dense_model = SentenceTransformer(dense_model_name, device=target_device)

        return cls(
            tfidf_matrix=tfidf_matrix,
            vectorizer=vectorizer,
            metadata_df=metadata_df,
            retrieval_tfidf_matrix=ret_mat,
            retrieval_vectorizer=ret_vec,
            bm25_tf_matrix=bm25_mat,
            bm25_vectorizer=bm25_vec,
            dense_embeddings=dense_emb,
            dense_model=dense_model,
        )

    def warmup_dense(self) -> None:
        if self.dense_model is not None:
            self.encode_query("pemanasan algoritma struktur data")

    def encode_query(self, query_text: str) -> np.ndarray:
        if self.dense_model is None:
            raise RuntimeError("Model dense embedding belum dimuat.")
        vec = self.dense_model.encode(
            [f"query: {query_text}"],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return np.asarray(vec, dtype=np.float32)

    @staticmethod
    def _csr_bytes(mat: csr_matrix | None) -> int:
        if mat is None:
            return 0
        return int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)

    def memory_usage_bytes(self) -> int:
        return self._csr_bytes(self.tfidf_matrix)

    def memory_report(self) -> dict:
        report = {
            "baseline_tfidf_shape": list(self.tfidf_matrix.shape),
            "baseline_tfidf_nnz": int(self.tfidf_matrix.nnz),
            "baseline_tfidf_ram_kb": round(self._csr_bytes(self.tfidf_matrix) / 1024.0, 2),
            "baseline_tfidf_disk_kb": round(BANK_MATRIX_PATH.stat().st_size / 1024.0, 2)
            if BANK_MATRIX_PATH.exists()
            else 0.0,
            "tuned_tfidf_ram_kb": round(self._csr_bytes(self.retrieval_tfidf_matrix) / 1024.0, 2),
            "tuned_tfidf_disk_kb": round(RETRIEVAL_TFIDF_MATRIX_PATH.stat().st_size / 1024.0, 2)
            if RETRIEVAL_TFIDF_MATRIX_PATH.exists()
            else 0.0,
            "bm25_ram_kb": round(self._csr_bytes(self.bm25_tf_matrix) / 1024.0, 2),
            "bm25_disk_kb": round(RETRIEVAL_BM25_TF_PATH.stat().st_size / 1024.0, 2)
            if RETRIEVAL_BM25_TF_PATH.exists()
            else 0.0,
            "dense_shape": list(self.dense_embeddings.shape) if self.dense_embeddings is not None else None,
            "dense_ram_kb": round(self.dense_embeddings.nbytes / 1024.0, 2)
            if self.dense_embeddings is not None
            else 0.0,
            "dense_disk_kb": round(DENSE_EMBEDDINGS_PATH.stat().st_size / 1024.0, 2)
            if DENSE_EMBEDDINGS_PATH.exists()
            else 0.0,
        }
        report["total_hybrid_ram_kb"] = round(
            report["tuned_tfidf_ram_kb"] + report["bm25_ram_kb"] + report["dense_ram_kb"],
            2,
        )
        return report

    def _score_bm25(
        self,
        query_text: str,
        candidate_indices: np.ndarray,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> np.ndarray:
        if self.bm25_tf_matrix is None or self._bm25_analyzer is None:
            raise RuntimeError("Matriks BM25 belum tersedia.")

        tokens = self._bm25_analyzer(query_text)
        term_ids = [self._bm25_vocab[t] for t in tokens if t in self._bm25_vocab]
        if not term_ids:
            return np.zeros(len(candidate_indices), dtype=np.float64)

        cols, q_counts = np.unique(term_ids, return_counts=True)
        sub = self.bm25_tf_matrix[candidate_indices][:, cols].toarray().astype(np.float64)
        dl = self._bm25_dl[candidate_indices][:, None]
        norm_dl = 1.0 - b + b * (dl / max(1e-9, self._bm25_avgdl))
        denom = np.maximum(sub + k1 * norm_dl, 1e-9)
        tf_part = (sub * (k1 + 1.0)) / denom
        scores = (tf_part * self._bm25_idf[cols][None, :] * q_counts[None, :]).sum(axis=1)
        return scores

    @staticmethod
    def _ranks_desc(scores: np.ndarray) -> np.ndarray:
        order = np.argsort(-scores, kind="mergesort")
        ranks = np.empty_like(order, dtype=np.float64)
        ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
        return ranks

    def search(
        self,
        query_text: str,
        subject_filter: str | None = None,
        top_k: int = 5,
        mode: str = "tfidf_tuned",
        course_weights: dict[str, float] | None = None,
        exclude_exact_match: bool = True,
        exact_match_threshold: float = RETRIEVAL_DUP_COSINE,
        rumpun_filter: str | None = None,
        exclude_ids: set[str] | None = None,
        rrf_k: int = 60,
        query_dense_vec: np.ndarray | None = None,
    ) -> list[dict]:
        if top_k <= 0:
            return []

        valid_modes = {"tfidf_raw", "tfidf_tuned", "bm25", "dense", "hybrid"}
        if mode not in valid_modes:
            raise ValueError(f"Mode retrieval '{mode}' tidak valid. Pilih dari: {sorted(valid_modes)}")

        if course_weights:
            allowed_courses = list(course_weights.keys())
            mask = np.isin(self._course_labels, allowed_courses)
        elif subject_filter is not None:
            mask = self._course_labels == subject_filter
        elif rumpun_filter is not None and self._rumpun_labels is not None:
            mask = self._rumpun_labels == rumpun_filter
        else:
            mask = np.ones(self.tfidf_matrix.shape[0], dtype=bool)
        if exclude_ids:
            mask &= ~np.isin(self._ids, list(exclude_ids))

        candidate_indices = np.flatnonzero(mask)
        if candidate_indices.size == 0:
            return []

        # raw classifier-space scores (char n-grams, slow) only when that mode is requested
        raw_scores: np.ndarray | None = None
        if mode == "tfidf_raw":
            q_raw = self.vectorizer.transform([query_text])
            raw_scores = (self.tfidf_matrix[candidate_indices] @ q_raw.T).toarray().ravel()

        tuned_scores: np.ndarray | None = None
        bm25_scores: np.ndarray | None = None
        dense_scores: np.ndarray | None = None
        rrf_scores: np.ndarray | None = None

        # tuned (word, stopword-aware) cosine is cheap: always computed, also used for the duplicate filter
        q_tuned = self.retrieval_vectorizer.transform([query_text])
        tuned_scores = (self.retrieval_tfidf_matrix[candidate_indices] @ q_tuned.T).toarray().ravel()

        if mode in {"bm25", "hybrid"}:
            bm25_scores = self._score_bm25(query_text, candidate_indices)

        if mode in {"dense", "hybrid"}:
            if self.dense_embeddings is None:
                raise RuntimeError("Embedding dense belum tersedia untuk mode dense/hybrid.")
            q_dense = query_dense_vec if query_dense_vec is not None else self.encode_query(query_text)
            dense_scores = (self.dense_embeddings[candidate_indices] @ q_dense).astype(np.float64)

        if mode == "tfidf_raw":
            rank_scores = raw_scores.copy()
            display_scores = raw_scores
        elif mode == "tfidf_tuned":
            assert tuned_scores is not None
            rank_scores = tuned_scores.copy()
            display_scores = tuned_scores
        elif mode == "bm25":
            assert bm25_scores is not None
            rank_scores = bm25_scores.copy()
            display_scores = bm25_scores
        elif mode == "dense":
            assert dense_scores is not None
            rank_scores = np.maximum(0.0, dense_scores)
            display_scores = dense_scores
        else: 
            assert bm25_scores is not None and dense_scores is not None and tuned_scores is not None
            sparse_for_rank = bm25_scores + 1e-4 * tuned_scores
            rank_sparse = self._ranks_desc(sparse_for_rank)
            rank_dense = self._ranks_desc(dense_scores)
            rrf_scores = (0.40 / (rrf_k + rank_sparse)) + (0.60 / (rrf_k + rank_dense))
            rank_scores = rrf_scores.copy()
            display_scores = 0.35 * tuned_scores + 0.65 * np.maximum(0.0, dense_scores)

        if course_weights:
            cand_courses = self._course_labels[candidate_indices]
            prior_mult = 0.85 + 0.15 * np.array(
                [float(course_weights.get(lbl, 0.0)) for lbl in cand_courses],
                dtype=np.float64,
            )
            rank_scores = rank_scores * prior_mult

        order = np.argsort(rank_scores)[::-1]
        results: list[dict] = []
        for local_idx in order:
            if exclude_exact_match and float(tuned_scores[local_idx]) >= exact_match_threshold:
                continue  # (near-)identical to the query: not a useful "similar" item

            row_idx = int(candidate_indices[local_idx])
            row = self.metadata_df.iloc[row_idx]
            sparse_val = float(tuned_scores[local_idx])
            results.append(
                {
                    "rank": len(results) + 1,
                    "similarity_score": round(float(display_scores[local_idx]), 4),
                    "sparse_score": round(sparse_val, 4),
                    "bm25_score": round(float(bm25_scores[local_idx]), 4) if bm25_scores is not None else None,
                    "dense_score": round(float(dense_scores[local_idx]), 4) if dense_scores is not None else None,
                    "rrf_score": round(float(rrf_scores[local_idx]), 6) if rrf_scores is not None else None,
                    "sample_id": str(row["sample_id"]),
                    "dataset_source": str(row.get("dataset_source", "global_mmlu_id")),
                    "subject": str(row["subject"]),
                    "course_label": str(row["course_label"]),
                    "rumpun": str(row.get("rumpun", "")),
                    "origin": str(row.get("origin", "")),
                    "license": str(row.get("license", "")),
                    "question": str(row["question"]),
                    "options": {
                        "A": str(row["option_a"]),
                        "B": str(row["option_b"]),
                        "C": str(row["option_c"]),
                        "D": str(row["option_d"]),
                    },
                    "answer": str(row["answer"]),
                    "kunci_diverifikasi": bool(row.get("kunci_diverifikasi", False)),
                }
            )
            if len(results) >= top_k:
                break

        return results

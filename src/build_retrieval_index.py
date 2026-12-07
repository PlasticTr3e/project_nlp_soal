import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    ARTIFACTS_DIR,
    DENSE_EMBEDDINGS_PATH,
    DENSE_MODEL_NAME,
    RETRIEVAL_BM25_TF_PATH,
    RETRIEVAL_BM25_VECTORIZER_PATH,
    RETRIEVAL_TFIDF_MATRIX_PATH,
    RETRIEVAL_TFIDF_VECTORIZER_PATH,
    TRAIN_REF_PATH,
)
from src.features import (
    build_bm25_vectorizer,
    build_retrieval_tfidf_vectorizer,
    fit_transform_and_save,
)


def _csr_ram_bytes(mat) -> int:
    return int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)


def run_build_retrieval_index() -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    train_ref_df = pd.read_parquet(TRAIN_REF_PATH)
    texts = train_ref_df["full_text"].tolist()

    print(f"[RetrievalIndex] Membangun indeks retrieval untuk {len(texts)} soal bank referensi")

    ret_vec, ret_mat = fit_transform_and_save(
        texts,
        vectorizer_path=RETRIEVAL_TFIDF_VECTORIZER_PATH,
        matrix_path=RETRIEVAL_TFIDF_MATRIX_PATH,
        vectorizer=build_retrieval_tfidf_vectorizer(),
    )

    bm25_vec, bm25_tf = fit_transform_and_save(
        texts,
        vectorizer_path=RETRIEVAL_BM25_VECTORIZER_PATH,
        matrix_path=RETRIEVAL_BM25_TF_PATH,
        vectorizer=build_bm25_vectorizer(),
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    dense_model = SentenceTransformer(DENSE_MODEL_NAME, device=device)
    passages = [f"passage: {t}" for t in texts]
    embeddings = dense_model.encode(
        passages,
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)
    encode_sec = time.perf_counter() - t0
    np.save(DENSE_EMBEDDINGS_PATH, embeddings)

    summary = {
        "num_bank_samples": int(len(texts)),
        "tuned_tfidf_vocab": int(len(ret_vec.vocabulary_)),
        "tuned_tfidf_shape": [int(ret_mat.shape[0]), int(ret_mat.shape[1])],
        "tuned_tfidf_npz_kb": round(RETRIEVAL_TFIDF_MATRIX_PATH.stat().st_size / 1024.0, 2),
        "tuned_tfidf_ram_kb": round(_csr_ram_bytes(ret_mat) / 1024.0, 2),
        "bm25_vocab": int(len(bm25_vec.vocabulary_)),
        "bm25_npz_kb": round(RETRIEVAL_BM25_TF_PATH.stat().st_size / 1024.0, 2),
        "bm25_ram_kb": round(_csr_ram_bytes(bm25_tf) / 1024.0, 2),
        "dense_model": DENSE_MODEL_NAME,
        "dense_shape": [int(embeddings.shape[0]), int(embeddings.shape[1])],
        "dense_dtype": str(embeddings.dtype),
        "dense_npy_kb": round(DENSE_EMBEDDINGS_PATH.stat().st_size / 1024.0, 2),
        "dense_ram_kb": round(float(embeddings.nbytes) / 1024.0, 2),
        "dense_encode_sec": round(float(encode_sec), 2),
    }

    print("[RetrievalIndex] Pembangunan indeks selesai:")
    print(
        f"  - Tuned TF-IDF CSR : shape={tuple(summary['tuned_tfidf_shape'])}, "
        f"disk={summary['tuned_tfidf_npz_kb']:.2f} KB, RAM={summary['tuned_tfidf_ram_kb']:.2f} KB"
    )
    print(
        f"  - BM25 TF CSR      : vocab={summary['bm25_vocab']}, "
        f"disk={summary['bm25_npz_kb']:.2f} KB, RAM={summary['bm25_ram_kb']:.2f} KB"
    )
    print(
        f"  - Dense E5-small   : shape={tuple(summary['dense_shape'])}, dtype={summary['dense_dtype']}, "
        f"disk={summary['dense_npy_kb']:.2f} KB, RAM={summary['dense_ram_kb']:.2f} KB (encode={summary['dense_encode_sec']:.2f}s)"
    )

    return summary


if __name__ == "__main__":
    run_build_retrieval_index()

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import save_npz

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    ARTIFACTS_DIR,
    BANK_MATRIX_PATH,
    CATALOG_PATH,
    VECTORIZER_PATH,
    DENSE_EMBEDDINGS_PATH,
    DENSE_MODEL_NAME,
    RETRIEVAL_BM25_TF_PATH,
    RETRIEVAL_BM25_VECTORIZER_PATH,
    RETRIEVAL_TFIDF_MATRIX_PATH,
    RETRIEVAL_TFIDF_VECTORIZER_PATH,
)
from src.features import (
    build_bm25_vectorizer,
    build_retrieval_tfidf_vectorizer,
    fit_transform_and_save,
)


def _csr_ram_bytes(mat) -> int:
    return int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)


def run_build_retrieval_index(with_dense: bool = True) -> dict:
    """Index the CATALOG (train + val + test_terj). The app uses the tuned TF-IDF view (cosine);
    raw classifier-space TF-IDF, BM25 and dense E5 are built for the retrieval ablation only."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    catalog = pd.read_parquet(CATALOG_PATH)
    texts = catalog["full_text"].tolist()

    print(f"[RetrievalIndex] Membangun indeks untuk katalog {len(texts)} soal")

    # classifier-space view (no refit: reuse the vectorizer trained on train only)
    clf_vec = joblib.load(VECTORIZER_PATH)
    save_npz(BANK_MATRIX_PATH, clf_vec.transform(texts).tocsr(), compressed=True)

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

    embeddings, encode_sec = None, 0.0
    if with_dense:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError:
            print("[RetrievalIndex] sentence-transformers tidak terpasang: indeks dense (ablasi) dilewati.")
            with_dense = False
    if with_dense:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        t0 = time.perf_counter()
        dense_model = SentenceTransformer(DENSE_MODEL_NAME, device=device)
        passages = [f"passage: {t}" for t in texts]
        embeddings = dense_model.encode(
            passages, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False,
        ).astype(np.float32)
        encode_sec = time.perf_counter() - t0
        np.save(DENSE_EMBEDDINGS_PATH, embeddings)
    elif DENSE_EMBEDDINGS_PATH.exists():
        DENSE_EMBEDDINGS_PATH.unlink()  # never keep a stale dense index from an older catalog

    summary = {
        "num_catalog": int(len(texts)),
        "tuned_tfidf_vocab": int(len(ret_vec.vocabulary_)),
        "tuned_tfidf_ram_kb": round(_csr_ram_bytes(ret_mat) / 1024.0, 2),
        "bm25_vocab": int(len(bm25_vec.vocabulary_)),
        "bm25_ram_kb": round(_csr_ram_bytes(bm25_tf) / 1024.0, 2),
        "dense_model": DENSE_MODEL_NAME if embeddings is not None else None,
        "dense_shape": list(embeddings.shape) if embeddings is not None else None,
        "dense_encode_sec": round(float(encode_sec), 2),
    }
    print(f"[RetrievalIndex] Selesai: {summary}")
    return summary


if __name__ == "__main__":
    run_build_retrieval_index()

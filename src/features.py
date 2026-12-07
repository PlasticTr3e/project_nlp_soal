import sys
from pathlib import Path
from typing import Iterable

import joblib
from scipy.sparse import csr_matrix, load_npz, save_npz
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ARTIFACTS_DIR, BANK_MATRIX_PATH, VECTORIZER_PATH

INDONESIAN_EXAM_STOPWORDS: list[str] = sorted(
    {
        "ada",
        "adalah",
        "agar",
        "akan",
        "anda",
        "antara",
        "apa",
        "apakah",
        "atas",
        "bagi",
        "bagaimana",
        "bahwa",
        "bawah",
        "berapa",
        "berapakah",
        "berikut",
        "berikutnya",
        "bisa",
        "dalam",
        "dapat",
        "dari",
        "dengan",
        "di",
        "dibawah",
        "diberikan",
        "digunakan",
        "dimana",
        "hal",
        "harus",
        "ini",
        "itu",
        "jawaban",
        "juga",
        "karena",
        "ke",
        "ketika",
        "kita",
        "lebih",
        "mana",
        "manakah",
        "memiliki",
        "mempunyai",
        "mengapa",
        "menggunakan",
        "mereka",
        "merupakan",
        "misalkan",
        "oleh",
        "opsi",
        "pada",
        "paling",
        "pernyataan",
        "pertimbangkan",
        "pilihan",
        "saat",
        "sangat",
        "sebagai",
        "sebuah",
        "secara",
        "sedang",
        "sehingga",
        "seorang",
        "serta",
        "siapa",
        "suatu",
        "sudah",
        "telah",
        "tentukan",
        "terjadi",
        "tersebut",
        "untuk",
        "yakni",
        "yaitu",
        "yang",
    }
)


def build_tfidf_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=15000,
        strip_accents="unicode",
    )


def build_retrieval_tfidf_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=20000,
        strip_accents="unicode",
        stop_words=INDONESIAN_EXAM_STOPWORDS,
        max_df=0.85,
        min_df=2,
    )


def build_bm25_vectorizer() -> CountVectorizer:
    return CountVectorizer(
        ngram_range=(1, 2),
        max_features=20000,
        strip_accents="unicode",
        stop_words=INDONESIAN_EXAM_STOPWORDS,
        max_df=0.85,
        min_df=2,
    )


def fit_transform_and_save(
    texts: Iterable[str],
    vectorizer_path: Path = VECTORIZER_PATH,
    matrix_path: Path = BANK_MATRIX_PATH,
    vectorizer: TfidfVectorizer | CountVectorizer | None = None,
) -> tuple[TfidfVectorizer | CountVectorizer, csr_matrix]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if vectorizer is None:
        vectorizer = build_tfidf_vectorizer()
    matrix = vectorizer.fit_transform(list(texts)).tocsr()

    joblib.dump(vectorizer, vectorizer_path)
    save_npz(matrix_path, matrix, compressed=True)
    return vectorizer, matrix


def load_tfidf_artifacts(
    vectorizer_path: Path = VECTORIZER_PATH,
    matrix_path: Path = BANK_MATRIX_PATH,
) -> tuple[TfidfVectorizer, csr_matrix]:
    vectorizer = joblib.load(vectorizer_path)
    tfidf_matrix = load_npz(matrix_path).tocsr()
    return vectorizer, tfidf_matrix

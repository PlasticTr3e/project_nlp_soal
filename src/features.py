import re
import sys
import unicodedata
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


def normalize_text(text: str) -> str:
    """Same normalization everywhere (train, eval, app): NFKC, lowercase, collapse whitespace.
    No stemming and no stopword removal for the classifier (the SVM learns which tokens matter)."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return re.sub(r"\s+", " ", text).strip()


def build_full_text(question: str, a: str, b: str, c: str, d: str) -> str:
    """Model input = question stem + the four options (domain terms often live in the options)."""
    parts = [str(question).strip()]
    for letter, opt in zip("ABCD", (a, b, c, d)):
        opt = "" if opt is None else str(opt).strip()
        if opt and opt.lower() != "nan":
            parts.append(f"{letter}. {opt}")
    return normalize_text("\n".join(parts))


def build_tfidf_vectorizer(
    analyzer: str = "word",
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 1,
) -> TfidfVectorizer:
    """Classifier vectorizer. analyzer/ngram/min_df are chosen on the validation set (train_svm.py)."""
    return TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=tuple(ngram_range),
        min_df=min_df,
        sublinear_tf=True,
        strip_accents="unicode",
        lowercase=True,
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

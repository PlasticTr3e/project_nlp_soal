"""Inference pipeline used by the app: calibrated SVM + two-tier decision + TF-IDF cosine retrieval.

No IndoBERT, no torch: IndoBERT is a paper-only comparator (see train_indobert.py / evaluate.py).
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import load_npz

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    BANK_MATRIX_PATH,
    CATALOG_PATH,
    COURSE_TO_RUMPUN,
    RUMPUN_LABELS,
    SVM_MODEL_PATH,
    SVM_TRAIN_MATRIX_PATH,
    TAU_SVM_PATH,
    TOP_K,
    VECTORIZER_PATH,
)
from src.decision import STATUS_COURSE, STATUS_RUMPUN, putuskan, rumpun_proba
from src.features import normalize_text
from src.retriever import QuestionRetriever

APP_RETRIEVAL_MODE = "tfidf_tuned"   # TF-IDF (stopword-aware, fit on catalog) + cosine


class ExamQuestionPipeline:
    def __init__(self) -> None:
        self.vectorizer = joblib.load(VECTORIZER_PATH)
        self.svm_model = joblib.load(SVM_MODEL_PATH)
        self.classes = np.asarray(self.svm_model.classes_)
        self.tau = json.loads(TAU_SVM_PATH.read_text())
        self.train_matrix = load_npz(SVM_TRAIN_MATRIX_PATH).tocsr()
        self.retriever = QuestionRetriever.from_artifacts(
            matrix_path=BANK_MATRIX_PATH, vectorizer_path=VECTORIZER_PATH,
            metadata_path=CATALOG_PATH, load_v2_indices=True, load_dense=False,
        )
        self.catalog = self.retriever.metadata_df

    def classify(self, question_text: str) -> dict:
        t0 = time.perf_counter()
        text = normalize_text(question_text)
        X = self.vectorizer.transform([text])
        proba = self.svm_model.predict_proba(X)
        max_sim = np.asarray((X @ self.train_matrix.T).max(axis=1).todense()).ravel()
        decision = putuskan(proba, self.classes, self.tau["tau_course"], self.tau["tau_rumpun"],
                            max_sim, self.tau.get("sim_gate"))[0]
        rp = rumpun_proba(proba, self.classes)[0]
        order = np.argsort(-proba[0])[:3]
        decision.update({
            "top3_courses": [{"course": str(self.classes[i]), "rumpun": COURSE_TO_RUMPUN[str(self.classes[i])],
                              "probability": float(proba[0, i])} for i in order],
            "rumpun_probabilities": {r: float(p) for r, p in sorted(zip(RUMPUN_LABELS, rp), key=lambda x: -x[1])},
            "max_similarity_to_train": float(max_sim[0]),
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
        })
        return decision

    def similar(self, question_text: str, course: str | None = None, rumpun: str | None = None,
                top_k: int = TOP_K, exclude_ids: set[str] | None = None) -> list[dict]:
        return self.retriever.search(
            normalize_text(question_text), subject_filter=course, rumpun_filter=rumpun,
            top_k=top_k, mode=APP_RETRIEVAL_MODE, exclude_ids=exclude_ids,
        )

    def predict_and_retrieve(self, question_text: str, top_k: int = TOP_K) -> dict:
        dec = self.classify(question_text)
        t0 = time.perf_counter()
        if dec["status"] == STATUS_COURSE:
            hits = self.similar(question_text, course=dec["course"], top_k=top_k)
        elif dec["status"] == STATUS_RUMPUN:
            hits = self.similar(question_text, rumpun=dec["rumpun"], top_k=top_k)
        else:
            hits = self.similar(question_text, top_k=top_k)
        dec["similar_questions"] = hits
        dec["retrieval_latency_ms"] = (time.perf_counter() - t0) * 1000.0
        return dec

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    BANK_MATRIX_PATH,
    DEFAULT_THRESHOLD,
    ID2LABEL,
    INDOBERT_MODEL_DIR,
    LOW_SIM_DENSE_THRESHOLD,
    LOW_SIM_SPARSE_THRESHOLD,
    SOFT_FILTER_THRESHOLD,
    SVM_MODEL_PATH,
    TRAIN_REF_PATH,
    VECTORIZER_PATH,
)
from src.retriever import QuestionRetriever


class ExamQuestionPipeline:

    def __init__(
        self,
        vectorizer_path: Path = VECTORIZER_PATH,
        svm_model_path: Path = SVM_MODEL_PATH,
        matrix_path: Path = BANK_MATRIX_PATH,
        metadata_path: Path = TRAIN_REF_PATH,
        indobert_dir: Path = INDOBERT_MODEL_DIR,
        device: str | None = None,
        load_dense: bool = True,
    ) -> None:
        self.vectorizer = joblib.load(vectorizer_path)
        self.svm_model = joblib.load(svm_model_path)

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.retriever = QuestionRetriever.from_artifacts(
            matrix_path=matrix_path,
            vectorizer_path=vectorizer_path,
            metadata_path=metadata_path,
            load_v2_indices=True,
            load_dense=load_dense,
            device=self.device,
        )

        self.indobert_tokenizer = AutoTokenizer.from_pretrained(str(indobert_dir))
        self.indobert_model = AutoModelForSequenceClassification.from_pretrained(str(indobert_dir))
        self.indobert_model.to(self.device)
        self.indobert_model.eval()

    def _resolve_id2label(self, pred_id: int) -> str:
        config_map = getattr(self.indobert_model.config, "id2label", None) or {}
        if pred_id in config_map:
            return str(config_map[pred_id])
        if str(pred_id) in config_map:
            return str(config_map[str(pred_id)])
        return ID2LABEL[pred_id]

    def warmup(self) -> None:
        dummy_text = "Contoh pemanasan pipeline algoritma struktur data A. O(1) B. O(n) C. O(log n) D. O(n^2)"
        self.predict_svm(dummy_text)
        self.predict_indobert(dummy_text)
        self.retriever.warmup_dense()
        self.retriever.search(dummy_text, top_k=1, mode="tfidf_raw")

    def predict_svm_proba(self, question_text: str) -> tuple[str, float, dict[str, float], float]:
        t0 = time.perf_counter()
        X_query = self.vectorizer.transform([question_text])
        probs = self.svm_model.predict_proba(X_query)[0]
        best_idx = int(np.argmax(probs))
        label = str(self.svm_model.classes_[best_idx])
        confidence = float(probs[best_idx])
        proba_dict = {str(c): float(p) for c, p in zip(self.svm_model.classes_, probs)}
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return label, confidence, proba_dict, latency_ms

    def predict_svm(self, question_text: str) -> tuple[str, float, float]:
        label, confidence, _, latency_ms = self.predict_svm_proba(question_text)
        return label, confidence, latency_ms

    def predict_indobert_proba(self, question_text: str) -> tuple[str, float, dict[str, float], float]:
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        inputs = self.indobert_tokenizer(
            question_text,
            max_length=256,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.indobert_model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()

        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        best_idx = int(np.argmax(probs))
        label = self._resolve_id2label(best_idx)
        confidence = float(probs[best_idx])
        proba_dict = {self._resolve_id2label(i): float(p) for i, p in enumerate(probs)}
        return label, confidence, proba_dict, latency_ms

    def predict_indobert(self, question_text: str) -> tuple[str, float, float]:
        label, confidence, _, latency_ms = self.predict_indobert_proba(question_text)
        return label, confidence, latency_ms

    def predict_and_retrieve(
        self,
        question_text: str,
        top_k: int = 3,
        threshold: float = DEFAULT_THRESHOLD,
        retrieval_mode: str = "hybrid",
        soft_filter_threshold: float = SOFT_FILTER_THRESHOLD,
    ) -> dict:
        svm_label, svm_conf, svm_proba, svm_latency_ms = self.predict_svm_proba(question_text)

        if svm_conf >= threshold:
            predicted_label = svm_label
            confidence = svm_conf
            proba_dict = svm_proba
            model_used = "LinearSVM"
            cls_latency_ms = svm_latency_ms
        else:
            bert_label, bert_conf, bert_proba, bert_latency_ms = self.predict_indobert_proba(question_text)
            predicted_label = bert_label
            confidence = bert_conf
            proba_dict = bert_proba
            model_used = "IndoBERT_Fallback"
            cls_latency_ms = svm_latency_ms + bert_latency_ms

        top2 = sorted(proba_dict.items(), key=lambda item: item[1], reverse=True)[:2]

        if confidence >= soft_filter_threshold or len(top2) < 2:
            subject_filter = predicted_label
            course_weights = None
            filter_mode = "hard_top1"
        else:
            denom = max(1e-9, top2[0][1] + top2[1][1])
            course_weights = {c: p / denom for c, p in top2}
            subject_filter = None
            filter_mode = "soft_top2"

        t_ret0 = time.perf_counter()
        similar_questions = self.retriever.search(
            question_text,
            subject_filter=subject_filter,
            course_weights=course_weights,
            top_k=top_k,
            mode=retrieval_mode,
        )
        ret_latency_ms = (time.perf_counter() - t_ret0) * 1000.0

        if not similar_questions:
            low_similarity_warning = True
        else:
            top1 = similar_questions[0]
            if retrieval_mode in {"hybrid", "dense"} and top1.get("dense_score") is not None:
                low_similarity_warning = (
                    float(top1["sparse_score"]) < LOW_SIM_SPARSE_THRESHOLD
                    and float(top1["dense_score"]) < LOW_SIM_DENSE_THRESHOLD
                )
            else:
                low_similarity_warning = float(top1["similarity_score"]) < LOW_SIM_SPARSE_THRESHOLD

        return {
            "predicted_course": predicted_label,
            "confidence": round(float(confidence), 4),
            "model_used": model_used,
            "retrieval_mode": retrieval_mode,
            "filter_mode": filter_mode,
            "top2_courses": [
                {"course": c, "probability": round(float(p), 4)} for c, p in top2
            ],
            "low_similarity_warning": bool(low_similarity_warning),
            "classification_latency_ms": round(float(cls_latency_ms), 3),
            "retrieval_latency_ms": round(float(ret_latency_ms), 3),
            "similar_questions": similar_questions,
        }

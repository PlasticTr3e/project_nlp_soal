import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    ARTIFACTS_DIR,
    CONFUSION_MATRIX_FIG_PATH,
    COURSE_LABELS,
    DEFAULT_THRESHOLD,
    EVAL_REPORT_PATH,
    RETRIEVAL_COMPARISON_FIG_PATH,
    SOFT_FILTER_THRESHOLD,
    TEST_EVAL_PATH,
    THRESHOLDS_TO_EVAL,
)
from src.pipeline import ExamQuestionPipeline

QUALITATIVE_DEMO_QUESTIONS: list[dict[str, str]] = [
    {
        "expected_course": "Algoritma, Struktur Data & Teori Komputasi",
        "title": "Kompleksitas Waktu & Struktur Data (Binary Heap / Dijkstra)",
        "text": (
            "Dalam implementasi algoritma Dijkstra untuk mencari lintasan terpendek pada graf berbobot non-negatif "
            "dengan V simpul dan E sisi menggunakan Binary Min-Heap sebagai priority queue, "
            "berapakah kompleksitas waktu asimtotiknya? "
            "A. O(V^2) "
            "B. O((V + E) log V) "
            "C. O(V * E) "
            "D. O(E log E + V^2)"
        ),
    },
    {
        "expected_course": "Keamanan Siber & Jaringan",
        "title": "Kriptografi & Keamanan Jaringan (TLS / Serangan MITM)",
        "text": (
            "Protokol TLS menggunakan kombinasi kriptografi asimetris dan simetris pada fase handshake. "
            "Mekanisme apa yang paling efektif untuk mencegah serangan Man-in-the-Middle (MITM) pada pertukaran kunci publik server? "
            "A. Menggunakan mode ECB pada AES "
            "B. Memverifikasi sertifikat digital X.509 yang ditandatangani oleh Certificate Authority (CA) terpercaya "
            "C. Memperbesar ukuran buffer TCP window "
            "D. Menonaktifkan DNSSEC dan menggunakan HTTP biasa"
        ),
    },
    {
        "expected_course": "Kecerdasan Buatan & Machine Learning",
        "title": "Regularisasi & Evaluasi Model Machine Learning",
        "text": (
            "Ketika melatih model regresi linier dengan banyak fitur yang saling berkorelasi tinggi, "
            "kita ingin menekan koefisien agar tidak meledak sekaligus melakukan seleksi fitur otomatis menjadi nol. "
            "Teknik regularisasi manakah yang paling sesuai? "
            "A. Regularisasi L1 (Lasso) "
            "B. Regularisasi L2 (Ridge) "
            "C. Batch Normalization saja "
            "D. K-Means Clustering"
        ),
    },
    {
        "expected_course": "Matematika Diskrit & Logika",
        "title": "Logika Predikat & Teori Grup",
        "text": (
            "Diberikan himpunan bilangan bulat modulo 7 tanpa nol, yaitu Z_7^* = {1, 2, 3, 4, 5, 6}, "
            "dengan operasi perkalian modulo 7. Manakah pernyataan yang benar mengenai struktur aljabar (Z_7^*, x)? "
            "A. Bukan merupakan grup karena tidak memiliki elemen identitas "
            "B. Merupakan grup siklik berorde 6 dengan generator 3 "
            "C. Tidak memenuhi sifat asosiatif "
            "D. Elemen 2 tidak memiliki invers perkalian modulo 7"
        ),
    },
    {
        "expected_course": "Sistem Digital & Arsitektur Komputer",
        "title": "Rangkaian Logika Sekuensial & Gerbang Digital (Flip-Flop JK / NAND)",
        "text": (
            "Dalam perancangan rangkaian logika sekuensial sinkron, sebuah flip-flop JK diberi masukan J = 1 dan K = 1 "
            "pada saat pulsa clock aktif bekerja. Kondisi keluaran Q berikutnya serta fungsi gerbang NAND sebagai "
            "komponen pembangun rangkaian tersebut adalah: "
            "A. Keluaran Q menjadi 0 (reset) dan NAND hanya membentuk gerbang OR "
            "B. Keluaran Q mengalami toggle (berubah ke komplemennya Q') dan gerbang NAND bersifat universal "
            "C. Keluaran Q berada dalam kondisi terlarang (invalid) seperti kait SR berbasis NOR "
            "D. Keluaran Q tetap bertahan (no change) dan rangkaian menjadi penguat operasional"
        ),
    },
]

PARAPHRASE_STRESS_QUESTIONS: list[dict[str, str]] = [
    {
        "expected_course": "Algoritma, Struktur Data & Teori Komputasi",
        "title": "Parafrase Binary Search vs Quicksort",
        "text": "Bagaimana kecepatan eksekusi pencarian biner dibandingkan pengurutan cepat saat data sudah terurut?",
    },
    {
        "expected_course": "Keamanan Siber & Jaringan",
        "title": "Parafrase MITM / Peladen Web",
        "text": "Bagaimana cara kerja penyadapan lalu lintas komunikasi terenkripsi antara klien dan peladen web?",
    },
    {
        "expected_course": "Kecerdasan Buatan & Machine Learning",
        "title": "Parafrase Overfitting Jaringan Saraf",
        "text": "Mengapa model jaringan saraf tiruan terlalu menghafal data latih namun gagal saat diuji pada data baru?",
    },
    {
        "expected_course": "Matematika Diskrit & Logika",
        "title": "Parafrase Kontraposisi Logika",
        "text": "Apakah pernyataan jika hujan maka jalan basah ekuivalen secara logis dengan kontraposisinya?",
    },
]


def _compute_cls_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
    }


def _short_label(name: str) -> str:
    mapping = {
        "Algoritma, Struktur Data & Teori Komputasi": "Algo & Teori",
        "Keamanan Siber & Jaringan": "Keamanan Siber",
        "Kecerdasan Buatan & Machine Learning": "AI & ML",
        "Matematika Diskrit & Logika": "MatDisk & Logika",
        "Sistem Digital & Arsitektur Komputer": "SisDig & Arsikom",
    }
    return mapping.get(name, name)


def _save_confusion_matrices_figure(
    y_true: np.ndarray,
    preds_map: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    short_names = [_short_label(c) for c in COURSE_LABELS]
    fig, axes = plt.subplots(1, len(preds_map), figsize=(18, 5.2), dpi=150)
    if len(preds_map) == 1:
        axes = [axes]

    for ax, (title, y_pred) in zip(axes, preds_map.items()):
        cm = confusion_matrix(y_true, y_pred, labels=COURSE_LABELS)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=short_names,
            yticklabels=short_names,
            ax=ax,
        )
        macro_f1 = f1_score(y_true, y_pred, average="macro")
        ax.set_title(f"{title}\n(Macro F1 = {macro_f1:.4f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        ax.tick_params(axis="x", rotation=30)
        ax.tick_params(axis="y", rotation=0)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _save_retrieval_comparison_figure(ablation_rows: list[dict], output_path: Path) -> None:
    df = pd.DataFrame(ablation_rows)
    x = np.arange(len(df))
    width = 0.26

    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=150)
    b1 = ax.bar(x - width, df["course_hit_at_3"], width, label="Course Hit@3 (End-to-End)", color="#1f77b4")
    b2 = ax.bar(x, df["sub_subject_consistency_at_3"], width, label="Sub-Subject Consistency@3", color="#2ca02c")
    b3 = ax.bar(x + width, df["sub_subject_consistency_at_5"], width, label="Sub-Subject Consistency@5", color="#ff7f0e")

    ax.set_ylim(0.75, 1.04)
    ax.set_ylabel("Skor")
    ax.set_title("Perbandingan Strategi Retrieval In-Memory pada Test Set (End-to-End Hybrid Classifier)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(df["strategy"], rotation=18, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _top_confused_pairs(cm: np.ndarray, labels: list[str], top_n: int = 5) -> list[dict]:
    pairs = []
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    {
                        "actual": labels[i],
                        "predicted": labels[j],
                        "count": int(cm[i, j]),
                    }
                )
    pairs.sort(key=lambda x: x["count"], reverse=True)
    return pairs[:top_n]


def _evaluate_retrieval_ablation(
    pipeline: ExamQuestionPipeline,
    test_df: pd.DataFrame,
    hybrid_probas: list[dict[str, float]],
    hybrid_preds: np.ndarray,
    hybrid_confs: np.ndarray,
) -> tuple[list[dict], dict]:
    queries = test_df["full_text"].tolist()
    true_subjects = test_df["subject"].tolist()
    true_courses = test_df["course_label"].tolist()

    strategies = [
        {"name": "TF-IDF Baseline (Hard)", "mode": "tfidf_raw", "soft": False},
        {"name": "TF-IDF Tuned + Stopword (Hard)", "mode": "tfidf_tuned", "soft": False},
        {"name": "Okapi BM25 CSR (Hard)", "mode": "bm25", "soft": False},
        {"name": "Dense E5-small (Hard)", "mode": "dense", "soft": False},
        {"name": "Hybrid BM25+E5 RRF (Hard)", "mode": "hybrid", "soft": False},
        {"name": "Hybrid BM25+E5 RRF (Soft Top-2)", "mode": "hybrid", "soft": True},
    ]

    ablation_rows: list[dict] = []
    for strat in strategies:
        c3_all: list[float] = []
        c5_all: list[float] = []
        course_hit3_all: list[float] = []
        c3_matdisk: list[float] = []
        c5_matdisk: list[float] = []
        c3_algo: list[float] = []
        latencies_ms: list[float] = []

        for q_text, q_subj, q_course, pred_course, conf, proba in zip(
            queries, true_subjects, true_courses, hybrid_preds, hybrid_confs, hybrid_probas
        ):
            if strat["soft"] and conf < SOFT_FILTER_THRESHOLD:
                top2 = sorted(proba.items(), key=lambda x: x[1], reverse=True)[:2]
                denom = max(1e-9, top2[0][1] + top2[1][1])
                c_weights = {c: p / denom for c, p in top2}
                s_filter = None
            else:
                c_weights = None
                s_filter = pred_course

            t0 = time.perf_counter()
            hits = pipeline.retriever.search(
                q_text,
                subject_filter=s_filter,
                course_weights=c_weights,
                top_k=5,
                mode=strat["mode"],
                exclude_exact_match=True,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            hit_subjects = [h["subject"] for h in hits]
            hit_courses = [h["course_label"] for h in hits]
            s3 = float(np.mean([s == q_subj for s in hit_subjects[:3]])) if hit_subjects[:3] else 0.0
            s5 = float(np.mean([s == q_subj for s in hit_subjects[:5]])) if hit_subjects[:5] else 0.0
            ch3 = float(np.mean([c == q_course for c in hit_courses[:3]])) if hit_courses[:3] else 0.0

            c3_all.append(s3)
            c5_all.append(s5)
            course_hit3_all.append(ch3)

            if q_course == "Matematika Diskrit & Logika":
                c3_matdisk.append(s3)
                c5_matdisk.append(s5)
            if q_course == "Algoritma, Struktur Data & Teori Komputasi":
                c3_algo.append(s3)

        ablation_rows.append(
            {
                "strategy": strat["name"],
                "course_hit_at_3": round(float(np.mean(course_hit3_all)), 4),
                "sub_subject_consistency_at_3": round(float(np.mean(c3_all)), 4),
                "sub_subject_consistency_at_5": round(float(np.mean(c5_all)), 4),
                "matdisk_consistency_at_3": round(float(np.mean(c3_matdisk)), 4) if c3_matdisk else 0.0,
                "matdisk_consistency_at_5": round(float(np.mean(c5_matdisk)), 4) if c5_matdisk else 0.0,
                "algo_consistency_at_3": round(float(np.mean(c3_algo)), 4) if c3_algo else 0.0,
                "avg_latency_ms": round(float(np.mean(latencies_ms)), 3),
                "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3),
            }
        )

    # Oracle upper bound untuk Hybrid vs TF-IDF Baseline
    oracle_summary: dict[str, dict] = {}
    for mode_key in ("tfidf_raw", "hybrid"):
        oc3, oc5 = [], []
        for q_text, q_subj, q_course in zip(queries, true_subjects, true_courses):
            hits = pipeline.retriever.search(q_text, subject_filter=q_course, top_k=5, mode=mode_key)
            hs = [h["subject"] for h in hits]
            oc3.append(float(np.mean([s == q_subj for s in hs[:3]])) if hs[:3] else 0.0)
            oc5.append(float(np.mean([s == q_subj for s in hs[:5]])) if hs[:5] else 0.0)
        oracle_summary[mode_key] = {
            "sub_subject_consistency_at_3": round(float(np.mean(oc3)), 4),
            "sub_subject_consistency_at_5": round(float(np.mean(oc5)), 4),
        }

    return ablation_rows, {
        "oracle_upper_bound": oracle_summary,
        "memory_report": pipeline.retriever.memory_report(),
        "num_queries": len(queries),
    }


def _run_paraphrase_stress_test(pipeline: ExamQuestionPipeline) -> list[dict]:
    stress_results: list[dict] = []
    for item in PARAPHRASE_STRESS_QUESTIONS:
        base_out = pipeline.predict_and_retrieve(
            item["text"],
            top_k=2,
            threshold=DEFAULT_THRESHOLD,
            retrieval_mode="tfidf_raw",
            soft_filter_threshold=0.0,
        )
        hyb_out = pipeline.predict_and_retrieve(
            item["text"],
            top_k=2,
            threshold=DEFAULT_THRESHOLD,
            retrieval_mode="hybrid",
            soft_filter_threshold=SOFT_FILTER_THRESHOLD,
        )
        stress_results.append(
            {
                "title": item["title"],
                "expected_course": item["expected_course"],
                "query_text": item["text"],
                "tfidf_raw": base_out,
                "hybrid_soft": hyb_out,
            }
        )
    return stress_results


def run_evaluation() -> dict:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    test_df = pd.read_parquet(TEST_EVAL_PATH).reset_index(drop=True)
    y_true = test_df["course_label"].to_numpy()

    pipeline = ExamQuestionPipeline(load_dense=True)
    pipeline.warmup()

    svm_preds: list[str] = []
    svm_confs: list[float] = []
    svm_probas: list[dict[str, float]] = []
    svm_lats: list[float] = []

    bert_preds: list[str] = []
    bert_confs: list[float] = []
    bert_probas: list[dict[str, float]] = []
    bert_lats: list[float] = []

    for text in test_df["full_text"].tolist():
        s_lbl, s_conf, s_prob, s_ms = pipeline.predict_svm_proba(text)
        svm_preds.append(s_lbl)
        svm_confs.append(s_conf)
        svm_probas.append(s_prob)
        svm_lats.append(s_ms)

        b_lbl, b_conf, b_prob, b_ms = pipeline.predict_indobert_proba(text)
        bert_preds.append(b_lbl)
        bert_confs.append(b_conf)
        bert_probas.append(b_prob)
        bert_lats.append(b_ms)

    svm_preds_arr = np.array(svm_preds)
    svm_confs_arr = np.array(svm_confs)
    svm_lats_arr = np.array(svm_lats)

    bert_preds_arr = np.array(bert_preds)
    bert_confs_arr = np.array(bert_confs)
    bert_lats_arr = np.array(bert_lats)

    comparison_rows: list[dict] = []
    comparison_rows.append(
        {
            "model": "LinearSVM (Calibrated)",
            **_compute_cls_metrics(y_true, svm_preds_arr),
            "avg_latency_ms": round(float(np.mean(svm_lats_arr)), 3),
            "fallback_rate_pct": 0.0,
        }
    )
    comparison_rows.append(
        {
            "model": "IndoBERT (Fine-Tuned)",
            **_compute_cls_metrics(y_true, bert_preds_arr),
            "avg_latency_ms": round(float(np.mean(bert_lats_arr)), 3),
            "fallback_rate_pct": 100.0,
        }
    )

    hybrid_preds_by_t: dict[float, np.ndarray] = {}
    hybrid_confs_by_t: dict[float, np.ndarray] = {}
    hybrid_probas_by_t: dict[float, list[dict[str, float]]] = {}

    for thresh in THRESHOLDS_TO_EVAL:
        use_fallback = svm_confs_arr < thresh
        h_preds = np.where(use_fallback, bert_preds_arr, svm_preds_arr)
        h_confs = np.where(use_fallback, bert_confs_arr, svm_confs_arr)
        h_probas = [bp if fb else sp for fb, sp, bp in zip(use_fallback, svm_probas, bert_probas)]
        h_lats = np.where(use_fallback, svm_lats_arr + bert_lats_arr, svm_lats_arr)
        fallback_pct = 100.0 * float(np.mean(use_fallback))

        hybrid_preds_by_t[thresh] = h_preds
        hybrid_confs_by_t[thresh] = h_confs
        hybrid_probas_by_t[thresh] = h_probas

        comparison_rows.append(
            {
                "model": f"Hybrid (threshold={thresh:.2f})",
                **_compute_cls_metrics(y_true, h_preds),
                "avg_latency_ms": round(float(np.mean(h_lats)), 3),
                "fallback_rate_pct": round(fallback_pct, 2),
            }
        )

    comparison_df = pd.DataFrame(comparison_rows)
    default_hybrid_preds = hybrid_preds_by_t[DEFAULT_THRESHOLD]
    default_hybrid_confs = hybrid_confs_by_t[DEFAULT_THRESHOLD]
    default_hybrid_probas = hybrid_probas_by_t[DEFAULT_THRESHOLD]

    per_source_rows: list[dict] = []
    if "dataset_source" in test_df.columns:
        for src_name in sorted(test_df["dataset_source"].unique()):
            src_mask = (test_df["dataset_source"] == src_name).to_numpy()
            y_src = y_true[src_mask]
            p_src = default_hybrid_preds[src_mask]
            per_source_rows.append(
                {
                    "dataset_source": src_name,
                    "samples": int(src_mask.sum()),
                    "accuracy": round(float(accuracy_score(y_src, p_src)), 4),
                    "macro_f1": round(float(f1_score(y_src, p_src, average="macro")), 4),
                }
            )

    cm_map = {
        "LinearSVM": confusion_matrix(y_true, svm_preds_arr, labels=COURSE_LABELS),
        "IndoBERT": confusion_matrix(y_true, bert_preds_arr, labels=COURSE_LABELS),
        f"Hybrid (t={DEFAULT_THRESHOLD:.2f})": confusion_matrix(y_true, default_hybrid_preds, labels=COURSE_LABELS),
    }

    _save_confusion_matrices_figure(
        y_true=y_true,
        preds_map={
            "LinearSVM": svm_preds_arr,
            "IndoBERT": bert_preds_arr,
            f"Hybrid (t={DEFAULT_THRESHOLD:.2f})": default_hybrid_preds,
        },
        output_path=CONFUSION_MATRIX_FIG_PATH,
    )

    ablation_rows, retrieval_extra = _evaluate_retrieval_ablation(
        pipeline=pipeline,
        test_df=test_df,
        hybrid_probas=default_hybrid_probas,
        hybrid_preds=default_hybrid_preds,
        hybrid_confs=default_hybrid_confs,
    )
    _save_retrieval_comparison_figure(ablation_rows, RETRIEVAL_COMPARISON_FIG_PATH)

    stress_results = _run_paraphrase_stress_test(pipeline)

    demo_results: list[dict] = []
    for item in QUALITATIVE_DEMO_QUESTIONS:
        res = pipeline.predict_and_retrieve(
            item["text"],
            top_k=3,
            threshold=DEFAULT_THRESHOLD,
            retrieval_mode="hybrid",
            soft_filter_threshold=SOFT_FILTER_THRESHOLD,
        )
        demo_results.append(
            {
                "title": item["title"],
                "expected_course": item["expected_course"],
                "query_text": item["text"],
                "output": res,
            }
        )

    eval_report = {
        "test_samples": int(len(test_df)),
        "course_labels": COURSE_LABELS,
        "classification_comparison": comparison_rows,
        "per_source_hybrid_metrics": per_source_rows,
        "svm_confidence_summary": {
            "min": round(float(np.min(svm_confs_arr)), 4),
            "p25": round(float(np.percentile(svm_confs_arr, 25)), 4),
            "median": round(float(np.median(svm_confs_arr)), 4),
            "p75": round(float(np.percentile(svm_confs_arr, 75)), 4),
            "max": round(float(np.max(svm_confs_arr)), 4),
        },
        "classification_reports": {
            "LinearSVM": classification_report(y_true, svm_preds_arr, labels=COURSE_LABELS, output_dict=True),
            "IndoBERT": classification_report(y_true, bert_preds_arr, labels=COURSE_LABELS, output_dict=True),
            f"Hybrid_{DEFAULT_THRESHOLD:.2f}": classification_report(
                y_true, default_hybrid_preds, labels=COURSE_LABELS, output_dict=True
            ),
        },
        "confusion_matrices": {k: v.tolist() for k, v in cm_map.items()},
        "top_confused_pairs": {k: _top_confused_pairs(v, COURSE_LABELS) for k, v in cm_map.items()},
        "retrieval_ablation": ablation_rows,
        "retrieval_and_memory": retrieval_extra,
        "paraphrase_stress_test": stress_results,
        "qualitative_demo": demo_results,
    }

    EVAL_REPORT_PATH.write_text(
        json.dumps(eval_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 88)
    print(f"1. PERBANDINGAN KLASIFIKASI MULTI-SUMBER PADA TEST SET (N={len(test_df)})")
    print("=" * 88)
    print(comparison_df.to_string(index=False))

    if per_source_rows:
        print("\nPerforma Hybrid (t=0.65) per Sumber Dataset:")
        print(pd.DataFrame(per_source_rows).to_string(index=False))

    print(f"\n--- Classification Report: Hybrid (threshold={DEFAULT_THRESHOLD:.2f}) ---")
    print(classification_report(y_true, default_hybrid_preds, labels=COURSE_LABELS, digits=4))

    print("\n" + "=" * 88)
    print("2. ABLASI STRATEGI RETRIEVAL IN-MEMORY & EFISIENSI MEMORI")
    print("=" * 88)
    print(pd.DataFrame(ablation_rows).to_string(index=False))
    print("\nOracle Upper Bound (filter mata kuliah aktual):")
    print(retrieval_extra["oracle_upper_bound"])
    print("\nJejak Memori & Disk Indeks Retrieval:")
    print(retrieval_extra["memory_report"])

    print("\n" + "=" * 88)
    print("3. STRESS TEST PARAFRASE (BASELINE TF-IDF vs HYBRID BM25+E5 RRF SOFT TOP-2)")
    print("=" * 88)
    for idx, s in enumerate(stress_results, start=1):
        b_hit = s["tfidf_raw"]["similar_questions"][0]
        h_hit = s["hybrid_soft"]["similar_questions"][0]
        print(f"\n[Stress #{idx}] {s['title']}")
        print(f"  Kueri  : {s['query_text']}")
        print(
            f"  TF-IDF : pred={s['tfidf_raw']['predicted_course']} | "
            f"Rank1(sim={b_hit['similarity_score']:.4f}, subj={b_hit['subject']}): {b_hit['question'][:100]}"
        )
        print(
            f"  Hybrid : pred={s['hybrid_soft']['predicted_course']} ({s['hybrid_soft']['filter_mode']}) | "
            f"Rank1(sim={h_hit['similarity_score']:.4f}, dense={h_hit['dense_score']:.4f}, "
            f"subj={h_hit['subject']}): {h_hit['question'][:100]}"
        )

    print("\n" + "=" * 88)
    print("4. DEMO KUALITATIF END-TO-END (HYBRID CLASSIFIER + HYBRID RETRIEVAL)")
    print("=" * 88)
    for idx, d in enumerate(demo_results, start=1):
        out = d["output"]
        print(f"\n[Demo #{idx}] {d['title']}")
        print(f"  Target Aktual   : {d['expected_course']}")
        print(
            f"  Prediksi Sistem : {out['predicted_course']} | Conf={out['confidence']:.4f} | "
            f"Model={out['model_used']} | Filter={out['filter_mode']} | LowSim={out['low_similarity_warning']}"
        )
        print(
            f"  Latensi         : cls={out['classification_latency_ms']:.2f} ms, ret={out['retrieval_latency_ms']:.2f} ms"
        )
        for hit in out["similar_questions"]:
            q_preview = hit["question"].replace("\n", " ")
            if len(q_preview) > 105:
                q_preview = q_preview[:102] + "..."
            print(
                f"    Rank {hit['rank']} (sim={hit['similarity_score']:.4f}, dense={hit['dense_score']:.4f}, "
                f"src={hit['dataset_source']}, subj={hit['subject']}, ans={hit['answer']}): {q_preview}"
            )

    print(f"\n[Evaluate] Laporan lengkap: {EVAL_REPORT_PATH}")
    print(f"[Evaluate] Plot Confusion Matrix: {CONFUSION_MATRIX_FIG_PATH}")
    print(f"[Evaluate] Plot Perbandingan Retrieval: {RETRIEVAL_COMPARISON_FIG_PATH}")

    return eval_report


if __name__ == "__main__":
    run_evaluation()

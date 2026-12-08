import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BANK_MATRIX_PATH,
    COURSE_LABELS,
    DEFAULT_THRESHOLD,
    INDOBERT_MODEL_DIR,
    SOFT_FILTER_THRESHOLD,
    SVM_MODEL_PATH,
    TRAIN_REF_PATH,
    VECTORIZER_PATH,
)
from src.pipeline import ExamQuestionPipeline

DEMO_EXAMPLES: dict[str, str] = {
    "Algoritma dan Struktur Data — Kompleksitas Dijkstra": (
        "Dalam implementasi algoritma Dijkstra untuk mencari lintasan terpendek pada graf berbobot non-negatif "
        "dengan V simpul dan E sisi menggunakan Binary Min-Heap sebagai priority queue, "
        "berapakah kompleksitas waktu asimtotiknya? "
        "A. O(V^2) "
        "B. O((V + E) log V) "
        "C. O(V * E) "
        "D. O(E log E + V^2)"
    ),
    "Keamanan Siber dan Jaringan — Handshake TLS dan MITM": (
        "Protokol TLS menggunakan kombinasi kriptografi asimetris dan simetris pada fase handshake. "
        "Mekanisme apa yang paling efektif untuk mencegah serangan Man-in-the-Middle (MITM) pada pertukaran kunci publik server? "
        "A. Menggunakan mode ECB pada AES "
        "B. Memverifikasi sertifikat digital X.509 yang ditandatangani oleh Certificate Authority (CA) terpercaya "
        "C. Memperbesar ukuran buffer TCP window "
        "D. Menonaktifkan DNSSEC dan menggunakan HTTP biasa"
    ),
    "Kecerdasan Buatan dan Machine Learning — Regularisasi Regresi Linier": (
        "Ketika melatih model regresi linier dengan banyak fitur yang saling berkorelasi tinggi, "
        "kita ingin menekan koefisien agar tidak meledak sekaligus melakukan seleksi fitur otomatis menjadi nol. "
        "Teknik regularisasi manakah yang paling sesuai? "
        "A. Regularisasi L1 (Lasso) "
        "B. Regularisasi L2 (Ridge) "
        "C. Batch Normalization saja "
        "D. K-Means Clustering"
    ),
    "Matematika Diskrit dan Logika — Teori Grup Modulo 7": (
        "Diberikan himpunan bilangan bulat modulo 7 tanpa nol, yaitu Z_7^* = {1, 2, 3, 4, 5, 6}, "
        "dengan operasi perkalian modulo 7. Manakah pernyataan yang benar mengenai struktur aljabar (Z_7^*, x)? "
        "A. Bukan merupakan grup karena tidak memiliki elemen identitas "
        "B. Merupakan grup siklik berorde 6 dengan generator 3 "
        "C. Tidak memenuhi sifat asosiatif "
        "D. Elemen 2 tidak memiliki invers perkalian modulo 7"
    ),
    "Sistem Digital dan Arsitektur Komputer — Flip-Flop JK dan Gerbang NAND": (
        "Dalam perancangan rangkaian logika sekuensial sinkron, sebuah flip-flop JK diberi masukan J = 1 dan K = 1 "
        "pada saat pulsa clock aktif bekerja. Kondisi keluaran Q berikutnya serta fungsi gerbang NAND sebagai "
        "komponen pembangun rangkaian tersebut adalah: "
        "A. Keluaran Q menjadi 0 (reset) dan NAND hanya membentuk gerbang OR "
        "B. Keluaran Q mengalami toggle (berubah ke komplemennya Q') dan gerbang NAND bersifat universal "
        "C. Keluaran Q berada dalam kondisi terlarang (invalid) seperti kait SR berbasis NOR "
        "D. Keluaran Q tetap bertahan (no change) dan rangkaian menjadi penguat operasional"
    ),
    "Parafrase Pendek — Binary Search vs Quicksort": (
        "Bagaimana kecepatan eksekusi pencarian biner dibandingkan pengurutan cepat saat data sudah terurut?"
    ),
    "Parafrase Pendek — Overfitting Jaringan Saraf": (
        "Mengapa model jaringan saraf tiruan terlalu menghafal data latih namun gagal saat diuji pada data baru?"
    ),
}


def _validate_required_artifacts() -> None:
    required_paths = [
        VECTORIZER_PATH,
        SVM_MODEL_PATH,
        BANK_MATRIX_PATH,
        TRAIN_REF_PATH,
        INDOBERT_MODEL_DIR,
    ]
    missing = [str(p.relative_to(PROJECT_ROOT)) for p in required_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Artefak model/indeks berikut belum tersedia: "
            + ", ".join(missing)
            + ". Jalankan `python run_all.py` terlebih dahulu."
        )


@st.cache_resource(show_spinner="Memuat model klasifikasi dan indeks retrieval...")
def load_pipeline(load_dense: bool) -> tuple[ExamQuestionPipeline, bool, str | None]:
    _validate_required_artifacts()
    try:
        pipeline = ExamQuestionPipeline(load_dense=load_dense)
        pipeline.warmup()
        return pipeline, load_dense, None
    except Exception as exc:
        if not load_dense:
            raise
        pipeline = ExamQuestionPipeline(load_dense=False)
        pipeline.warmup()
        return pipeline, False, str(exc)


def compose_query_text(
    question: str,
    opt_a: str,
    opt_b: str,
    opt_c: str,
    opt_d: str,
) -> str:
    q = question.strip()
    options = [
        ("A", opt_a.strip()),
        ("B", opt_b.strip()),
        ("C", opt_c.strip()),
        ("D", opt_d.strip()),
    ]
    filled = [f"{letter}. {text}" for letter, text in options if text]
    if not filled:
        return q
    return f"{q} {' '.join(filled)}".strip()


def _load_selected_example() -> None:
    title = st.session_state.get("selected_example")
    if title in DEMO_EXAMPLES:
        st.session_state["question_input"] = DEMO_EXAMPLES[title]
        for key in ("opt_a", "opt_b", "opt_c", "opt_d"):
            st.session_state[key] = ""


def _render_classification_result(result: dict) -> None:
    st.subheader("1. Hasil Klasifikasi Mata Kuliah")
    with st.container(border=True):
        st.caption("Mata Kuliah Terprediksi")
        st.subheader(result["predicted_course"])

        model_display = (
            "Linear SVM"
            if result["model_used"] == "LinearSVM"
            else "IndoBERT (Fallback)"
        )
        filter_display = (
            "Hard Top-1"
            if result["filter_mode"] == "hard_top1"
            else "Soft Top-2"
        )
        cls_ms = float(result["classification_latency_ms"])
        ret_ms = float(result["retrieval_latency_ms"])
        total_ms = cls_ms + ret_ms

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Confidence", f"{result['confidence'] * 100:.1f}%")
        col2.metric("Model Digunakan", model_display)
        col3.metric("Filter Retrieval", filter_display)
        col4.metric("Total Latensi", f"{total_ms:.1f} ms")

        st.caption(
            f"Rincian latensi — Klasifikasi: {cls_ms:.1f} ms | "
            f"Retrieval ({result['retrieval_mode']}): {ret_ms:.1f} ms"
        )

    st.markdown("**Probabilitas Mata Kuliah**")
    for item in result.get("top2_courses", []):
        prob = float(item["probability"])
        c_name, c_pct = st.columns([4, 1])
        c_name.write(item["course"])
        c_pct.write(f"**{prob * 100:.1f}%**")
        st.progress(min(max(prob, 0.0), 1.0))


def _render_similar_questions(result: dict) -> None:
    st.subheader("2. Rekomendasi Top-K Soal Serupa")

    if result.get("low_similarity_warning"):
        st.warning(
            "Kemiripan dengan bank soal referensi tergolong rendah. "
            "Pertanyaan mungkin berada di luar cakupan bank soal atau menggunakan istilah yang sangat berbeda."
        )

    similar_questions = result.get("similar_questions", [])
    if not similar_questions:
        st.info("Tidak ditemukan soal serupa yang cocok.")
        return

    for item in similar_questions:
        with st.container(border=True):
            header_left, header_right = st.columns([4, 1])
            header_left.markdown(f"**#{item['rank']} — {item['course_label']}**")
            header_left.caption(
                f"Subjek: {item['subject']} | Sumber: {item['dataset_source']}"
            )
            header_right.markdown(
                f"<div style='text-align: right;'><strong>Skor: {item['similarity_score']:.4f}</strong></div>",
                unsafe_allow_html=True,
            )

            st.markdown(item["question"])

            options = item.get("options", {})
            option_lines = [
                f"- **{letter}.** {options[letter]}"
                for letter in ("A", "B", "C", "D")
                if letter in options
            ]
            if option_lines:
                st.markdown("\n".join(option_lines))

            with st.expander("Lihat Kunci Jawaban dan Detail Skor"):
                st.write(f"**Kunci Jawaban:** {item.get('answer', '-')}")
                score_parts = [f"`sample_id`: `{item['sample_id']}`"]
                score_parts.append(f"`sparse`: {item['sparse_score']:.4f}")
                if item.get("bm25_score") is not None:
                    score_parts.append(f"`bm25`: {item['bm25_score']:.4f}")
                if item.get("dense_score") is not None:
                    score_parts.append(f"`dense`: {item['dense_score']:.4f}")
                if item.get("rrf_score") is not None:
                    score_parts.append(f"`rrf`: {item['rrf_score']:.6f}")
                st.caption(" | ".join(score_parts))


def main() -> None:
    st.set_page_config(
        page_title="Demo Inferensi NLP Soal Ujian",
        layout="wide",
    )

    st.session_state.setdefault("question_input", "")
    st.session_state.setdefault("opt_a", "")
    st.session_state.setdefault("opt_b", "")
    st.session_state.setdefault("opt_c", "")
    st.session_state.setdefault("opt_d", "")

    with st.sidebar:
        st.header("Pengaturan Inferensi")
        load_dense_opt = st.checkbox(
            "Aktifkan Dense Embedding (E5-Small)",
            value=True,
            help="Menonaktifkan opsi ini membuat aplikasi hanya memakai indeks sparse (BM25 / TF-IDF) tanpa memuat model E5-Small.",
        )

    try:
        pipeline, dense_active, dense_error = load_pipeline(load_dense_opt)
    except Exception as exc:
        st.error(f"Gagal memuat pipeline inferensi: {exc}")
        st.stop()

    with st.sidebar:
        if dense_error:
            st.warning(
                "Model dense embedding gagal dimuat; beralih ke mode sparse. "
                f"Detail: {dense_error}"
            )

        if dense_active:
            available_modes = ["hybrid", "bm25", "tfidf_tuned", "dense", "tfidf_raw"]
        else:
            available_modes = ["bm25", "tfidf_tuned", "tfidf_raw"]

        retrieval_mode = st.selectbox(
            "Mode Retrieval",
            options=available_modes,
            index=0,
        )
        top_k = st.slider(
            "Top-K Soal Serupa",
            min_value=1,
            max_value=10,
            value=3,
        )
        threshold = st.slider(
            "Threshold Fallback IndoBERT",
            min_value=0.30,
            max_value=0.95,
            value=float(DEFAULT_THRESHOLD),
            step=0.05,
            help="Jika confidence Linear SVM berada di bawah threshold ini, sistem otomatis melakukan fallback ke IndoBERT.",
        )
        soft_filter_threshold = st.slider(
            "Threshold Soft Top-2 Filter",
            min_value=0.50,
            max_value=0.99,
            value=float(SOFT_FILTER_THRESHOLD),
            step=0.05,
            help="Jika confidence berada di bawah threshold ini, retrieval mencari pada Top-2 mata kuliah teratas.",
        )

        st.divider()
        st.caption(f"Perangkat aktif: `{pipeline.device}`")
        st.caption("5 Target Mata Kuliah:")
        st.caption("\n".join(f"• {lbl}" for lbl in COURSE_LABELS))

    st.title("Demo Inferensi Klasifikasi dan Retrieval Soal Ujian")
    st.write(
        "Sistem dual-output untuk memprediksi mata kuliah Informatika/Ilmu Komputer "
        "(Linear SVM + fallback IndoBERT) dan mencari soal serupa dari bank soal referensi "
        "(Hybrid BM25 + E5-Small RRF)."
    )

    ex_col, btn_col = st.columns([4, 1], vertical_alignment="bottom")
    ex_col.selectbox(
        "Contoh Soal Cepat",
        options=list(DEMO_EXAMPLES.keys()),
        key="selected_example",
    )
    btn_col.button(
        "Muat Contoh",
        on_click=_load_selected_example,
        use_container_width=True,
    )

    question_text = st.text_area(
        "Teks Soal Ujian",
        key="question_input",
        height=140,
        placeholder="Masukkan pertanyaan soal ujian berbahasa Indonesia (boleh menyertakan opsi A-D langsung atau melalui bagian opsional di bawah)...",
    )

    with st.expander("Opsi Pilihan Ganda (Opsional — A, B, C, D)"):
        row1_a, row1_b = st.columns(2)
        opt_a = row1_a.text_input("Opsi A", key="opt_a")
        opt_b = row1_b.text_input("Opsi B", key="opt_b")
        row2_c, row2_d = st.columns(2)
        opt_c = row2_c.text_input("Opsi C", key="opt_c")
        opt_d = row2_d.text_input("Opsi D", key="opt_d")

    submitted = st.button("Prediksi dan Cari Soal Serupa", type="primary")
    if submitted:
        if not question_text.strip():
            st.warning("Silakan masukkan teks soal ujian terlebih dahulu.")
        else:
            full_query = compose_query_text(question_text, opt_a, opt_b, opt_c, opt_d)
            with st.spinner("Menjalankan inferensi klasifikasi dan retrieval..."):
                result = pipeline.predict_and_retrieve(
                    question_text=full_query,
                    top_k=top_k,
                    threshold=threshold,
                    retrieval_mode=retrieval_mode,
                    soft_filter_threshold=soft_filter_threshold,
                )
            st.session_state["last_result"] = result

    if "last_result" in st.session_state:
        st.divider()
        _render_classification_result(st.session_state["last_result"])
        st.divider()
        _render_similar_questions(st.session_state["last_result"])


if __name__ == "__main__":
    main()

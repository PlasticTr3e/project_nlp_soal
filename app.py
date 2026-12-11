"""Bank Soal Cerdas Indonesia - Streamlit demo (V3).

Run:  pip install -r requirements-app.txt  &&  streamlit run app.py
Needs the artifacts produced by `python run_all.py --mode dev` (no IndoBERT / torch required).
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CATALOG_PATH,
    RESULTS_CSV,
    RUMPUN_TO_COURSES,
    SVM_CONFIG_PATH,
    SVM_MODEL_PATH,
    TAU_SVM_PATH,
    VECTORIZER_PATH,
)
from src.decision import STATUS_COURSE, STATUS_RUMPUN

DEMO_EXAMPLES: dict[str, str] = {
    "1. Soal jelas - Kimia (ikatan ion)": (
        "Ikatan apakah yang terbentuk antara atom natrium dan atom klorin dalam senyawa NaCl? "
        "A. ikatan kovalen B. ikatan ion C. ikatan logam D. ikatan hidrogen"
    ),
    "2. Soal jelas - Algoritma (pencarian biner)": (
        "Berapa kompleksitas waktu terburuk pencarian biner pada larik terurut berukuran n? "
        "A. O(1) B. O(log n) C. O(n) D. O(n log n)"
    ),
    "3. Soal lintas mata kuliah - Ekonomi Mikro/Makro (berhenti di rumpun)": (
        "Apa dampak kenaikan biaya produksi terhadap keputusan perusahaan dan kesejahteraan konsumen? "
        "A. harga naik B. harga turun C. output naik D. tidak berpengaruh"
    ),
    "4. Di luar cakupan - Sejarah SMA (harus ditolak)": (
        "Siapakah tokoh yang membacakan teks proklamasi kemerdekaan Indonesia pada 17 Agustus 1945? "
        "A. Soekarno B. Mohammad Hatta C. Sutan Sjahrir D. Tan Malaka"
    ),
    "5. Bidang non-Informatika - Psikologi": (
        "Menurut teori perkembangan kognitif Piaget, pada tahap apakah anak mulai memahami konsep konservasi? "
        "A. sensorimotor B. praoperasional C. operasional konkret D. operasional formal"
    ),
    "6. Keterbatasan - soal hitungan pendek (Kimia, ditolak walau model yakin)": (
        "Berapakah perubahan entalpi pembakaran 1 mol metana jika diketahui entalpi pembentukan CO2, H2O, dan CH4? "
        "A. -890 kJ B. +890 kJ C. -445 kJ D. 0 kJ"
    ),
}


def _artifacts_ready() -> list[str]:
    need = [VECTORIZER_PATH, SVM_MODEL_PATH, TAU_SVM_PATH, CATALOG_PATH]
    return [str(p.relative_to(PROJECT_ROOT)) for p in need if not p.exists()]


@st.cache_resource(show_spinner="Memuat model dan bank soal...")
def load_pipeline():
    from src.pipeline import ExamQuestionPipeline

    return ExamQuestionPipeline()


def compose_query(question: str, opts: list[str]) -> str:
    filled = [f"{l}. {t.strip()}" for l, t in zip("ABCD", opts) if t.strip()]
    return " ".join([question.strip(), *filled]).strip()


def render_question_card(row: dict, header: str, show_source: bool = True) -> None:
    with st.container(border=True):
        st.markdown(header)
        st.markdown(row["question"])
        st.markdown("\n".join(f"- **{l}.** {row['options'][l]}" for l in "ABCD"))
        with st.expander("Lihat kunci jawaban"):
            st.write(f"**Kunci:** {row['answer']}")
            if row.get("kunci_diverifikasi"):
                st.caption("✅ Kunci sudah dicek tim (audit).")
            else:
                st.caption("⚠️ Kunci dari sumber data, belum diverifikasi tim (audit sampel menemukan ±5% kunci keliru).")
            if show_source:
                st.caption(f"Sumber: {row.get('origin', '')} | lisensi {row.get('license', '')} | id `{row['sample_id']}`")


def tab_klasifikasi(pipe) -> None:
    st.session_state.setdefault("q", "")
    st.selectbox("Contoh soal (opsional)", ["-"] + list(DEMO_EXAMPLES), key="example",
                 on_change=lambda: st.session_state.update(q=DEMO_EXAMPLES.get(st.session_state["example"], "")))
    st.text_area("Tempel soal (boleh beserta opsi A-D dalam satu teks)", key="q", height=140)
    with st.expander("Atau isi opsi terpisah"):
        cols = st.columns(2)
        opts = [cols[i % 2].text_input(f"Opsi {l}", key=f"opt_{l}") for i, l in enumerate("ABCD")]
    if not st.button("Proses", type="primary"):
        return
    text = compose_query(st.session_state["q"], opts)
    if len(text) < 15:
        st.warning("Soal terlalu pendek.")
        return
    r = pipe.predict_and_retrieve(text)

    st.subheader("Mata kuliah")
    if r["status"] == STATUS_COURSE:
        st.success(f"**{r['course']}**  \nrumpun {r['rumpun']} - keyakinan {r['p_course']:.0%}")
    elif r["status"] == STATUS_RUMPUN:
        st.info(f"**Rumpun {r['rumpun']}** - mata kuliah belum dapat dipastikan  \n"
                f"(keyakinan rumpun {r['p_rumpun']:.0%}; kandidat teratas: {r['top3_courses'][0]['course']})")
    else:
        why = "soal ini jauh dari semua soal di bank" if r["far_from_bank"] else "keyakinan model rendah"
        st.warning(f"**Mata kuliah belum dapat dipastikan** ({why}). Soal mungkin di luar 23 mata kuliah yang dicakup.")
    c1, c2 = st.columns(2)
    with c1:
        st.caption("3 mata kuliah teratas")
        for item in r["top3_courses"]:
            st.progress(min(1.0, item["probability"]), text=f"{item['course']} - {item['probability']:.0%}")
    with c2:
        st.caption("3 rumpun teratas")
        for name, p in list(r["rumpun_probabilities"].items())[:3]:
            st.progress(min(1.0, p), text=f"{name} - {p:.0%}")
    st.caption(f"Waktu proses: {r['latency_ms']:.0f} ms klasifikasi + {r['retrieval_latency_ms']:.0f} ms pencarian")

    st.subheader("5 soal latihan serupa")
    scope = {STATUS_COURSE: f"dicari di mata kuliah {r['course']}", STATUS_RUMPUN: f"dicari di rumpun {r['rumpun']}"}.get(
        r["status"], "dicari di seluruh bank soal")
    st.caption(scope)
    hits = r["similar_questions"]
    if not hits:
        st.info("Tidak ada soal serupa.")
    if hits and hits[0]["similarity_score"] < 0.10:
        st.warning("Kemiripan rendah: bank soal mungkin belum punya soal dengan topik ini.")
    for h in hits:
        render_question_card(h, f"**#{h['rank']} - {h['course_label']}** (kemiripan {h['similarity_score']:.2f})")


def tab_katalog(pipe) -> None:
    cat: pd.DataFrame = pipe.catalog
    c1, c2, c3 = st.columns([1, 1, 1.2])
    rumpun = c1.selectbox("Rumpun", ["Semua"] + list(RUMPUN_TO_COURSES))
    courses = sum(RUMPUN_TO_COURSES.values(), []) if rumpun == "Semua" else RUMPUN_TO_COURSES[rumpun]
    course = c2.selectbox("Mata kuliah", ["Semua"] + courses)
    kw = c3.text_input("Cari kata", "")
    view = cat
    if rumpun != "Semua":
        view = view[view["rumpun"] == rumpun]
    if course != "Semua":
        view = view[view["course_label"] == course]
    if kw.strip():
        view = view[view["full_text"].str.contains(kw.strip().lower(), regex=False)]
    per_page = 10
    pages = max(1, -(-len(view) // per_page))
    page = st.number_input(f"Halaman (dari {pages})", 1, pages, 1)
    st.caption(f"{len(view)} soal")
    for _, row in view.iloc[(page - 1) * per_page: page * per_page].iterrows():
        render_question_card(
            {"question": row["question"], "options": {l: row[f"option_{l.lower()}"] for l in "ABCD"}, "answer": row["answer"],
             "origin": row["origin"], "license": row["license"], "sample_id": row["sample_id"],
             "kunci_diverifikasi": bool(row.get("kunci_diverifikasi", False))},
            f"**{row['course_label']}** - {row['rumpun']}",
        )


def tab_tentang() -> None:
    st.markdown(
        "**Cara kerja.** Soal diubah menjadi vektor TF-IDF (potongan huruf), lalu Linear SVM yang dikalibrasi "
        "memberi peluang untuk 23 mata kuliah. Peluang rumpun = jumlah peluang mata kuliah di rumpun itu. "
        "Jika peluang mata kuliah di bawah ambang, aplikasi hanya menyebut rumpunnya; jika rumpun pun ragu, "
        "atau soal sangat jauh dari semua soal latih, aplikasi menolak menebak. Semua ambang dipilih dari data "
        "validasi. Soal serupa dicari dengan kemiripan kosinus TF-IDF di dalam mata kuliah/rumpun yang ditebak."
    )
    st.markdown(
        "**Keterbatasan.** Soal latih adalah terjemahan Global-MMLU (Apache-2.0), bukan soal asli Indonesia. "
        "Cakupan hanya 23 mata kuliah. Kunci jawaban berasal dari sumber data dan belum seluruhnya diverifikasi tim."
    )
    if SVM_CONFIG_PATH.exists():
        cfg = json.loads(SVM_CONFIG_PATH.read_text())
        st.caption(f"Model: {cfg['config']} | val macro-F1 {cfg['svm_val']['macro_f1']:.3f} | ambang {cfg['tau']}")
    if RESULTS_CSV.exists():
        st.caption("Hasil evaluasi final tersedia di artifacts/eval/results.csv")


def main() -> None:
    st.set_page_config(page_title="Bank Soal Cerdas Indonesia", layout="wide")
    st.title("Bank Soal Cerdas Indonesia")
    st.caption("Tebak mata kuliah sebuah soal dan temukan latihan serupa - 23 mata kuliah, 7 rumpun")
    missing = _artifacts_ready()
    if missing:
        st.error("Artefak belum ada: " + ", ".join(missing) + ". Jalankan `python run_all.py --mode dev` dulu.")
        st.stop()
    if SVM_CONFIG_PATH.exists():
        import sklearn

        trained = json.loads(SVM_CONFIG_PATH.read_text()).get("sklearn_version")
        if trained and trained != sklearn.__version__:
            st.warning(f"Model dilatih dengan scikit-learn {trained}, tetapi terpasang {sklearn.__version__}. "
                       f"Jalankan: pip install scikit-learn=={trained}")
    pipe = load_pipeline()
    t1, t2, t3 = st.tabs(["Klasifikasi & soal serupa", "Katalog", "Tentang"])
    with t1:
        tab_klasifikasi(pipe)
    with t2:
        tab_katalog(pipe)
    with t3:
        tab_tentang()


if __name__ == "__main__":
    main()

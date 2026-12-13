from __future__ import annotations

import html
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
    DATASET_STATS_CSV,
    RESULTS_CSV,
    RUMPUN_TO_COURSES,
    SVM_CONFIG_PATH,
    SVM_MODEL_PATH,
    TAU_SVM_PATH,
    VECTORIZER_PATH,
)
from src.decision import STATUS_COURSE, STATUS_RUMPUN

DEMO_EXAMPLES: dict[str, str] = {
    "1. Kimia Dasar: Ikatan Ion (soal jelas)": (
        "Ikatan apakah yang terbentuk antara atom natrium dan atom klorin dalam senyawa NaCl? "
        "A. ikatan kovalen B. ikatan ion C. ikatan logam D. ikatan hidrogen"
    ),
    "2. Algoritma & Struktur Data: Pencarian Biner (soal jelas)": (
        "Berapa kompleksitas waktu terburuk pencarian biner pada larik terurut berukuran n? "
        "A. O(1) B. O(log n) C. O(n) D. O(n log n)"
    ),
    "3. Ekonomi Mikro/Makro: Lintas Mata Kuliah (berhenti di rumpun)": (
        "Apa dampak kenaikan biaya produksi terhadap keputusan perusahaan dan kesejahteraan konsumen? "
        "A. harga naik B. harga turun C. output naik D. tidak berpengaruh"
    ),
    "4. Sejarah SMA: Di Luar Cakupan (harus ditolak)": (
        "Siapakah tokoh yang membacakan teks proklamasi kemerdekaan Indonesia pada 17 Agustus 1945? "
        "A. Soekarno B. Mohammad Hatta C. Sutan Sjahrir D. Tan Malaka"
    ),
    "5. Psikologi Umum: Perkembangan Kognitif Piaget": (
        "Menurut teori perkembangan kognitif Piaget, pada tahap apakah anak mulai memahami konsep konservasi? "
        "A. sensorimotor B. praoperasional C. operasional konkret D. operasional formal"
    ),
    "6. Batas Model: Soal Hitungan Pendek (Kimia, ditolak walau model yakin)": (
        "Berapakah perubahan entalpi pembakaran 1 mol metana jika diketahui entalpi pembentukan CO2, H2O, dan CH4? "
        "A. -890 kJ B. +890 kJ C. -445 kJ D. 0 kJ"
    ),
}

def inject_styles() -> None:
    css = """
    <style>
    :root {
        --bg: #141413;
        --surface: #1C1B1A;
        --surface-2: #262422;
        --ink: #F5F5F4;
        --ink-muted: #B5B0AA;
        --border: #8A847E;
        --rule-subtle: #33302D;
        --accent: #93C5FD;
        --accent-ink: #0F172A;
        --accent-hover: #BFDBFE;
        --bar-muted: #8A847E;
        --course-bg: #052E16;
        --course-fg: #BBF7D0;
        --course-border: #22C55E;
        --rumpun-bg: #172554;
        --rumpun-fg: #BFDBFE;
        --rumpun-border: #60A5FA;
        --reject-bg: #451A03;
        --reject-fg: #FDE68A;
        --reject-border: #F59E0B;
        --verdict-shadow: 0 2px 8px rgba(0, 0, 0, 0.35);
        --font-serif: 'Newsreader', Georgia, 'Times New Roman', serif;
        --font-sans: 'Source Sans 3', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        --font-mono: 'IBM Plex Mono', Consolas, monospace;
    }

    .stApp {
        background-color: var(--bg);
        color: var(--ink);
        font-family: var(--font-sans);
        color-scheme: dark;
    }

    .stApp header[data-testid="stHeader"] {
        background-color: transparent;
    }

    .stApp .block-container {
        max-width: 1080px;
        padding: clamp(3rem, 5vw, 3.6rem) clamp(0.95rem, 2.5vw, 2rem) 3.25rem;
    }

    .stApp p, .stApp li, .stApp label, .stApp span {
        color: var(--ink);
    }

    .stApp [data-testid="stCaptionContainer"] p {
        color: var(--ink-muted);
        font-size: 0.9rem;
    }

    /* Accessible cursor and focus rules (R-32, R-39) */
    .stApp button:not(:disabled),
    .stApp [role="tab"],
    .stApp summary,
    .stApp [data-baseweb="select"] {
        cursor: pointer;
    }

    .stApp button:disabled,
    .stApp [aria-disabled="true"] {
        cursor: not-allowed;
        opacity: 0.52;
    }

    .stApp button:focus-visible,
    .stApp [role="tab"]:focus-visible,
    .stApp summary:focus-visible,
    .stApp textarea:focus-visible,
    .stApp input:focus-visible,
    .stApp [data-baseweb="select"]:focus-within {
        outline: 2px solid var(--accent);
        outline-offset: 2px;
    }

    /* Form inputs and BaseWeb widgets synced to active theme (R-21, R-34) */
    .stApp [data-baseweb="textarea"],
    .stApp [data-baseweb="textarea"] div,
    .stApp [data-baseweb="input"],
    .stApp [data-baseweb="input"] div,
    .stApp [data-baseweb="base-input"],
    .stApp [data-baseweb="select"] > div,
    .stApp [data-baseweb="select"] div {
        background-color: var(--surface) !important;
        color: var(--ink) !important;
    }

    .stApp [data-baseweb="textarea"],
    .stApp [data-baseweb="input"] > div,
    .stApp [data-baseweb="select"] > div {
        border: 1px solid var(--border) !important;
        border-radius: 4px !important;
    }

    .stApp [data-baseweb="select"] span,
    .stApp [data-baseweb="select"] div,
    .stApp [data-baseweb="select"] svg {
        color: var(--ink) !important;
        fill: var(--ink) !important;
    }

    .stApp textarea,
    .stApp input {
        color: var(--ink) !important;
        -webkit-text-fill-color: var(--ink) !important;
        background-color: var(--surface) !important;
        font-family: var(--font-sans) !important;
    }

    .stApp textarea::placeholder,
    .stApp input::placeholder {
        color: var(--ink-muted) !important;
        -webkit-text-fill-color: var(--ink-muted) !important;
        opacity: 1 !important;
    }

    [data-baseweb="popover"],
    [data-baseweb="popover"] > div,
    [data-baseweb="popover"] [role="listbox"],
    [data-baseweb="popover"] ul {
        background-color: var(--surface) !important;
        color: var(--ink) !important;
    }

    [data-baseweb="popover"] [role="listbox"],
    [data-baseweb="popover"] ul {
        border: 1px solid var(--border) !important;
    }

    [data-baseweb="popover"] [role="option"] {
        background-color: var(--surface) !important;
        color: var(--ink) !important;
    }

    [data-baseweb="popover"] [role="option"]:hover,
    [data-baseweb="popover"] [role="option"][aria-selected="true"] {
        background-color: var(--surface-2) !important;
        color: var(--ink) !important;
    }

    .stApp code {
        background-color: var(--surface-2) !important;
        color: var(--ink) !important;
        border: 1px solid var(--rule-subtle);
        border-radius: 3px;
        padding: 0.08rem 0.32rem;
        font-family: var(--font-mono) !important;
    }

    /* Buttons (min 44px tap target, distinct hover/active) */
    .stApp button[kind="primary"] {
        background-color: var(--accent) !important;
        color: var(--accent-ink) !important;
        border: 1px solid var(--accent) !important;
        border-radius: 4px !important;
        min-height: 2.75rem !important;
        font-weight: 600 !important;
        transition: background-color 140ms ease, transform 100ms ease;
    }

    .stApp button[kind="primary"] *,
    .stApp button[kind="primary"] p {
        color: var(--accent-ink) !important;
        -webkit-text-fill-color: var(--accent-ink) !important;
    }

    .stApp button[kind="primary"]:hover:not(:disabled) {
        background-color: var(--accent-hover) !important;
        border-color: var(--accent-hover) !important;
    }

    .stApp button[kind="primary"]:active:not(:disabled) {
        transform: translateY(1px);
    }

    .stApp button[kind="secondary"] {
        background-color: var(--surface) !important;
        color: var(--ink) !important;
        border: 1px solid var(--border) !important;
        border-radius: 4px !important;
        min-height: 2.75rem !important;
        font-weight: 600 !important;
        transition: background-color 140ms ease;
    }

    .stApp button[kind="secondary"]:hover:not(:disabled) {
        background-color: var(--surface-2) !important;
    }

    /* Tabs */
    .stApp [data-baseweb="tab-list"] {
        gap: 0.25rem;
        flex-wrap: wrap;
        border-bottom: 1px solid var(--border);
        margin-bottom: 1rem;
    }

    .stApp button[role="tab"] {
        min-height: 2.75rem;
        padding: 0.5rem 0.9rem;
        font-weight: 600;
        background-color: transparent !important;
        color: var(--ink-muted) !important;
        border-radius: 4px 4px 0 0;
    }

    .stApp button[role="tab"] p {
        color: var(--ink-muted) !important;
    }

    .stApp button[role="tab"][aria-selected="true"] {
        color: var(--accent) !important;
        border-bottom: 3px solid var(--accent) !important;
        background-color: var(--surface-2) !important;
    }

    .stApp button[role="tab"][aria-selected="true"] p {
        color: var(--accent) !important;
    }

    /* Expanders */
    .stApp [data-testid="stExpander"] {
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: 4px;
    }

    .stApp [data-testid="stExpander"] summary {
        min-height: 2.75rem;
        color: var(--ink);
        font-weight: 600;
    }

    /* Editorial Masthead */
    .bs-masthead {
        border-bottom: 3px double var(--border);
        padding-bottom: 0.9rem;
        margin-bottom: 0.75rem;
    }

    .bs-title {
        font-family: var(--font-serif);
        font-size: clamp(1.6rem, 3.1vw, 2.2rem);
        font-weight: 700;
        line-height: 1.15;
        margin: 0 0 0.35rem 0;
        color: var(--ink);
        letter-spacing: -0.01em;
    }

    .bs-subtitle {
        font-size: 1rem;
        line-height: 1.45;
        color: var(--ink-muted);
        margin: 0 0 0.65rem 0;
    }

    .bs-meta-strip {
        display: inline-block;
        font-family: var(--font-mono);
        font-size: 0.78rem;
        background-color: var(--surface-2);
        color: var(--ink);
        border: 1px solid var(--rule-subtle);
        border-radius: 3px;
        padding: 0.25rem 0.6rem;
    }

    /* Section headings */
    .bs-section-title {
        font-family: var(--font-serif);
        font-size: clamp(1.2rem, 2vw, 1.45rem);
        font-weight: 600;
        color: var(--ink);
        margin: 0.25rem 0 0.35rem 0;
    }

    /* Verdict sheet (sole elevated card, R-12) */
    .bs-verdict-card {
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 1.15rem 1.25rem;
        box-shadow: var(--verdict-shadow);
        margin-bottom: 0.75rem;
    }

    .bs-stamp {
        display: inline-block;
        font-family: var(--font-mono);
        font-size: 0.74rem;
        font-weight: 500;
        letter-spacing: 0.04em;
        padding: 0.22rem 0.55rem;
        border-radius: 3px;
        margin-bottom: 0.65rem;
    }

    .bs-stamp--course {
        background-color: var(--course-bg);
        color: var(--course-fg);
        border: 1px solid var(--course-border);
    }

    .bs-stamp--rumpun {
        background-color: var(--rumpun-bg);
        color: var(--rumpun-fg);
        border: 1px solid var(--rumpun-border);
    }

    .bs-stamp--reject {
        background-color: var(--reject-bg);
        color: var(--reject-fg);
        border: 1px solid var(--reject-border);
    }

    .bs-verdict-heading {
        font-family: var(--font-serif);
        font-size: clamp(1.3rem, 2.3vw, 1.7rem);
        font-weight: 700;
        line-height: 1.2;
        color: var(--ink);
        margin: 0 0 0.45rem 0;
    }

    .bs-verdict-reason {
        font-size: 0.95rem;
        line-height: 1.5;
        color: var(--ink-muted);
        margin: 0 0 0.85rem 0;
    }

    .bs-verdict-footer {
        font-family: var(--font-mono);
        font-size: 0.78rem;
        color: var(--ink-muted);
        border-top: 1px solid var(--rule-subtle);
        padding-top: 0.55rem;
        overflow-wrap: anywhere;
    }

    /* Calibrated probability panel */
    .bs-prob-panel {
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: 6px;
        padding: 1rem 1.1rem;
        margin-bottom: 0.75rem;
    }

    .bs-prob-group-label {
        font-family: var(--font-mono);
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--ink-muted);
        margin: 0 0 0.45rem 0;
    }

    .bs-prob-row {
        margin-bottom: 0.5rem;
    }

    .bs-prob-row:last-child {
        margin-bottom: 0;
    }

    .bs-prob-head {
        display: flex;
        justify-content: space-between;
        gap: 0.5rem;
        font-size: 0.88rem;
        color: var(--ink);
        margin-bottom: 0.2rem;
    }

    .bs-prob-pct {
        font-family: var(--font-mono);
        font-size: 0.84rem;
        white-space: nowrap;
    }

    .bs-prob-track {
        width: 100%;
        height: 7px;
        background-color: var(--surface-2);
        border-radius: 2px;
        overflow: hidden;
    }

    .bs-prob-fill {
        height: 100%;
        background-color: var(--bar-muted);
    }

    .bs-prob-fill--top {
        background-color: var(--accent);
    }

    /* Question sheet cards */
    .bs-q-header {
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: baseline;
        gap: 0.4rem 0.85rem;
        border-bottom: 1px solid var(--rule-subtle);
        padding-bottom: 0.45rem;
        margin-bottom: 0.65rem;
    }

    .bs-q-title {
        font-weight: 700;
        font-size: 0.96rem;
        color: var(--ink);
    }

    .bs-q-meta {
        font-family: var(--font-mono);
        font-size: 0.78rem;
        color: var(--ink-muted);
        overflow-wrap: anywhere;
    }

    .bs-featured-tag {
        display: inline-block;
        font-family: var(--font-mono);
        font-size: 0.72rem;
        background-color: var(--surface-2);
        color: var(--accent);
        border: 1px solid var(--accent);
        border-radius: 3px;
        padding: 0.1rem 0.42rem;
        margin-right: 0.45rem;
    }

    .bs-options-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.45rem 0.75rem;
        margin: 0.55rem 0 0.7rem 0;
    }

    .bs-option-box {
        background-color: var(--surface-2);
        border: 1px solid var(--rule-subtle);
        border-radius: 4px;
        padding: 0.45rem 0.65rem;
        font-size: 0.92rem;
        line-height: 1.4;
        color: var(--ink);
        overflow-wrap: anywhere;
    }

    .bs-option-key {
        font-family: var(--font-mono);
        font-weight: 600;
        margin-right: 0.35rem;
        color: var(--ink);
    }

    /* Empty & validation states (R-27) */
    .bs-empty-sheet {
        background-color: var(--surface);
        border: 1px dashed var(--border);
        border-radius: 6px;
        padding: 1.1rem 1.25rem;
        margin-top: 0.65rem;
    }

    .bs-tier-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.75rem;
        margin-top: 0.75rem;
    }

    .bs-tier-box {
        background-color: var(--surface-2);
        border: 1px solid var(--rule-subtle);
        border-radius: 4px;
        padding: 0.65rem 0.8rem;
    }

    .bs-tier-box h4 {
        font-family: var(--font-sans);
        font-size: 0.88rem;
        font-weight: 700;
        margin: 0 0 0.25rem 0;
        color: var(--ink);
    }

    .bs-tier-box p {
        font-size: 0.85rem;
        line-height: 1.4;
        margin: 0;
        color: var(--ink-muted);
    }

    .bs-alert-box {
        background-color: var(--reject-bg);
        color: var(--reject-fg);
        border: 1px solid var(--reject-border);
        border-radius: 4px;
        padding: 0.75rem 0.95rem;
        margin: 0.65rem 0;
        font-size: 0.93rem;
        line-height: 1.45;
    }

    /* Evaluation table */
    .bs-table-wrap {
        width: 100%;
        overflow-x: auto;
        border: 1px solid var(--border);
        border-radius: 6px;
        background-color: var(--surface);
        margin: 0.5rem 0 1rem 0;
    }

    .bs-eval-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.9rem;
    }

    .bs-eval-table th,
    .bs-eval-table td {
        text-align: left;
        padding: 0.55rem 0.75rem;
        border-bottom: 1px solid var(--rule-subtle);
        color: var(--ink);
    }

    .bs-eval-table th {
        background-color: var(--surface-2);
        font-family: var(--font-mono);
        font-size: 0.78rem;
        color: var(--ink);
    }

    .bs-eval-table td.num {
        font-family: var(--font-mono);
        font-size: 0.84rem;
        white-space: nowrap;
    }

    @media (max-width: 960px) {
        .bs-tier-grid {
            grid-template-columns: 1fr;
        }
    }

    @media (max-width: 640px) {
        .bs-options-grid {
            grid-template-columns: 1fr;
        }
        .bs-verdict-card,
        .bs-prob-panel,
        .bs-empty-sheet {
            padding: 0.9rem 0.95rem;
        }
        .stApp button[role="tab"] {
            padding: 0.45rem 0.6rem;
            font-size: 0.88rem;
        }
        .bs-eval-table th,
        .bs-eval-table td {
            padding: 0.42rem 0.45rem;
            font-size: 0.78rem;
        }
    }

    @media (prefers-reduced-motion: reduce) {
        .stApp * {
            transition: none !important;
            animation: none !important;
        }
    }
    </style>
    """
    st.html(css)


def _artifacts_ready() -> list[str]:
    need = [VECTORIZER_PATH, SVM_MODEL_PATH, TAU_SVM_PATH, CATALOG_PATH]
    return [str(p.relative_to(PROJECT_ROOT)) for p in need if not p.exists()]


@st.cache_resource(show_spinner="Memuat model dan katalog soal...")
def load_pipeline():
    from src.pipeline import ExamQuestionPipeline

    return ExamQuestionPipeline()


def compose_query(question: str, opts: list[str]) -> str:
    filled = [f"{letter}. {text.strip()}" for letter, text in zip("ABCD", opts) if text.strip()]
    return " ".join([question.strip(), *filled]).strip()


def _on_select_example() -> None:
    choice = st.session_state.get("example_select", "")
    if choice in DEMO_EXAMPLES:
        st.session_state["q"] = DEMO_EXAMPLES[choice]
        for letter in "ABCD":
            st.session_state[f"opt_{letter}"] = ""
        st.session_state["validation_error"] = ""


def _clear_form() -> None:
    st.session_state["q"] = ""
    for letter in "ABCD":
        st.session_state[f"opt_{letter}"] = ""
    st.session_state["example_select"] = "Pilih contoh soal..."
    st.session_state["validation_error"] = ""
    st.session_state.pop("last_result", None)


def _reset_catalog_page() -> None:
    st.session_state["cat_page"] = 1


def _on_rumpun_change() -> None:
    selected_rumpun = st.session_state.get("cat_rumpun", "Semua")
    valid_courses = (
        sum(RUMPUN_TO_COURSES.values(), [])
        if selected_rumpun == "Semua"
        else RUMPUN_TO_COURSES.get(selected_rumpun, [])
    )
    if st.session_state.get("cat_course") not in ["Semua", *valid_courses]:
        st.session_state["cat_course"] = "Semua"
    st.session_state["cat_page"] = 1


def _reset_catalog_filters() -> None:
    st.session_state["cat_rumpun"] = "Semua"
    st.session_state["cat_course"] = "Semua"
    st.session_state["cat_kw"] = ""
    st.session_state["cat_page"] = 1


def _render_prob_bars(title: str, rows: list[tuple[str, float]]) -> str:
    items_html = []
    for idx, (label, prob) in enumerate(rows):
        pct = max(0.0, min(100.0, prob * 100.0))
        fill_cls = "bs-prob-fill bs-prob-fill--top" if idx == 0 else "bs-prob-fill"
        items_html.append(
            f"<div class='bs-prob-row'>"
            f"<div class='bs-prob-head'><span>{html.escape(label)}</span>"
            f"<span class='bs-prob-pct'>{pct:.1f}%</span></div>"
            f"<div class='bs-prob-track'><div class='{fill_cls}' style='width:{pct:.1f}%'></div></div>"
            f"</div>"
        )
    return f"<p class='bs-prob-group-label'>{html.escape(title)}</p>{''.join(items_html)}"


def _render_verdict_and_probs(r: dict, tau_cfg: dict) -> None:
    tau_c = float(tau_cfg.get("tau_course", 0.51))
    tau_r = float(tau_cfg.get("tau_rumpun", 0.51))
    sim_gate = tau_cfg.get("sim_gate")

    if r["status"] == STATUS_COURSE:
        stamp_cls = "bs-stamp bs-stamp--course"
        stamp_text = "MATA KULIAH TERIDENTIFIKASI"
        heading = r["course"]
        reason = (
            f"Termasuk rumpun {r['rumpun']}. Peluang terkalibrasi mencapai {r['p_course']:.1%} "
            f"(melewati ambang mata kuliah {tau_c:.0%})."
        )
    elif r["status"] == STATUS_RUMPUN:
        stamp_cls = "bs-stamp bs-stamp--rumpun"
        stamp_text = "HANYA RUMPUN TERIDENTIFIKASI"
        heading = f"Rumpun {r['rumpun']}"
        top_course = r["top3_courses"][0]["course"]
        reason = (
            f"Peluang rumpun mencapai {r['p_rumpun']:.1%} (melewati ambang rumpun {tau_r:.0%}), "
            f"tetapi kandidat mata kuliah teratas ({top_course}: {r['p_course']:.1%}) "
            f"masih di bawah ambang {tau_c:.0%}."
        )
    else:
        stamp_cls = "bs-stamp bs-stamp--reject"
        stamp_text = "BELUM DAPAT DIPASTIKAN"
        heading = "Di luar cakupan atau model masih ragu"
        if r.get("far_from_bank") and sim_gate is not None:
            reason = (
                f"Kemiripan kosinus maksimum ke soal latih adalah {r['max_similarity_to_train']:.3f}, "
                f"di bawah gerbang kemiripan {float(sim_gate):.3f}. Soal kemungkinan berada di luar "
                f"23 mata kuliah yang dicakup."
            )
        else:
            reason = (
                f"Peluang mata kuliah teratas ({r['p_course']:.1%}) dan rumpun teratas "
                f"({r['p_rumpun']:.1%}) berada di bawah ambang minimum {tau_c:.0%}."
            )

    col_verdict, col_probs = st.columns([1.35, 1])
    with col_verdict:
        st.markdown(
            f"""
            <div class="bs-verdict-card">
                <div class="{stamp_cls}">{stamp_text}</div>
                <h2 class="bs-verdict-heading">{html.escape(heading)}</h2>
                <p class="bs-verdict-reason">{html.escape(reason)}</p>
                <div class="bs-verdict-footer">
                    Klasifikasi {r['latency_ms']:.1f} ms | Pencarian katalog {r['retrieval_latency_ms']:.1f} ms |
                    Kemiripan maksimum ke data latih {r['max_similarity_to_train']:.3f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_probs:
        top3_courses = [(item["course"], float(item["probability"])) for item in r["top3_courses"]]
        top3_rumpun = list(r["rumpun_probabilities"].items())[:3]
        courses_html = _render_prob_bars("3 mata kuliah teratas", top3_courses)
        rumpun_html = _render_prob_bars("3 rumpun teratas", [(k, float(v)) for k, v in top3_rumpun])
        st.markdown(
            f"""
            <div class="bs-prob-panel">
                {courses_html}
                <div style="height:0.8rem;"></div>
                {rumpun_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_empty_state(tau_cfg: dict) -> None:
    tau_c = float(tau_cfg.get("tau_course", 0.51))
    tau_r = float(tau_cfg.get("tau_rumpun", 0.51))
    sim_gate = tau_cfg.get("sim_gate")
    gate_text = f"{float(sim_gate):.3f}" if sim_gate is not None else "nonaktif"
    st.markdown(
        f"""
        <div class="bs-empty-sheet">
            <h3 class="bs-section-title" style="margin-top:0;">Siap memeriksa soal kuliah</h3>
            <p style="margin:0; color:var(--ink-muted); font-size:0.95rem; line-height:1.5;">
                Tempel teks soal di atas atau pilih salah satu contoh kasus uji, lalu tekan
                <strong>Identifikasi Mata Kuliah &amp; Cari Latihan</strong>. Sistem menghasilkan satu dari tiga keputusan berikut:
            </p>
            <div class="bs-tier-grid">
                <div class="bs-tier-box">
                    <h4>1. Mata Kuliah</h4>
                    <p>Peluang terkalibrasi &ge; {tau_c:.0%}. Menampilkan mata kuliah beserta 5 soal latihan dalam mata kuliah tersebut.</p>
                </div>
                <div class="bs-tier-box">
                    <h4>2. Hanya Rumpun</h4>
                    <p>Peluang mata kuliah &lt; {tau_c:.0%}, tetapi peluang rumpun &ge; {tau_r:.0%}. Pencarian latihan diperluas ke rumpun terkait.</p>
                </div>
                <div class="bs-tier-box">
                    <h4>3. Ditolak</h4>
                    <p>Keyakinan di bawah ambang atau kemiripan ke data latih &lt; {gate_text}. Sistem menahan tebakan untuk soal di luar cakupan.</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_question_card(row: dict, title: str, meta: str, featured: bool = False) -> None:
    with st.container(border=True):
        badge_html = "<span class='bs-featured-tag'>RUJUKAN TERDEKAT #1</span>" if featured else ""
        st.markdown(
            f"""
            <div class="bs-q-header">
                <div class="bs-q-title">{badge_html}{html.escape(title)}</div>
                <div class="bs-q-meta">{html.escape(meta)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(row["question"])

        opts_html = "".join(
            f"<div class='bs-option-box'><span class='bs-option-key'>{letter}.</span>"
            f"{html.escape(str(row['options'].get(letter, '')))}</div>"
            for letter in "ABCD"
        )
        st.markdown(f"<div class='bs-options-grid'>{opts_html}</div>", unsafe_allow_html=True)

        with st.expander("Buka kunci jawaban dan asal soal"):
            ans = str(row.get("answer", "-"))
            ans_text = str(row["options"].get(ans, ""))
            st.markdown(f"**Kunci jawaban:** `{ans}` ({ans_text})" if ans_text else f"**Kunci jawaban:** `{ans}`")
            if row.get("kunci_diverifikasi"):
                st.caption("Status kunci: Terverifikasi oleh audit tim.")
            else:
                st.caption(
                    "Status kunci: Berasal dari sumber Global-MMLU dan belum diaudit manual "
                    "(audit sampel menemukan sekitar 5% kunci sumber keliru)."
                )
            st.caption(
                f"Sumber: {row.get('origin', '-')} | Lisensi: {row.get('license', '-')} | "
                f"ID: `{row.get('sample_id', '-')}`"
            )


def tab_klasifikasi(pipe) -> None:
    st.session_state.setdefault("q", "")
    st.session_state.setdefault("example_select", "Pilih contoh soal...")
    st.session_state.setdefault("validation_error", "")

    st.selectbox(
        "Contoh kasus uji (opsional)",
        ["Pilih contoh soal...", *DEMO_EXAMPLES.keys()],
        key="example_select",
        on_change=_on_select_example,
    )

    st.text_area(
        "Teks soal ujian (tempel soal utuh atau pokok pertanyaan)",
        key="q",
        height=135,
        placeholder=(
            "Contoh: Berapa kompleksitas waktu terburuk pencarian biner pada larik terurut berukuran n? "
            "A. O(1) B. O(log n) C. O(n) D. O(n log n)"
        ),
    )

    with st.expander("Pisahkan opsi pilihan ganda A sampai D (opsional)"):
        cols = st.columns(2)
        opts = [cols[i % 2].text_input(f"Opsi {letter}", key=f"opt_{letter}") for i, letter in enumerate("ABCD")]

    col_submit, col_clear = st.columns([2.4, 1])
    submitted = col_submit.button(
        "Identifikasi Mata Kuliah & Cari Latihan",
        type="primary",
        use_container_width=True,
    )
    col_clear.button(
        "Kosongkan Lembar",
        on_click=_clear_form,
        use_container_width=True,
    )

    if submitted:
        text = compose_query(st.session_state["q"], opts)
        if len(text) < 15:
            st.session_state["validation_error"] = (
                "Teks soal terlalu pendek (minimal 15 karakter). "
                "Tambahkan kalimat soal yang lengkap atau sertakan opsi A sampai D."
            )
            st.session_state.pop("last_result", None)
        else:
            st.session_state["validation_error"] = ""
            with st.spinner("Menghitung peluang 23 mata kuliah dan menelusuri 4.542 soal katalog..."):
                st.session_state["last_result"] = pipe.predict_and_retrieve(text)

    if st.session_state.get("validation_error"):
        st.markdown(
            f"<div class='bs-alert-box' role='alert'>{html.escape(st.session_state['validation_error'])}</div>",
            unsafe_allow_html=True,
        )

    result = st.session_state.get("last_result")
    if result is None:
        if not st.session_state.get("validation_error"):
            _render_empty_state(pipe.tau)
        return

    _render_verdict_and_probs(result, pipe.tau)

    st.markdown("<h3 class='bs-section-title'>5 soal latihan serupa</h3>", unsafe_allow_html=True)
    scope = {
        STATUS_COURSE: f"Ruang pencarian: Mata kuliah {result['course']}",
        STATUS_RUMPUN: f"Ruang pencarian: Rumpun {result['rumpun']}",
    }.get(result["status"], "Ruang pencarian: Seluruh katalog (4.542 soal)")
    st.caption(scope)

    hits = result["similar_questions"]
    if not hits:
        st.markdown(
            "<div class='bs-alert-box'>Tidak ditemukan soal serupa pada ruang pencarian ini.</div>",
            unsafe_allow_html=True,
        )
        return

    if hits[0]["similarity_score"] < 0.10:
        st.markdown(
            "<div class='bs-alert-box'>"
            "Kemiripan kosinus teratas di bawah 0.10. Bank soal mungkin belum memiliki latihan dengan topik yang tepat sama."
            "</div>",
            unsafe_allow_html=True,
        )

    for idx, hit in enumerate(hits):
        title = f"#{hit['rank']} {hit['course_label']}"
        meta = f"Rumpun {hit.get('rumpun', '-')} | Kemiripan {hit['similarity_score']:.3f}"
        render_question_card(hit, title=title, meta=meta, featured=(idx == 0))


def tab_katalog(pipe) -> None:
    cat: pd.DataFrame = pipe.catalog
    st.session_state.setdefault("cat_rumpun", "Semua")
    st.session_state.setdefault("cat_course", "Semua")
    st.session_state.setdefault("cat_kw", "")
    st.session_state.setdefault("cat_page", 1)

    c1, c2, c3, c4 = st.columns([1, 1.15, 1.35, 0.7], vertical_alignment="bottom")
    rumpun = c1.selectbox(
        "Rumpun ilmu",
        ["Semua", *RUMPUN_TO_COURSES.keys()],
        key="cat_rumpun",
        on_change=_on_rumpun_change,
    )
    courses = sum(RUMPUN_TO_COURSES.values(), []) if rumpun == "Semua" else RUMPUN_TO_COURSES[rumpun]
    course = c2.selectbox(
        "Mata kuliah",
        ["Semua", *courses],
        key="cat_course",
        on_change=_reset_catalog_page,
    )
    kw = c3.text_input(
        "Cari kata atau topik",
        key="cat_kw",
        placeholder="Misal: integral, rekursi, inflasi",
        on_change=_reset_catalog_page,
    )
    is_default = rumpun == "Semua" and course == "Semua" and not kw.strip()
    c4.button(
        "Reset Filter",
        on_click=_reset_catalog_filters,
        disabled=is_default,
        use_container_width=True,
    )

    view = cat
    if rumpun != "Semua":
        view = view[view["rumpun"] == rumpun]
    if course != "Semua":
        view = view[view["course_label"] == course]
    if kw.strip():
        view = view[view["full_text"].str.contains(kw.strip(), case=False, na=False, regex=False)]

    total_rows = len(view)
    if total_rows == 0:
        st.markdown(
            "<div class='bs-empty-sheet'>"
            "<h3 class='bs-section-title' style='margin-top:0;'>Tidak ada soal yang cocok</h3>"
            "<p style='margin:0; color:var(--ink-muted);'>"
            "Ubah kata kunci pencarian atau pilih ulang rumpun dan mata kuliah."
            "</p></div>",
            unsafe_allow_html=True,
        )
        st.button("Reset Semua Filter", key="cat_empty_reset", on_click=_reset_catalog_filters)
        return

    per_page = 10
    pages = max(1, -(-total_rows // per_page))
    page = max(1, min(int(st.session_state.get("cat_page", 1)), pages))
    st.session_state["cat_page"] = page

    start_idx = (page - 1) * per_page + 1
    end_idx = min(total_rows, page * per_page)

    p_info, p_prev, p_num, p_next = st.columns([2.2, 0.85, 1.1, 0.85], vertical_alignment="center")
    p_info.caption(f"Menampilkan {start_idx} sampai {end_idx} dari {total_rows:,} soal")
    if p_prev.button("Sebelumnya", disabled=(page <= 1), use_container_width=True):
        st.session_state["cat_page"] = page - 1
        st.rerun()
    p_num.markdown(
        f"<div style='text-align:center; font-family:var(--font-mono); font-size:0.84rem;'>"
        f"Hal {page} / {pages}</div>",
        unsafe_allow_html=True,
    )
    if p_next.button("Berikutnya", disabled=(page >= pages), use_container_width=True):
        st.session_state["cat_page"] = page + 1
        st.rerun()

    for _, row in view.iloc[start_idx - 1 : end_idx].iterrows():
        card_payload = {
            "question": row["question"],
            "options": {letter: row[f"option_{letter.lower()}"] for letter in "ABCD"},
            "answer": row["answer"],
            "origin": row["origin"],
            "license": row["license"],
            "sample_id": row["sample_id"],
            "kunci_diverifikasi": bool(row.get("kunci_diverifikasi", False)),
        }
        render_question_card(
            card_payload,
            title=str(row["course_label"]),
            meta=f"Rumpun {row['rumpun']} | {row['sample_id']}",
        )


def tab_tentang(pipe) -> None:
    col_method, col_scope = st.columns(2)
    with col_method:
        st.markdown("<h3 class='bs-section-title'>Cara kerja model</h3>", unsafe_allow_html=True)
        st.markdown(
            "Soal diubah menjadi vektor TF-IDF (unigram kata yang dipilih lewat validasi), "
            "lalu Linear SVM terkalibrasi Platt menghitung peluang untuk 23 mata kuliah. "
            "Peluang rumpun adalah jumlah peluang mata kuliah di dalam rumpun tersebut. "
            "Soal latihan serupa dicari memakai kemiripan kosinus TF-IDF di dalam mata kuliah atau rumpun yang ditebak."
        )
    with col_scope:
        st.markdown("<h3 class='bs-section-title'>Batasan jujur</h3>", unsafe_allow_html=True)
        st.markdown(
            "Data latih berasal dari terjemahan Global-MMLU (Apache-2.0), bukan soal asli perguruan tinggi Indonesia. "
            "Cakupan terbatas pada 23 mata kuliah dalam 7 rumpun. Kunci jawaban berasal dari sumber data dan baru sebagian "
            "diaudit manual; aplikasi tidak menjalankan IndoBERT agar tetap ringan di laptop tanpa GPU."
        )

    if SVM_CONFIG_PATH.exists() and TAU_SVM_PATH.exists():
        cfg = json.loads(SVM_CONFIG_PATH.read_text(encoding="utf-8"))
        tau = json.loads(TAU_SVM_PATH.read_text(encoding="utf-8"))
        st.markdown("<h3 class='bs-section-title'>Setelan terkalibrasi dari validasi</h3>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="bs-meta-strip">
                Kosa kata: {cfg['vocab_size']:,} kata | Latih: {cfg['n_train']:,} soal |
                Ambang mata kuliah: {tau['tau_course']:.2f} | Ambang rumpun: {tau['tau_rumpun']:.2f} |
                Gerbang kemiripan: {tau['sim_gate']:.3f} | Latensi CPU: {cfg['latency_ms_per_query_cpu']:.2f} ms/soal
            </div>
            """,
            unsafe_allow_html=True,
        )

    if RESULTS_CSV.exists():
        st.markdown("<h3 class='bs-section-title' style='margin-top:1rem;'>Ringkasan evaluasi terkunci</h3>", unsafe_allow_html=True)
        res_df = pd.read_csv(RESULTS_CSV)
        wanted = [
            ("SVM", "test_terj", "macro_f1", "SVM (Aplikasi)", "Uji terjemahan (n=682) Macro-F1"),
            ("SVM", "test_terj", "acc_when_status_mata_kuliah", "SVM (Aplikasi)", "Uji terjemahan: Akurasi saat yakin"),
            ("SVM", "test_asli", "macro_f1", "SVM (Aplikasi)", "Soal asli tim (n=230) Macro-F1"),
            ("SVM", "test_asli", "acc_when_status_mata_kuliah", "SVM (Aplikasi)", "Soal asli tim: Akurasi saat yakin"),
            ("SVM", "ood_test", "status_ditolak", "SVM (Aplikasi)", "Soal SMA luar cakupan (n=116) Ditolak"),
            ("IndoBERT_mean3seed", "test_terj", "macro_f1", "IndoBERT (3 seed, pembanding)", "Uji terjemahan (n=682) Macro-F1"),
            ("IndoBERT_mean3seed", "test_asli", "macro_f1", "IndoBERT (3 seed, pembanding)", "Soal asli tim (n=230) Macro-F1"),
        ]
        rows_html = []
        for model_key, split_key, metric_key, model_label, desc in wanted:
            sub = res_df[(res_df["model"] == model_key) & (res_df["split"] == split_key) & (res_df["metric"] == metric_key)]
            if sub.empty:
                continue
            r0 = sub.iloc[0]
            val_str = f"{float(r0['value']):.3f}"
            if pd.notna(r0.get("ci_low")) and pd.notna(r0.get("ci_high")):
                interval_str = f"[{float(r0['ci_low']):.3f}, {float(r0['ci_high']):.3f}]"
            elif pd.notna(r0.get("std")):
                interval_str = f"+/- {float(r0['std']):.3f} (std)"
            else:
                interval_str = "-"
            rows_html.append(
                f"<tr><td>{html.escape(model_label)}</td><td>{html.escape(desc)}</td>"
                f"<td class='num'>{val_str}</td><td class='num'>{html.escape(interval_str)}</td></tr>"
            )
        if rows_html:
            st.markdown(
                "<div class='bs-table-wrap'><table class='bs-eval-table'>"
                "<thead><tr><th>Model</th><th>Skenario Uji</th><th>Skor</th><th>Interval / Sebaran</th></tr></thead>"
                f"<tbody>{''.join(rows_html)}</tbody></table></div>",
                unsafe_allow_html=True,
            )

    st.markdown("<h3 class='bs-section-title'>Sebaran katalog per rumpun</h3>", unsafe_allow_html=True)
    if DATASET_STATS_CSV.exists():
        stats_df = pd.read_csv(DATASET_STATS_CSV)
        stats_df = stats_df[stats_df["rumpun"].notna() & (stats_df["rumpun"] != "TOTAL")].copy()
        summary = (
            stats_df.groupby("rumpun", as_index=False)
            .agg(
                mata_kuliah=("course_label", "nunique"),
                katalog=("train", lambda s: 0),
                total=("TOTAL", "sum"),
            )
        )
        cat_counts = pipe.catalog["rumpun"].value_counts().to_dict()
        summary["katalog"] = summary["rumpun"].map(lambda r: int(cat_counts.get(r, 0)))
        summary = summary.sort_values("katalog", ascending=False)
        body = "".join(
            f"<tr><td>{html.escape(str(r['rumpun']))}</td>"
            f"<td class='num'>{int(r['mata_kuliah'])}</td>"
            f"<td class='num'>{int(r['katalog']):,}</td></tr>"
            for _, r in summary.iterrows()
        )
        st.markdown(
            "<div class='bs-table-wrap'><table class='bs-eval-table'>"
            "<thead><tr><th>Rumpun Ilmu</th><th>Jumlah Mata Kuliah</th><th>Soal di Katalog</th></tr></thead>"
            f"<tbody>{body}</tbody></table></div>",
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(page_title="Bank Soal Cerdas Indonesia", layout="wide")
    inject_styles()

    missing = _artifacts_ready()
    if missing:
        st.error(
            "Artefak model belum tersedia: " + ", ".join(missing) + ". "
            "Jalankan `python run_all.py --mode dev` terlebih dahulu."
        )
        st.stop()

    pipe = load_pipeline()
    n_catalog = len(pipe.catalog)
    n_courses = len(pipe.classes)
    n_rumpun = len(RUMPUN_TO_COURSES)

    st.markdown(
        f"""
        <div class="bs-masthead">
            <h1 class="bs-title">Bank Soal Cerdas Indonesia</h1>
            <p class="bs-subtitle">
                Identifikasi mata kuliah untuk soal kuliah S1/D4 dan temukan 5 soal latihan serupa dari katalog terkurasi.
            </p>
            <div class="bs-meta-strip">
                {n_catalog:,} soal katalog | {n_courses} mata kuliah | {n_rumpun} rumpun | Linear SVM terkalibrasi
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if SVM_CONFIG_PATH.exists():
        import sklearn

        trained_ver = json.loads(SVM_CONFIG_PATH.read_text(encoding="utf-8")).get("sklearn_version")
        if trained_ver and trained_ver != sklearn.__version__:
            st.markdown(
                f"<div class='bs-alert-box' role='alert'>"
                f"Model dilatih dengan scikit-learn {html.escape(str(trained_ver))}, "
                f"sedangkan lingkungan aktif memakai {html.escape(str(sklearn.__version__))}. "
                f"Jalankan: <code>pip install scikit-learn=={html.escape(str(trained_ver))}</code>"
                f"</div>",
                unsafe_allow_html=True,
            )

    tab_uji, tab_kat, tab_eval = st.tabs(["Uji Soal", "Katalog", "Evaluasi"])
    with tab_uji:
        tab_klasifikasi(pipe)
    with tab_kat:
        tab_katalog(pipe)
    with tab_eval:
        tab_tentang(pipe)


if __name__ == "__main__":
    main()

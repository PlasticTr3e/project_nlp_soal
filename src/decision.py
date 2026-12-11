"""Two-tier decision rule shared by training, evaluation and the app (one implementation, no drift).

Status:
  "mata_kuliah"  p(best course) >= tau_course                        -> show the course
  "rumpun"       else p(best rumpun) >= tau_rumpun                    -> show only the rumpun
  "ditolak"      else, or the input is far from every training item  -> "Mata kuliah belum dapat dipastikan"

p(rumpun) = sum of the calibrated probabilities of the courses in that rumpun.
Thresholds are chosen on the validation split only (never on a test split).
"""
from __future__ import annotations

import numpy as np

from src.config import COURSE_TO_RUMPUN, MIN_COVERAGE_FALLBACK, RUMPUN_LABELS, TARGET_SELECTIVE_ACC

STATUS_COURSE, STATUS_RUMPUN, STATUS_REJECT = "mata_kuliah", "rumpun", "ditolak"


def rumpun_proba(proba: np.ndarray, classes) -> np.ndarray:
    """(n, n_courses) course probabilities -> (n, n_rumpun) rumpun probabilities, columns ordered as RUMPUN_LABELS."""
    proba = np.atleast_2d(proba)
    out = np.zeros((proba.shape[0], len(RUMPUN_LABELS)))
    for j, c in enumerate(classes):
        out[:, RUMPUN_LABELS.index(COURSE_TO_RUMPUN[str(c)])] += proba[:, j]
    return out


def choose_tau(confidence: np.ndarray, correct: np.ndarray, target: float = TARGET_SELECTIVE_ACC) -> dict:
    """Smallest threshold whose answered items reach `target` accuracy.
    Fallback (target unreachable): best accuracy among thresholds that still answer >= MIN_COVERAGE_FALLBACK."""
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, bool)
    grid = np.round(np.arange(0.0, 1.0, 0.01), 2)
    rows = []
    for t in grid:
        m = confidence >= t
        if m.sum() == 0:
            break
        rows.append((t, m.mean(), correct[m].mean()))
    for t, cov, acc in rows:
        if acc >= target:
            return {"tau": float(t), "coverage": float(cov), "selective_acc": float(acc), "rule": f"acc>={target}"}
    ok = [r for r in rows if r[1] >= MIN_COVERAGE_FALLBACK] or rows
    t, cov, acc = max(ok, key=lambda r: r[2])
    return {"tau": float(t), "coverage": float(cov), "selective_acc": float(acc),
            "rule": f"fallback: target {target} tidak tercapai, akurasi terbaik dengan coverage>={MIN_COVERAGE_FALLBACK}"}


def risk_coverage(confidence: np.ndarray, correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-np.asarray(confidence))
    c = np.asarray(correct, float)[order]
    n = np.arange(1, len(c) + 1)
    return n / len(c), np.cumsum(c) / n  # coverage, selective accuracy


def putuskan(
    proba: np.ndarray,
    classes,
    tau_course: float,
    tau_rumpun: float,
    max_sim: np.ndarray | None = None,
    sim_gate: float | None = None,
) -> list[dict]:
    """Vectorized two-tier decision. Returns one dict per row."""
    proba = np.atleast_2d(proba)
    classes = np.asarray(classes)
    rp = rumpun_proba(proba, classes)
    out = []
    for i in range(proba.shape[0]):
        ci, ri = int(proba[i].argmax()), int(rp[i].argmax())
        pc, pr = float(proba[i, ci]), float(rp[i, ri])
        far = sim_gate is not None and max_sim is not None and float(max_sim[i]) < sim_gate
        if far:
            status = STATUS_REJECT
        elif pc >= tau_course:
            status = STATUS_COURSE
        elif pr >= tau_rumpun:
            status = STATUS_RUMPUN
        else:
            status = STATUS_REJECT
        out.append({
            "status": status,
            "course": str(classes[ci]), "p_course": pc,
            "rumpun": RUMPUN_LABELS[ri], "p_rumpun": pr,
            "far_from_bank": bool(far),
        })
    return out

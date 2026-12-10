"""End-to-end runner (V3).

Fase 3 (Colab, GPU):   python run_all.py --mode dev
Fase 5 (Colab, ONCE):  python run_all.py --mode final          # needs data/manual/test_asli.csv
Laptop / no GPU:       python run_all.py --mode dev --skip-indobert --no-dense
Code check only:       python run_all.py --mode dev --smoke    # tiny IndoBERT run, results are NOT valid

Order: data_prep -> train_svm -> build_retrieval_index -> train_indobert -> evaluate
In final mode, training is NOT repeated: models and thresholds from the dev run are frozen.
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["dev", "final"], default="dev")
    ap.add_argument("--skip-indobert", action="store_true", help="skip IndoBERT (no GPU)")
    ap.add_argument("--no-dense", action="store_true", help="skip E5 dense index (retrieval ablation)")
    ap.add_argument("--smoke", action="store_true", help="tiny IndoBERT run to check the code (results invalid)")
    ap.add_argument("--rerun-reason", default=None, help="required to repeat a final run (logged for the paper)")
    a = ap.parse_args()

    from src.data_prep import run_data_prep
    from src.evaluate import run_evaluation

    if a.mode == "dev":
        from src.build_retrieval_index import run_build_retrieval_index
        from src.train_svm import run_train_svm

        run_data_prep()
        run_train_svm()
        run_build_retrieval_index(with_dense=not a.no_dense)
        if not a.skip_indobert:
            from src.train_indobert import run_train_indobert

            run_train_indobert(fast_smoke=a.smoke)
        run_evaluation("dev")
    else:
        # Re-run data_prep only to load/validate test_asli.csv; train/val/test_terj are deterministic (seed 42),
        # so the splits the models were trained on do not change. Then open the test sets once.
        run_data_prep()
        run_evaluation("final", a.rerun_reason)


if __name__ == "__main__":
    main()

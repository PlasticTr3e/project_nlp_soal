import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.build_retrieval_index import run_build_retrieval_index
from src.data_prep import run_data_prep
from src.evaluate import run_evaluation
from src.train_indobert import run_train_indobert
from src.train_svm import run_train_svm


def main() -> None:

    cuda_ok = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    print(f"[Env] PyTorch={torch.__version__} | CUDA Available={cuda_ok} | Device={device_name}\n")

    run_data_prep()

    run_train_svm()

    run_build_retrieval_index()

    run_train_indobert()

    run_evaluation()


if __name__ == "__main__":
    main()

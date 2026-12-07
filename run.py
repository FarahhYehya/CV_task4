"""Starts the backend with the C++ or the Python implementation (D32).

Run from CV_task4 (venv active):
  python run.py                          -> C++ (default)
  python run.py --impl python --reload   -> Python reference code, restart on file change

Why an environment variable: uvicorn --reload runs the app in a NEW child process. The child does not
see this script's arguments, but it inherits the environment, so app/implementation.py reads CV_IMPL.
"""

import argparse
import os
import sys
from pathlib import Path

import uvicorn

CV_TASK4_DIR = Path(__file__).resolve().parent
CPP_MODULE_DIR = CV_TASK4_DIR / "cpp" / "build" / "Release"  # where the built project4 module is


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the Task 4 backend.")
    parser.add_argument("--impl", choices=["cpp", "python"], default="cpp",
                        help="code for optimal, otsu, spectral, kmeans, agglomerative (default: cpp)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="restart when a Python file changes")
    args = parser.parse_args()

    os.environ["CV_IMPL"] = args.impl
    # project4 is always needed (local, region growing, mean shift are C++ only).
    # The --reload child gets a copy of this sys.path (multiprocessing "spawn" sends it along).
    sys.path.insert(0, str(CPP_MODULE_DIR))

    print(f"Backend implementation: {args.impl}")
    uvicorn.run("app.main:app", port=args.port, reload=args.reload, app_dir=str(CV_TASK4_DIR))


if __name__ == "__main__":
    main()

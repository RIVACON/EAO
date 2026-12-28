# Check if all the notebooks collected in the documentation run successfully
import argparse
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import nbformat
from nbconvert.preprocessors import CellExecutionError, ExecutePreprocessor

warnings.filterwarnings("ignore")

# Do not evaluate blacklist of notebooks (e.g., with long run-time)
blacklist = ["large_problems.ipynb"]


def get_installed_kernels() -> dict[str, dict]:
    """Return {kernel_name: spec_dict} from jupyter kernelspec."""
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "jupyter", "kernelspec", "list", "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        return data.get("kernelspecs", {})
    except Exception:
        return {}


def resolve_kernel_name(requested_kernel: str | None = None) -> str:
    """Pick an installed Jupyter kernel, preferring requested/env/eao_env."""
    installed = get_installed_kernels()
    installed_names = list(installed.keys())

    candidates = [
        requested_kernel,
        os.getenv("EAO_NOTEBOOK_KERNEL"),
        os.getenv("CONDA_DEFAULT_ENV"),
        "eao_env",
        "python3",
    ]

    for candidate in candidates:
        if candidate and candidate in installed:
            return candidate

    current_exe = os.path.normcase(os.path.abspath(sys.executable))
    for name, spec in installed.items():
        resource_dir = spec.get("resource_dir", "")
        if not resource_dir:
            continue
        kernel_json = Path(resource_dir) / "kernel.json"
        try:
            argv = json.loads(kernel_json.read_text(encoding="utf-8")).get("argv", [])
            if argv and os.path.normcase(os.path.abspath(argv[0])) == current_exe:
                return name
        except Exception:
            continue

    if installed_names:
        return installed_names[0]

    return "python3"


def execute_notebook(
    notebook_file: str | Path,
    notebook_folder: str | Path,
    kernel_name: str = "eao_env",
    timeout: int = 1800,
) -> bool:
    """Run a Jupyter notebook and return True if all cells succeed."""
    folder_path = Path(notebook_folder)
    notebook_path = folder_path / notebook_file
    try:
        with open(notebook_path, "r", encoding="utf-8") as f:
            nb = nbformat.read(f, as_version=4)

        ep = ExecutePreprocessor(timeout=timeout, kernel_name=kernel_name)
        ep.preprocess(nb, {"metadata": {"path": str(folder_path)}})

    except FileNotFoundError:
        print(f"Notebook file not found: {notebook_path}")
        return False

    except CellExecutionError as e:
        print(e)
        print(
            f"Error executing notebook {notebook_path}"
            "\nPlease load it manually for debugging."
        )
        return False

    print(f"Notebook {notebook_path}: SUCCESS")
    return True


def find_all_notebooks() -> list[tuple[str, str]]:
    """Find all non-blacklisted notebooks under doc/source/samples subdirectories."""
    path_all_notebooks = Path("doc") / "source" / "samples"
    if not path_all_notebooks.is_dir():
        print(f"Samples folder not found: {path_all_notebooks}")
        return []

    pairs: list[tuple[str, str]] = []
    for folder in sorted(path_all_notebooks.iterdir()):
        if folder.is_dir():
            print(f"Checking folder {folder}")
            for file in sorted(folder.iterdir()):
                if file.suffix == ".ipynb":
                    if file.name not in blacklist:
                        print(f"\t{file.name}")
                        pairs.append((str(folder), file.name))
                    else:
                        print(f"ignored \t{file.name}")
        else:
            print(f"File {folder} not a folder: SKIP")
    return pairs


def test_notebook_execution(requested_kernel: str | None = None) -> bool:
    """Run all notebooks and return True if there are no errors."""
    folder_file_pairs = find_all_notebooks()
    tot = len(folder_file_pairs)
    print(f"Total of {tot} notebooks to run.")
    fail: list[str] = []

    kernel_name = resolve_kernel_name(requested_kernel)
    print(f"Using Jupyter kernel: {kernel_name}")

    for path_folder, filename in folder_file_pairs:
        full_file = Path(path_folder) / filename
        print(f"Testing: {full_file}")
        res = execute_notebook(filename, path_folder, kernel_name=kernel_name)
        if not res:
            print(f"Notebook: {full_file}: FAIL")
            fail.append(str(full_file))

    if fail:
        print("The following notebooks FAILED:")
        for fullfile in fail:
            print(fullfile)
        return False
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EAO sample notebooks.")
    parser.add_argument(
        "--kernel",
        default=None,
        help="Jupyter kernel name to use (auto-detected if omitted).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    res = test_notebook_execution(requested_kernel=args.kernel)
    print(res)
    if res:
        print("Running Samples: SUCCESS")
        sys.exit(0)
    else:
        print("Running Samples: FAIL")
        sys.exit(1)

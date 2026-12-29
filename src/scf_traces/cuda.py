"""Check a CUDA 12 installation and optionally link the cuSOLVER wheel inside a venv."""

import argparse
import sys
import sysconfig
from pathlib import Path


def link_solver(root):
    """GPU4PySCF looks for the unversioned name, absent from some NVIDIA wheels."""
    library = root / "nvidia" / "cusolver" / "lib"
    alias = library / "libcusolver.so"
    version = library / "libcusolver.so.11"
    if version.is_file() and not alias.exists() and not alias.is_symlink():
        if sys.prefix == sys.base_prefix or not library.resolve().is_relative_to(Path(sys.prefix).resolve()):
            raise RuntimeError("Only link cuSOLVER inside an active virtual environment.")
        alias.symlink_to(version.name)
        print(f"Linked {alias} to {version.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--link", action="store_true", help="Add the missing libcusolver.so alias in this venv"
    )
    args = parser.parse_args()
    try:
        if args.link:
            link_solver(Path(sysconfig.get_path("purelib")))
        import cupy as cp
        import gpu4pyscf

        device = cp.cuda.Device()
        print(f"GPU4PySCF {gpu4pyscf.__version__}, CuPy {cp.__version__}, CUDA device {device.id}")
        if float(cp.ones(1).sum()) != 1.0:
            raise RuntimeError("CUDA array check failed")
    except (ImportError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

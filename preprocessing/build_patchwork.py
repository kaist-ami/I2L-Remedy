"""Build the standalone Python binding from the pinned Patchwork++ source."""
import argparse
import os
from pathlib import Path
import subprocess
import sysconfig

import pybind11


REVISION = "12c08f7d37bf828fb451a735879cb22e3e9f112d"
EIGEN_REVISION = "dde02fceedfc1ba09d4d4f71a2b5dafcfcb85491"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Clean patchwork-plusplus checkout")
    parser.add_argument("eigen", type=Path, help="Eigen 3.3.4 source directory")
    args = parser.parse_args()
    src = args.source.resolve()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=src, text=True).strip()
    if head != REVISION:
        parser.error(f"Expected Patchwork++ {REVISION}, got {head}")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "patchworkpp", "python_wrapper"],
                   cwd=src, check=True)
    eigen = args.eigen.resolve()
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=eigen, text=True).strip() != EIGEN_REVISION:
        parser.error(f"Expected Eigen 3.3.4 at {EIGEN_REVISION}")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "Eigen"], cwd=eigen, check=True)
    output = Path(__file__).resolve().with_name("pypatchworkpp" + sysconfig.get_config_var("EXT_SUFFIX"))
    if output.exists():
        parser.error(f"Move the existing binding aside before rebuilding: {output}")
    subprocess.run([
        os.environ.get("CXX", "c++"), "-O3", "-DNDEBUG", "-std=gnu++14", "-fPIC", "-shared",
        "-fvisibility=hidden", "-isystem", str(eigen), "-I" + sysconfig.get_path("include"),
        "-I" + pybind11.get_include(), "-Ipatchworkpp/include", "python_wrapper/pybinding.cpp",
        "patchworkpp/src/patchworkpp.cpp", "-o", str(output),
    ], cwd=src, check=True)
    print(f"Built {output.name}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build an isolated copy of the released SpInfer bitmap kernel for the A100 sweep."""
import argparse
import shutil
from pathlib import Path


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError("Unexpected SpInfer source near " + repr(old))
    return source.replace(old, new)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    original = args.upstream.resolve()
    output = args.output.resolve()
    if original == output or original in output.parents:
        parser.error("Choose a new output directory outside the upstream source.")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(str(original / "csrc"), str(output / "csrc"))
    for folder, filename in [("build", "SpMM_API.cuh"), ("kernel_benchmark", "spmm_test_utils.h")]:
        (output / folder).mkdir()
        shutil.copy2(str(original / folder / filename), str(output / folder / filename))
    shutil.copy2(str(Path(__file__).with_name("near30.cu")), str(output / "kernel_benchmark"))
    launcher = output / "csrc" / "SpMM_API.cu"
    source = launcher.read_text()
    # Every invocation of the driver runs one input in one process. A host-side
    # capacity avoids copying the device-side maximum back during timed calls.
    anchor = "template<typename TilingConfig>\nstatic void SpMM_SplitK_Kernel_Ex_bitmap_v3"
    capacity = """static int near30_tile_capacity = 0;
extern "C" void near30_set_tile_capacity(int capacity) {
    near30_tile_capacity = capacity;
}

"""
    source = replace_once(source, anchor, capacity + anchor)
    source = replace_once(source, "static int SHMEM_SZ =", "const int SHMEM_SZ =")
    source = replace_once(source, "2304 * sizeof(half)", "near30_tile_capacity * sizeof(half)")
    launcher.write_text(source)
    (output / "build_near30.sh").write_text("""#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
nvcc_bin="${NVCC:-nvcc}"
flags=(-arch="${SPINFER_CUDA_ARCH:-sm_80}" -maxrregcount=255 --use_fast_math)
"$nvcc_bin" "${flags[@]}" -std=c++11 -Xcompiler -fPIC --shared csrc/SpMM_API.cu -o build/libSpMM_API.so -lcublas -lcusparse
"$nvcc_bin" "${flags[@]}" -std=c++14 -Ibuild kernel_benchmark/near30.cu -Lbuild -lSpMM_API -lcublas -lcusparse -Xlinker -rpath -Xlinker '$ORIGIN/build' -o near30
""")


if __name__ == "__main__":
    main()

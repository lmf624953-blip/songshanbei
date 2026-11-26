#!/usr/bin/env bash
set -eo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/env/machine.local.sh"
export PATH="$SONGSHAN_GCC_ROOT/bin:$PATH"
for directory in lib64 isl/lib gmp/lib mpfr/lib mpc/lib; do
    export LD_LIBRARY_PATH="$SONGSHAN_GCC_ROOT/$directory:${LD_LIBRARY_PATH:-}"
done
export CC="$SONGSHAN_GCC_ROOT/bin/gcc"
export CXX="$SONGSHAN_GCC_ROOT/bin/g++"
mkdir -p "$project_root/sources"
build_dir="$project_root/sources/xmake-build"
if [[ ! -d "$build_dir" ]]; then
    cp -a "$SONGSHAN_STORAGE/sources/xmake" "$build_dir"
fi
cd "$build_dir"
./configure --prefix="$project_root/.local"
make -j "${SONGSHAN_BUILD_JOBS:-4}"
make install
"$project_root/.local/bin/xmake" --version

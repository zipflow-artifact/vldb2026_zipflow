curr_path=$(pwd)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo $curr_path
echo $SCRIPT_DIR
nvcomp_path="$SCRIPT_DIR/nvCOMP_baseline/nvCOMP/benchmarks/build"
mkdir -p "$nvcomp_path"
cd $nvcomp_path || return
# cmake clean || return
# cmake --target clean || return
rm -rf $nvcomp_path/*
# cmake clean || return
cmake -DCMAKE_PREFIX_PATH="$SCRIPT_DIR/nvcomp/lib/cmake/nvcomp" .. || return
make all -j || return
cd $curr_path || return
echo "Finish nvcomp MAKE"
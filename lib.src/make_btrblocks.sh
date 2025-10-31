SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "$SCRIPT_DIR"

rm -rf "$SCRIPT_DIR/btrblocks/build"
mkdir -p "$SCRIPT_DIR/btrblocks/build"
cd "$SCRIPT_DIR/btrblocks/build"
cmake ..
make example_compression -j
cd "$SCRIPT_DIR"

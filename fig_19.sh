if [ $# -lt 1 ]; then
    echo "Usage: $0 <file_path>"
    exit 1
fi

python3 ./run_profile_for_optimal_order.py "$1/"

for i in {1..22}; do
    python3 ./run_end2end.py -f "$1/" -q $i -o nocomp
    python3 ./run_end2end.py -f "$1/" -q $i -o nvcomp
    python3 ./run_end2end.py -f "$1/" -q $i -o serial
    python3 ./run_end2end.py -f "$1/" -q $i -o pipe
done


##Run duckdb benchmarks
echo "Creating DuckDB database..."
python3 ./lib.src/duckdb_1.4.1_artifact/create_db.py
echo "Executing DuckDB queries..."
python3 ./lib.src/duckdb_1.4.1_artifact/duck_run.py
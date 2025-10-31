import run_nvcomp_bestcomp
import parquet_test
import os
import json
import zipflow
import compressors.decomp_file_functions
import subprocess
import re
import argparse

files = [
    "L_COMMITDATE",
    "L_DISCOUNT",
    "L_EXTENDEDPRICE",
    "L_LINESTATUS",
    "L_ORDERKEY",
    "L_PARTKEY",
    "L_QUANTITY",
    "L_RECEIPTDATE",
    "L_RETURNFLAG",
    "L_SHIPDATE",
    "L_SHIPINSTRUCT",
    "L_SHIPMODE",
    "L_SUPPKEY",
    "L_TAX",
    "O_COMMENT",
    "O_CUSTKEY",
    "O_ORDERDATE",
    "O_ORDERKEY",
    "O_SHIPPRIORITY",
    "O_TOTALPRICE",
    "PS_AVAILQTY",
    "PS_PARTKEY",
    "PS_SUPPKEY",
    "PS_SUPPLYCOST"
]




zipflow_output_file = "./log/zipflow_file_level.json"


def run_parquet_best_comp(tensor_dir, log_json, file_list):
    column_codec_pairs = [
        ("L_COMMITDATE", "RLE_DICT"),
        ("L_DISCOUNT", "RLE_DICT"),
        ("L_EXTENDEDPRICE", "BYTE_STREAM_SPLIT"),
        ("L_LINESTATUS", "RLE_DICT"),
        ("L_ORDERKEY", "DELTA"),
        ("L_PARTKEY", "DELTA"),
        ("L_QUANTITY", "RLE_DICT"),
        ("L_RECEIPTDATE", "RLE_DICT"),
        ("L_RETURNFLAG", "RLE_DICT"),
        ("L_SHIPDATE", "RLE_DICT"),
        ("L_SHIPINSTRUCT", "RLE_DICT"),
        ("L_SHIPMODE", "RLE_DICT"),
        ("L_SUPPKEY", "DELTA"),
        ("L_TAX", "RLE_DICT"),
        ("O_COMMENT", "DELTA_LENGTH_BYTE_ARRAY"),
        ("O_CUSTKEY", "DELTA"),
        ("O_ORDERDATE", "RLE_DICT"),
        ("O_ORDERKEY", "DELTA"),
        ("O_ORDERPRIORITY", "RLE_DICT"),
        ("O_SHIPPRIORITY", "RLE_DICT"),
        ("O_TOTALPRICE", "BYTE_STREAM_SPLIT"),
        ("PS_AVAILQTY", "RLE_DICT"),
        ("PS_PARTKEY", "DELTA"),
        ("PS_SUPPKEY", "DELTA"),
        ("PS_SUPPLYCOST", "RLE_DICT"),
    ]
    if not os.path.exists(log_json):
        with open(log_json, "w") as f:
            json.dump({}, f, indent=4)
    log = {}
    with open(log_json, "r") as f:
        log = json.load(f)
    for file, encode in column_codec_pairs:
        print(f"Running parquet compression for column: {file}")
        if file not in file_list:
            continue
        file_name, encode, compress, encoded_ratio, compressed_ratio = parquet_test.run_comp(tensor_dir + file + ".npy", "./tmp", encode, "zstd")
        if file_name not in log:
            log[file_name] = {}
        log[file_name]["parquet"] = {
            "encoding": encode,
            "compression": compress,
            "encoded_ratio": encoded_ratio,
            "compressed_ratio": compressed_ratio
        }
    with open(log_json, "w") as f:
        json.dump(log, f, indent=4)
    print("Results saved to ", log_json)


# def run_parquet_zstd_comp():
#     parquet_test.run_comp()

def run_btrblock_best_comp(tensor_dir, log_json, file_list):
    data=[
    "L_COMMITDATE 3",
    "L_DISCOUNT 3",
    "L_EXTENDEDPRICE 3",
    "L_LINESTATUS 1",
    "L_ORDERKEY 2",
    "L_PARTKEY 2",
    "L_QUANTITY 2",
    "L_RECEIPTDATE 3",
    "L_RETURNFLAG 1",
    "L_SHIPDATE 3",
    "L_SHIPINSTRUCT 1",
    "L_SHIPMODE 1",
    "L_SUPPKEY 2",
    "L_TAX 3",
    "O_COMMENT 3",
    "O_CUSTKEY 2",
    "O_ORDERDATE 3",
    "O_ORDERKEY 2",
    "O_SHIPPRIORITY 2",
    "O_TOTALPRICE 3",
    "PS_AVAILQTY 2",
    "PS_PARTKEY 2",
    "PS_SUPPKEY 2",
    "PS_SUPPLYCOST 3"
    ]
    btrblock_path = os.path.dirname(os.path.abspath(__file__)) + "/lib/btrblocks/build/"
    # Delete the raw output file if it exists
    btrblocks_raw_output = "./log/btrblocks_raw_output.txt"
    if os.path.exists(btrblocks_raw_output):
        os.remove(btrblocks_raw_output)

    # Split the data string into lines and parse each line
    for entry in data:
        parts = entry.strip().split()
        if len(parts) != 2:
            continue
        col_name, data_type = parts
        if col_name not in file_list:
            continue
        print(f"Running btrblock compression for column: {col_name}")
        with open(btrblocks_raw_output, "a") as out_f:
            npy_path = tensor_dir + f"{col_name}.npy"
            try:
                subprocess.run(
                    [btrblock_path + "example_compression", "5", npy_path, data_type],
                    check=True,
                    stdout=out_f,
                    stderr=out_f
                )
            except subprocess.CalledProcessError as e:
                out_f.write(f"Compression failed for {col_name}: {e}\n")
            out_f.write(f"Column: {col_name}, Data Type: {data_type}\n")

        # out_f.write("Done\n")
    parse_btrblock_output("./log/btrblocks_raw_output.txt", log_json)

def parse_btrblock_output(input_file, output_json):
    with open(input_file, 'r') as file:
        input_text = file.read()
    with open(output_json, "r") as f:
        json_data = json.load(f)

    # Regular expression to capture column name and compression ratio
    # Example line: "- compression ratio 15.0542"
    # Followed by: "Column: L_DISCOUNT, Data Type: 3"
    pattern = r'compression ratio ([0-9.]+).*?Column: ([A-Z_]+),'

    matches = re.findall(pattern, input_text, re.DOTALL)

    for comp_ratio, column_name in matches:
        try:
            print(f"Column: {column_name}, Compression Ratio: {comp_ratio}")
            comp_ratio = float(comp_ratio)
        except ValueError:
            print(f"Invalid compression ratio '{comp_ratio}' for column '{column_name}'")
            continue
        if column_name not in json_data:
            json_data[column_name] = {}
        json_data[column_name]["btrblock"] = {
            "compression_ratio": float(1/comp_ratio)
        }
    with open(output_json, "w") as f:
        json.dump(json_data, f, indent=4)
    print("Results saved to ", output_json)

    return json_data

def prepare_compressed_proposed(file_name, tensor_dir):
    uppercase_file_name = file_name.upper()
    if "O_COMMENT" in uppercase_file_name:
        # print("O_COMMENT uses CPU for compression")
        column = zipflow.from_npy(tensor_dir + uppercase_file_name + ".npy").cpu()
    else:
        column = zipflow.from_npy(tensor_dir + uppercase_file_name + ".npy",  zipflow.device())
    compress_function_str = "compress_" + file_name.lower()
    compress_function = getattr(compressors.decomp_file_functions, compress_function_str)
    column_comp, column_const = compress_function(column)
    del column
    return column_comp, column_const

def copy_and_decompress(compressed, comp_const, decompress_func):
    compressed = compressed.to(zipflow.device(), non_blocking=True)
    decompressed = decompress_func(compressed, comp_const)
    return decompressed

def move_data(data):
    return data.to(zipflow.device())

def run_files_movement(tensor_dir, target_files):
    print(f"Running ZipFlow experiment...")
    proposed_latency = {}
    try:
        with open(zipflow_output_file, 'r') as f:
            proposed_latency = json.load(f)
    except FileNotFoundError:
        proposed_latency = {}
    for file_name in target_files:
        print(f"Running Zipflow benchmark on {file_name} ")
        column_comp, column_const = prepare_compressed_proposed(file_name, tensor_dir)
        column_comp = column_comp.to("cpu", non_blocking=True).pin_memory()
        decomp_func = getattr(compressors.decomp_file_functions, "decompress_" + file_name.lower())
        io_latency = zipflow.perform(lambda: move_data(column_comp))
        x = column_comp.to(zipflow.device())
        total_latency = zipflow.perform(lambda: copy_and_decompress(column_comp, column_const, decomp_func))
        decomp_latency = zipflow.perform(lambda: decomp_func(x, column_const))

        decompressed = decomp_func(x, column_const)
        decompression_throughput = column_comp.nbytes / decomp_latency / 1024 / 1024 / 1024  # GB/s
        compression_ratio = column_comp.nbytes / decompressed.nbytes
        proposed_latency[file_name] = {
            "decompression_throughput": decompression_throughput,
            "compression_ratio": compression_ratio,
            "io_latency": io_latency,
            "decomp_latency": decomp_latency,
            "total_latency": total_latency
        }

    with open(zipflow_output_file, 'w') as f:
        json.dump(proposed_latency, f, indent=4)
    print("Results saved to ", zipflow_output_file)


def check_values_fig16(file_list):
    if not os.path.exists(zipflow_output_file):
        return file_list
    with open(zipflow_output_file, "r") as f:
        data = json.load(f)

    target_file_list = []
    for file_name in file_list:
        if "compression_ratio" not in data.get(file_name, {}):
            # print(f"Missing compression_ratio for {file_name}")
            target_file_list.append(file_name)

    return target_file_list


def add_zipflow_in_fig16_log(file_list, log_file):
    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            outlog = json.load(f)
    else:
        outlog = {}
    
    with open(zipflow_output_file, "r") as f:
        data = json.load(f)

    for file_name in file_list:
        outlog.setdefault(file_name, {})
        outlog[file_name].setdefault("zipflow", {})
        outlog[file_name]["zipflow"]["compression_ratio"] = data.get(file_name, {}).get("compression_ratio", 0)

    with open(log_file, "w") as f:
        json.dump(outlog, f, indent=4)
    print("Results saved to ", log_file)
    

def main():
    parser = argparse.ArgumentParser(description="Run compression benchmarks.")
    parser.add_argument("-t", "--target_directory", type=str, required=True, help="Directory for input tensors")
    parser.add_argument("-l", "--log_file", type=str, default="./log/fig16.json", help="Path to log file")
    args = parser.parse_args()
    if not args.log_file.endswith('.json'):
        raise ValueError("Log file must have a .json extension.")
    
    os.makedirs("./log", exist_ok=True)
    tensor_dir = args.target_directory + "/"
    log_file = args.log_file
    file_list = files
    run_nvcomp_bestcomp.run_nvcomp_decomp(tensor_dir, log_file, file_list)
    run_parquet_best_comp(tensor_dir, log_file, file_list)
    run_btrblock_best_comp(tensor_dir, log_file, file_list)
    target_files = check_values_fig16(file_list)
    print(f"Files to process for ZipFlow: {target_files}")
    run_files_movement(tensor_dir, target_files)
    add_zipflow_in_fig16_log(file_list, log_file)

    print("All results saved to ", log_file)
if __name__ == "__main__":
    main()
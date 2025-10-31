import json
import sys
import zipflow
import compressors.decomp_file_functions
from fig_16 import move_data, copy_and_decompress

zipflow_output_file = "./log/zipflow_file_level.json"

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


extra_files = [
    "O_ORDERPRIORITY",
    "C_MKTSEGMENT",
    "C_PHONE_dict",
    "C_NATIONKEY",
    "C_CUSTKEY",
    "C_ACCTBAL",
    "C_PHONE",
    "C_NAME",
    "C_ADDRESS",
    "C_COMMENT",
    "N_NATIONKEY",
    "N_NAME",
    "N_REGIONKEY",
    "R_REGIONKEY",
    "R_NAME",
    "P_SIZE",
    "P_MFGR",
    "P_TYPE",
    "P_CONTAINER",
    "P_BRAND",
    "P_NAME_dict",
    "P_NAME",
    "P_PARTKEY",
    "P_NAME_codes",
    "S_SUPPKEY",
    "S_NATIONKEY",
    "S_NAME",
    "S_ADDRESS",
    "S_PHONE",
    "S_ACCTBAL",
    "S_COMMENT_dict",
    "S_COMMENT_codes",
    "O_ORDERSTATUS"
]



def measure_extra_file_latency(tensor_dir, files, output_file):
    profiled_latency = {}
    try:
        with open(output_file, 'r') as f:
            profiled_latency = json.load(f)
    except FileNotFoundError:
        profiled_latency = {}
    # measure extra files
    for file_name in files:
        column = zipflow.from_npy(tensor_dir + file_name + ".npy",  "cpu").pin_memory()
        io_latency = zipflow.perform(lambda: column.to(zipflow.device()))
        profiled_latency[file_name] = {"io_latency": io_latency, "decomp_latency": 0}
    with open(output_file, 'w') as f:
        json.dump(profiled_latency, f, indent=4)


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

def profile_files_movement(tensor_dir, target_files):
    proposed_latency = {}
    try:
        with open(zipflow_output_file, 'r') as f:
            proposed_latency = json.load(f)
    except FileNotFoundError:
        proposed_latency = {}
    for file_name in target_files:
        print(f"Profiling Zipflow benchmark on {file_name} ")
        if file_name in proposed_latency and "decomp_latency" in proposed_latency[file_name] and "io_latency" in proposed_latency[file_name]:
            print(f"Skipping {file_name} as it is already profiled.")
            continue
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


def main():
    profile_files_movement(sys.argv[1], files)
    measure_extra_file_latency(sys.argv[1], extra_files, zipflow_output_file)

if __name__ == "__main__":
    main()
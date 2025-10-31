import re
import compressors.ans_kernels.rans_decomp as rans
import compressors.decomp_file_functions
import torch
import zipflow
import os
import numpy
import sys
import json
import argparse
import time
from run_nvcomp_files_optimal import nvcomp_optimal
import subprocess


device = zipflow.device()
bandwidth_drop = int(os.environ.get('DROP', 1))
first_stream = torch.cuda.Stream()
secondary_stream = torch.cuda.Stream()
# tpch_file_orders = [
#     ['L_EXTENDEDPRICE', 'L_DISCOUNT', 'L_TAX', 'L_QUANTITY', 'L_SHIPDATE', 'L_RETURNFLAG', 'L_LINESTATUS'],
#     ['PS_PARTKEY', 'PS_SUPPKEY', 'PS_SUPPLYCOST', 'S_NAME', 'S_NATIONKEY', 'S_SUPPKEY', 'P_SIZE', 'P_TYPE', 'R_NAME', 'R_REGIONKEY', 'N_NAME', 'N_REGIONKEY', 'N_NATIONKEY', 'S_COMMENT_codes', 'S_ACCTBAL', 'S_PHONE', 'S_ADDRESS', 'P_MFGR', 'P_PARTKEY'],
#     ['O_SHIPPRIORITY', 'O_ORDERKEY', 'L_ORDERKEY', 'L_EXTENDEDPRICE', 'L_DISCOUNT', 'L_SHIPDATE', 'O_CUSTKEY', 'O_ORDERDATE', 'C_MKTSEGMENT', 'C_CUSTKEY'],
#     ['O_ORDERKEY', 'L_ORDERKEY', 'L_RECEIPTDATE', 'L_COMMITDATE', 'O_ORDERDATE', 'O_ORDERPRIORITY'],
#     ['O_ORDERKEY', 'L_ORDERKEY', 'L_EXTENDEDPRICE', 'L_DISCOUNT', 'L_SUPPKEY', 'O_CUSTKEY', 'O_ORDERDATE', 'S_SUPPKEY', 'R_NAME', 'R_REGIONKEY', 'N_REGIONKEY', 'N_NAME', 'N_NATIONKEY', 'S_NATIONKEY', 'C_NATIONKEY', 'C_CUSTKEY'],
#     ['L_EXTENDEDPRICE', 'L_DISCOUNT', 'L_QUANTITY', 'L_SHIPDATE'],
#     ['O_ORDERKEY', 'L_ORDERKEY', 'L_EXTENDEDPRICE', 'L_DISCOUNT', 'L_SUPPKEY', 'L_SHIPDATE', 'O_CUSTKEY', 'C_CUSTKEY', 'N_NAME', 'N_NATIONKEY', 'C_NATIONKEY', 'S_NATIONKEY', 'S_SUPPKEY'],
#     ['O_ORDERKEY', 'L_ORDERKEY', 'L_EXTENDEDPRICE', 'L_DISCOUNT', 'L_PARTKEY', 'L_SUPPKEY', 'O_CUSTKEY', 'O_ORDERDATE', 'S_NATIONKEY', 'S_SUPPKEY', 'R_NAME', 'R_REGIONKEY', 'N_NAME', 'N_REGIONKEY', 'N_NATIONKEY', 'C_NATIONKEY', 'C_CUSTKEY', 'P_TYPE', 'P_PARTKEY'],
#     ['O_ORDERKEY', 'PS_PARTKEY', 'PS_SUPPKEY', 'L_ORDERKEY', 'L_EXTENDEDPRICE', 'L_DISCOUNT', 'L_PARTKEY', 'L_SUPPKEY', 'L_QUANTITY', 'O_ORDERDATE', 'PS_SUPPLYCOST', 'S_NATIONKEY', 'S_SUPPKEY', 'N_NAME', 'N_NATIONKEY', 'P_NAME_codes', 'P_PARTKEY', 'P_NAME_dict'],
#     ['O_ORDERKEY', 'L_ORDERKEY', 'L_EXTENDEDPRICE', 'L_DISCOUNT', 'L_RETURNFLAG', 'O_CUSTKEY', 'O_ORDERDATE', 'C_COMMENT', 'C_ACCTBAL', 'C_PHONE', 'C_NATIONKEY', 'C_ADDRESS', 'N_NAME', 'N_NATIONKEY', 'C_NAME', 'C_CUSTKEY'],
#     ['PS_PARTKEY', 'PS_SUPPKEY', 'PS_AVAILQTY', 'PS_SUPPLYCOST', 'N_NAME', 'N_NATIONKEY', 'S_NATIONKEY', 'S_SUPPKEY'],
#     ['O_ORDERKEY', 'L_ORDERKEY', 'L_SHIPDATE', 'L_RECEIPTDATE', 'L_COMMITDATE', 'L_SHIPMODE', 'O_ORDERPRIORITY'],
#     ['O_COMMENT', 'O_CUSTKEY', 'C_CUSTKEY'],
#     ['L_EXTENDEDPRICE', 'L_DISCOUNT', 'L_PARTKEY', 'L_SHIPDATE', 'P_TYPE', 'P_PARTKEY'],
#     ['L_EXTENDEDPRICE', 'L_DISCOUNT', 'L_SUPPKEY', 'L_SHIPDATE', 'S_PHONE', 'S_ADDRESS', 'S_NAME', 'S_SUPPKEY'],
#     ['PS_PARTKEY', 'PS_SUPPKEY', 'P_SIZE', 'P_TYPE', 'P_BRAND', 'P_PARTKEY', 'S_COMMENT_codes', 'S_SUPPKEY', 'S_COMMENT_dict'],
#     ['L_EXTENDEDPRICE', 'L_PARTKEY', 'L_QUANTITY', 'P_CONTAINER', 'P_BRAND', 'P_PARTKEY'],
#     ['O_ORDERKEY', 'L_ORDERKEY', 'L_QUANTITY', 'O_TOTALPRICE', 'O_CUSTKEY', 'O_ORDERDATE', 'C_NAME', 'C_CUSTKEY'],
#     ['L_EXTENDEDPRICE', 'L_DISCOUNT', 'L_PARTKEY', 'L_QUANTITY', 'L_SHIPMODE', 'L_SHIPINSTRUCT', 'P_CONTAINER', 'P_SIZE', 'P_BRAND', 'P_PARTKEY'],
#     ['PS_PARTKEY', 'PS_SUPPKEY', 'L_PARTKEY', 'L_SUPPKEY', 'L_QUANTITY', 'L_SHIPDATE', 'PS_AVAILQTY', 'P_NAME', 'P_PARTKEY', 'S_NATIONKEY', 'S_ADDRESS', 'N_NAME', 'N_NATIONKEY', 'S_NAME', 'S_SUPPKEY', 'P_NAME_dict'],
#     ['O_ORDERKEY', 'L_ORDERKEY', 'L_SUPPKEY', 'L_RECEIPTDATE', 'L_COMMITDATE', 'N_NATIONKEY', 'O_ORDERSTATUS', 'S_NATIONKEY', 'N_NAME', 'S_NAME', 'S_SUPPKEY'],
#     ['O_CUSTKEY', 'C_ACCTBAL', 'C_PHONE', 'C_CUSTKEY', 'C_PHONE_dict']
# ]

def johnson_algorithm(size_list, decomp_list):
    num_col = len(size_list)
    jobs = list(range(num_col))
    left = []
    right = []

    size_list_copy = size_list.copy()
    decomp_list_copy = decomp_list.copy()

    while len(jobs) > 0:
        min_size = min(size_list_copy)
        min_decomp = min(decomp_list_copy)
        if min_size < min_decomp:
            left.append(jobs.pop(size_list_copy.index(min_size)))
            decomp_list_copy.pop(size_list_copy.index(min_size))
            size_list_copy.pop(size_list_copy.index(min_size))
        else:
            right.append(jobs.pop(decomp_list_copy.index(min_decomp)))
            size_list_copy.pop(decomp_list_copy.index(min_decomp))
            decomp_list_copy.pop(decomp_list_copy.index(min_decomp))
    order = left + right[::-1]

    memory_point = 0
    decomp_point = 0
    for i in range(num_col):
        memory_point = memory_point + size_list[order[i]]
        decomp_point = max(memory_point, decomp_point) + decomp_list[order[i]]
    print(f"algorithm latency: {decomp_point}")
    return order


def get_algorithm_order(columns, profiled_path):
    with open(profiled_path, "r") as f:
        file_latencies = json.load(f)
    latencies = {}

    for file_name, latency in file_latencies.items():
        if file_name in columns:
            latencies[file_name] = [latency["io_latency"], latency["decomp_latency"]]

    size_list = [latencies[col][0] for col in columns]
    decomp_list = [latencies[col][1] for col in columns]
    # algorithmd_order = algorithm_opt(size_list, decomp_list)
    algorithmd_order = johnson_algorithm(size_list, decomp_list)
    reordered_columns = [columns[i] for i in algorithmd_order]
    return reordered_columns


def run_nvcomp_query(tensor_dir, query):
    algs = []
    for file_name in query:
        optimal_algorithm = "none"
        for entry in nvcomp_optimal:
            if file_name in entry:
                optimal_algorithm = entry.split(" ")[1]
                if len(entry.split(" ")) > 2:
                    optimal_algorithm = optimal_algorithm + ", " + entry.split(" ")[2]
                if len(entry.split(" ")) > 3:
                    optimal_algorithm = optimal_algorithm + ", " + " ".join(entry.split(" ")[3:])
                break
        algs.append(optimal_algorithm)

    query_string = "|".join(query)
    algs_string = "|".join(algs)

    print(query_string) 
    print(algs)

    print(algs_string)
    time.sleep(1)
    command = f" taskset --cpu-list 0-23 ./lib/nvcomp_src/build/measure_chunked \"{query_string}\"  \"{algs_string}\" \"{tensor_dir}\""
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    # Wait for the command to finish
    time.sleep(1)
    output = result.stdout
    error = result.stderr
    query_time = parse_nvcomp_query_output(output, error)
    if query_time is not None:
        print(f"Extracted query time: {query_time} seconds")
    return query_time

def parse_nvcomp_query_output(output, error):
    # Example output line: "Total Decompression Time: 1234.56 ms"
    query_time_pattern = re.compile(r"E2E query time \(s\): ([0-9.]+)")
    match = query_time_pattern.search(output)
    if match:
        query_time = float(match.group(1))
        return query_time
    else:
        print("Could not find query time in the output.")
        print("Output was:")
        print(output)
        print("Error was:")
        print(error)
        return None

class CODEC:
    def decodeX(self, file_name, data, metadata):
        decompress_function_str = "decompress_" + file_name.lower()
        if hasattr(compressors.decomp_file_functions, decompress_function_str):
            decompress_function = getattr(compressors.decomp_file_functions, decompress_function_str)
            return decompress_function(data, metadata)
        else:
            # print(f"no decompresion to {file_name}")
            return data

    def encodeX(self, file_name, data):
        compress_function_str = "compress_" + file_name.lower()
        if hasattr(compressors.decomp_file_functions, compress_function_str):
            compress_function = getattr(compressors.decomp_file_functions, compress_function_str)
            return compress_function(data)
        else:
            # print(f"no compresion to {file_name}")
            return data, 0

def compress_all(filepath, files):
    ret = [None]*len(files)
    metadata = [None]*len(files)
    i = 0

    encoder = CODEC()
    for file in files:
        if file != "O_COMMENT":
            data = torch.from_numpy(numpy.load(f'{filepath}{file}.npy')).view(-1).to(device)
        else:
            data = torch.from_numpy(numpy.load(f'{filepath}{file}.npy'))
        compressed, meta = encoder.encodeX(file,data)
        ret[i] = compressed.cpu().pin_memory()
        metadata[i] = meta
        ratio = (compressed.nbytes * 100) / data.nbytes
        if ratio < 100:
            print(f'Compressed {file}, compression ratio {ratio:.2f}%')
        else:
            print(f'Loaded {file} to CPU without compression')
        i = i + 1
    return ret, metadata



def load_all(folder):
  return [zipflow.from_npy(os.path.join(folder, x), 'cpu') for x in sorted(os.listdir(folder)) if x.endswith('.npy')]

def load_data(files, tensor_dir):
    return [zipflow.from_npy(tensor_dir+ f + ".npy", 'cpu') for f in files]

def move_data(datas):
    for data in datas:
        gdata = data.to(device)
    return gdata


def serial(files, xs, meta):
    decoder = CODEC()
    ys = [None] * len(xs)
    ys = [torch.empty_like(xs[i], device=device) for i in range(len(xs))]    
    for i, x in enumerate(xs):
        ys[i].copy_(x)
        ys[i] = decoder.decodeX(files[i], ys[i], meta[i])
    return ys

def pipeline(files, xs, meta, enable=True):
    default_stream = first_stream
    another_stream = secondary_stream if enable else default_stream
    decoder = CODEC()

    ys = [None] * len(xs)
    ys = [torch.empty_like(xs[i], device=device) for i in range(len(xs))]

    events = [torch.cuda.Event(blocking=False) for _ in range(len(xs))]

    ## do memory operations
    for i, x in enumerate(xs):
        with torch.cuda.stream(default_stream):
            for _ in range(bandwidth_drop):
                ys[i].copy_(x, non_blocking=True)
            events[i].record()
    ## do decompression
    for i ,x in enumerate(xs):
        with torch.cuda.stream(another_stream):
            events[i].wait()
            # endevents[i].record()
            # print(f"push decode {i}")
            ys[i] = decoder.decodeX(files[i], ys[i],meta[i])
    torch.cuda.synchronize()
    return ys[-1]


def main():
    parser = argparse.ArgumentParser(description="Run GenZip compression pipeline.")
    parser.add_argument('-f', '--file-dir', type=str, default='./results/', help='Directory containing .npy files')
    parser.add_argument('-q', '--target-query-num', type=int, default=1, help='Query number to run')
    parser.add_argument('-o', '--option', type=str, default='pipe', help='Execution option: pipe, serial, nvcomp, nocomp')
    parser.add_argument('-l', '--log-file', type=str, default='./log/fig19.json', help='Optional log file to write latency/results')
    args = parser.parse_args()
    # Ensure log file exists; if not, create an empty one
    try:
        with open(args.log_file, 'r') as f:
            logs = json.load(f)
    except FileNotFoundError:
        logs = {}

    file_dir = args.file_dir
    target_query_num = args.target_query_num
    ## sanity check
    if not os.path.exists(file_dir):
        print(f"Directory {file_dir} does not exist.")
        return

    tpch_files = []
    file_path = f'./input_list/input_data_list_for_{target_query_num:02d}.txt'
    with open(file_path, 'r') as f:
        lines = f.readlines()
        for line in lines:
            line = line.strip()
            if not line.endswith('.npy'):
                raise ValueError(f"File {line} does not have a .npy extension")
            tpch_files.append(line[:-4])


    missing_files = []
    for col in tpch_files:
        file_path = os.path.join(file_dir, f"{col}.npy")
        if not os.path.isfile(file_path):
            missing_files.append(file_path)

    if missing_files:
        print("Missing files:")
        for f in missing_files:
            print(f)
            raise RuntimeError(f"Required file {f} is missing.")
    else:
        print("All files exist.")


    # algorithm_order = tpch_file_orders[target_query_num-1]
    print(f"Running TPCH-{target_query_num}")


    # Ensure logs is a dict and has the correct structure for logging
    tpch_key = f'TPCH-{target_query_num}'
    if tpch_key not in logs:
        logs[tpch_key] = {}

    if args.option == 'nocomp':
        print("Running no compression...")
        files = load_data(tpch_files, file_dir)
        latency = zipflow.perform(lambda: move_data(files), text='NoCompQuery')
        logs[f'TPCH-{target_query_num}']['noComp'] = latency
    if args.option == 'nvcomp':
        print("Running nvCOMP compression...")
        query_time = run_nvcomp_query(file_dir, tpch_files)
        if query_time is not None:
            logs[f'TPCH-{target_query_num}']['nvComp'] = query_time
    if args.option == 'serial':
        print("Running serial compression...")
        xs1 , xs1_meta = compress_all(file_dir, tpch_files)
        latency = zipflow.perform(lambda: serial(tpch_files, xs1, xs1_meta), text='SerialCompCopyDecomp')
        logs[f'TPCH-{target_query_num}']['serial(fig20)'] = latency

    if args.option == 'pipe':
        print("Running pipelined compression...")
        algorithm_order = get_algorithm_order(tpch_files, f'./log/zipflow_file_level.json')
        xs2 , xs2_meta = compress_all(file_dir, algorithm_order)
        print("Pipeline order: " + " -> ".join(algorithm_order))
        pipeline_latency = torch.perform(lambda: pipeline(algorithm_order, xs2 , xs2_meta), text='CompCopyPipelinedAlgorithm')
        logs[f'TPCH-{target_query_num}']['pipe'] = pipeline_latency


    with open(args.log_file, 'w') as f:
        json.dump(logs, f, indent=4)
    print(f"Log file updated: {args.log_file}")


if __name__ == "__main__":
    main()
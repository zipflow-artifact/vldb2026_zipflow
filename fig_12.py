
import json
import subprocess
import numpy as np
import torch
import zipflow
import os
import compressors.bitpack_kernels
import re
import argparse

nvcomp_path = os.path.dirname(os.path.abspath(__file__)) + "/lib/nvCOMP_baseline/nvCOMP/benchmarks/build"

def generate_synthetic_data(target_directory):
    os.makedirs(target_directory, exist_ok=True)

    num_samples = 4*1024*1024*1024 / np.dtype(np.int64).itemsize

    for x in range(1, 33):
        filename = os.path.join(target_directory, f"bitpack_to_{x}bits.npy")
        print(f"Generating synthetic data {filename}...")
        max_val = 2 ** x - 1
        data = np.random.randint(
            low=0,
            high=max_val + 1,
            size=(int(num_samples),),   
            dtype=np.int64
        )
        np.save(filename, data)
        print(f"{filename} generated")
    print("Data generation complete.")
    return

def run_nvcomp_bitcomp(input_file, type, iteration):
    if type == 'int32':
        ttype = 'uint'
    elif type == 'int64':
        ttype = 'ulonglong'
    else:
        raise ValueError("Unsupported type. Use 'int32' or 'int64'.")
    print(f"Running nvCOMP bitcomp for {input_file}...")
    result = subprocess.run([f'{nvcomp_path}/benchmark_bitcomp_chunked', '-t', ttype,'-f' , input_file, '-i', str(iteration)], capture_output=True, text=True)
    output_str = result.stdout.strip()
    lines = output_str.splitlines()
    compressed_ratio = None
    decomp_throughput = None
    decomp_time = None
    uncompressed_bytes = None
    print(output_str)

    for line in lines:
        if "uncompressed (B)" in line:
            uncompressed_bytes = int(line.split("uncompressed (B):")[1].strip())
        elif "compressed ratio" in line:
            compressed_ratio = float(line.split("compressed ratio:")[1].split(",")[0].strip())
        elif "decompression throughput" in line:
            decomp_throughput = float(line.split(":")[1].split()[0].strip())
        elif "decompression time" in line:
            decomp_time = float(line.split(":")[1].split()[0].strip())
    print(f"--- nvCOMP results")
    print(f"Compressed ratio: {100/compressed_ratio:.2f}%")
    print(f"Decompression throughput (GB/s): {decomp_throughput}")
    print(f"Decompression time (s): {decomp_time}")
    mem_throughput = (uncompressed_bytes * (1 + 1/compressed_ratio)) / 1e9 / decomp_time
    return 1/compressed_ratio, decomp_throughput, mem_throughput, decomp_time


def execute_nvcomp_bitcomp(input_file, log_file, tensor_dir, iteration):
    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            log_data = json.load(f)
    else:
        log_data = {}

    compressed_ratio, decomp_throughput, mem_throughput, decomp_time = run_nvcomp_bitcomp(tensor_dir + input_file + ".npy", 'int64', iteration)
    log_data[input_file] = {
        "compressed_ratio": float(compressed_ratio),
        "decomp_throughput": float(decomp_throughput),
        "mem_throughput": float(mem_throughput),
        "decomp_time": float(decomp_time)
    }
    with open(log_file, "w") as f:
        json.dump(log_data, f, indent=2)
    print(f"Results logged for {input_file}:")

def run_zipflow_bitpack(tensor_dir):
    input_tensor = torch.from_numpy(np.load(tensor_dir)).to(zipflow.device())
    # Extract x from the file name (expects pattern: bitpack_to_{x}bits)
    base_name = os.path.basename(tensor_dir)
    match = re.match(r'bitpack_to_(\d+)bits\.npy$', base_name)
    if not match:
        raise ValueError(f"Could not extract bit width from file name: {base_name}")
    x = match.group(1)

    # Fetch compressor and decompressor from bitpack_kernels
    compress_func = getattr(compressors.bitpack_kernels, f'compress_bit{x}')
    decompress_func = getattr(compressors.bitpack_kernels, f'decompress_bit{x}')

    comp_data, size = compress_func(input_tensor)
    compress_ratio = 100 * (comp_data.nbytes) / input_tensor.nbytes
    print(f"Compressed data size: {comp_data.nbytes} bytes, Original data size: {input_tensor.nbytes} bytes")

    final_out = decompress_func(comp_data, size)

    if torch.equal(final_out, input_tensor):
        print("Decompression successful: final_out matches input.")
    else:
        print("Decompression failed: final_out does not match input.")
        raise ValueError("Decompressed data does not match original input tensor.")

    latency = zipflow.perform(lambda: decompress_func(comp_data, size))
    decomp_throughput = input_tensor.nbytes / 1e9 / latency
    
    print(f"--- ZipFlow results")
    print(f"Compressed ratio: {compress_ratio:.2f}%")
    print(f"Decompression throughput (GB/s): {decomp_throughput:.2f} GB/s")
    print(f"Decompression time (s): {latency:.6f} seconds")
    return compress_ratio/100, decomp_throughput, latency


def execute_zipflow_bitpack(input_pattern, log_file, tensor_dir):
    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            log_data = json.load(f)
    else:
        log_data = {}

    compratio, decomp_throughput, latency = run_zipflow_bitpack(tensor_dir + input_pattern + ".npy")
    log_data[input_pattern] = {
        "zipflow_compratio": float(compratio),
        "zipflow_decomp_throughput": float(decomp_throughput),
        "zipflow_latency": float(latency)
    }
    with open(log_file, "w") as f:
        json.dump(log_data, f, indent=2)
    

def main():
    parser = argparse.ArgumentParser(description="Run compression benchmarks.")
    parser.add_argument("-t", "--target_directory", type=str, required=True, help="Directory for input tensors", metavar="DIR") 
    parser.add_argument("-s", "--skip_data_generate", action="store_true", help="Skip synthetic data generation")
    parser.add_argument("-i", "--iteration", type=int, default=2, help="Number of iterations for benchmarking")
    parser.add_argument("-l", "--log_file", type=str, default="./log/fig12.json", help="Path to log file")
    args = parser.parse_args()

    if not args.log_file.endswith('.json'):
        raise ValueError("Log file must have a .json extension.")

    target_directory = args.target_directory + "/"
    if args.skip_data_generate is False:
        generate_synthetic_data(target_directory)
    os.makedirs("./log", exist_ok=True)
    iteration = args.iteration
    log_file = args.log_file
    os.makedirs("./log", exist_ok=True)
    iteration = 2
    for i in range(1, 33):
        input_pattern = f"bitpack_to_{i}bits"
        execute_zipflow_bitpack(input_pattern, log_file, target_directory)
        execute_nvcomp_bitcomp(input_pattern, log_file, target_directory, iteration)

if __name__ == "__main__":
    main()

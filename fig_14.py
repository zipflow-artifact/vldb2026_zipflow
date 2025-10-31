
import argparse
import json
import subprocess
import numpy as np
import torch
import zipflow
import os
from compressors.ans_comp import compress_ans, decompress_ans, define_ans_kernel
from compressors.ans_comp import compress_ans_1024
from compressors.ans_comp import decompress_ans_1024
from compressors.ans_comp import define_ans_kernel_1024

import re

nvcomp_path = os.path.dirname(os.path.abspath(__file__)) + "/lib/nvCOMP_baseline/nvCOMP/benchmarks/build"


def generate_grouped_tensor(size_mb, num_groups, group_ratios):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # device = 'cpu'
    num_elements = size_mb * 1024 * 1024  # bytes
    assert num_elements % 1 == 0, "Size must be a multiple of 1 byte"
    num_elements = int(num_elements)

    values_per_group = 256 // num_groups
    assert len(group_ratios) == num_groups, "group_ratios length must match num_groups"
    assert sum(group_ratios) > 0, "Sum of group_ratios must be positive"

    total_ratio = sum(group_ratios)
    group_counts = [int(num_elements * r / total_ratio) for r in group_ratios]
    group_counts[-1] += num_elements - sum(group_counts)

    tensor_values = []
    for group_idx, count in enumerate(group_counts):
        start_val = group_idx * values_per_group
        end_val = start_val + values_per_group
        group_values = torch.arange(start_val, end_val, dtype=torch.uint8, device=device)
        repeats = count // values_per_group
        remainder = count % values_per_group
        vals = group_values.repeat(repeats)
        if remainder > 0:
            vals = torch.cat([vals, group_values[:remainder]])
        tensor_values.append(vals)

    # Append numbers from 0 to 255 to tensor_values
    # tensor_values.append(torch.arange(0, 256, dtype=torch.uint8, device=device))


    all_values = torch.cat(tensor_values)
    perm = torch.randperm(all_values.size(0), device=device)
    all_values = all_values[perm]

    tensor = all_values.to(dtype=torch.int8)
    return tensor.cpu()

def generate_synthetic_data(target_directory):
    os.makedirs(target_directory, exist_ok=True)
    group_ratios = []
    group_ratios.append([1,2] + [0]*(256-2))
    group_ratios.append([1,2,1] + [0]*(128-3))
    group_ratios.append([1,2,1] + [0]*(32-3))
    # group_ratios.append([1,2,1] + [0]*(8-3))
    # group_ratios.append([40,40,5,4,3,2,1,1,1,1] + [0]*(16-8))
    group_ratios.append([100, 100, 50, 50, 50, 1, 1, 1, 1, 1, 1, 1] + [0]*(6))
    size_mb = 600
    ver = 1
    for ratio in group_ratios:
        filename_base = f'ans_{size_mb}MB_skew_ver{ver}'
        print(f"Generating synthetic data {filename_base}...")
        num_groups = len(ratio)
        tensor = generate_grouped_tensor(size_mb//10, num_groups, ratio)
        tensor = tensor.repeat(10)
        os.makedirs(target_directory, exist_ok=True)
        npy_path = os.path.join(target_directory, filename_base + '.npy')
        np.save(npy_path, tensor.numpy())
        print(f"   saved to {npy_path}")
        ver += 1

    group_ratios = []
    group_ratios.append([110,90] + [0]*126)
    group_ratios.append([120,80] + [0]*126)
    group_ratios.append([130,70] + [0]*126)
    group_ratios.append([140,60] + [0]*126)
    group_ratios.append([150,50] + [0]*126)
    for ratio in group_ratios:
        filename_base = f'ans_{size_mb}MB_skew_{ratio[0]//10}_{ratio[1]//10}'
        print(f"Generating synthetic data {filename_base}...")
        num_groups = len(ratio)
        tensor = generate_grouped_tensor(size_mb//10, num_groups, ratio)
        tensor = tensor.repeat(10)
        os.makedirs(target_directory, exist_ok=True)
        npy_path = os.path.join(target_directory, filename_base + '.npy')
        np.save(npy_path, tensor.numpy())
        print(f"  saved to {npy_path}")

    return

def measure_genzip_ans_speed(pattern_dir, input_pattern):
    print(f"Measuring ZipFlow performance on {input_pattern}...")
    input_tensor = zipflow.from_npy(pattern_dir+input_pattern+".npy",  zipflow.device())

    if "ver4" or "ver3" in input_pattern:
        data, meta = compress_ans_1024(input_tensor)
        compress_ratio = 100 * (data.nbytes) / input_tensor.nbytes
        decomp_func = getattr(zipflow.ops, 'decode_fn_parallel_' + input_pattern.lower())
        symbol_num = meta.numpy()[0]
        outbuf = torch.empty(symbol_num*2, dtype=torch.int8, device=zipflow.device())
        latency = zipflow.perform(lambda: decompress_ans_1024(data, meta, decomp_func, outbuf), 500)
        decomp_throughput = input_tensor.nbytes / 1e9 / latency
        final_out = decompress_ans_1024(data, meta , decomp_func)
    else:
        data, meta = compress_ans(input_tensor)
        compress_ratio = 100 * (data.nbytes) / input_tensor.nbytes
        decomp_func = getattr(zipflow.ops, 'decode_fn_parallel_' + input_pattern.lower())
        symbol_num = meta.numpy()[0]
        outbuf = torch.empty(symbol_num*2, dtype=torch.int8, device=zipflow.device())
        latency = zipflow.perform(lambda: decompress_ans(data, meta, decomp_func, outbuf), 500)
        decomp_throughput = input_tensor.nbytes / 1e9 / latency
        final_out = decompress_ans(data, meta , decomp_func)

    if torch.equal(final_out, input_tensor):
        print("Decompression successful: final_out matches input.")
    else:
        print("Decompression failed: final_out does not match input.")
        raise ValueError("Decompressed data does not match original input tensor.")

    print(f"--- ZipFlow results")
    print(f"Compressed ratio: {compress_ratio:.2f}%")
    print(f"Decompression throughput (GB/s): {decomp_throughput:.2f} GB/s")
    print(f"Decompression time (s): {latency:.6f} seconds")
    return compress_ratio/100, decomp_throughput, latency


def run_nvcomp_ans(input_file):
    print(f"Running nvCOMP benchmark on {input_file}...")
    result = subprocess.run([f'{nvcomp_path}/benchmark_ans_chunked', '-f' , input_file, '-i', '10'], capture_output=True, text=True)
    output_str = result.stdout.strip()
    lines = output_str.splitlines()
    compressed_ratio = None
    decomp_throughput = None
    decomp_time = None
    uncompressed_bytes = None

    for line in lines:
        if "uncompressed (B)" in line:
            uncompressed_bytes = int(line.split("uncompressed (B):")[1].strip())
        elif "compressed ratio" in line:
            compressed_ratio = float(line.split("compressed ratio:")[1].split(",")[0].strip())
        elif "decompression throughput" in line:
            decomp_throughput = float(line.split(":")[1].split()[0].strip())
        elif "decompression time" in line:
            decomp_time = float(line.split(":")[1].split()[0].strip())
    
    # Check if all result types are float, else print all outputs
    if not all(isinstance(x, float) for x in [compressed_ratio, decomp_throughput, decomp_time]):
        print("nvCOMP output:")
        print(output_str)
        raise ValueError("Failed to parse all required nvCOMP output values.")

    print(f"--- nvCOMP results")
    print(f"Compressed ratio: {100/compressed_ratio:.2f}%")
    print(f"Decompression throughput (GB/s): {decomp_throughput}")
    print(f"Decompression time (s): {decomp_time}")
    mem_throughput = (uncompressed_bytes * (1 + 1/compressed_ratio)) / 1e9 / decomp_time
    return 1/compressed_ratio, decomp_throughput, mem_throughput, decomp_time

def open_log_file(log_file):
    if os.path.exists(log_file):
        with open(log_file, 'r') as f:
            log_data = json.load(f)
    else:
        log_data = {}
    return log_data

def execute_log_both_ans(target_directory, input_pattern, log_file):
    log_data = open_log_file(log_file)

    g_compress_ratio, g_decomp_throughput, g_latency = measure_genzip_ans_speed(target_directory, input_pattern)
    compressed_ratio, decomp_throughput, mem_throughput, decomp_time = run_nvcomp_ans(target_directory + input_pattern + ".npy")

    # Extract the last _number suffix from input_pattern (e.g., "_512")
    match = re.search(r'(_\d+)$', input_pattern)
    if match:
        sliced_input_pattern = input_pattern[:match.start()]
    else:
        sliced_input_pattern = input_pattern
    nvcomp_data = log_data.get(sliced_input_pattern, {})

    log_data[input_pattern] = {
        "zipflow_compratio": g_compress_ratio,
        "zipflow_decomp_throughput": g_decomp_throughput,
        # "zipflow_latency": g_latency,
        "nvcomp_compratio": compressed_ratio,
        "nvcomp_decomp_throughput": decomp_throughput,
        # "nvcomp_latency": decomp_time,
        # "nvcomp_mem_throughput": mem_throughput
        # "nvcomp_compratio": nvcomp_data.get("nvcomp_compratio", None),
        # "nvcomp_decomp_throughput": nvcomp_data.get("nvcomp_decomp_throughput", None),
        # "nvcomp_latency": nvcomp_data.get("nvcomp_latency", None),
        # "nvcomp_mem_throughput": nvcomp_data.get("nvcomp_mem_throughput", None)
    }

    with open(log_file, 'w') as f:
        json.dump(log_data, f, indent=2)

def main():
    parser = argparse.ArgumentParser(description="Run compression benchmarks.")
    parser.add_argument("-t", "--target_directory", type=str, required=True, help="Directory for input tensors", metavar="DIR") 
    parser.add_argument("-s", "--skip_data_generate", action="store_true", help="Skip synthetic data generation")
    parser.add_argument("-l", "--log_file", type=str, default="./log/fig14.json", help="Path to log file")
    args = parser.parse_args()
    if not args.log_file.endswith('.json'):
        raise ValueError("Log file must have a .json extension.")
    os.makedirs("./log", exist_ok=True)

    log_file = args.log_file
    target_directory = args.target_directory + "/"
    if args.skip_data_generate is False:
        generate_synthetic_data(target_directory)
        
    file_list = [
        "ans_600MB_skew_11_9",
        "ans_600MB_skew_12_8",
        "ans_600MB_skew_13_7",
        "ans_600MB_skew_14_6",
        "ans_600MB_skew_15_5",
        "ans_600MB_skew_ver1",
        "ans_600MB_skew_ver2",
        "ans_600MB_skew_ver3",
        "ans_600MB_skew_ver4",
    ]

    for input_pattern in file_list:
        if "ver4" or "ver3" in input_pattern:
            define_ans_kernel_1024(input_pattern)
        else:
            define_ans_kernel(input_pattern)

    for input_pattern in file_list:
        execute_log_both_ans(target_directory, input_pattern, log_file)

    # log_data = open_log_file('./fig14_log.json')
    # print("key\tgenzip_compratio\tnvcomp_compratio\tgenzip_decomp_throughput\tnvcomp_decomp_throughput\tgenzip_latency\tnvcomp_latency")
    # for key, vals in log_data.items():
    #     print(f"{key} | {vals['genzip_compratio']:.4f} | {vals['nvcomp_compratio']:.4f} | {vals['genzip_decomp_throughput']:.2f} | {vals['nvcomp_decomp_throughput']:.2f} | {vals['genzip_latency']:.6f} | {vals['nvcomp_latency']:.6f}")


if __name__ == "__main__":
    main()
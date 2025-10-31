import argparse
import subprocess
import re
import sys
import json
from run_nvcomp_files_optimal import run_nvcomp_files_decomp, log_nvcomp_optimal_json
import zipflow
import torch
from fig_16 import run_files_movement, zipflow_output_file, files
import os




def check_files_to_process(file_list):
    if not os.path.exists(zipflow_output_file):
        with open(zipflow_output_file, "w") as f:
            json.dump({}, f)
    with open(zipflow_output_file, "r") as f:
        data = json.load(f)

    zipflow_target_file_list = []
    for file_name in file_list:
        if "decompression_throughput" not in data.get(file_name, {}) or "compression_ratio" not in data.get(file_name, {}):
            # print(f"Missing compression_ratio for {file_name}")
            zipflow_target_file_list.append(file_name)
    
    if not os.path.exists(log_nvcomp_optimal_json):
        with open(log_nvcomp_optimal_json, "w") as f:
            json.dump({}, f)
    with open(log_nvcomp_optimal_json, "r") as f:
        data = json.load(f)

    
    nvcomp_target_file_list = []
    for file_name in file_list:
        if "decompression_throughput" not in data.get(file_name, {}) or "compression_ratio" not in data.get(file_name, {}):
            # print(f"Missing compression_ratio for {file_name}")
            nvcomp_target_file_list.append(file_name)

    return zipflow_target_file_list, nvcomp_target_file_list

def make_fig17_log(file_list, log_file):
    outlog = {}
    with open(zipflow_output_file, "r") as f:
        data = json.load(f)

    for file_name in file_list:
        outlog.setdefault(file_name, {})
        if file_name not in data:
            print(f"Missing data for {file_name}")
            continue
        outlog.setdefault(file_name, {})
        if "decompression_throughput" not in data[file_name]:
            print(f"Missing decompression_throughput for {file_name}")
        if "compression_ratio" not in data[file_name]:
            print(f"Missing compression_ratio for {file_name}")
        outlog[file_name]["zipflow_decompression_throughput"] = data[file_name].get("decompression_throughput", 0)
        outlog[file_name]["zipflow_compression_ratio"] = data[file_name].get("compression_ratio", 0)

            
    with open(log_nvcomp_optimal_json, "r") as f:
        data = json.load(f)
    for file_name in file_list:
        if file_name not in data:
            print(f"Missing data for {file_name}")
            continue
        outlog.setdefault(file_name, {})
        if "decompression_throughput" not in data[file_name]:
            print(f"Missing decompression_throughput for {file_name}")
        if "compression_ratio" not in data[file_name]:
            print(f"Missing compression_ratio for {file_name}")
        outlog[file_name]["nvcomp_decompression_throughput"] = data[file_name].get("decompression_throughput", 0)
        outlog[file_name]["nvcomp_compression_ratio"] = data[file_name].get("compression_ratio", 0)

    with open(log_file, "w") as f:
        json.dump(outlog, f, indent=4)

def main():
    parser = argparse.ArgumentParser(description="Run compression benchmarks.")
    parser.add_argument("-t", "--target_directory", type=str, required=True, help="Directory for input tensors")
    parser.add_argument("-l", "--log_file", type=str, default="./log/fig17.json", help="Path to log file")
    args = parser.parse_args()
    if not args.log_file.endswith('.json'):
        raise ValueError("Log file must have a .json extension.")

    os.makedirs("./log", exist_ok=True)
    tensor_dir = args.target_directory + "/"
    log_file = args.log_file    

    file_list = files
    zipflow_target_files, nvcomp_target_files = check_files_to_process(file_list)
    print(f"Files to process for ZipFlow: {zipflow_target_files}")
    run_files_movement(tensor_dir, zipflow_target_files)

    print(f"Files to process for nvComp: {nvcomp_target_files}")
    run_nvcomp_files_decomp(tensor_dir, nvcomp_target_files)

    make_fig17_log(file_list, log_file)

if __name__ == "__main__":
    main()
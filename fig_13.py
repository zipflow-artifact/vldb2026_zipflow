
import argparse
import json
import subprocess
import numpy as np
import torch
import zipflow
import os
import compressors.fig13_rle_functions

nvcomp_path = os.path.dirname(os.path.abspath(__file__)) + "/lib/nvCOMP_baseline/nvCOMP/benchmarks/build"
current_file_path = os.path.dirname(os.path.abspath(__file__))

zipflow.export(name="grouppar_naive_i32", ir="final_out[presum[N] + J].set(N) where J in (presum[N + 1] - presum[N])", \
    inputs=["presum=int32[N]", "final_out=int32[L]"], config="~N~:[32,32,2]", flags=["type=dump"])

zipflow.export(name='rle_compare_diff_i32', \
    ir='mask[N] = (data[N + 1] != data[N]).int8()',flags=['type=dump', 'index_type=int32'],\
    inputs=['data=int32[N]'])
zipflow.export(name='rle_compare_diff_i64', \
    ir='mask[N] = (data[N + 1] != data[N]).int8()',flags=['type=dump', 'index_type=int64'],\
    inputs=['data=int64[N]'])
zipflow.export(name='rle_decode_chunk', \
  ir='final_out[(presum[N] & 65535)  + (chunk_num[N].int64() << 16) + J].set(outline[N]) where J in ((presum[N + 1] - presum[N])& 65535)', \
  inputs=['chunk_num=int16[M]', 'outline=int64[N]',  'presum=int16[N]', 'final_out=int64[L]'],flags=['type=dump'], config=f'~N~:[2048, 512, 2]')

zipflow.export(name='rle_chunk_expend',\
              ir='chunk_num[chunk_counts[N] + J].set(N.int16()) where J in (chunk_counts[N + 1] - chunk_counts[N])', \
              inputs=['chunk_counts=int32[N]', 'chunk_num=int16[M]'], flags=['type=dump'], config=f'~N~:[2, 512, 32]')

def define_rle_with_config_chunk(input_pattern, in_type):
    if in_type == 'int32':
        print("Error: int32 not supported")
        return -1
    #   config_path1 = current_file_path + '/config_optimizer/bf_iterator/rlechunk_results/'
    #   config_path2 = current_file_path + '/config_optimizer/bf_iterator/rlechunk2_results/'
    #   with open(config_path1 + f"{input_pattern}.json", "r") as f:
    #       config_json1 = json.load(f)
    #   with open(config_path2 + f"{input_pattern}.json", "r") as f:
    #       config_json2 = json.load(f)
    elif in_type == 'int64':
      config_path1 = current_file_path + '/rlechunk64_results/'
      config_path2 = current_file_path + '/rlechunk2_results/'
      with open(config_path1 + f"{input_pattern}.json", "r") as f:
          config_json1 = json.load(f)
      with open(config_path2 + f"{input_pattern}.json", "r") as f:
          config_json2 = json.load(f)
    else:
        raise ValueError("Unsupported type. Use  'int64'.")
    config1 = config_json1["best_config"][0]
    config1 = [int(x) for x in config1.strip("[]").split(",")]
    config2 = config_json2["best_config"][0]
    config2 = [int(x) for x in config2.strip("[]").split(",")]  
    print(f"Using config rle_chunk_decode: {config1} , rle_chunk_expend: {config2}")

    kernel_decode_chunk = f'rle_decode_chunk_{input_pattern}'
    kernel_chunk_expend = f'rle_chunk_expend_{input_pattern}'

    mod_file = f'./ops/{kernel_decode_chunk}.mod'
    mod_file2 = f'./ops/{kernel_chunk_expend}.mod'
    if os.path.exists(mod_file):
      print(f"Module {mod_file} removed.")
      os.remove(mod_file)
    if os.path.exists(mod_file2):
      print(f"Module {mod_file2} removed.")
      os.remove(mod_file2)

    # if in_type == 'int32':
    #   zipflow.export(name=f'rle_decode_chunk', \
    #     ir='final_out[(presum[N] & 65535)  + (chunk_num[N].int32() << 16) + J].set(outline[N]) where J in ((presum[N + 1] - presum[N])& 65535)', \
    #     inputs=['chunk_num=int16[M]', 'outline=int32[N]', 'presum=int16[N]', 'final_out=int32[L]'], flags=['type=dump'], config=f'~N~:[{config1[0]},{config1[1]},{config1[2]}]') 
    #   zipflow.export(name=f'rle_chunk_expend',\
    #     ir='chunk_num[chunk_counts[N] + J].set(N.int16()) where J in (chunk_counts[N + 1] - chunk_counts[N])',\
    #     inputs=['chunk_counts=int32[N]', 'chunk_num=int16[M]'], flags=['type=dump'], config=f'~N~:[{config2[0]},{config2[1]},{config2[2]}]') 


    if in_type == 'int64':
      zipflow.export(name=f'{kernel_decode_chunk}', \
        ir='final_out[(presum[N] & 65535)  + (chunk_num[N].int64() << 16) + J].set(outline[N]) where J in ((presum[N + 1] - presum[N])& 65535)', \
        inputs=['chunk_num=int16[M]', 'outline=int64[N]', 'presum=int16[N]', 'final_out=int64[L]'], flags=['type=dump'], config=f'~N~:[{config1[0]},{config1[1]},{config1[2]}]') 
      zipflow.export(name=f'{kernel_chunk_expend}',\
        ir='chunk_num[chunk_counts[N] + J].set(N.int16()) where J in (chunk_counts[N + 1] - chunk_counts[N])', \
        inputs=['chunk_counts=int32[N]', 'chunk_num=int16[M]'], flags=['type=dump'], config=f'~N~:[{config2[0]},{config2[1]},{config2[2]}]') 

    else:
        raise ValueError("Unsupported type. Use  'int64'.")
    return 0



def open_log_file(log_file):
    if os.path.exists(log_file):
        with open(log_file, 'r') as f:
            log_data = json.load(f)
    else:
        log_data = {}
    return log_data


def run_nvcomp_rle(input_file, type):
    if type == 'int32':
        ttype = 'uint'
    elif type == 'int64':
        ttype = 'ulonglong'
    else:
        raise ValueError("Unsupported type. Use 'int32' or 'int64'.")
    print(f"Running nvCOMP benchmark on {input_file} ")
    result = subprocess.run([f'{nvcomp_path}/benchmark_cascaded_chunked', '-t', ttype, '-r', '1', '-d', '0' , '-b', '0', '-f' , input_file], capture_output=True, text=True)
    output_str = result.stdout.strip()
    lines = output_str.splitlines()
    error = result.stderr.strip()
    compressed_ratio = None
    decomp_throughput = None
    decomp_time = None
    uncompressed_bytes = None
    # print(output_str)

    for line in lines:
        if "uncompressed (B)" in line:
            uncompressed_bytes = int(line.split("uncompressed (B):")[1].strip())
        elif "compressed ratio" in line:
            compressed_ratio = float(line.split("compressed ratio:")[1].split(",")[0].strip())
        elif "decompression throughput" in line:
            decomp_throughput = float(line.split(":")[1].split()[0].strip())
        elif "decompression time" in line:
            decomp_time = float(line.split(":")[1].split()[0].strip())

    values = [compressed_ratio, decomp_throughput, decomp_time]
    for idx, val in enumerate(values):
        try:
            float(val)
        except ValueError:
            print(f"Error: Value '{val}' is not a valid float.")
            print("nvCOMP error output:")
            print(error)
            raise ValueError(f"Invalid float value '{val}'.")
    print(f"--- nvCOMP results")
    print(f"Compressed ratio: {100/compressed_ratio:.2f}%")
    print(f"Decompression throughput (GB/s): {decomp_throughput}")
    print(f"Decompression time (s): {decomp_time}")
    mem_throughput = (uncompressed_bytes * (1 + 1/compressed_ratio)) / 1e9 / decomp_time
    return 1/compressed_ratio, decomp_throughput, mem_throughput, decomp_time

def save_tensor(rle_count, k_name, tensor_dir):
    presum = torch.empty([1 + rle_count.size(0)], dtype=torch.int32, device=zipflow.device())
    torch.cumsum(rle_count, 0, dtype=torch.int32, out=presum[1:])
    presum[0], final_size = 0, int(presum[-1].item())
    final_out = torch.empty([final_size], dtype=torch.int32, device=presum.device)
    zipflow.ops.grouppar_naive_i32(presum, final_out)
    # print("First 100 values in final_out:", final_out)
    np.save(tensor_dir + k_name + ".npy", final_out.to(torch.int64).cpu().numpy())
    print(f"Saved tensor {k_name} to {tensor_dir + k_name + '.npy'}")
    # torch.save(presum, tensor_dir + k_name + "_data.pt")
    # torch.save(final_out, tensor_dir + k_name + "_out.pt")
    return

def test_generator_even(val, target_directory, data_size=100000000):
    name = f"even_{val}"
    print(f"Generating synthetic data {name}...")
    rle_count = torch.full((data_size//val,), val, dtype=torch.int32, device= zipflow.device())
    save_tensor(rle_count, name, target_directory)
    print(f"{name} generated")
    return rle_count, name

def test_generator_random(min, max, target_directory, data_size = 100000000):
    name = f"random_{min}_{max}"
    print(f"Generating synthetic data {name}...")
    rle_count = torch.randint(min, max, [data_size//((min+max)//2)], dtype=torch.int32, device=zipflow.device())
    save_tensor(rle_count, name, target_directory)
    print(f"{name} generated")
    return rle_count, name

def test_generator_outlier(even_val, outlier_val, outlier_freq, target_directory, data_size=100000000):
    name = f"outlier_even{even_val}_outlier{outlier_val}_freq{outlier_freq}"
    print(f"Generating synthetic data {name}...")
    avg = even_val *outlier_freq + outlier_val
    outlier_count = data_size // avg
    num_even = outlier_count * outlier_freq
    num_outliers = outlier_count
    # print(f"num_even = {num_even}, num_outliers = {num_outliers}, outlier_freq = {outlier_freq}")

    # Create the main values and outliers
    even_values = torch.full((num_even,), even_val, dtype=torch.int32, device=zipflow.device())
    outlier_values = torch.full((num_outliers,), outlier_val, dtype=torch.int32, device=zipflow.device())

    # Concatenate and shuffle
    rle_count = torch.cat([even_values, outlier_values])
    indices = torch.randperm(rle_count.size(0), device=zipflow.device())
    rle_count = rle_count[indices]
    # print(f"rle_count.sum() = {rle_count.sum()}")
    # print(f"rle_count.size() = {rle_count.size()}")
    # print(f"rle_count = {rle_count[0:30]}")

    save_tensor(rle_count, name, target_directory)
    print(f"{name} generated")

    return rle_count, name

def test_generator_concat(file1, file2, target_directory):
    k_name = f"concat_{os.path.basename(file1).replace('.npy','')}_{os.path.basename(file2).replace('.npy','')}"
    print(f"Generating synthetic data {k_name}...")
    tensor1 = torch.from_numpy(np.load(file1)).to(zipflow.device())
    tensor2 = torch.from_numpy(np.load(file2)).to(zipflow.device())
    half1 = tensor1[:tensor1.size(0)//2]
    half2 = tensor2[tensor2.size(0)//2:]
    final_out = torch.cat([half1, half2])
    np.save(target_directory + k_name + ".npy", final_out.to(torch.int64).cpu().numpy())
    print(f"{k_name} generated")
    # save_tensor(rle_count, name, target_directory)
    return final_out, k_name



def generate_synthetic_data(target_directory):
    os.makedirs(target_directory, exist_ok=True)
    print("WARNING: This will generate about 50GB of synthetic data. Make sure you have enough disk space before proceeding.")

    num_samples = 4*1024*1024*1024 / np.dtype(np.int64).itemsize
    test_generator_even(2, target_directory, int(num_samples))
    test_generator_even(16, target_directory, int(num_samples))
    test_generator_even(128, target_directory, int(num_samples))
    test_generator_even(1024, target_directory, int(num_samples))
    test_generator_random(1, 3, target_directory, int(num_samples))
    test_generator_random(1, 31, target_directory, int(num_samples))
    test_generator_random(1, 255, target_directory, int(num_samples))
    test_generator_random(1, 2047, target_directory, int(num_samples))
    test_generator_outlier(1, 1024, 512, target_directory, int(num_samples))
    test_generator_outlier(1, 1024, 128, target_directory, int(num_samples))
    test_generator_outlier(1, 1024, 64, target_directory, int(num_samples))
    test_generator_concat(target_directory + "even_2.npy", target_directory + "outlier_even1_outlier1024_freq512.npy", target_directory)
    test_generator_concat(target_directory + "random_1_255.npy", target_directory + "outlier_even1_outlier1024_freq512.npy", target_directory)
    test_generator_concat(target_directory + "even_2.npy", target_directory + "random_1_255.npy", target_directory)

    print("Data generation complete.")
    return

def zipflow_rle_decompress_chunk( count, outline, size, chunk_counts):

    presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
    # presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
    presum[0] = 0
    torch.cumsum(count, 0, out=presum[1:])
    final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

    chunk_num = torch.empty([count.numel()], dtype=count.dtype, device=count.device)
    zipflow.ops.rle_chunk_expend(chunk_counts[:-1], chunk_num)
    zipflow.ops.rle_decode_chunk(chunk_num, outline, presum[:-1], final_out)
    return final_out

def zipflow_rle_compress(input, type):
    mask = torch.empty([input.numel() + 1], dtype=torch.bool, device=input.device)
    mask[0], mask[-1] = True, True
    if type == 'int32':
        zipflow.ops.rle_compare_diff_i32(input[:-1], out=mask[1:-1])
        ids = torch.nonzero(mask).view(-1).to(torch.int32)
    elif type == 'int64':
        zipflow.ops.rle_compare_diff_i64(input[:-1], out=mask[1:-1])
        ids = torch.nonzero(mask).view(-1).to(torch.int64)
    else:
        raise ValueError("Unsupported type. Use 'int32' or 'int64'.")
    return torch.index_select(input, 0, ids[:-1]), (ids[1:] - ids[:-1]).to(torch.int16)

def zipflow_rle_compress_chunk(input, type):
    value, count = zipflow_rle_compress(input, type)
    presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
    presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
    torch.cumsum(count, 0, out=presum[1:])
    idx = torch.arange(0, presum.numel()-1, device=value.device, dtype=value.dtype)
    chunk_count = (presum[idx] < 0) & (presum[idx + 1] >= 0)
    ids = torch.nonzero(chunk_count == 1).view(-1)
    ids = ids + 1
    ids = torch.cat([torch.tensor([0], device=ids.device, dtype=ids.dtype), ids, torch.tensor([presum.numel() - 1], device=ids.device, dtype=ids.dtype)]).to(torch.int32)
    size = input.numel()
    return value, count, ids, size

def measure_zipflow_rle_speed(file_path, in_type):
    # input_tensor = torch.from_numpy(np.load(file_path)).to(zipflow.device())
    print(f"Running Zipflow benchmark on {file_path} ")
    input_tensor = zipflow.from_npy(file_path,  zipflow.device())
    outline, count, ids, size = zipflow_rle_compress_chunk(input_tensor, in_type)
    final_out = zipflow_rle_decompress_chunk(count, outline, size, ids)

    if torch.equal(final_out, input_tensor):
        print("Decompression successful: final_out matches input.")
    else:
        print("Decompression failed: final_out does not match input.")
        mismatch_indices = (final_out != input_tensor).nonzero(as_tuple=True)[0]
        print(f"First 3 mismatches (up to 3):")
        for idx in mismatch_indices[:3]:
          idx = idx.item()
          start = max(0, idx - 10)
          end = min(idx + 11, input_tensor.numel())
          print(f"Mismatch at index {idx}:")
          print(f"  input_tensor[{start}:{end}]: {input_tensor[start:end].cpu().numpy()}")
          print(f"  final_out   [{start}:{end}]: {final_out[start:end].cpu().numpy()}")
        raise ValueError("Decompression failed: final_out does not match input.")

    file_name = os.path.basename(file_path)
    file_name = file_name.replace('.npy','')
    decomp_func = getattr(compressors.fig13_rle_functions, f'zipflow_rle_decompress_chunk_{file_name}')

    latency = zipflow.perform(lambda: decomp_func(count, outline, size ,ids), 30)
    decomp_throughput = input_tensor.nbytes / 1e9 / latency
    compress_ratio = 100 * (count.nbytes + outline.nbytes + ids.nbytes) / input_tensor.nbytes
    # latency = zipflow.perform(lambda: zipflow_rle_decompress(count, outline, decomp_func), 30)

    
    print(f"--- Zipflow results")
    print(f"Compressed ratio: {compress_ratio:.2f}%")
    print(f"Decompression throughput (GB/s): {decomp_throughput:.2f} GB/s")
    print(f"Decompression time (s): {latency:.6f} seconds")
    return compress_ratio/100, decomp_throughput, latency


def execute_log_both_rle(target_dir, input_pattern, log_file, in_type):
    log_data = open_log_file(log_file)
    g_compress_ratio, g_decomp_throughput, g_latency = measure_zipflow_rle_speed(target_dir + ".npy", in_type = in_type)
    compressed_ratio, decomp_throughput, mem_throughput, decomp_time =run_nvcomp_rle(target_dir + ".npy", type=in_type)

    log_data[input_pattern] = {
        "zipflow_compratio": g_compress_ratio,
        "zipflow_decomp_throughput": g_decomp_throughput,
        "zipflow_latency": g_latency,
        "nvcomp_compratio": compressed_ratio,
        "nvcomp_decomp_throughput": decomp_throughput,
        "nvcomp_latency": decomp_time,
    }
    with open(log_file, 'w') as f:
        json.dump(log_data, f, indent=2)
    

def main():
    parser = argparse.ArgumentParser(description="Run compression benchmarks.")
    parser.add_argument("-t", "--target_directory", type=str, required=True, help="Directory for input tensors", metavar="DIR") 
    parser.add_argument("-s", "--skip_data_generate", action="store_true", help="Skip synthetic data generation")
    parser.add_argument("-l", "--log_file", type=str, default="./log/fig13.json", help="Path to log file")
    args = parser.parse_args()

    if not args.log_file.endswith('.json'):
        raise ValueError("Log file must have a .json extension.")

    target_directory = args.target_directory + "/"
    os.makedirs("./log", exist_ok=True)
    if args.skip_data_generate is False:
        generate_synthetic_data(target_directory)
    log_file = args.log_file
    

    file_list = [
        "even_2",
        "even_16",
        "even_128",
        "even_1024",
        "random_1_3",
        "random_1_31",
        "random_1_255",
        "random_1_2047",
        "outlier_even1_outlier1024_freq512",
        "outlier_even1_outlier1024_freq128",
        "outlier_even1_outlier1024_freq64",
        "concat_even_2_outlier_even1_outlier1024_freq512",
        "concat_random_1_255_outlier_even1_outlier1024_freq512",
        "concat_even_2_random_1_255"
    ]

    for input_pattern in file_list:
        define_rle_with_config_chunk(input_pattern, 'int64')

    for input_pattern in file_list:
        execute_log_both_rle(target_directory + input_pattern, input_pattern, log_file, 'int64')

    # log_data = open_log_file(log_file)
    # print("key\tzipflow_compratio\tnvcomp_compratio\tzipflow_decomp_throughput\tnvcomp_decomp_throughput\tzipflow_latency\tnvcomp_latency")
    # for key, vals in log_data.items():
    #     print(f"{key} | {vals['zipflow_compratio']:.2f} | {vals['nvcomp_compratio']:.2f} | {vals['zipflow_decomp_throughput']:.2f} | {vals['nvcomp_decomp_throughput']:.2f} | {vals['zipflow_latency']:.6f} | {vals['nvcomp_latency']:.6f}")


if __name__ == "__main__":
    main()
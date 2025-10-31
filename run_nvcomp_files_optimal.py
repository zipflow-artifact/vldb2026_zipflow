import subprocess
import os
import json
import re

nvcomp_optimal=[
"L_COMMITDATE bitcomp longlong",
"L_DISCOUNT lz4",
"L_EXTENDEDPRICE cascaded longlong 1 0 0",
"L_LINESTATUS bitcomp uchar 1",
"L_ORDERKEY cascaded ulonglong 1 1 1",
"L_PARTKEY bitcomp ulonglong 1",
"L_PARTKEY cascaded longlong 1 2 1",
"L_QUANTITY bitcomp ulonglong",
"L_RECEIPTDATE bitcomp ulonglong",
"L_RETURNFLAG ans",
"L_SHIPDATE bitcomp ulonglong",
"L_SHIPINSTRUCT bitcomp uchar",
"L_SHIPMODE ans",
"L_SUPPKEY bitcomp ulonglong",
"L_TAX lz4",
"O_COMMENT snappy",
"O_CUSTKEY bitcomp ulonglong",
"O_ORDERDATE bitcomp ulonglong",
"O_ORDERKEY bitcomp ulonglong",
"O_ORDERPRIORITY ans",
"O_SHIPPRIORITY bitcomp ushort",
"O_TOTALPRICE ans",
"PS_AVAILQTY bitcomp ulonglong",
"PS_PARTKEY cascaded longlong 1 1 1 ",
"PS_SUPPKEY bitcomp ulonglong",
"PS_SUPPLYCOST gdeflate char 5",
]

log_nvcomp_optimal_json = "./log/nvcomp_optimal_filelevel.json"
log_nvcomp_optimal_txt = "./log/nvcomp_optimal_filelevel.txt"
nvcomp_path = os.path.dirname(os.path.abspath(__file__)) + "/lib/nvCOMP_baseline/nvCOMP/benchmarks/build"

def run_nvcomp_files_decomp(file_path, nvcomp_input, output_json = log_nvcomp_optimal_json, output_txt = log_nvcomp_optimal_txt):
    if os.path.exists(output_txt):
        os.remove(output_txt)
    # Ensure output files exist
    for path in [output_txt, output_json]:
        if not os.path.exists(path):
            with open(path, 'w') as f:
                if path.endswith('.json'):
                    json.dump({}, f)
                else:
                    pass
    for entry in nvcomp_optimal:
        parts = entry.split()
        col_name = parts[0]
        comp_type = parts[1]
        data_type = parts[2] if len(parts) > 2 else ""
        b = parts[3] if len(parts) > 3 else ""
        r = parts[4] if len(parts) > 4 else ""
        d = parts[5] if len(parts) > 5 else ""

        if col_name not in nvcomp_input:
            continue
            
        print(f"nvCOMP: Processing column: {col_name}, Compression: {comp_type}, Data Type: {data_type}")
        cmd = [f"{nvcomp_path}/benchmark_{comp_type}_chunked", "-f", f"{file_path}{col_name}.npy", "-i", "10"]

        if not b:
            if not data_type:
                pass  # cmd is already set
            else:
                cmd += ["-t", data_type]
        else:
            if comp_type == "gdeflate":
                # print("gdeflate", b)
                cmd += ["-a", b]
            elif comp_type == "bitcomp":
                # print("bitcomp", b)
                cmd += ["-t", data_type, "-a", b]
            else:
                # print("cascaded", b, r, d)
                cmd += ["-t", data_type, "-b", b, "-r", r, "-d", d]
                # cmd += ["-i", "30", "-t", data_type, "-b", b, "-r", r, "-d", d]
        comp_type_full = comp_type + ("_" + data_type if data_type else "")

        # print(f"Running nvCOMP command: {' '.join(cmd)}") 

        # with open(output_txt, "a") as outfile:
        #     # outfile.write(f"Column: {col_name}, Compression: {comp_type}, Data Type: {data_type}\n")
        #     subprocess.run(cmd, stdout=outfile, stderr=subprocess.STDOUT)
        #     outfile.write(f"above for {col_name}\n")

        # print(f"Completed processing for column: {col_name}")
        # print(f"Logged to {output_txt}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        stdout_output = result.stdout
        error = result.stderr

        print(f"Completed processing for column: {col_name}")

        parse_output(stdout_output, output_json, error, col_name, comp_type_full)

    # parse_output(output_txt, output_json)
    print(f"JSON results saved to {output_json}")



def parse_output(input_text, output, error, col_name, comp_type_full):
    # with open(f'{input}', 'r') as file:
    #     input_text = file.read()
    # print(input_text)
    
    if os.path.exists(output):
        with open(output, 'r') as json_file:
            try:
                log_data = json.load(json_file)
            except json.JSONDecodeError:
                log_data = {}
    else:
        log_data = {}

    # Regular expression to capture the required fields
    pattern = r'''
        comp_size:\s*\d+,\s*compressed\sratio:\s*([0-9.]+).*?
        compression\sthroughput\s\(GB/s\):\s*([0-9.]+).*?
        decompression\sthroughput\s\(GB/s\):\s*([0-9.]+).*?
        decompression\stime\s\(s\):\s*([0-9.]+).*?
        mem\stime\s\(s\):\s*([0-9.]+).*?
        decomp\s\+\si/o\stime\s\(s\):\s*([0-9.]+).*?
        # above\sfor\s([a-zA-Z_]+)
    '''

    # Use re.DOTALL to match across newlines and re.VERBOSE to allow comments in the pattern
    matches = re.findall(pattern, input_text, re.DOTALL | re.VERBOSE)

    # print(f"{'Column':<20} | {'Comp Ratio':<12} | {'Comp Thpt (GB/s)':<18} | {'Decomp Thpt (GB/s)':<20} | {'Decomp Time (s)':<17} | {'Mem Time (s)':<13} | {'Decomp+I/O Time (s)':<20}")
    # print("-" * 120)
    for match in matches:
        comp_ratio = match[0]
        comp_thpt = match[1]
        decomp_thpt = match[2]
        decomp_time = match[3]
        mem_time = match[4]
        decomp_io_time = match[5]
        column_name = col_name

        # Check if all values can be converted to float
        values = [comp_ratio, comp_thpt, decomp_thpt, decomp_time, mem_time, decomp_io_time]
        for idx, val in enumerate(values):
            try:
                float(val)
            except ValueError:
                print(f"Error: Value '{val}' is not a valid float.")
                print("nvCOMP error output:")
                print(error)
                raise ValueError(f"Invalid float value '{val}'.")

        # print(f"{column_name:<20} | {comp_ratio:<12} | {comp_thpt:<18} | {decomp_thpt:<20} | {decomp_time:<17} | {mem_time:<13} | {decomp_io_time:<20}")
        log_data[column_name] = {
            "compression_ratio": float(1/float(comp_ratio)),
            # "comp_throughput": float(comp_thpt),
            "decompression_throughput": float(decomp_thpt),
            "decomp_latency": float(decomp_time),
            "io_latency": float(mem_time),
            "total_latency": float(decomp_io_time),
            "comp_type": comp_type_full
        }

    with open(output, 'w') as json_file:
        json.dump(log_data, json_file, indent=4)
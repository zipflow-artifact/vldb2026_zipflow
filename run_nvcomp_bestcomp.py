import subprocess
import os
import json
import re

nvcomp_input = [
    "L_COMMITDATE bitcomp longlong",
    "L_DISCOUNT gdeflate",
    "L_EXTENDEDPRICE cascaded longlong",
    "L_LINESTATUS bitcomp uchar",
    "L_ORDERKEY cascaded ulonglong",
    "L_PARTKEY cascaded longlong",
    "L_QUANTITY bitcomp ulonglong",
    "L_RECEIPTDATE bitcomp ulonglong",
    "L_RETURNFLAG ans",
    "L_SHIPDATE bitcomp ulonglong",
    "L_SHIPINSTRUCT bitcomp uchar",
    "L_SHIPMODE ans",
    "L_SUPPKEY bitcomp ulonglong",
    "L_TAX gdeflate",
    "O_COMMENT snappy",
    "O_CUSTKEY bitcomp ulonglong",
    "O_ORDERDATE bitcomp ulonglong",
    "O_ORDERKEY bitcomp ulonglong",
    "O_ORDERPRIORITY ans",
    "O_SHIPPRIORITY bitcomp ushort",
    "O_TOTALPRICE ans",
    "PS_AVAILQTY bitcomp ulonglong",
    "PS_PARTKEY cascaded longlong",
    "PS_SUPPKEY bitcomp ulonglong",
    "PS_SUPPLYCOST ans"
]

nvcomp_path = os.path.dirname(os.path.abspath(__file__)) + "/lib/nvCOMP_baseline/nvCOMP/benchmarks/build"
output_txt = "./log/nvcomp_bestcomp_log.txt"
output_json = "./log/nvcomp_bestcomp_log.json"

def run_nvcomp_decomp(file_path, output_json, file_list, output_txt=output_txt):
    print("Starting nvCOMP compression ratio with best compression options...")
    # Ensure output files exist
    for path in [output_txt, output_json]:
        if not os.path.exists(path):
            with open(path, 'w') as f:
                if path.endswith('.json'):
                    json.dump({}, f)
                else:
                    pass
    for entry in nvcomp_input:
        parts = entry.split()
        col_name = parts[0]
        comp_type = parts[1]
        data_type = parts[2] if len(parts) > 2 else ""
        b = parts[3] if len(parts) > 3 else ""
        r = parts[4] if len(parts) > 4 else ""
        d = parts[5] if len(parts) > 5 else ""
        if col_name not in file_list:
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
                # cmd += ["i", "10" ,"-t", data_type, "-b", b, "-r", r, "-d", d]
                cmd += ["-t", data_type, "-b", b, "-r", r, "-d", d]

        comp_type_full = comp_type + ("_" + data_type if data_type else "")

        # with open(output_txt, "a") as outfile:
            # outfile.write(f"Column: {col_name}, Compression: {comp_type}, Data Type: {data_type}\n")
            # outfile.write(f"above for {col_name}, compressed with [{comp_type_full}]\n")
        # subprocess.run(cmd, stdout=outfile, stderr=subprocess.STDOUT)
        result = subprocess.run(cmd, capture_output=True, text=True)
        stdout_output = result.stdout
        error = result.stderr

        print(f"Completed processing for column: {col_name}")

        parse_output(stdout_output, output_json, error, col_name, comp_type_full)
    print(f"JSON results saved to {output_json}")
    if os.path.exists(output_txt):
        os.remove(output_txt)
    return

def parse_output(input_text, output, error, col_name, comp_type_full):
    # Read existing JSON if present and non-empty, else start with empty dict
    if os.path.exists(output):
        try:
            with open(output, 'r') as json_file:
                log_data = json.load(json_file)
                if not isinstance(log_data, dict):
                    log_data = {}
        except (json.JSONDecodeError, ValueError):
            log_data = {}
    else:
        log_data = {}

    # Regex to capture compressed ratio
    ratio_pattern = r'compressed\sratio:\s*([0-9.]+)'
    match = re.search(ratio_pattern, input_text)
    if match:
        comp_ratio = match.group(1)
        try:
            comp_ratio_float = float(comp_ratio)
        except ValueError:
            print(f"Error: Value '{comp_ratio}' is not a valid float.")
            print("nvCOMP error output:")
            print(error)
            raise ValueError(f"Invalid float value '{comp_ratio}'.")
        # Use a placeholder column name since it's not in the output
        column_name = col_name
        if column_name not in log_data:
            log_data[column_name] = {}
        log_data[column_name]["nvcomp"] = {
            "comp_params" : comp_type_full,
            "compressed_ratio": float(1 / comp_ratio_float)
        }

    with open(output, 'w') as json_file:
        json.dump(log_data, json_file, indent=4)

import pyarrow.parquet as pq 
import numpy as np
import pandas as pd
import pyarrow as pa
import os
import sys
from io import StringIO
import json

def get_uncompressed_data(parquet_file):
    total_size = 0
    file_meta = pq.read_metadata(parquet_file)
    num_rg =file_meta.num_row_groups
    for rg in range(0, num_rg):
        rg_meta = file_meta.row_group(rg)
        for cg in range(0, rg_meta.num_columns):
            cg_meta = rg_meta.column(cg)
            total_size = total_size + cg_meta.total_uncompressed_size

    return total_size

def get_compressed_data(parquet_file):
    total_size = 0
    file_meta = pq.read_metadata(parquet_file)
    num_rg =file_meta.num_row_groups
    for rg in range(0, num_rg):
        rg_meta = file_meta.row_group(rg)
        for cg in range(0, rg_meta.num_columns):
            cg_meta = rg_meta.column(cg)
            total_size = total_size + cg_meta.total_compressed_size
    return total_size


def print_pqmeta(parquet_file):
    
    print("-----File metadata-----")
    file_meta = pq.read_metadata(parquet_file)
    print(f" number of row groups: {file_meta.num_row_groups}")
    print(f" number of rows: {file_meta.num_rows}")
    print(f" number of columns: {file_meta.num_columns}")

    print("-----Column metadata-----")
    row1_meta = file_meta.row_group(0)
    column1_meta = row1_meta.column(0)
    print(f" compression : {column1_meta.compression}")
    print(f" encodings : {column1_meta.encodings}")
    print(f" physical type : {column1_meta.physical_type}")
    print(f"logical type: {file_meta.schema.column(0).logical_type}")
    print(f"physical type(schema): {file_meta.schema.column(0).physical_type}")



def run_comp(input_file, output_file, encode, compress):

    array = np.load(input_file, allow_pickle=True)

    if "O_COMMENT" in input_file:
        byte_array_column = [row.tobytes() for row in array]
        df = pd.DataFrame(byte_array_column)
    else:
        df = pd.DataFrame(array)
    table = pa.Table.from_pandas(df)


    if encode == 'RLE_DICT':
        pq.write_table(table, output_file, compression=compress)
    elif encode == 'DELTA':
        pq.write_table(table, output_file, compression=compress, use_dictionary=False, column_encoding='DELTA_BINARY_PACKED')
    elif encode == 'BYTE_STREAM_SPLIT':
        pq.write_table(table, output_file, compression=compress, use_dictionary=False, column_encoding='BYTE_STREAM_SPLIT')
    elif encode == 'RLE_ONLY':
        pq.write_table(table, output_file, compression=compress, use_dictionary=False, column_encoding='RLE')
    else:
        pq.write_table(table, output_file, compression=compress, use_dictionary=False, column_encoding=encode)


    print_pqmeta(output_file)

    input_size = os.path.getsize(input_file)
    encoded_size = get_uncompressed_data(output_file)
    compressed_size = get_compressed_data(output_file)


    file_name = input_file.split('/')[-1].split('.')[0]
    encoded_ratio = encoded_size/input_size
    compressed_ratio = compressed_size/input_size
    print(f"{file_name}| {encode} | {compress} |{encoded_ratio}|{compressed_ratio}")


    return file_name, encode, compress, encoded_ratio, compressed_ratio

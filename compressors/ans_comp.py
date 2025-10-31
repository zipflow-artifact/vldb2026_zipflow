import json
import zipflow
import compressors.ans_kernels.rans_decomp as rans
import compressors.ans_kernels.rans_decomp_256 as rans256
import compressors.ans_kernels.rans_decomp_512 as rans512
import compressors.ans_kernels.rans_decomp_1024 as rans1024
import compressors.ans_kernels.rans_decomp_2048 as rans2048
import compressors.ans_kernels.rans_decomp_4096 as rans4096
import torch
import numpy as np
import os

current_file_path = os.path.dirname(os.path.abspath(__file__))

def define_ans_kernel(file_name):
    config_file_path = current_file_path + '/a100_nvcompVS_best_config.json'
    config_dict = {}
    file_name = file_name.lower()

    try:
        if os.path.exists(config_file_path):
            with open(config_file_path, 'r') as file:
                config_dict = json.load(file)
        else:
            print(f"ERROR: no file in {config_file_path}")
            return 0    
    except (json.JSONDecodeError, FileNotFoundError):
        print(f"ERROR: error opening file in {config_file_path}")
        return 0
    
    try:
        config = str(config_dict[file_name][0])
    except KeyError:
        raise KeyError(f"Kernel {file_name} not found in config file.")


    file_path = './ops/' + file_name + '.mod'
    if os.path.isfile(file_path):
        os.remove(file_path)
        print(f"The file {file_path} has been deleted successfully.")
    else:
        print(f"The file {file_path} does not exist.")

    file_name  = "decode_fn_parallel_" + file_name
    print(f"change {file_name} config to {config}")

    zipflow.export(name= file_name, source=r'''
    @DEF_FUNC: alphabet:int8[N], bitarray:int16[B], cum_freq:int32[N], cum_freq_table:int8[M], freq:int32[N], offset:int32[WN], state:int32[PN] -> symbols:int8[PS, PN]
    @DEF_BIND: ~PN~:''' + config + r''', ~%~:''' + config + r'''
    @DEF_LDS: local_freq_tbl:int8[2048]

    #define NUM_BITS_M 10
    #define TABLE_SIZE (1 << (NUM_BITS_M))
    #define PAGE_SIZE 4096
    #define L 0x8000        // 1 << (STATE_BITS - ENCODED_BITS)

    void main() {
        int pid = BLOCK_X * THREAD_X_SIZE + THREAD_X;
        if (pid >= size_of_PN()) return;
        
        int x = state(pid);
        int _offset = offset(pid >> 5);

        #pragma unroll
        for (int i = 0; i < TABLE_SIZE; i ++)
            local_freq_tbl[i] = cum_freq_table(i);
        thread_barrier();

        int accum = 0;
        for (int i = 0; i < PAGE_SIZE; i++) {
            int id = (unsigned char)local_freq_tbl[x & (TABLE_SIZE - 1)];
            bool read = (freq(id) * (x >> NUM_BITS_M) + (x & (TABLE_SIZE - 1)) - cum_freq(id)) < L;
            stream_flush(read, total, rank) {
                accum += total;
                symbols(PAGE_SIZE - 1 - i, pid) = alphabet(id);
                x = freq(id) * (x >> NUM_BITS_M) + (x & (TABLE_SIZE - 1)) - cum_freq(id);
                if (read) x = (x << 16) | (bitarray(_offset - accum + rank) & 0xffff);
            }
        }
    }
    ''')
    ans_decode_func = getattr(zipflow.ops, file_name)
    return ans_decode_func


def define_ans_kernel_4096(file_name):
    config_file_path = current_file_path + '/a100_nvcompVS_best_config.json'
    config_dict = {}
    file_name = file_name.lower()

    try:
        if os.path.exists(config_file_path):
            with open(config_file_path, 'r') as file:
                config_dict = json.load(file)
        else:
            print(f"ERROR: no file in {config_file_path}")
            return 0    
    except (json.JSONDecodeError, FileNotFoundError):
        print(f"ERROR: error opening file in {config_file_path}")
        return 0
    
    try:
        config = str(config_dict[file_name][0])
    except KeyError:
        raise KeyError(f"Kernel {file_name} not found in config file.")


    file_path = './ops/' + file_name + '.mod'
    if os.path.isfile(file_path):
        os.remove(file_path)
        print(f"The file {file_path} has been deleted successfully.")
    else:
        print(f"The file {file_path} does not exist.")

    file_name  = "decode_fn_parallel_" + file_name
    print(f"change {file_name} config to {config}")

    zipflow.export(name= file_name, source=r'''
    @DEF_FUNC: alphabet:int8[N], bitarray:int16[B], cum_freq:int32[N], cum_freq_table:int8[M], freq:int32[N], offset:int32[WN], state:int32[PN] -> symbols:int8[PS, PN]
    @DEF_BIND: ~PN~:''' + config + r''', ~%~:''' + config + r'''
    @DEF_LDS: local_freq_tbl:int8[2048]

    #define NUM_BITS_M 10
    #define TABLE_SIZE (1 << (NUM_BITS_M))
    #define PAGE_SIZE 4096
    #define L 0x8000        // 1 << (STATE_BITS - ENCODED_BITS)

    void main() {
        int pid = BLOCK_X * THREAD_X_SIZE + THREAD_X;
        if (pid >= size_of_PN()) return;
        
        int x = state(pid);
        int _offset = offset(pid >> 5);

        #pragma unroll
        for (int i = 0; i < TABLE_SIZE; i ++)
            local_freq_tbl[i] = cum_freq_table(i);
        thread_barrier();

        int accum = 0;
        for (int i = 0; i < PAGE_SIZE; i++) {
            int id = (unsigned char)local_freq_tbl[x & (TABLE_SIZE - 1)];
            bool read = (freq(id) * (x >> NUM_BITS_M) + (x & (TABLE_SIZE - 1)) - cum_freq(id)) < L;
            stream_flush(read, total, rank) {
                accum += total;
                symbols(PAGE_SIZE - 1 - i, pid) = alphabet(id);
                x = freq(id) * (x >> NUM_BITS_M) + (x & (TABLE_SIZE - 1)) - cum_freq(id);
                if (read) x = (x << 16) | (bitarray(_offset - accum + rank) & 0xffff);
            }
        }
    }
    ''')
    ans_decode_func = getattr(zipflow.ops, file_name)
    return ans_decode_func


def define_ans_kernel_2048(file_name):
    config_file_path = current_file_path + '/a100_nvcompVS_best_config.json'
    config_dict = {}
    file_name = file_name.lower()

    try:
        if os.path.exists(config_file_path):
            with open(config_file_path, 'r') as file:
                config_dict = json.load(file)
        else:
            print(f"ERROR: no file in {config_file_path}")
            return 0    
    except (json.JSONDecodeError, FileNotFoundError):
        print(f"ERROR: error opening file in {config_file_path}")
        return 0
    
    try:
        config = str(config_dict[file_name][0])
    except KeyError:
        raise KeyError(f"Kernel {file_name} not found in config file.")


    file_path = './ops/' + file_name + '.mod'
    if os.path.isfile(file_path):
        os.remove(file_path)
        print(f"The file {file_path} has been deleted successfully.")
    else:
        print(f"The file {file_path} does not exist.")

    file_name  = "decode_fn_parallel_" + file_name
    print(f"change {file_name} config to {config}")

    zipflow.export(name= file_name, source=r'''
    @DEF_FUNC: alphabet:int8[N], bitarray:int16[B], cum_freq:int32[N], cum_freq_table:int8[M], freq:int32[N], offset:int32[WN], state:int32[PN] -> symbols:int8[PS, PN]
    @DEF_BIND: ~PN~:''' + config + r''', ~%~:''' + config + r'''
    @DEF_LDS: local_freq_tbl:int8[2048]

    #define NUM_BITS_M 10
    #define TABLE_SIZE (1 << (NUM_BITS_M))
    #define PAGE_SIZE 2048
    #define L 0x8000        // 1 << (STATE_BITS - ENCODED_BITS)

    void main() {
        int pid = BLOCK_X * THREAD_X_SIZE + THREAD_X;
        if (pid >= size_of_PN()) return;
        
        int x = state(pid);
        int _offset = offset(pid >> 5);

        #pragma unroll
        for (int i = 0; i < TABLE_SIZE; i ++)
            local_freq_tbl[i] = cum_freq_table(i);
        thread_barrier();

        int accum = 0;
        for (int i = 0; i < PAGE_SIZE; i++) {
            int id = (unsigned char)local_freq_tbl[x & (TABLE_SIZE - 1)];
            bool read = (freq(id) * (x >> NUM_BITS_M) + (x & (TABLE_SIZE - 1)) - cum_freq(id)) < L;
            stream_flush(read, total, rank) {
                accum += total;
                symbols(PAGE_SIZE - 1 - i, pid) = alphabet(id);
                x = freq(id) * (x >> NUM_BITS_M) + (x & (TABLE_SIZE - 1)) - cum_freq(id);
                if (read) x = (x << 16) | (bitarray(_offset - accum + rank) & 0xffff);
            }
        }
    }
    ''')
    ans_decode_func = getattr(zipflow.ops, file_name)
    return ans_decode_func

def define_ans_kernel_1024(file_name):
    config_file_path = current_file_path + '/a100_nvcompVS_best_config.json'
    config_dict = {}
    file_name = file_name.lower()

    try:
        if os.path.exists(config_file_path):
            with open(config_file_path, 'r') as file:
                config_dict = json.load(file)
        else:
            print(f"ERROR: no file in {config_file_path}")
            return 0    
    except (json.JSONDecodeError, FileNotFoundError):
        print(f"ERROR: error opening file in {config_file_path}")
        return 0
    
    try:
        config = str(config_dict[file_name][0])
    except KeyError:
        raise KeyError(f"Kernel {file_name} not found in config file.")


    file_path = './ops/' + file_name + '.mod'
    if os.path.isfile(file_path):
        os.remove(file_path)
        print(f"The file {file_path} has been deleted successfully.")
    else:
        print(f"The file {file_path} does not exist.")

    file_name  = "decode_fn_parallel_" + file_name
    print(f"change {file_name} config to {config}")

    zipflow.export(name= file_name, source=r'''
    @DEF_FUNC: alphabet:int8[N], bitarray:int16[B], cum_freq:int32[N], cum_freq_table:int8[M], freq:int32[N], offset:int32[WN], state:int32[PN] -> symbols:int8[PS, PN]
    @DEF_BIND: ~PN~:''' + config + r''', ~%~:''' + config + r'''
    @DEF_LDS: local_freq_tbl:int8[2048]

    #define NUM_BITS_M 10
    #define TABLE_SIZE (1 << (NUM_BITS_M))
    #define PAGE_SIZE 1024
    #define L 0x8000        // 1 << (STATE_BITS - ENCODED_BITS)

    void main() {
        int pid = BLOCK_X * THREAD_X_SIZE + THREAD_X;
        if (pid >= size_of_PN()) return;
        
        int x = state(pid);
        int _offset = offset(pid >> 5);

        #pragma unroll
        for (int i = 0; i < TABLE_SIZE; i ++)
            local_freq_tbl[i] = cum_freq_table(i);
        thread_barrier();

        int accum = 0;
        for (int i = 0; i < PAGE_SIZE; i++) {
            int id = (unsigned char)local_freq_tbl[x & (TABLE_SIZE - 1)];
            bool read = (freq(id) * (x >> NUM_BITS_M) + (x & (TABLE_SIZE - 1)) - cum_freq(id)) < L;
            stream_flush(read, total, rank) {
                accum += total;
                symbols(PAGE_SIZE - 1 - i, pid) = alphabet(id);
                x = freq(id) * (x >> NUM_BITS_M) + (x & (TABLE_SIZE - 1)) - cum_freq(id);
                if (read) x = (x << 16) | (bitarray(_offset - accum + rank) & 0xffff);
            }
        }
    }
    ''')
    ans_decode_func = getattr(zipflow.ops, file_name)
    return ans_decode_func

def define_ans_kernel_512(file_name):
    config_file_path = current_file_path + '/a100_nvcompVS_best_config.json'
    config_dict = {}
    file_name = file_name.lower()

    try:
        if os.path.exists(config_file_path):
            with open(config_file_path, 'r') as file:
                config_dict = json.load(file)
        else:
            print(f"ERROR: no file in {config_file_path}")
            return 0    
    except (json.JSONDecodeError, FileNotFoundError):
        print(f"ERROR: error opening file in {config_file_path}")
        return 0
    
    try:
        config = str(config_dict[file_name][0])
    except KeyError:
        raise KeyError(f"Kernel {file_name} not found in config file.")


    file_path = './ops/' + file_name + '.mod'
    if os.path.isfile(file_path):
        os.remove(file_path)
        print(f"The file {file_path} has been deleted successfully.")
    else:
        print(f"The file {file_path} does not exist.")

    file_name  = "decode_fn_parallel_" + file_name
    print(f"change {file_name} config to {config}")

    zipflow.export(name= file_name, source=r'''
    @DEF_FUNC: alphabet:int8[N], bitarray:int16[B], cum_freq:int32[N], cum_freq_table:int8[M], freq:int32[N], offset:int32[WN], state:int32[PN] -> symbols:int8[PS, PN]
    @DEF_BIND: ~PN~:''' + config + r''', ~%~:''' + config + r'''
    @DEF_LDS: local_freq_tbl:int8[2048]

    #define NUM_BITS_M 10
    #define TABLE_SIZE (1 << (NUM_BITS_M))
    #define PAGE_SIZE 512
    #define L 0x8000        // 1 << (STATE_BITS - ENCODED_BITS)

    void main() {
        int pid = BLOCK_X * THREAD_X_SIZE + THREAD_X;
        if (pid >= size_of_PN()) return;
        
        int x = state(pid);
        int _offset = offset(pid >> 5);

        #pragma unroll
        for (int i = 0; i < TABLE_SIZE; i ++)
            local_freq_tbl[i] = cum_freq_table(i);
        thread_barrier();

        int accum = 0;
        for (int i = 0; i < PAGE_SIZE; i++) {
            int id = (unsigned char)local_freq_tbl[x & (TABLE_SIZE - 1)];
            bool read = (freq(id) * (x >> NUM_BITS_M) + (x & (TABLE_SIZE - 1)) - cum_freq(id)) < L;
            stream_flush(read, total, rank) {
                accum += total;
                symbols(PAGE_SIZE - 1 - i, pid) = alphabet(id);
                x = freq(id) * (x >> NUM_BITS_M) + (x & (TABLE_SIZE - 1)) - cum_freq(id);
                if (read) x = (x << 16) | (bitarray(_offset - accum + rank) & 0xffff);
            }
        }
    }
    ''')
    ans_decode_func = getattr(zipflow.ops, file_name)
    return ans_decode_func

def define_ans_kernel_256(file_name):
    config_file_path = current_file_path + '/a100_nvcompVS_best_config.json'
    config_dict = {}
    file_name = file_name.lower()

    try:
        if os.path.exists(config_file_path):
            with open(config_file_path, 'r') as file:
                config_dict = json.load(file)
        else:
            print(f"ERROR: no file in {config_file_path}")
            return 0    
    except (json.JSONDecodeError, FileNotFoundError):
        print(f"ERROR: error opening file in {config_file_path}")
        return 0
    
    try:
        config = str(config_dict[file_name][0])
    except KeyError:
        raise KeyError(f"Kernel {file_name} not found in config file.")


    file_path = './ops/' + file_name + '.mod'
    if os.path.isfile(file_path):
        os.remove(file_path)
        print(f"The file {file_path} has been deleted successfully.")
    else:
        print(f"The file {file_path} does not exist.")

    file_name  = "decode_fn_parallel_" + file_name
    print(f"change {file_name} config to {config}")

    zipflow.export(name= file_name, source=r'''
    @DEF_FUNC: alphabet:int8[N], bitarray:int16[B], cum_freq:int32[N], cum_freq_table:int8[M], freq:int32[N], offset:int32[WN], state:int32[PN] -> symbols:int8[PS, PN]
    @DEF_BIND: ~PN~:''' + config + r''', ~%~:''' + config + r'''
    @DEF_LDS: local_freq_tbl:int8[2048]

    #define NUM_BITS_M 10
    #define TABLE_SIZE (1 << (NUM_BITS_M))
    #define PAGE_SIZE 256
    #define L 0x8000        // 1 << (STATE_BITS - ENCODED_BITS)

    void main() {
        int pid = BLOCK_X * THREAD_X_SIZE + THREAD_X;
        if (pid >= size_of_PN()) return;
        
        int x = state(pid);
        int _offset = offset(pid >> 5);

        #pragma unroll
        for (int i = 0; i < TABLE_SIZE; i ++)
            local_freq_tbl[i] = cum_freq_table(i);
        thread_barrier();

        int accum = 0;
        for (int i = 0; i < PAGE_SIZE; i++) {
            int id = (unsigned char)local_freq_tbl[x & (TABLE_SIZE - 1)];
            bool read = (freq(id) * (x >> NUM_BITS_M) + (x & (TABLE_SIZE - 1)) - cum_freq(id)) < L;
            stream_flush(read, total, rank) {
                accum += total;
                symbols(PAGE_SIZE - 1 - i, pid) = alphabet(id);
                x = freq(id) * (x >> NUM_BITS_M) + (x & (TABLE_SIZE - 1)) - cum_freq(id);
                if (read) x = (x << 16) | (bitarray(_offset - accum + rank) & 0xffff);
            }
        }
    }
    ''')
    ans_decode_func = getattr(zipflow.ops, file_name)
    return ans_decode_func


def compress_ans(data):
  data = data.view(-1).view(torch.int8).view(-1)
  params = rans.aransParams(data, name="temp.npy")
  encoder = rans.aransEncoder(params)
  t0 = zipflow.wait()
  compressed_data, meta_data = encoder.encode()
  return compressed_data , meta_data

def decompress_ans(data, meta, decomp_func, outbuf=None):
  decoder = rans.aransDecoder()
  decompressed_data = decoder.decode(data, meta, decomp_func, outbuf)
  return decompressed_data


def compress_ans_256(data):
  data = data.view(-1).view(torch.int8).view(-1)
  params = rans256.aransParams(data, name="temp.npy")
  encoder = rans256.aransEncoder(params)
  t0 = zipflow.wait()
  compressed_data, meta_data = encoder.encode()
  return compressed_data , meta_data

def decompress_ans_256(data, meta, decomp_func, outbuf=None):
  decoder = rans256.aransDecoder()
  decompressed_data = decoder.decode(data, meta, decomp_func, outbuf)
  return decompressed_data

def compress_ans_512(data):
  data = data.view(-1).view(torch.int8).view(-1)
  params = rans512.aransParams(data, name="temp.npy")
  encoder = rans512.aransEncoder(params)
  t0 = zipflow.wait()
  compressed_data, meta_data = encoder.encode()
  return compressed_data , meta_data
def decompress_ans_512(data, meta, decomp_func, outbuf=None):
    decoder = rans512.aransDecoder()
    decompressed_data = decoder.decode(data, meta, decomp_func, outbuf)
    return decompressed_data

def compress_ans_1024(data):
    data = data.view(-1).view(torch.int8).view(-1)
    params = rans1024.aransParams(data, name="temp.npy")
    encoder = rans1024.aransEncoder(params)
    t0 = zipflow.wait()
    compressed_data, meta_data = encoder.encode()
    return compressed_data , meta_data
def decompress_ans_1024(data, meta, decomp_func, outbuf=None):
    decoder = rans1024.aransDecoder()
    decompressed_data = decoder.decode(data, meta, decomp_func, outbuf)
    return decompressed_data
def compress_ans_2048(data):
    data = data.view(-1).view(torch.int8).view(-1)
    params = rans2048.aransParams(data, name="temp.npy")
    encoder = rans2048.aransEncoder(params)
    t0 = zipflow.wait()
    compressed_data, meta_data = encoder.encode()
    return compressed_data , meta_data
def decompress_ans_2048(data, meta, decomp_func, outbuf=None):
    decoder = rans2048.aransDecoder()
    decompressed_data = decoder.decode(data, meta, decomp_func, outbuf)
    return decompressed_data
def compress_ans_4096(data):
    data = data.view(-1).view(torch.int8).view(-1)
    params = rans4096.aransParams(data, name="temp.npy")
    encoder = rans4096.aransEncoder(params)
    t0 = zipflow.wait()
    compressed_data, meta_data = encoder.encode()
    return compressed_data , meta_data
def decompress_ans_4096(data, meta, decomp_func, outbuf=None):
    decoder = rans4096.aransDecoder()
    decompressed_data = decoder.decode(data, meta, decomp_func, outbuf)
    return decompressed_data

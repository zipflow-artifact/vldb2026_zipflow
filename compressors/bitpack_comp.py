import torch
import numpy
import zipflow
import math


def bitpack_compress(tensor):
    data_len = tensor.shape[0]
    comp_len = math.ceil(data_len/8)
    padding = (8 - (data_len % 8)) % 8
    comp_tensor = torch.zeros(comp_len, dtype=torch.int8, device=tensor.device)
    padded_tensor = torch.cat([tensor, torch.zeros(padding, dtype=torch.int8, device=tensor.device)])

    for i in range(8):
        comp_tensor += (padded_tensor[i:padding+data_len:8]) << i
    
    return comp_tensor, data_len

def bitpack_decompress(comp_tensor, data_len):
    comp_len = comp_tensor.shape[0]
    total_len = comp_len * 8
    decompressed_tensor = torch.empty(total_len, dtype=torch.int8, device=comp_tensor.device)

    for i in range(8):
        decompressed_tensor[i:total_len:8] = (comp_tensor >> i) & 1

    return decompressed_tensor[:data_len]


def bitpack_compress2b(tensor):
    data_len = tensor.shape[0]
    comp_len = math.ceil(data_len/4)
    padding = (4 - (data_len % 4)) % 4
    comp_tensor = torch.zeros(comp_len, dtype=torch.int8, device=tensor.device)
    # print(comp_tensor)
    padded_tensor = torch.cat([tensor, torch.zeros(padding, dtype=torch.int8, device=tensor.device)])
    # print(padded_tensor)
    for i in range(4):
        comp_tensor = (comp_tensor<<2) + padded_tensor[i:padding+data_len:4]
    return comp_tensor, data_len

def bitpack_compress4b(tensor):
    data_len = tensor.shape[0]
    comp_len = math.ceil(data_len/2)
    padding = (2 - (data_len % 2)) % 2
    comp_tensor = torch.zeros(comp_len, dtype=torch.int8, device=tensor.device)
    # print(comp_tensor)
    padded_tensor = torch.cat([tensor, torch.zeros(padding, dtype=torch.int8, device=tensor.device)])
    # print(padded_tensor)
    for i in range(2):
        comp_tensor = (comp_tensor<<4) + padded_tensor[i:padding+data_len:2]
    return comp_tensor, data_len


def bitpack_decompress2b(comp_tensor, data_len):
    comp_len = comp_tensor.shape[0]
    total_len = comp_len * 4
    decompressed_tensor = torch.empty(total_len, dtype=torch.int8, device=comp_tensor.device)

    for i in range(4):
        decompressed_tensor[i:total_len:4] = (comp_tensor >> (6 - i*2)) & 3

    return decompressed_tensor[:data_len]

def bitpack_decompress4b(comp_tensor, data_len):
    comp_len = comp_tensor.shape[0]
    total_len = comp_len * 2
    decompressed_tensor = torch.empty(total_len, dtype=torch.int8, device=comp_tensor.device)

    for i in range(2):
        decompressed_tensor[i:total_len:2] = (comp_tensor >> (4 - i*4)) & 15
    return decompressed_tensor[:data_len]


def find_optbit(tensor):
    min_val = tensor.min().item()
    max_val = tensor.max().item()
    range_val = max_val - min_val
    num_bits = math.ceil(math.log2(range_val + 1))
    rtn_numbits = num_bits

    powers = []
    power = 0
    while num_bits > 0:
        if num_bits % 2 == 1:
            powers.append(2 ** power)
        num_bits = num_bits // 2
        power += 1

    # print('Max:', max_val, ' Min:', min_val, ' / ' ,rtn_numbits, 'bits needed, divided to ' , powers)
    return powers, rtn_numbits, min_val  # Reverse to get the powers in descending order

def bitpack_compressA(tensor):
    precisions, num_bits, min_val = find_optbit(tensor)
    comp32tensor = torch.zeros(1, dtype = torch.int32 , device = tensor.device)
    comp16tensor = torch.zeros(1, dtype = torch.int16 , device = tensor.device)
    comp8tensor = torch.zeros(1, dtype = torch.int8 , device = tensor.device)
    comp4tensor = torch.zeros(1, dtype = torch.int8 , device = tensor.device)
    comp2tensor = torch.zeros(1, dtype = torch.int8 , device = tensor.device)
    comp1tensor = torch.zeros(1, dtype = torch.int8 , device = tensor.device)
    d_len = tensor.shape[0]
    tensor = tensor - min_val

    for p in precisions:
        if p == 32:
            comp32tensor = (tensor & ((1<<32) -1)).to(torch.uint32)
            tensor = tensor >> 32
        elif p == 16:
            comp16tensor = (tensor & ((1<<16) -1)).to(torch.uint16)
            tensor = tensor >> 16
        elif p == 8:
            comp8tensor = (tensor & ((1<<8) -1)).to(torch.uint8)
            tensor = tensor >> 8
        elif p == 4:
            comp4tensor, d_len = bitpack_compress4b((tensor%16).to(torch.int8))
            tensor = tensor >> 4
        elif p == 2:
            comp2tensor, d_len = bitpack_compress2b((tensor%4).to(torch.int8))
            tensor = tensor >> 2
        elif p == 1:
            comp1tensor, d_len = bitpack_compress((tensor%2).to(torch.int8))
            tensor = tensor >> 1

    return (comp32tensor, comp16tensor, comp8tensor, comp4tensor, comp2tensor, comp1tensor, d_len, precisions, min_val)


def bitpack_decompressA(compressed_tensors, input_precision):
    precisions = compressed_tensors[7]
    decompressed_bits = 0
    decompressed_tensor = torch.zeros(compressed_tensors[6], dtype= input_precision, device = compressed_tensors[0].device)
    for p in precisions:
        if p == 1:
            decompressed_tensor = decompressed_tensor + bitpack_decompress(compressed_tensors[5], compressed_tensors[6]).to(input_precision)
            decompressed_bits += 1
        elif p == 2:
            decompressed_tensor = decompressed_tensor + (bitpack_decompress2b(compressed_tensors[4], compressed_tensors[6]).to(input_precision) << decompressed_bits)
            decompressed_bits += 2
        elif p == 4:
            decompressed_tensor = decompressed_tensor + (bitpack_decompress4b(compressed_tensors[3], compressed_tensors[6]).to(input_precision) << decompressed_bits)
            decompressed_bits += 4
        elif p == 8:
            decompressed_tensor = decompressed_tensor + (compressed_tensors[2].to(input_precision) << decompressed_bits)
            decompressed_bits += 8
        elif p == 16:
            decompressed_tensor = decompressed_tensor + (compressed_tensors[1].to(input_precision) << decompressed_bits)
            decompressed_bits += 16
        elif p == 32:
            decompressed_tensor = decompressed_tensor + (compressed_tensors[0].to(input_precision) << decompressed_bits)
            decompressed_bits += 32
    decompressed_tensor = decompressed_tensor + compressed_tensors[8]
    return decompressed_tensor

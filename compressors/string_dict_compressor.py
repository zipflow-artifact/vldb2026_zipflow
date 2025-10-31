import torch
import numpy 
import numpy as np
import zipflow
import os
from compressors.bitpack_comp import bitpack_compressA, bitpack_decompressA
import gc
# os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

DICT_BYTE = 32
COMP_BLOCK = 1*1024*1024*1024
DECOMP_BLOCK = 5000000
WORD_MAX_LOG = 26
DICT_MAX = 16
WATER_MARK = (1 << 13)
device = zipflow.device()


def get_dict_lengths_zeros(dictionary, dicttype):
  print(dictionary.shape)
  zero_mask = (dictionary == 0).to(dicttype)
  first_zero = torch.argmax(zero_mask, dim = 1).to(dicttype)
  for i in range(32):
    first_zero[-(i+1)] = i+1

  return first_zero

def get_dict_lengths(dictionary):
  zero_mask = (dictionary == 0).int()
  first_zero = torch.argmax(zero_mask, dim = 1).int()
  for i in range(DICT_BYTE):
    first_zero[-(i+1)] = i+1
  return first_zero
    

# zipflow.export(name='expend_words', 
#   ir='final_out[pos[N] - wordlength[N] + M].set(dictionary[words[N],M]) where M in (wordlength[N]) ',
#   inputs=['wordlength=int32[N]', 'words=int32[N]','pos=int64[N]', 'dictionary=int8[K,O]',   'final_out=int8[L]'], flags=['type=dump'])

# zipflow.export(name='expend_words_2d', 
#     ir='final_out[pos[N] - dictlen[words[N]] + M].set(dictionary[words[N],M]) where M in (dictlen[words[N]]) ',
#     inputs=['dictionary=int8[K,O]', 'pos=int32[N]', 'dictlen=int32[K]', 'words=int16[N]',  'final_out=int8[L]'], flags=['type=dump'], config='~N~:[1024,64,64]')

# zipflow.export(name='expend_words_2d_64b', 
#     ir='final_out[pos[N] - dictlen[words[N]]+ M].set(dictionary[words[N],M]) where M in (dictlen[words[N]]) ',
#     inputs=['dictionary=int8[K,O]', 'pos=int64[N]', 'dictlen=int64[K]', 'words=int32[N]',  'final_out=int8[L]'], flags=['type=dump', 'index_type=int64'], config='~N~:[1024,128,4]') # 1024,128,4 /2048,128,4 # fine tuned from 2048, 64, 2
# zipflow.export(ir='setsymlen_64b[N].set(dictlen[outline[N]])', inputs=['dictlen=int64[K]','outline=int32[N]', 'setsymlen_64b=int64[N]'], config='~N~:[32,32,1]')

zipflow.export(ir='compress_i64_b1[(N / 64)] +=! (data[N] & 1) << ((N % 64)*1)', inputs=['data=int64[N]', 'compress_i64_b1=int64[M]'])
zipflow.export(ir='compress_i64_b2[(N / 32)] +=! (data[N] & 3) << ((N % 32)*2)', inputs=['data=int64[N]', 'compress_i64_b2=int64[M]'])
zipflow.export(ir='compress_i64_b4[(N / 16)] +=! (data[N] & 15) << ((N % 16)*4)', inputs=['data=int64[N]', 'compress_i64_b4=int64[M]'])
zipflow.export(ir='compress_i64_b8[(N / 8)] +=! (data[N] & 255) << ((N % 8)*8)', inputs=['data=int64[N]', 'compress_i64_b8=int64[M]'])
zipflow.export(ir='compress_i64_b16[(N / 4)] +=! (data[N] & 65535) << ((N % 4)*16)', inputs=['data=int64[N]', 'compress_i64_b16=int64[M]'])
zipflow.export(ir='compress_i64_b32[(N / 2)] +=! (data[N] & 4294967295) << ((N % 2)*32)', inputs=['data=int64[N]', 'compress_i64_b32=int64[M]'])

def addzero_dict(dictionary):
  x = torch.zeros((DICT_BYTE,DICT_BYTE), device=dictionary.device, dtype = torch.int8)
  dictionary2 = torch.cat((dictionary,x),0)
  return dictionary2


zipflow.export(name='copy_values',ir='final_out[N,K].set(data[indexs[N]+K]) where K in O', 
    inputs=['data=int8[M]', 'indexs=int32[N]' ,'final_out=int8[N,O]'], flags=['type=dump'])

zipflow.export(name='encode_zero',ir='encoded_out[zero_index[M]].set(codes[zero_len[M]-1]).when((zero_len[M]<32) & (zero_len[M]>0))', 
    inputs=['zero_index=int32[M]', 'zero_len=int32[M]','codes=int32[O]' ,'encoded_out=int32[N]'], flags=['type=dump'])

zipflow.export(name='encode_zero32',ir='encoded_out[zero_index[M].set(zero_index[M]+1)-1].set(codes[0]).when(zero_len[M]>=32)', 
    inputs=['zero_index=int32[M]','zero_len=int32[M]', 'codes=int32[O]' ,'encoded_out=int32[N]'], flags=['type=dump'])

zipflow.export(name='get_slice_indexs', ir ='indexs[M].set(M).when((data[M]>122) | (data[M]<65)| (M % xrows[0] == 0))',
              inputs=['data=int8[M]', 'xrows=int32[O]', 'indexs=int32[M]'], flags=['type=dump'])

zipflow.export(name='get_zeros_start', ir='zeros_index[M].set(M).when((encoded[M+1]==0) & (encoded[M]!=0))',
            inputs=['encoded=int32[M]', 'zeros_index=int32[M]'], flags=['type=dump'])


def compress_dict_string_block(tensor):
    row = tensor.shape[1]
    tensor = tensor.view(-1)

    slice_indexs = torch.zeros(tensor.numel(), device = tensor.device, dtype = torch.int32)
    zipflow.ops.get_slice_indexs(tensor,torch.tensor([row] , device=tensor.device, dtype = torch.int32), slice_indexs)
    slice_indexs[0] = 1
    slice_indexs = slice_indexs[slice_indexs != 0]
    slice_indexs[0] = 0

    slice_len = slice_indexs.diff(append=torch.tensor([tensor.numel()], device= tensor.device)).int()

    word_count = 0
    encoded = torch.zeros(slice_indexs.numel(), device = tensor.device, dtype = torch.int32)
    dictionary = torch.zeros((1<<DICT_MAX,DICT_BYTE), device = tensor.device, dtype = torch.int8)

    for i in range(slice_len.max()):
        mask = (slice_len == i+1)
        list_of_words = torch.zeros((mask.sum(), i+1), device = tensor.device, dtype = torch.int8)
        zipflow.ops.copy_values(tensor, slice_indexs[mask], list_of_words)
        partial_dict, outline = list_of_words.unique(dim=0, return_inverse=True)        
        outline = outline+word_count

        encoded[mask] = outline.to(torch.int32)
        dictionary[word_count:word_count+partial_dict.shape[0],:i+1] = partial_dict

        word_count += partial_dict.shape[0]
    
    dictionary = dictionary[:word_count+32]
    dictionary[-31:, -1] = torch.arange(128, 159, dtype=torch.int8, device=dictionary.device)

    zeros = (encoded == 0).to(torch.int8)
    zeros_delta = torch.diff(zeros, prepend=torch.tensor([0], device=tensor.device), append=torch.tensor([0], device=tensor.device)).int()
    zeros_index = torch.nonzero(zeros_delta == 1).to(torch.int32)
    zeros_len = torch.nonzero(zeros_delta == -1).to(torch.int32) - zeros_index

    dict_max = dictionary.shape[0]
    codes = torch.tensor(dict_max-DICT_BYTE, device=tensor.device, dtype = torch.int32).view(1)
    while (zeros_len >= 32).sum() > 0:
      zipflow.ops.encode_zero32(codes, zeros_index, zeros_len, encoded)
      # zeros_index[zeros_len >= 32] += 1
      zeros_len[zeros_len >= 32] -= 32

    codes = torch.arange(dict_max, dict_max-DICT_BYTE, -1, device=tensor.device, dtype = torch.int32) -1
    zipflow.ops.encode_zero(codes, zeros_index, zeros_len, encoded)


    ret_tens = encoded[(encoded != 0)]


    return ret_tens, dictionary
  

def merge_and_remap(index_list, dict_list):

    assert len(dict_list) == len(index_list)

    device = dict_list[0].device
    dict_list  = [d.to(device=device, dtype=torch.int8) for d in dict_list]
    index_list = [i.to(device=device, dtype=torch.int32) for i in index_list]

    sizes = [d.size(0) - 32 for d in dict_list]  # exclude last 32 rows from each dict
    dict_main = [d[:-32] for d in dict_list]     # remove last 32 rows
    concat_dict = torch.cat(dict_main, dim=0)    # shape: (sum(Mi-32), 32), int8
    merged_dict, inverse = torch.unique(concat_dict, dim=0, return_inverse=True)
    # Add 32 empty rows at the end of merged_dict
    merged_size = merged_dict.shape[0]
    empty_rows = torch.zeros((32, merged_dict.shape[1]), dtype=torch.int8, device=merged_dict.device)
    merged_dict = torch.cat([merged_dict, empty_rows], dim=0)

    remapped_indices = []
    start = 0
    for Mi, idx in zip(sizes, index_list):
        local2global = inverse[start:start+Mi]
        offset = merged_size - Mi
        # Add 32 lanes to local2global
        local2global_ext = torch.cat([local2global, torch.arange(merged_size, merged_size + 32, device=device, dtype=local2global.dtype)])
        new_idx = local2global_ext[idx.to(torch.int64)].to(torch.int32)
        remapped_indices.append(new_idx)
        start += Mi

    concatenated_all = torch.cat(remapped_indices, dim=0) if remapped_indices else torch.empty((0,), dtype=torch.int32)

    merged_dict = merged_dict.to(torch.int8)

    return merged_dict, concatenated_all

def bitpack_o_comment(dictionary, outline):
    outline_pack8 = torch.zeros([(outline.numel() + 7) // 8], dtype=torch.int64, device=zipflow.device())

    compressed_ = outline.to(torch.int64)
    outline_pack4 = torch.zeros([(compressed_.numel() + 15) // 16], dtype=torch.int64, device=zipflow.device())
    zipflow.ops.compress_i64_b4(compressed_, outline_pack4)
    # compoutline = (compressed_ - compressed_.min()).to(torch.int64)
    compressed_ = compressed_ >> 4
    zipflow.ops.compress_i64_b8(compressed_, outline_pack8)

    dictionary_pack = torch.zeros([(dictionary.numel() + 7) // 8], dtype=torch.int64, device=zipflow.device())
    zipflow.ops.compress_i64_b8(dictionary.flatten().to(torch.int64), dictionary_pack)

    out_npy = torch.cat([outline_pack8, outline_pack4, dictionary_pack],0)
    meta_values = [compressed_.numel(), dictionary.numel(),  compressed_.min().item()]
    return out_npy, meta_values

def compress_with_string_dictionary(input_data):
    # input_data = input_data.cpu()
    # print(input_data.shape)
    # if (len(input_data.shape) == 1):
    #     input_data = input_data.view(-1,78)
    list_tensor = []
    list_dictionary = []
    dim = input_data.shape[1]
    row = input_data.shape[0]

    ## slice the blocks in size of 2GB
    block_row = COMP_BLOCK//dim
    b = 0
    for i in range(0, row, block_row):
        # print(f"encode block {b}")
        l_idx = i+block_row
        if i+block_row > row:
            l_idx = row
        block = input_data[i:l_idx].to(device)
        ind_ , dict_ = compress_dict_string_block(block)
        list_tensor.append(ind_)
        list_dictionary.append(dict_)
        b = b + 1
        del block

    dictionary, outline = merge_and_remap(list_tensor, list_dictionary)

    for t in list_tensor:
        del t
    for d in list_dictionary:
        del d
    torch.cuda.empty_cache()
    del list_tensor, list_dictionary

    return dictionary, outline, [input_data.shape[0] , input_data.shape[1]]



def string_dict_decomp_tester(dictionary, outline, original, metadata):
    row = metadata[0]
    dim = metadata[1]
    dict_len = get_dict_lengths_zeros(dictionary, torch.int64)

    block = outline.shape[0] // 6
    index = 0
    left_rows = outline.shape[0]
    decomp_pos = 0
    decomp_tensor = torch.empty((row*dim), dtype= torch.int8, device= zipflow.device())

    while left_rows > 0:
        num_values = block if left_rows>block else left_rows
        words_len = torch.empty(num_values , device = zipflow.device(), dtype = torch.int64)
        word_pos = torch.empty(num_values, device = zipflow.device(), dtype = torch.int64)
        zipflow.ops.setsymlen_64b(dict_len, outline[index*block:(index*block) + num_values], words_len)
        torch.cumsum(words_len, dim=0, dtype=torch.int64, out = word_pos)
        zipflow.ops.expend_words_2d_64b(
                                dictionary,
                                dict_len,
                                word_pos,
                                outline[index*block:(index*block) + num_values], 
                                decomp_tensor[decomp_pos:decomp_pos + word_pos[-1]])
        decomp_pos += word_pos[-1]
        left_rows = left_rows - num_values
        index += 1


    decompressed_data = decomp_tensor.view(row,dim)
    del decomp_tensor, dictionary, outline

    print('\n=====================')
    print('[Step-4: Check Matching]')

    is_match = (decompressed_data == original.to(device)).all().item()
    input_size = original.nbytes
    print('  Match with Original:', is_match)
    print('  Original Size:', input_size)


def main():
    device = zipflow.device()
    input_data = torch.from_numpy(numpy.load('/work1/gwangoo/tpch_sf100/O_COMMENT_full.npy')).cpu()

    dictionary, outline, metadata = compress_with_string_dictionary(input_data)
    string_dict_decomp_tester(dictionary, outline, input_data, metadata)

if __name__ == "__main__":
    main()

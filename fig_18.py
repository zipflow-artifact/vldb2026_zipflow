import argparse
import zipflow
import torch
import json
import os

zipflow.export(name='rle_compare_diff_i64',
    ir='mask[N] = (data[N + 1] != data[N]).int8()',flags=['type=dump', 'index_type=int64'],
    inputs=['data=int64[N]'])
def rle_compress(tensor):
  if( tensor.numel() + 1) < (2<<31):
    mask = torch.empty([tensor.numel() + 1], dtype=torch.bool, device=tensor.device)
    mask[0], mask[-1] = True, True
    zipflow.ops.rle_compare_diff_i64(tensor[:-1], out=mask[1:-1])
    ids = torch.nonzero(mask).view(-1).to(torch.int64)
  else:
    ids = torch.zeros([1], dtype=torch.int64, device=tensor.device)
    block = (tensor.numel() + 1) // 10
    start_index = 0
    while start_index != tensor.numel() - 1 :
      end_index = start_index + block
      if end_index > tensor.numel() - 1 :
        end_index = tensor.numel() - 1 
      mask = torch.empty([end_index - start_index], dtype=torch.bool, device=tensor.device)
      zipflow.ops.rle_compare_diff_i64(tensor[start_index:end_index], out=mask)
      temp_ids = torch.nonzero(mask).view(-1).to(torch.int64) + start_index + 1
      ids = torch.cat((ids, temp_ids))
      start_index = end_index
      del temp_ids
    ids = torch.cat((ids, torch.tensor([tensor.numel()], dtype=torch.int64, device=tensor.device)))
  del mask
  return torch.index_select(tensor, 0, ids[:-1]), ids[1:] - ids[:-1]
  
zipflow.export(ir='compress_i64_b32[(N / 2)] +=! (data[N]& 2147483647) << ((N % 2)*32)', inputs=['data=int64[N]', 'compress_i64_b32=int64[M]'])
def compress_l_orderkey(data):
  x = data.to(zipflow.device()).view(-1)
  outline, count = rle_compress(x)

  outline_pack = torch.zeros([(outline.numel() + 1) // 2], dtype=torch.int64, device=zipflow.device())
  zipflow.ops.compress_i64_b32(outline, outline_pack)
  print("code",outline, count, outline_pack)
  out = torch.cat([outline_pack, count],0)
  return out, [data.numel(),outline_pack.numel(), count.numel()]

zipflow.export(name='rle_decode_from_outline_i64_l_orderkey1',
ir='final_out[presum[N] + J].set(outline[N]) where J in (presum[N + 1] - presum[N])',
inputs=['presum=int64[N]', 'outline=int64[N]', 'final_out=int64[L]'], flags=['type=dump'], config='~N~:[256,256,4]') # 256,256,4 # 32, 64, 1

def rle_decompress_l_orderkey1(outline, count, size, count_size):
  presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
  presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
  torch.cumsum(count, 0, dtype=count.dtype, out=presum[1:])
  final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

  zipflow.ops.rle_decode_from_outline_i64_l_orderkey1(outline, presum[:-1], final_out)

  return final_out

zipflow.export(ir='decompress64_b32_o64[N].set((data[N / 2] >> ((N % 2)*32)) & 2147483647)', inputs=['data=int64[M]', 'decompress64_b32_o64=int64[N]'],config='~N~:[32,64,1]')
def decompress_l_orderkey(data, original_size, return_value=False):
  outline_pack = data[:original_size[1]]
  count = data[original_size[1]:]

  outline = torch.empty([original_size[2]], dtype=torch.int64, device=zipflow.device())
  zipflow.ops.decompress64_b32_o64(outline_pack, outline)
  out = rle_decompress_l_orderkey1(outline, count, original_size[0], original_size[2])
  
#   out = rle_decompress_l_orderkey_fuse(outline_pack, count, original_size[0])
  return out

zipflow.export(name='rle_decode_from_outline_i64_l_orderkey_fuse',
  ir='final_out[presum[N] + J].set(((outline[N / 2] >> ((N % 2)*32)) & 2147483647)) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[M]', 'final_out=int64[L]'], flags=['type=dump', 'index_type=int64'], config='~N~:[256,256,4]') # 256,256,4 # 32, 64, 1
def rle_decompress_l_orderkey_fuse(outline, count, size):
  presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
  presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
  torch.cumsum(count, 0, dtype=count.dtype, out=presum[1:])
  final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)
  zipflow.ops.rle_decode_from_outline_i64_l_orderkey_fuse(outline, presum[:-1], final_out)
  return final_out

def decompress_l_orderkey_fused(data, original_size, return_value=False):
  outline_pack = data[:original_size[1]]
  count = data[original_size[1]:]
 
  out = rle_decompress_l_orderkey_fuse(outline_pack, count, original_size[0])
  return out


zipflow.export(ir='compress_i64_b4[(N / 16)] +=! (data[N] & 15) << ((N % 16)*4)', inputs=['data=int64[N]', 'compress_i64_b4=int64[M]'])
zipflow.export(ir='compress_i64_b8_s4[(N / 8)] +=! ((data[N] >> 4) & 255) << ((N % 8)*8)', inputs=['data=int64[N]', 'compress_i64_b8_s4=int64[M]'])
def compress_l_shipdate(data):
  # Using a single int32 to store 32 elements
  x = data.to(zipflow.device())
  dictionary, indices = x.unique(return_inverse=True)

  out8 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int64, device=zipflow.device())
  out4 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int64, device=zipflow.device())
  zipflow.ops.compress_i64_b4(indices, out4)
  zipflow.ops.compress_i64_b8_s4(indices, out8)
  out = torch.cat([out8, out4, dictionary],0)
  return out, data.numel()

zipflow.export(name='index_as_bitpack',ir='final_out[N].set(dictionary[((data8[N / 8]>>((N % 8)*8) & 255) << 4) + ((data4[N / 16] >> ((N % 16)*4)) & 15) ])',inputs=['dictionary=int64[L]','data8=int64[M]', 'data4=int64[O]', 'final_out=int64[N]'])
def decompress_l_shipdate(data, original_size):
  out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
  data8 = data[:((original_size + 7) // 8)]
  data4 = data[((original_size + 7) // 8):((original_size + 7) // 8)+((original_size + 15) // 16)]
  dictionary = data[((original_size + 7) // 8)+((original_size + 15) // 16):]

  zipflow.ops.index_as_bitpack(data4, data8, dictionary, out)
  return out

zipflow.export(name='index_shipdate',ir='final_out[N].set(dictionary[data[N]])',inputs=['dictionary=int64[L]', 'data=int64[N]', 'final_out=int64[N]'])
zipflow.export(name='bitpack_shipdate',ir='final_out[N].set(((data8[N / 8]>>((N % 8)*8) & 255) << 4) + ((data4[N / 16] >> ((N % 16)*4)) & 15))',inputs=['data8=int64[M]', 'data4=int64[O]', 'final_out=int64[N]'])

## ablation
def decompress_l_shipdate_unfused(data, original_size):
  out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
  data8 = data[:((original_size + 7) // 8)]
  data4 = data[((original_size + 7) // 8):((original_size + 7) // 8)+((original_size + 15) // 16)]
  dictionary = data[((original_size + 7) // 8)+((original_size + 15) // 16):]
  out1 = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
  zipflow.ops.bitpack_shipdate(data4, data8, out1)
  zipflow.ops.index_shipdate(out1, dictionary, out)
  return out

zipflow.export(ir='compress64_b8_o32[(N / 4)] +=! (data[N] & 255) << ((N % 4)*8)', inputs=['data=int64[N]', 'compress64_b8_o32=int32[M]'])
zipflow.export(ir='compress64_b16_o32[(N / 2)] +=! (data[N] & 65535) << ((N % 2)*16)', inputs=['data=int64[N]', 'compress64_b16_o32=int32[M]'])

def compress_l_extendedprice(data):
  block_size = 512
  ptr_bitwidth = block_size.bit_length() - 1
  chunk_size = 96
  word_size = 32
  # Using a single int32 to store 32 elements
  x = data
  int_tensor = (x*100).round().to(torch.int64)
  int_tensor16 = int_tensor >> 8
  out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
  out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.compress64_b16_o32(int_tensor16, out16)
  zipflow.ops.compress64_b8_o32(int_tensor, out8)
  # out24 = torch.cat([out16, out8],0)

  ## calculate errors
  original_size = data.numel()
  decomp = torch.zeros([original_size], dtype=torch.float64, device=zipflow.device())
  zipflow.ops.decomp_float2int(int_tensor, decomp)
  errors = x.view(-1) - decomp.view(-1)

  nonzero_errors = torch.nonzero(errors, as_tuple=True)[0]
  exception_index = nonzero_errors.clone().to(torch.int32)
  exception_values = errors[nonzero_errors].clone().to(torch.float64)

  error_offset_dict = torch.zeros((original_size + block_size -1)//block_size, dtype=torch.int32, device=zipflow.device())
  exception_bitmap = torch.zeros((original_size + chunk_size -1)//chunk_size, dtype=torch.int32, device=zipflow.device())

  num_blocks = (original_size + block_size -1)//block_size
  block_indices = (exception_index // block_size)
  exception_counts = torch.bincount(block_indices, minlength=num_blocks)
  error_offsets = torch.cat([torch.tensor([0], dtype=torch.int32, device=zipflow.device()), exception_counts.cumsum(0)[:-1]])
  error_offset_dict[:num_blocks] = error_offsets

  errors_pad = torch.zeros((((errors.numel() -1)//chunk_size) + 1)*chunk_size, dtype=errors.dtype, device=zipflow.device())
  errors_pad[:errors.numel()] = errors
  errors_to_2d = errors_pad.view(-1, chunk_size)
  for j in range(chunk_size // word_size):
    mask = (errors_to_2d[:, j*word_size:(j+1)*word_size] != 0).any(dim=1).to(torch.int32)  # 1 if any nonzero, else 0
    first_nonzero_idx = torch.where(
        mask == 1,
        (errors_to_2d[:, j*word_size:(j+1)*word_size] != 0).float().argmax(dim=1),
        torch.zeros_like(mask)
    ).to(torch.int32)
    first_nonzero_idx += (torch.arange(errors_to_2d.size(0), device=first_nonzero_idx.device) * chunk_size + j * word_size).to(torch.int32)
    first_nonzero_exception_idx = (torch.searchsorted(exception_index, first_nonzero_idx) - error_offset_dict[(torch.arange(errors_to_2d.size(0), device=first_nonzero_idx.device) * chunk_size + j * word_size)//block_size]) * mask

    exception_bitmap |= ((mask << ptr_bitwidth) | (first_nonzero_exception_idx & ((1 << ptr_bitwidth) - 1))) << (j * (ptr_bitwidth + 1))

  exception_values = exception_values.contiguous()
  exc_bytes = exception_values.view(torch.uint8)
  exc_int = exc_bytes.view(torch.int32)
  out = torch.cat([
      exc_int.view(-1),
      out16.view(-1).to(torch.int32),
      out8.view(-1).to(torch.int32),
      error_offset_dict.view(-1).to(torch.int32),
      exception_bitmap.view(-1).to(torch.int32),
      exception_index.view(-1).to(torch.int32)
  ])
  metadata = [
      exc_int.numel(),
      out16.numel(),
      out8.numel(),
      error_offset_dict.numel(),
      exception_bitmap.numel(),
      exception_index.numel(),
      data.numel()
  ]

  return out, metadata


# zipflow.export(ir='decomp_float2int_l_extendedprice[N].set(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0)', inputs=['data16=int32[M]', 'data8=int32[O]', 'decomp_float2int_l_extendedprice=float64[N]'], config='~N~:[32,64,1]')

zipflow.export(ir='decomp_float2int_l_extendedpriceX[N].set( \
  (((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0).when( \
    ((exception_bitmap[N/96]) >> (((N % 96)/32)*10 + 10-1) & 1) == 0, (((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1))]).when( \
      (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1))] == N), (((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 1]).when( \
        (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 1] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 2]).when( \
          (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 2] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 3]).when( \
            (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 3] == N), (((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 4]).when( \
              (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 4] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 5]).when( \
                (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 5] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 6]).when( \
                  (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 6] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 7]).when( \
                    (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) +7] == N), (((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 8]).when( \
                      (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 8] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 9]).when( \
                        (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 9] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 10]).when( \
                          (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 10] == N), (((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 11]).when( \
                            (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 11] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 12]).when( \
                              (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 12] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 13]).when( \
                                (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 13] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 14]).when( \
                                  (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 14] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 15]).when( \
                                    (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 15] == N), (((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 16]).when( \
                                      (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 16] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 17]).when( \
                                        (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 17] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 18]).when( \
                                          (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 18] == N), (((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 19]).when( \
                                            (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 19] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 20]).when( \
                                              (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 20] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 21]).when( \
                                                (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 21] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 22]).when( \
                                                  (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 22] == N), (((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 23]).when( \
                                                    (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 23] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 24]).when( \
                                                      (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 24] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 25]).when( \
                                                        (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 25] == N), (((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 26]).when( \
                                                          (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 26] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 27]).when( \
                                                            (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 27] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 28]).when( \
                                                              (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 28] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 29]).when( \
                                                                (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 29] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 30]).when( \
                                                                  (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 30] == N),(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 31]).when( \
                                                                    (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 31] == N), (((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0)\
                                                                  )\
                                                                )\
                                                              )\
                                                            )\
                                                          )\
                                                        )\
                                                      )\
                                                    )\
                                                  )\
                                                )\
                                              )\
                                            )\
                                          )\
                                        )\
                                      )\
                                    )\
                                  )\
                                )\
                              )\
                            )\
                          )\
                        )\
                      )\
                    )\
                  )\
                )\
              )\
            )\
          )\
        )\
      )\
    )\
  )\
)', inputs=['data16=int32[M]', 'data8=int32[Y]', 'error_offset_dict=int32[X]' ,'exception_bitmap=int32[O]', 'exception_index=int32[K]','exception_values=float64[K]', 'decomp_float2int_l_extendedpriceX=float64[N]'], config='~N~:[8,128,1]')

def decompress_l_extendedprice(data, metadata):
  exc_int_size, out16_size, out8_size, error_offset_dict_size, exception_bitmap_size, exception_index_size, original_size = metadata
  exc_int, out16, out8, error_offset_dict, exception_bitmap, exception_index = torch.split(
      data,
      [exc_int_size, out16_size, out8_size, error_offset_dict_size, exception_bitmap_size, exception_index_size]
  )
  exc_bytes = exc_int.view(torch.uint8)
  exception_values = exc_bytes.view(torch.float64)
  out24 =  torch.empty([original_size], dtype=torch.float64, device=zipflow.device())
  zipflow.ops.decomp_float2int_l_extendedpriceX(out16, out8, error_offset_dict, exception_bitmap,exception_index, exception_values, out24)
  return out24



zipflow.export(ir='decompress_extprice_bit8[N].set((data8[N / 4] >> ((N % 4)*8)) & 255)', inputs=['data8=int32[O]', 'decompress_extprice_bit8=int64[N]'], config='~N~:[32,64,1]')
zipflow.export(ir='decompress_extprice_bit16[N].set(((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8)', inputs=['data16=int32[M]', 'decompress_extprice_bit16=int64[N]'], config='~N~:[32,64,1]')
zipflow.export(ir='decompress_extprice_bit[N].set((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255))', inputs=['data16=int32[M]', 'data8=int32[O]', 'decompress_extprice_bit=int64[N]'], config='~N~:[32,64,1]')
zipflow.export(ir='decompress_extprice_float[N].set( \
  (data[N].cast(`float64`)/ 100.0).when( \
    ((exception_bitmap[N/96]) >> (((N % 96)/32)*10 + 10-1) & 1) == 0, (data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1))]).when( \
      (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1))] == N), (data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 1]).when( \
        (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 1] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 2]).when( \
          (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 2] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 3]).when( \
            (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 3] == N), (data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 4]).when( \
              (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 4] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 5]).when( \
                (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 5] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 6]).when( \
                  (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 6] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 7]).when( \
                    (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) +7] == N), (data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 8]).when( \
                      (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 8] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 9]).when( \
                        (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 9] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 10]).when( \
                          (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 10] == N), (data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 11]).when( \
                            (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 11] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 12]).when( \
                              (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 12] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 13]).when( \
                                (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 13] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 14]).when( \
                                  (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 14] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 15]).when( \
                                    (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 15] == N), (data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 16]).when( \
                                      (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 16] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 17]).when( \
                                        (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 17] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 18]).when( \
                                          (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 18] == N), (data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 19]).when( \
                                            (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 19] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 20]).when( \
                                              (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 20] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 21]).when( \
                                                (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 21] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 22]).when( \
                                                  (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 22] == N), (data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 23]).when( \
                                                    (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 23] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 24]).when( \
                                                      (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 24] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 25]).when( \
                                                        (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 25] == N), (data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 26]).when( \
                                                          (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 26] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 27]).when( \
                                                            (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 27] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 28]).when( \
                                                              (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 28] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 29]).when( \
                                                                (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 29] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 30]).when( \
                                                                  (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 30] == N),(data[N].cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 31]).when( \
                                                                    (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 31] == N), (data[N].cast(`float64`)/ 100.0)\
                                                                  )\
                                                                )\
                                                              )\
                                                            )\
                                                          )\
                                                        )\
                                                      )\
                                                    )\
                                                  )\
                                                )\
                                              )\
                                            )\
                                          )\
                                        )\
                                      )\
                                    )\
                                  )\
                                )\
                              )\
                            )\
                          )\
                        )\
                      )\
                    )\
                  )\
                )\
              )\
            )\
          )\
        )\
      )\
    )\
  )\
)', inputs=['data=int64[M]', 'error_offset_dict=int32[X]' ,'exception_bitmap=int32[O]', 'exception_index=int32[K]','exception_values=float64[K]', 'decompress_extprice_float=float64[N]'], config='~N~:[8,128,1]')



def decompress_l_extendedprice_unfused(data, metadata):
  exc_int_size, out16_size, out8_size, error_offset_dict_size, exception_bitmap_size, exception_index_size, original_size = metadata
  exc_int, out16, out8, error_offset_dict, exception_bitmap, exception_index = torch.split(
      data,
      [exc_int_size, out16_size, out8_size, error_offset_dict_size, exception_bitmap_size, exception_index_size]
  )
  exc_bytes = exc_int.view(torch.uint8)
  exception_values = exc_bytes.view(torch.float64)
  out24 =  torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
  out24float =  torch.empty([original_size], dtype=torch.float64, device=zipflow.device())
  zipflow.ops.decompress_extprice_bit(out16, out8, out24)
  zipflow.ops.decompress_extprice_float(out24, error_offset_dict, exception_bitmap,exception_index, exception_values, out24float)
  return out24float



def main():
    parser = argparse.ArgumentParser(description="Run compression benchmarks.")
    parser.add_argument("-t", "--target_directory", type=str, required=True, help="Directory for input tensors")
    parser.add_argument("-l", "--log_file", type=str, default="./log/fig18.json", help="Path to log file")
    args = parser.parse_args()
    if not args.log_file.endswith('.json'):
        raise ValueError("Log file must have a .json extension.")

    os.makedirs("./log", exist_ok=True)
    tensor_dir = args.target_directory + "/"
    log_file = args.log_file

    l_extendedprice = zipflow.from_npy(tensor_dir + "L_EXTENDEDPRICE.npy",  zipflow.device())
    compressed, original_size = compress_l_extendedprice(l_extendedprice)
    decompressed = decompress_l_extendedprice(compressed, original_size)
    if torch.equal(decompressed.view(-1), l_extendedprice.view(-1)):
        print("L_EXTENDEDPRICE Decompression successful: final_out matches input.")
    else:
        print("L_EXTENDEDPRICE Decompression failed: final_out does not match input.")
        raise ValueError("Decompressed data does not match original input tensor.")
    decompressed_unfused = decompress_l_extendedprice_unfused(compressed, original_size)
    if torch.equal(decompressed_unfused.view(-1), l_extendedprice.view(-1) ):
        print("L_EXTENDEDPRICE unfused Decompression successful: final_out matches input.")
    else:
        print("L_EXTENDEDPRICE unfused Decompression failed: final_out does not match input.")
        raise ValueError("Decompressed data does not match original input tensor.")
    
    l_extendedprice_latency_fused = zipflow.perform(lambda: decompress_l_extendedprice(compressed, original_size), 100)
    l_extendedprice_latency_unfused = zipflow.perform(lambda: decompress_l_extendedprice_unfused(compressed, original_size), 100)
    print(f"L_EXTENDEDPRICE fused latency: {l_extendedprice_latency_fused:.6f} seconds")
    print(f"L_EXTENDEDPRICE unfused latency: {l_extendedprice_latency_unfused:.6f} seconds")

    del l_extendedprice, compressed, decompressed, decompressed_unfused

    l_shipdate = zipflow.from_npy(tensor_dir + "L_SHIPDATE.npy",  zipflow.device())
    compressed, original_size = compress_l_shipdate(l_shipdate)
    decompressed = decompress_l_shipdate(compressed, original_size)
    if torch.equal(decompressed.view(-1), l_shipdate.view(-1)):
        print("L_SHIPDATE Decompression successful: final_out matches input.")
    else:
        print("L_SHIPDATE Decompression failed: final_out does not match input.")
        raise ValueError("Decompressed data does not match original input tensor.")
    decompressed_unfused = decompress_l_shipdate_unfused(compressed, original_size)
    if torch.equal(decompressed_unfused.view(-1), l_shipdate.view(-1)):
        print("L_SHIPDATE unfused Decompression successful: final_out matches input.")
    else:
        print("L_SHIPDATE unfused Decompression failed: final_out does not match input.")
        raise ValueError("Decompressed data does not match original input tensor.")
    l_shipdate_latency_fused = zipflow.perform(lambda: decompress_l_shipdate(compressed, original_size), 100)
    l_shipdate_latency_unfused = zipflow.perform(lambda: decompress_l_shipdate_unfused(compressed, original_size), 100)
    print(f"L_SHIPDATE fused latency: {l_shipdate_latency_fused:.6f} seconds")
    print(f"L_SHIPDATE unfused latency: {l_shipdate_latency_unfused:.6f} seconds")

    del l_shipdate, compressed, decompressed, decompressed_unfused

    l_orderkey = zipflow.from_npy(tensor_dir + "L_ORDERKEY.npy",  zipflow.device())
    compressed, original_size = compress_l_orderkey(l_orderkey)
    decompressed = decompress_l_orderkey(compressed, original_size)
    if torch.equal(decompressed.view(-1), l_orderkey.view(-1)):
        print("L_ORDERKEY Decompression successful: final_out matches input.")
    else:
        print("L_ORDERKEY Decompression failed: final_out does not match input.")
        raise ValueError("Decompressed data does not match original input tensor.")
    l_orderkey_latency = zipflow.perform(lambda: decompress_l_orderkey(compressed, original_size), 100)
    print(f"L_ORDERKEY latency: {l_orderkey_latency:.6f} seconds")
    decompressed_fused = decompress_l_orderkey_fused(compressed, original_size)
    if torch.equal(decompressed_fused.view(-1), l_orderkey.view(-1)):
        print("L_ORDERKEY fused Decompression successful: final_out matches input.")
    else:
        print("L_ORDERKEY fused Decompression failed: final_out does not match input.")
        raise ValueError("Decompressed data does not match original input tensor.")
    l_orderkey_latency_fused = zipflow.perform(lambda: decompress_l_orderkey_fused(compressed, original_size), 100)
    print(f"L_ORDERKEY fused latency: {l_orderkey_latency_fused:.6f} seconds")

    log_data = {
        "float2int_bitpack_fused": l_extendedprice_latency_fused,
        "float2int_bitpack_nonfused": l_extendedprice_latency_unfused,
        "dictionary_bitpack_fused": l_shipdate_latency_fused,
        "dictionary_bitpack_nonfused": l_shipdate_latency_unfused,
        "rle_bitpack_fused": l_orderkey_latency_fused,
        "rle_bitpack_nonfused": l_orderkey_latency
    }

    os.makedirs("./log", exist_ok=True)
    with open(log_file, "w") as f:
        json.dump(log_data, f, indent=2)


if __name__ == "__main__":
  main()

#!/usr/bin/env python3
import os, sys, json
import torch
import gc
import math
import zipflow
import numpy
import compressors.ans_kernels.rans_decomp as rans
import compressors.bitpack_comp as bitpack_float
from compressors.string_dict_compressor import compress_with_string_dictionary, bitpack_o_comment


DEBUG = False
SCALE = "sf100"


if SCALE == "sf10":
  kernel_dir = '/mnt/sql_nfs/gwangooyeo/tensors/sf10/'  # h100``
elif SCALE == "sf100":
  kernel_dir = '/mnt/sql_nfs/gwangooyeo/tensors/sf100/'  # h100
elif SCALE == "sf1000":
  kernel_dir = '/mnt/sql_nfs/gwangooyeo/tensors/sf1000/'  # h100

def memory_stats():
    print(torch.cuda.memory_allocated()/1024**2)
    print(torch.cuda.memory_reserved()/1024**2)

zipflow.export(ir='decomp_float2int[N].set((data[N].cast(`float64`)/ 100.0))', inputs=['data=int64[M]', 'decomp_float2int=float64[N]'])
zipflow.export(ir='compress_f64_to_i4[N / 8] +=! (data[N] * 100 + 1e-6).int32() << ((N % 8) * 4)', inputs=['data=float64[N]', 'compress_f64_to_i4=int32[M]'])
zipflow.export(ir='decomp_float2int_l_discount[N].set((((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0))', inputs=['data=int32[M]', 'decomp_float2int_l_discount=float64[N]'])
zipflow.export(ir='compress_input3_b4[(N / 8)] +=! (data[N] & 15) << ((N % 8)*4)', inputs=['data=int32[N]', 'compress_input3_b4=int32[M]'])
zipflow.export(ir='decompress_input3_b4[N].set((data[N / 8] >> ((N % 8)*4)) & 15)', inputs=['data=int32[M]', 'decompress_input3_b4=int32[N]'], config='~N~:[32,64,1]')
zipflow.export(ir='compress32_b1_o32[(N / 32)] +=! (data[N] & 1) << ((N % 32)*1)', inputs=['data=int32[N]', 'compress32_b1_o32=int32[M]'])
zipflow.export(ir='compress32_b2_o32[(N / 16)] +=! (data[N] & 3) << ((N % 16)*2)', inputs=['data=int32[N]', 'compress32_b2_o32=int32[M]'])
zipflow.export(ir='compress32_b4_o32[(N / 8)] +=! (data[N] & 15) << ((N % 8)*4)', inputs=['data=int32[N]', 'compress32_b4_o32=int32[M]'])
zipflow.export(ir='compress32_b8_o32[(N / 4)] +=! (data[N] & 255) << ((N % 4)*8)', inputs=['data=int32[N]', 'compress32_b8_o32=int32[M]'])
zipflow.export(ir='compress32_b16_o32[(N / 2)] +=! (data[N] & 65535) << ((N % 2)*16)', inputs=['data=int32[N]', 'compress32_b16_o32=int32[M]'])
zipflow.export(ir='decomp_float2int_l_extendedprice[N].set(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255)).cast(`float64`)/ 100.0)', inputs=['data16=int32[M]', 'data8=int32[O]', 'decomp_float2int_l_extendedprice=float64[N]'], config='~N~:[32,64,1]')
zipflow.export(ir='decomp_float2int_ps_supplycost[N].set(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 1) + ((data1[N / 32] >> ((N % 32)*1)) & 1)).cast(`float64`)/ 100.0)', inputs=['data16=int32[M]', 'data1=int32[O]', 'decomp_float2int_ps_supplycost=float64[N]'], config='~N~:[32,64,1]')
zipflow.export(ir='decompress_o_comment_codes[N].set( \
              ((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 12) + \
              (((data8[N / 4] >> ((N % 4)*8)) & 255) << 4) + \
              ((data4[N / 8] >> ((N % 8)*4)) & 15)) \
              )', inputs=['data16=int32[M]', 'data8=int32[K]', 'data4=int32[O]', 'decompress_o_comment_codes=int32[N]'], config='~N~:[16,32,1]')
zipflow.export(ir='decomp_float2int_o_totalprice[N].set(\
              ((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 10) + \
              (((data8[N / 4] >> ((N % 4)*8)) & 255) << 2) +  \
              ((data2[N / 16] >> ((N % 16)*2)) & 3)).cast(`float64`)/ 100.0 \
              )', inputs=['data16=int32[M]', 'data8=int32[M]', 'data2=int32[O]', 'decomp_float2int_o_totalprice=float64[N]'], config='~N~:[32,64,1]')
zipflow.export(ir='decompress_commentlink[N].set(((((data16[N / 2] >> ((N % 2)*16)) & 65535) << 1) + ((data1[N / 32] >> ((N % 32)*1)) & 1)))', inputs=['data16=int32[M]', 'data1=int32[O]', 'decompress_commentlink=int32[N]'], config='~N~:[32,64,1]')
zipflow.export(ir='compress_i8[N / 32] +=! data[N] << (N % 32)', inputs=['data=int8[N]', 'compress_i8=int32[M]'])
zipflow.export(ir='decomp_bitpack_l_linestatus[N].set((data[N / 32] >> (N % 32)) & 1)', inputs=['data=int32[M]', 'decomp_bitpack_l_linestatus=int8[N]'], config='~N~:[16,1024,1]')
zipflow.export(ir='compress_i8_b2[(N / 16)] +=! data[N] << ((N % 16)*2)', inputs=['data=int8[N]', 'compress_i8_b2=int32[M]'])
zipflow.export(ir='decomp_bitpack_l_shipinstruct[N].set((data[N / 16] >> ((N % 16)*2)) & 3)', inputs=['data=int32[M]', 'decomp_bitpack_l_shipinstruct=int8[N]'], config='~N~:[32,64,1]')
zipflow.export(ir='decomp_bitpack_l_shipmode[N].set(((data1[N / 32] >> (N % 32)) & 1) + (((data2[N / 16] >> ((N % 16)*2)) & 3) << 1))', inputs=['data1=int32[M]','data2=int32[M]', 'decomp_bitpack_l_shipmode=int8[N]'], config='~N~:[32,64,1]')
zipflow.export(ir='compress_quant_b2[(N / 16)] +=! (data[N] & 3) << ((N % 16)*2)', flags=['type=dump', 'index_type=int64'], inputs=['data=int64[N]', 'compress_quant_b2=int32[M]'])
zipflow.export(ir='compress_quant_b4[(N / 8)] +=! ((data[N]>>2) & 15) << ((N % 8)*4)',flags=['type=dump', 'index_type=int64'], inputs=['data=int64[N]', 'compress_quant_b4=int32[M]'])
zipflow.export(ir='decompress_quant_b[N].set((((data4[N / 8] >> ((N % 8)*4)) & 15)<<2) + ((data2[N / 16] >> ((N % 16)*2)) & 3))',flags=['type=dump', 'index_type=int64'], inputs=['data4=int32[M]','data2=int32[M]', 'decompress_quant_b=int64[N]'], config='~N~:[32,64,1]')
zipflow.export(ir='compress_i64_b4[(N / 16)] +=! (data[N] & 15) << ((N % 16)*4)', inputs=['data=int64[N]', 'compress_i64_b4=int64[M]'])
zipflow.export(ir='compress_i64_b8_s4[(N / 8)] +=! ((data[N] >> 4) & 255) << ((N % 8)*8)', inputs=['data=int64[N]', 'compress_i64_b8_s4=int64[M]'])
zipflow.export(ir='compress_i64_b8[(N / 8)] +=! (data[N] & 255) << ((N % 8)*8)', inputs=['data=int64[N]', 'compress_i64_b8=int64[M]'])

zipflow.export(name='index_as_bitpack',ir='final_out[N].set(dictionary[((data8[N / 8]>>((N % 8)*8) & 255) << 4) + ((data4[N / 16] >> ((N % 16)*4)) & 15) ])',inputs=['dictionary=int64[L]','data8=int64[M]', 'data4=int64[O]', 'final_out=int64[N]'])
zipflow.export(name='bitpack_dnn',ir='final_out[N].set(((data8[N / 4]>>((N % 4)*8) & 255) << 5) + ((data4[N / 8] >> ((N % 8)* 4) & 15) <<1) + (data1[N / 32] >> (N % 32) & 1))',inputs=['data8=int32[M]', 'data4=int32[O]','data1=int32[K]', 'final_out=int32[N]'])
zipflow.export(name='index_as_bitpack_dnn',ir='final_out[N].set(dictionary[((data8[N / 4]>>((N % 4)*8) & 255) << 5) + ((data4[N / 8] >> ((N % 8)* 4) & 15) <<1) + (data1[N / 32] >> (N % 32) & 1) ])',inputs=['dictionary=float16[L]','data8=int32[M]', 'data4=int32[O]','data1=int32[K]', 'final_out=float16[N]'], config='~N~:[4,128,1]')
zipflow.export(name='index_as_bitpack_l_orderkey',ir='final_out[N].set(dictionary[(out_i[N / 32] >> ((N % 32)*2)) & 3])',inputs=['dictionary=int64[L]','out_i=int64[M]', 'final_out=int64[N]'],  config='~N~:[1,512,1]') #32,64,1

zipflow.export(name='index_as_bitpack_ps_suppkey',ir='final_out[N].set(dictionary[(out_i[N / 4] >> ((N % 4)*8)) & 255])',inputs=['dictionary=int64[L]','out_i=int32[M]', 'final_out=int64[N]'],  config='~N~:[1,1024,2]') #32,64,1
zipflow.export(name='index_as_bitpack_ps_suppkey2',ir='final_out[N].set(dictionary[(out_i[N / 4] >> ((N % 4)*8)) & 255])',inputs=['dictionary=int32[L]','out_i=int32[M]', 'final_out=int32[N]'],  config='~N~:[1,512,1]') #32,64,1  
zipflow.export(ir='decompress_i64_b4[N].set((data[N / 16] >> ((N % 16)*4)) & 15)', inputs=['data=int64[M]', 'decompress_i64_b4=int64[N]'], config='~N~:[32,64,1]')
zipflow.export(ir='decompress_i64_b8[N].set((data[N / 8] >> ((N % 8)*8)) & 255)', inputs=['data=int64[M]', 'decompress_i64_b8=int64[N]'], config='~N~:[32,64,1]')

zipflow.export(ir='compress64_b1_o64[(N / 64)] +=! (data[N] & 1) << ((N % 64)*1)', inputs=['data=int64[N]', 'compress64_b1_o64=int64[M]'])
zipflow.export(ir='compress64_b2_o64[(N / 32)] +=! (data[N] & 3) << ((N % 32)*2)', inputs=['data=int64[N]', 'compress64_b2_o64=int64[M]'])
zipflow.export(ir='compress64_b4_o64[(N / 16)] +=! (data[N] & 15) << ((N % 16)*4)', inputs=['data=int64[N]', 'compress64_b4_o64=int64[M]'])
zipflow.export(ir='compress64_b8_o64[(N / 8)] +=! (data[N] & 255) << ((N % 8)*8)', inputs=['data=int64[N]', 'compress64_b8_o64=int64[M]'])
zipflow.export(ir='decompress64_b2_o64[N].set((data[N / 32] >> ((N % 32)*2)) & 3)', inputs=['data=int64[M]', 'decompress64_b2_o64=int64[N]'], config='~N~:[1,256,1]') # 32,64,1
zipflow.export(ir='decompress64_b8_o64[N].set((data[N / 8] >> ((N % 8)*8)) & 255)', inputs=['data=int64[M]', 'decompress64_b8_o64=int64[N]'])


zipflow.export(ir='compress_c_custkey_b32[(N / 2)] +=! (data[N] & 4294967295) << ((N % 2)*32)', inputs=['data=int64[N]', 'compress_c_custkey_b32=int64[M]'])
zipflow.export(ir='decompress_c_custkey_b32[N].set((data[N / 2] >> ((N % 2)*32)) & 4294967295)', inputs=['data=int64[M]', 'decompress_c_custkey_b32=int64[N]'], config='~N~:[1,256,64]')
zipflow.export(ir='compress64_b1_o32[(N / 32)] +=! (data[N] & 1) << (N % 32)', inputs=['data=int64[N]', 'compress64_b1_o32=int32[M]'])
zipflow.export(ir='compress64_b2_o32[(N / 16)] +=! (data[N] & 3) << ((N % 16)*2)', inputs=['data=int64[N]', 'compress64_b2_o32=int32[M]'])
zipflow.export(ir='compress64_b4_o32[(N / 8)] +=! (data[N] & 15) << ((N % 8)*4)', inputs=['data=int64[N]', 'compress64_b4_o32=int32[M]'])
zipflow.export(ir='compress64_b8_o32[(N / 4)] +=! (data[N] & 255) << ((N % 4)*8)', inputs=['data=int64[N]', 'compress64_b8_o32=int32[M]'])
zipflow.export(ir='compress64_b16_o32[(N / 2)] +=! (data[N] & 65535) << ((N % 2)*16)', inputs=['data=int64[N]', 'compress64_b16_o32=int32[M]'])
zipflow.export(ir='decomp_bitpack_o_custkey[N].set( \
    ( (((data16[N / 2] >> ((N % 2)*16)) & 65535) << 8) + ((data8[N / 4] >> ((N % 4)*8)) & 255 ) )  \
    ) \
    ', inputs=['data16=int32[M]', 'data8=int32[O]', 'decomp_bitpack_o_custkey=int64[N]'], config='~N~:[32,64,1]')
zipflow.export(ir='decomp_bitpack_l_partkey[N].set( \
    ( (((data16[N / 2] >> ((N % 2)*16)) & 65535) << 9) + (((data8[N / 4] >> ((N % 4)*8)) & 255 ) << 1) + ((data1[N / 32] >> ((N % 32)*1)) & 1) ) \
    ) \
    ', inputs=['data16=int32[M]', 'data8=int32[O]',  'data1=int32[Q]', 'decomp_bitpack_l_partkey=int64[N]'], config='~N~:[32,64,1]')


zipflow.export(ir='decomp_bitpack_l_suppkey[N].set( \
    ( (((data16[N / 2] >> ((N % 2)*16)) & 65535) << 4) + ((data4[N / 8] >> ((N % 8)*4)) & 15) ) \
    ) \
    ', inputs=['data16=int32[M]',  'data4=int32[Q]', 'decomp_bitpack_l_suppkey=int64[N]'], config='~N~:[32,64,1]')
zipflow.export(ir='decomp_bitpack_ps_availqty[N].set( \
    ( (((data8[N / 4] >> ((N % 4)*8)) & 255) << 6) + (((data4[N / 8] >> ((N % 8)*4)) & 15 ) << 2) + ((data2[N / 16] >> ((N % 16)*2)) & 3) ) \
    ) \
    ', inputs=['data8=int32[M]', 'data4=int32[O]',  'data2=int32[Q]', 'decomp_bitpack_ps_availqty=int64[N]'], config='~N~:[32,64,1]')


zipflow.export(ir='decompress_i32_b84[N].set(((data8[N / 8]>>((N % 8)*8) & 255) << 4) + ((data4[N / 16] >> ((N % 16)*4)) & 15))',inputs=['data8=int64[M]', 'data4=int64[O]', 'decompress_i32_b84=int32[N]'])
zipflow.export(ir='decompress_i8_b8[N].set((data[N / 8] >> ((N % 8)*8)) & 255)', inputs=['data=int64[M]', 'decompress_i8_b8=int8[N]'], config='~N~:[32,64,1]')
zipflow.export(ir='setzerolen[zeros[N]].set(count[N])', inputs=['count=int32[N]','zeros=int64[N]', 'setzerolen=int32[M]'], config='~N~:[32,32,1]')
zipflow.export(ir='setsymlen_32b[N].set(dictlen[outline[N]])', inputs=['dictlen=int32[K]','outline=int32[N]', 'setsymlen_32b=int32[N]'], config='~N~:[32,32,1]')
zipflow.export(ir='setsymlen_64b[N].set(dictlen[outline[N]])', inputs=['dictlen=int64[K]','outline=int32[N]', 'setsymlen_64b=int64[N]'], config='~N~:[32,32,1]')



zipflow.export(name='expend_words_2d_64b', 
    ir='final_out[pos[N] - dictlen[words[N]]+ M].set(dictionary[words[N],M]) where M in (dictlen[words[N]]) ',
    inputs=['dictionary=int8[K,O]', 'pos=int64[N]', 'dictlen=int64[K]', 'words=int32[N]',  'final_out=int8[L]'], flags=['type=dump', 'index_type=int64'], config='~N~:[1024,128,4]') # 1024,128,4 /2048,128,4 # fine tuned from 2048, 64, 2


zipflow.export(name='expend_words_2d_32b', 
    ir='final_out[pos[N] - dictlen[words[N]]+ M].set(dictionary[words[N],M]) where M in (dictlen[words[N]]) ',
    inputs=['dictionary=int8[K,O]', 'pos=int32[N]', 'dictlen=int32[K]', 'words=int32[N]',  'final_out=int8[L]'], flags=['type=dump'], config='~N~:[2048,128,4]') # 2048,128,4 # fine tuned from 2048, 64, 2
zipflow.export(name='delta_decode_from_outline_i64_o_orderkey',
  ir='final_out[presum[N] + J].set(outline[N] + J) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[N]', 'final_out=int64[L]'], flags=['type=dump'] , config='~N~:[512,256,4]') # 32,64,2
zipflow.export(name='delta_decode_from_outline_i64_l_orderkey',
  ir='final_out[presum[N] + J].set(outline[N] + J) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[N]', 'final_out=int64[L]'], flags=['type=dump'] , config='~N~:[512,256,4]') # 32,64,2

zipflow.export(name='delta_compare_increase_i64',
  ir='mask[N] = (data[N + 1] - data[N] != data[N].like(1)).int8()',
  inputs=['data=int64[N]'])
zipflow.export(name='rle_compare_diff_i64',
  ir='mask[N] = (data[N + 1] != data[N]).int8()',flags=['type=dump', 'index_type=int64'],
  inputs=['data=int64[N]'])
zipflow.export(name='rle_decode_from_outline_i64_ps_partkey2',
  ir='final_out[presum[N] + J].set(outline[N]) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[N]', 'final_out=int64[L]'], flags=['type=dump'], config='~N~:[1,512,2048]') #1,1024,256 
zipflow.export(name='delta_decode_from_outline_i64_ps_partkey',
  ir='final_out[presum[N] + J].set(outline[N] + J) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[N]', 'final_out=int64[L]'], flags=['type=dump'] , config='~N~:[1,1024,2048]') # 1,1024,256
zipflow.export(name='rle_decode_from_outline_i64_ps_suppkey',
  ir='final_out[presum[N] + J].set(outline[N]) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[N]', 'final_out=int64[L]'], flags=['type=dump'], config='~N~:[256,256,2]') #32,32,2
zipflow.export(name='rle_decode_from_outline_i64_o_shippriority',
  ir='final_out[presum[N] + J].set(outline[N]) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[N]', 'final_out=int64[L]'], flags=['type=dump'], config='~N~:[1,1024,256]')

zipflow.export(name='rle_decode_from_outline_i64_ps_partkey1',
  ir='final_out[presum[N] + J].set(outline[N]) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[N]', 'final_out=int64[L]'], flags=['type=dump'], config='~N~:[256,256,2]') # 32,64,2
zipflow.export(name='rle_decode_from_outline_i64_ps_partkey3',
  ir='final_out[presum[N] + J].set(outline[N]) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[N]', 'final_out=int64[L]'], flags=['type=dump'], config='~N~:[1,1024,4]')  #1,1024,256
zipflow.export(name='rle_decode_from_outline_i64_o_orderkey1',
  ir='final_out[presum[N] + J].set(outline[N]) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[N]', 'final_out=int64[L]'], flags=['type=dump'], config='~N~:[1,512,2048]') #1,1024,256
zipflow.export(name='rle_decode_from_outline_i64_o_orderkey0',
  ir='final_out[presum[N] + J].set(outline[N]) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[N]', 'final_out=int64[L]'], flags=['type=dump'], config='~N~:[1,512,2048]') #1,1024,256
zipflow.export(name='rle_decode_from_outline_i64_l_orderkey0',
  ir='final_out[presum[N] + J].set(outline[N]) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[N]', 'final_out=int64[L]'], flags=['type=dump'], config='~N~:[1,1024,512]') # 1,1024,256
zipflow.export(name='rle_decode_from_outline_i64_l_orderkey1',
  ir='final_out[presum[N] + J].set(outline[N]) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[N]', 'final_out=int64[L]'], flags=['type=dump'], config='~N~:[256,256,4]') # 256,256,4 # 32, 64, 1
zipflow.export(name= 'decode_fn_parallel_o_comment_sf100', source=r'''
        @DEF_FUNC: alphabet:int8[N], bitarray:int16[B], cum_freq:int32[N], cum_freq_table:int8[M], freq:int32[N], offset:int32[WN], state:int32[PN] -> symbols:int8[PS, PN]
        @DEF_BIND: ~PN~:''' + '256' + r''', ~%~:''' + '256' + r'''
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
zipflow.export(name= 'decode_fn_parallel_l_returnflag', source=r'''
        @DEF_FUNC: alphabet:int8[N], bitarray:int16[B], cum_freq:int32[N], cum_freq_table:int8[M], freq:int32[N], offset:int32[WN], state:int32[PN] -> symbols:int8[PS, PN]
        @DEF_BIND: ~PN~:''' + '128' + r''', ~%~:''' + '128' + r'''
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
zipflow.export(name= 'decode_fn_parallel_o_orderpriority', source=r'''
        @DEF_FUNC: alphabet:int8[N], bitarray:int16[B], cum_freq:int32[N], cum_freq_table:int8[M], freq:int32[N], offset:int32[WN], state:int32[PN] -> symbols:int8[PS, PN]
        @DEF_BIND: ~PN~:''' + '32' + r''', ~%~:''' + '32' + r'''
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
zipflow.export(name= 'decode_fn_parallel_l_shipmode', source=r'''
        @DEF_FUNC: alphabet:int8[N], bitarray:int16[B], cum_freq:int32[N], cum_freq_table:int8[M], freq:int32[N], offset:int32[WN], state:int32[PN] -> symbols:int8[PS, PN]
        @DEF_BIND: ~PN~:''' + '128' + r''', ~%~:''' + '128' + r'''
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

zipflow.export(ir='decomp_float2int_l_discountX[N].set( \
    (((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0).when( \
      ((exception_bitmap[N/96]) >> (((N % 96)/32)*10 + 10-1) & 1) == 0, (((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1))]).when( \
        (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1))] == N), (((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 1]).when( \
          (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 1] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 2]).when( \
            (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 2] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 3]).when( \
              (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 3] == N), (((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 4]).when( \
                (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 4] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 5]).when( \
                  (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 5] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 6]).when( \
                    (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 6] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 7]).when( \
                      (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) +7] == N), (((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 8]).when( \
                        (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 8] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 9]).when( \
                          (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 9] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 10]).when( \
                            (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 10] == N), (((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 11]).when( \
                              (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 11] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 12]).when( \
                                (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 12] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 13]).when( \
                                  (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 13] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 14]).when( \
                                    (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 14] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 15]).when( \
                                      (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 15] == N), (((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 16]).when( \
                                        (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 16] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 17]).when( \
                                          (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 17] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 18]).when( \
                                            (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 18] == N), (((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 19]).when( \
                                              (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 19] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 20]).when( \
                                                (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 20] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 21]).when( \
                                                  (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 21] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 22]).when( \
                                                    (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 22] == N), (((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 23]).when( \
                                                      (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 23] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 24]).when( \
                                                        (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 24] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 25]).when( \
                                                          (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 25] == N), (((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 26]).when( \
                                                            (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 26] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 27]).when( \
                                                              (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 27] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 28]).when( \
                                                                (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 28] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 29]).when( \
                                                                  (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 29] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 30]).when( \
                                                                    (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 30] == N),(((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0 + exception_values[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 31]).when( \
                                                                      (exception_index[error_offset_dict[N/512] +(((exception_bitmap[N/96])>>(((N % 96)/32)*10))&(512-1)) + 31] == N), (((data[N / 8] >> ((N % 8) * 4)) & 15).cast(`float64`)/ 100.0)\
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
  )', inputs=['data=int32[M]', 'error_offset_dict=int32[X]' ,'exception_bitmap=int32[O]', 'exception_index=int32[K]','exception_values=float64[K]', 'decomp_float2int_l_discountX=float64[N]'], config='~N~:[4,128,1]')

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



def delta_compress(tensor):
  mask = torch.empty([tensor.numel() + 1], dtype=torch.bool, device=tensor.device)
  mask[0], mask[-1] = True, True
  zipflow.ops.delta_compare_increase_i64(tensor[:-1], out=mask[1:-1])
  ids = torch.nonzero(mask).view(-1).to(torch.int64)
  return torch.index_select(tensor, 0, ids[:-1]), ids[1:] - ids[:-1]

def delta_tensor_compress(tensor):
  delta_V =tensor.diff( prepend=torch.tensor([int(0)] , device= tensor.device))
  return delta_V

def delta_tensor_decompress(tensor):
  return torch.cumsum(tensor, dim=0)

def delta_decompress_l_orderkey(outline, count, size, count_size):
  presum = torch.empty([count_size+1], dtype=count.dtype, device=count.device)
  torch.zeros(1,  dtype=count.dtype, device=zipflow.device(), out = presum[0])
  torch.cumsum(count, 0, dtype=count.dtype, out=presum[1:])
  final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

  if DEBUG:
    torch.save(outline, kernel_dir + 'delta_decode_from_outline_i64_l_orderkey_outline.pt')
    torch.save(presum[:-1], kernel_dir + 'delta_decode_from_outline_i64_l_orderkey_presum.pt')
    torch.save(final_out, kernel_dir + 'delta_decode_from_outline_i64_l_orderkey_out.pt')

  zipflow.ops.delta_decode_from_outline_i64_l_orderkey(outline, presum[:-1], final_out)
  return final_out


def delta_decompress_o_orderkey(outline, count, size):
  presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
  presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
  torch.cumsum(count, 0, dtype=count.dtype, out=presum[1:])
  final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

  if DEBUG:
    torch.save(outline, kernel_dir + 'delta_decode_from_outline_i64_o_orderkey_outline.pt')
    torch.save(presum[:-1], kernel_dir + 'delta_decode_from_outline_i64_o_orderkey_presum.pt')
    torch.save(final_out, kernel_dir + 'delta_decode_from_outline_i64_o_orderkey_out.pt')
  
  zipflow.ops.delta_decode_from_outline_i64_o_orderkey(outline, presum[:-1], final_out)
  return final_out

def delta_decompress_ps_partkey(outline, count, size):
  presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
  presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
  torch.cumsum(count, 0, dtype=count.dtype, out=presum[1:])
  final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)
  
  if DEBUG:
    torch.save(outline, kernel_dir + 'delta_decode_from_outline_i64_ps_partkey_outline.pt')
    torch.save(presum[:-1], kernel_dir + 'delta_decode_from_outline_i64_ps_partkey_presum.pt')
    torch.save(final_out, kernel_dir + 'delta_decode_from_outline_i64_ps_partkey_out.pt')

  zipflow.ops.delta_decode_from_outline_i64_ps_partkey(outline, presum[:-1], final_out)

  return final_out

def rle_decompress_ps_suppkey(outline, count, size):
  presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
  presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device()) 
  torch.cumsum(count, 0, dtype=count.dtype, out=presum[1:])
  final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)
  
  if DEBUG:
    torch.save(outline, kernel_dir + 'rle_decode_from_outline_i64_ps_suppkey_outline.pt')
    torch.save(presum[:-1], kernel_dir + 'rle_decode_from_outline_i64_ps_suppkey_presum.pt')
    torch.save(final_out, kernel_dir + 'rle_decode_from_outline_i64_ps_suppkey_out.pt')

  zipflow.ops.rle_decode_from_outline_i64_ps_suppkey(outline, presum[:-1], final_out)
  return final_out


def rle_decompress_o_shippriority(outline, count, size):
  presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
  presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device()) 
  torch.cumsum(count, 0, dtype=count.dtype, out=presum[1:])
  final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

  if DEBUG:
      torch.save(outline, kernel_dir + 'rle_decode_from_outline_i64_o_shippriority_outline.pt')
      torch.save(presum[:-1], kernel_dir + 'rle_decode_from_outline_i64_o_shippriority_presum.pt')
      torch.save(final_out, kernel_dir + 'rle_decode_from_outline_i64_o_shippriority_out.pt')

  zipflow.ops.rle_decode_from_outline_i64_o_shippriority(outline, presum[:-1], final_out)
  return final_out


def rle_decompress_ps_partkey1(outline, count, size):
  presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
  presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device()) 
  torch.cumsum(count, 0, dtype=count.dtype, out=presum[1:])
  final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

  if DEBUG:
    torch.save(outline, kernel_dir + 'rle_decode_from_outline_i64_ps_partkey1_outline.pt')
    torch.save(presum[:-1], kernel_dir + 'rle_decode_from_outline_i64_ps_partkey1_presum.pt')
    torch.save(final_out, kernel_dir + 'rle_decode_from_outline_i64_ps_partkey1_out.pt')
  zipflow.ops.rle_decode_from_outline_i64_ps_partkey1(outline, presum[:-1], final_out)
  return final_out


def rle_decompress_ps_partkey2(outline, count, size):
  presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
  presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device()) 
  torch.cumsum(count, 0, dtype=count.dtype, out=presum[1:])
  final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

  if DEBUG:
    torch.save(outline, kernel_dir + 'rle_decode_from_outline_i64_ps_partkey2_outline.pt')
    torch.save(presum[:-1], kernel_dir + 'rle_decode_from_outline_i64_ps_partkey2_presum.pt')
    torch.save(final_out, kernel_dir + 'rle_decode_from_outline_i64_ps_partkey2_out.pt')

  zipflow.ops.rle_decode_from_outline_i64_ps_partkey2(outline, presum[:-1], final_out)
  return final_out


def rle_decompress_ps_partkey3(outline, count, size):
  presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
  presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device()) 
  torch.cumsum(count, 0, dtype=count.dtype, out=presum[1:])
  final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

  if DEBUG:
    torch.save(outline, kernel_dir + 'rle_decode_from_outline_i64_ps_partkey3_outline.pt')
    torch.save(presum[:-1], kernel_dir + 'rle_decode_from_outline_i64_ps_partkey3_presum.pt')
    torch.save(final_out, kernel_dir + 'rle_decode_from_outline_i64_ps_partkey3_out.pt')

  zipflow.ops.rle_decode_from_outline_i64_ps_partkey3(outline, presum[:-1], final_out)
  return final_out

def rle_decompress_o_orderkey1(outline, count, size):
  presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
  presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
  torch.cumsum(count, 0, dtype=count.dtype, out=presum[1:])
  final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)
  if DEBUG:
    torch.save(outline, kernel_dir + 'rle_decode_from_outline_i64_o_orderkey1_outline.pt')
    torch.save(presum[:-1], kernel_dir + 'rle_decode_from_outline_i64_o_orderkey1_presum.pt')
    torch.save(final_out, kernel_dir + 'rle_decode_from_outline_i64_o_orderkey1_out.pt')

  zipflow.ops.rle_decode_from_outline_i64_o_orderkey1(outline, presum[:-1], final_out)
  return final_out

zipflow.export(name='rle_decode_from_outline_i64_o_orderkey0_fuse',
    ir='final_out[presum[N] + J].set(((outline[N / 8] >> ((N % 8)*8)) & 255)) where J in (presum[N + 1] - presum[N])',
    inputs=['presum=int64[N]', 'outline=int64[M]', 'final_out=int64[L]'], flags=['type=dump'], config='~N~:[1,512,64]') #1,1024,256
def rle_decompress_o_orderkey0(outline, count, size):
  presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
  presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
  torch.cumsum(count, 0, dtype=count.dtype, out=presum[1:])
  final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

  if DEBUG:
    torch.save(outline, kernel_dir + 'rle_decode_from_outline_i64_o_orderkey0_outline.pt')
    torch.save(presum[:-1], kernel_dir + 'rle_decode_from_outline_i64_o_orderkey0_presum.pt')
    torch.save(final_out, kernel_dir + 'rle_decode_from_outline_i64_o_orderkey0_out.pt')

  zipflow.ops.rle_decode_from_outline_i64_o_orderkey0_fuse(outline, presum[:-1], final_out)
  return final_out

zipflow.export(name='rle_decode_from_outline_i64_l_orderkey0',
  ir='final_out[presum[N] + J].set(((outline[N / 8] >> ((N % 8)*8)) & 255)) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[M]', 'final_out=int64[L]'], flags=['type=dump'], config='~N~:[1,512,64]') # 1,1024,256
def rle_decompress_l_orderkey0(outline, count, size, count_size):
  presum = torch.empty([count_size+1], dtype=count.dtype, device=count.device)
  torch.zeros(1,  dtype=count.dtype, device=zipflow.device(), out = presum[0])
  torch.cumsum(count, 0, dtype=count.dtype, out=presum[1:])
  final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

  if DEBUG:
    torch.save(outline, kernel_dir + 'rle_decode_from_outline_i64_l_orderkey0_outline.pt')
    torch.save(presum[:-1], kernel_dir + 'rle_decode_from_outline_i64_l_orderkey0_presum.pt')
    torch.save(final_out, kernel_dir + 'rle_decode_from_outline_i64_l_orderkey0_out.pt')
  zipflow.ops.rle_decode_from_outline_i64_l_orderkey0(outline, presum[:-1], final_out)
  return final_out



def rle_decompress_l_orderkey1(outline, count, size, count_size):
  presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
  presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
  torch.cumsum(count, 0, dtype=count.dtype, out=presum[1:])
  final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

  if DEBUG:
    torch.save(outline, kernel_dir + 'rle_decode_from_outline_i64_l_orderkey1_outline.pt')
    torch.save(presum[:-1], kernel_dir + 'rle_decode_from_outline_i64_l_orderkey1_presum.pt')
    torch.save(final_out, kernel_dir + 'rle_decode_from_outline_i64_l_orderkey1_out.pt')

  zipflow.ops.rle_decode_from_outline_i64_l_orderkey1(outline, presum[:-1], final_out)

  return final_out


def get_dict_lengths_zeros(dictionary, dicttype):
  zero_mask = (dictionary == 0).to(dicttype)
  first_zero = torch.argmax(zero_mask, dim = 1).to(dicttype)
  for i in range(32):
    first_zero[-(i+1)] = i+1

  return first_zero


def compress_l_discount(data):
  block_size = 512
  ptr_bitwidth = block_size.bit_length() - 1
  chunk_size = 96
  word_size = 32
  # Using a single int32 to store 32 elements
  x = data
  int_tensor = (x*100).round().to(torch.int64)
  
  out8 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.compress64_b4_o32(int_tensor, out8)

  ## calculate errors
  original_size = data.numel()
  out = torch.zeros([original_size], dtype=torch.float64, device=zipflow.device())
  zipflow.ops.decomp_float2int(int_tensor, out)
  # out = torch.empty([original_size], dtype=torch.float64, device=zipflow.device())
  # zipflow.ops.decomp_float2int_l_discount(out8, out)
  errors = x.view(-1) - out.view(-1)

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
      out8.view(-1).to(torch.int32),
      error_offset_dict.view(-1).to(torch.int32),
      exception_bitmap.view(-1).to(torch.int32),
      exception_index.view(-1).to(torch.int32)
  ])
  metadata = [
      exc_int.numel(),
      out8.numel(),
      error_offset_dict.numel(),
      exception_bitmap.numel(),
      exception_index.numel(),
      data.numel()
  ]

  return out, metadata


def decompress_l_discount(data, metadata):
  exc_int_size, out8_size, error_offset_dict_size, exception_bitmap_size, exception_index_size, original_size = metadata
  exc_int, out8, error_offset_dict, exception_bitmap, exception_index = torch.split(
      data,
      [exc_int_size, out8_size, error_offset_dict_size, exception_bitmap_size, exception_index_size]
  )
  exc_bytes = exc_int.view(torch.uint8)
  exception_values = exc_bytes.view(torch.float64)
  out = torch.empty([original_size], dtype=torch.float64, device=zipflow.device())
  # zipflow.ops.decomp_float2int(data, out)
  zipflow.ops.decomp_float2int_l_discountX(out8, error_offset_dict, exception_bitmap,exception_index, exception_values, out)
  return out

# def compress_l_discount(data):
#   x = data
#   int_tensor = (x*100).round().to(torch.int64)
#   out8 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
#   zipflow.ops.compress64_b4_o32(int_tensor, out8)
#   return out8, data.numel()

# def decompress_l_discount(data, original_size):
#   out = torch.empty([original_size], dtype=torch.float64, device=zipflow.device())
#   if DEBUG:
#     torch.save(data, kernel_dir + 'decomp_float2int_l_discount_data.pt')
#     torch.save(out, kernel_dir + 'decomp_float2int_l_discount_out.pt')
#   zipflow.ops.decomp_float2int_l_discount(data, out)
#   return out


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

# def compress_l_extendedprice(data):
#   # Using a single int32 to store 32 elements
#   x = data
#   int_tensor = (x*100).round().to(torch.int64)
#   int_tensor16 = int_tensor >> 8
#   out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
#   out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
#   zipflow.ops.compress64_b16_o32(int_tensor16, out16)
#   zipflow.ops.compress64_b8_o32(int_tensor, out8)
#   out = torch.cat([out16, out8],0)
#   return out, data.numel()

# def decompress_l_extendedprice(data, original_size):
#   out24 =  torch.empty([original_size], dtype=torch.float64, device=zipflow.device())

#   if DEBUG:
#     torch.save(data[:((original_size + 1) // 2)], kernel_dir + 'decomp_float2int_l_extendedprice_data1.pt')
#     torch.save(data[((original_size + 1) // 2):], kernel_dir + 'decomp_float2int_l_extendedprice_data2.pt')
#     torch.save(out24, kernel_dir + 'decomp_float2int_l_extendedprice_out.pt')
#   zipflow.ops.decomp_float2int_l_extendedprice(data[:((original_size + 1) // 2)], data[((original_size + 1) // 2):], out24)

#   return out24


def compress_l_linestatus(data):
	x = data.to(zipflow.device())
	out = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_i8(x, out)
	return out, data.numel()

def decompress_l_linestatus(data, original_size):
  out = torch.empty([original_size], dtype=torch.int8, device=zipflow.device())

  if DEBUG:
    torch.save(data, kernel_dir + 'decomp_bitpack_l_linestatus_data.pt')
    torch.save(out, kernel_dir + 'decomp_bitpack_l_linestatus_out.pt')

  zipflow.ops.decomp_bitpack_l_linestatus(data, out)
  return out

def compress_l_quantity(data):
  x = data.to(zipflow.device())
  out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.compress_quant_b2(x, out2)
  out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.compress_quant_b4(x, out4)
  out = torch.cat([out4, out2],0)
  return out, data.numel()

def decompress_l_quantity(data, original_size, return_value=True):

  out6 = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
  data4 = data[:((original_size + 7) // 8)]
  data2 = data[((original_size + 7) // 8):]
  if DEBUG:
    torch.save(data2, kernel_dir + 'decompress_quant_b_data4.pt')
    torch.save(data4,  kernel_dir + 'decompress_quant_b_data2.pt')
    torch.save(out6, kernel_dir + 'decompress_quant_b_out.pt')

  zipflow.ops.decompress_quant_b(data2, data4, out6)
  
  if return_value:
    return out6
  
  return torch.zeros([1], dtype=torch.int64, device=zipflow.device())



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

def decompress_l_shipdate(data, original_size):
  out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
  data8 = data[:((original_size + 7) // 8)]
  data4 = data[((original_size + 7) // 8):((original_size + 7) // 8)+((original_size + 15) // 16)]
  dictionary = data[((original_size + 7) // 8)+((original_size + 15) // 16):]

  if DEBUG:
    torch.save(data8, kernel_dir + 'index_as_bitpack_l_shipdate_data8.pt')
    torch.save(data4, kernel_dir + 'index_as_bitpack_l_shipdate_data4.pt')
    torch.save(dictionary, kernel_dir + 'index_as_bitpack_l_shipdate_dictionary.pt')
    torch.save(out, kernel_dir + 'index_as_bitpack_l_shipdate_out.pt')
    
  zipflow.ops.index_as_bitpack(  data4, data8, dictionary ,out)
  return out


def compress_o_orderkey(data):
  x = data.to(zipflow.device()).view(-1)
  outline, count = rle_compress(x)
  outline2, count2 = delta_compress(outline)
  delta1 = delta_tensor_compress(outline2)
  outline3, count3 = rle_compress(delta1)

  count_pack = count[0:1]
  out_r3, count_r3 = rle_compress(count2)


  outline3_pack = torch.zeros([(outline3.numel() + 7) // 8], dtype=torch.int64, device=zipflow.device())
  zipflow.ops.compress_i64_b8(outline3, outline3_pack)
  count3_pack = count3

  out = torch.cat([out_r3, count_r3, outline3_pack, count3_pack],0)
  return out, [data.numel(), out_r3.numel(), count_r3.numel(), outline3_pack.numel(), count3_pack.numel(), count.numel(), count2.numel(), outline3.numel(), count3.numel()]

def decompress_o_orderkey(data, original_size):
  out_r3 = data[:original_size[1]]
  count_r3 = data[original_size[1]: original_size[1] + original_size[2]]
  outline3_pack = data[original_size[1] + original_size[2]:original_size[1] + original_size[2]+original_size[3]]
  count3_pack = data[original_size[1] + original_size[2] + original_size[3]:]

  count2 = rle_decompress_o_orderkey1(out_r3, count_r3, original_size[6])

  count3 = count3_pack
  outline2 = delta_tensor_decompress(rle_decompress_o_orderkey0(outline3_pack, count3, original_size[6]))
  outline = delta_decompress_o_orderkey(outline2, count2, original_size[5])
  return outline


def compress_l_orderkey(data):
  x = data.to(zipflow.device()).view(-1)
  outline, count = rle_compress(x)
  outline2, count2 = delta_compress(outline)
  delta1 = delta_tensor_compress(outline2)
  outline3, count3 = rle_compress(delta1)  

  count_pack = torch.zeros([(count.numel() + 15) // 16], dtype=torch.int64, device=zipflow.device())
  zipflow.ops.compress_i64_b4(count, count_pack)

  count2_pack = torch.zeros([(count2.numel() + 15) // 16], dtype=torch.int64, device=zipflow.device())
  zipflow.ops.compress_i64_b4(count2, count2_pack)

  outline3_pack = torch.zeros([(outline3.numel() + 7) // 8], dtype=torch.int64, device=zipflow.device())
  zipflow.ops.compress_i64_b8(outline3, outline3_pack)

  count3_pack = count3

  out = torch.cat([count_pack, count2_pack, outline3_pack, count3_pack],0)
  return out, [data.numel(), count_pack.numel(), count2_pack.numel(), outline3_pack.numel(), count3_pack.numel(), count.numel(), count2.numel(), outline3.numel(), count3.numel()]


def decompress_l_orderkey(data, original_size, return_value=True):

  count_pack = data[:original_size[1]]
  count2_pack = data[original_size[1]: original_size[1] + original_size[2]]
  outline3_pack = data[original_size[1] + original_size[2]:original_size[1] + original_size[2]+original_size[3]]
  count3_pack = data[original_size[1] + original_size[2] + original_size[3]:]

  count = torch.empty([original_size[5]], dtype=torch.int64, device=zipflow.device())
  zipflow.ops.decompress_i64_b4(count_pack, count)
  count2 = torch.empty([original_size[6]], dtype=torch.int64, device=zipflow.device())
  zipflow.ops.decompress_i64_b4(count2_pack, count2)
  count3 = count3_pack

  outline2 = delta_tensor_decompress(rle_decompress_l_orderkey0(outline3_pack, count3, original_size[6], original_size[4]))
  outline = delta_decompress_l_orderkey(outline2, count2, original_size[5], original_size[6 ])

  out = rle_decompress_l_orderkey1( outline, count, original_size[0], original_size[5])

  if return_value:
    return out
  
  return torch.empty([0], dtype=torch.int64, device=zipflow.device())

def compress_o_comment_step1(data):
  dictionary, outline, metadata_1 = compress_with_string_dictionary(data)
  out, metadata_2 = bitpack_o_comment(dictionary, outline)
  del dictionary, outline
  metadata = metadata_1 + metadata_2

  out = out.to(zipflow.device())
  return out, metadata


def decompress_o_comment_dict(data, original_size):
  row = original_size[0]
  dim = original_size[1]

  size0 = (original_size[2]+7) // 8
  size1 = (original_size[2]+15) // 16
  size2 = (original_size[3]+7) // 8

  outline_pack8 = data[:size0]
  outline_pack4 = data[size0: size0 + size1 ]
  dictionary_pack = data[size0 + size1:]


  outline = torch.empty([original_size[2]], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.decompress_i32_b84(outline_pack4, outline_pack8, outline)
  dictionaryA = torch.empty([original_size[3]], dtype=torch.int8, device=zipflow.device())
  zipflow.ops.decompress_i8_b8(dictionary_pack, dictionaryA)
  dictionary = dictionaryA.view(original_size[3]//32, 32)

  decomp_tensor = torch.empty((row*dim), dtype= torch.int8, device= zipflow.device())
  dict_len = get_dict_lengths_zeros(dictionary, torch.int64)

  block = outline.shape[0] // 6
  index = 0
  left_rows = outline.shape[0]
  decomp_pos = 0

  while left_rows > 0:

    num_values = block if left_rows>block else left_rows
    words_len = torch.empty(num_values , device = zipflow.device(), dtype = torch.int64)
    word_pos = torch.empty(num_values, device = zipflow.device(), dtype = torch.int64)
    zipflow.ops.setsymlen_64b(dict_len, outline[index*block:(index*block) + num_values], words_len)
    torch.cumsum(words_len, dim=0, dtype=torch.int64, out = word_pos)

    if DEBUG and index == 0:
      torch.save(dictionary, kernel_dir + 'expend_words_2d_64b_dictionary.pt')
      torch.save(dict_len, kernel_dir + 'expend_words_2d_64b_dict_len.pt')
      torch.save(word_pos, kernel_dir + 'expend_words_2d_64b_word_pos.pt')
      torch.save(outline[index*block:(index*block) + num_values], kernel_dir + 'expend_words_2d_64b_outline.pt')
      torch.save(decomp_tensor[decomp_pos:decomp_pos + word_pos[-1]], kernel_dir + 'expend_words_2d_64b_decomp_tensor.pt')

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

  return decompressed_data

def compress_o_comment_deep(data):
  datax, metadata = compress_o_comment_step1(data)
  data_int8 = datax.view(-1).view(torch.int8).view(-1)
  if "MI50" in torch.cuda.get_device_name():
    data_list = rans.chunk_data(data_int8, 5e8)
  else:
    data_list = rans.chunk_data(data_int8, 1e9)
  metadata.append(len(data_list))
  compressed = [None]*len(data_list)
  i = 0

  for block in data_list:
    metadata.append(block.numel())
    params = rans.aransParams(block, name="O_COMMENT.npy")
    encoder = rans.aransEncoder(params)
    t0 = zipflow.wait()
    compressed[i], meta = encoder.encode()
    metadata.append(compressed[i].numel())
    metadata.append(meta)
    i = i+1
    del block

  compressed_data = torch.cat(compressed, 0)
  metadata.append(data_int8.numel())
  return compressed_data, metadata


def decompress_o_comment_deep(data, original_size):
  decomp_ans = torch.empty([original_size[-1]], dtype=torch.int8, device=zipflow.device())
  start_d = 0
  end_d = 0
  start = 0
  end = 0
  if DEBUG:
    func = zipflow.ops.decode_fn_parallel
  else:
    func = zipflow.ops.decode_fn_parallel_o_comment_sf100
  for i in range(original_size[5]):
    start = end 
    end = end + original_size[i*3+7]
    start_d = end_d 
    end_d = end_d + original_size[i*3+6]
    decoder = rans.aransDecoder()
    decomp_ans[start_d:end_d] = decoder.decode(data[start:end], original_size[i*3+8] , func)
    # decomp_ans[start_d:end_d] = decoder.decode(data[start:end], original_size[i*3+8] ,"O_COMMENT_sf100")
  
  decompressed_data = decompress_o_comment_dict(decomp_ans.view(-1).view(torch.int64).view(-1), original_size)
  return decompressed_data

def compress_l_partkey(data):
  # Using a single int32 to store 32 elements
  x = data.to(zipflow.device())
  x16 = x >> 9
  x8 = x >> 1
  out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
  out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
  out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.compress64_b16_o32(x16, out16)
  zipflow.ops.compress64_b8_o32(x8, out8)
  zipflow.ops.compress64_b1_o32(x, out1)
  out = torch.cat([out16, out8, out1],0)
  return out, data.numel()

def decompress_l_partkey(data, original_size):
  out25 = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
  if DEBUG:
    torch.save(data, kernel_dir + 'decomp_bitpack_l_partkey_data1.pt')
    torch.save(data, kernel_dir + 'decomp_bitpack_l_partkey_data2.pt')
    torch.save(data, kernel_dir + 'decomp_bitpack_l_partkey_data3.pt')
    torch.save(out25, kernel_dir + 'decomp_bitpack_l_partkey_out.pt')

  zipflow.ops.decomp_bitpack_l_partkey( \
      data[((original_size + 1) // 2) + ((original_size + 3) // 4) :],  \
      data[:((original_size + 1) // 2)], \
      data[((original_size + 1) // 2):((original_size + 1) // 2) + ((original_size + 3) // 4)],  out25)
  return out25

def compress_o_custkey(data):
  # Using a single int32 to store 32 elements
  x = data.to(zipflow.device())
  x16 = x >> 8
  x8 = x
  out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
  out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.compress64_b16_o32(x16, out16)
  zipflow.ops.compress64_b8_o32(x8, out8)
  out = torch.cat([out16, out8],0)
  return out, data.numel()

def decompress_o_custkey(data, original_size):
  out24 = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
  if DEBUG:
    torch.save(data[:((original_size + 1) // 2)], kernel_dir + 'decomp_bitpack_o_custkey_data1.pt')
    torch.save(data[((original_size + 1) // 2):], kernel_dir + 'decomp_bitpack_o_custkey_data2.pt')
    torch.save(out24, kernel_dir + 'decomp_bitpack_o_custkey_out.pt')
  zipflow.ops.decomp_bitpack_o_custkey( \
      data[:((original_size + 1) // 2)], \
      data[((original_size + 1) // 2):],  out24)
  return out24

def compress_l_suppkey(data):
  # Using a single int32 to store 32 elements
  x = data.to(zipflow.device())
  x16 = x >> 4
  out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
  out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.compress64_b16_o32(x16, out16)
  zipflow.ops.compress64_b4_o32(x, out4)
  out = torch.cat([out16, out4],0)

  return out, data.numel()

def decompress_l_suppkey(data, original_size):
  out20 = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
  if DEBUG:
    torch.save(data[:((original_size + 1) // 2)], kernel_dir + 'decomp_bitpack_l_suppkey_data1.pt')
    torch.save(data[((original_size + 1) // 2) :], kernel_dir + 'decomp_bitpack_l_suppkey_data2.pt')
    torch.save(out20, kernel_dir + 'decomp_bitpack_l_suppkey_out.pt')

  zipflow.ops.decomp_bitpack_l_suppkey( \
      data[:((original_size + 1) // 2)], \
      data[((original_size + 1) // 2) :],  \
      out20)
  
  return out20

def compress_s_comment_link(data):
  # Using a single int32 to store 32 elements
  x = data
  x16 = x >> 1
  out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
  out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.compress32_b16_o32(x16, out16)
  zipflow.ops.compress32_b1_o32(x, out1)
  out = torch.cat([out16, out1],0)
  return out, data.numel()

def decompress_s_comment_link(data, original_size):

  out24 =  torch.empty([original_size], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.decompress_commentlink( data[((original_size + 1) // 2):],data[:((original_size + 1) // 2)], out24)

  return out24

def compress_ps_availqty(data):
  x = data.to(zipflow.device())
  x8 = x >> 6
  x4 = x >> 2
  out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
  out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
  out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.compress64_b8_o32(x8, out8)
  zipflow.ops.compress64_b4_o32(x4, out4)
  zipflow.ops.compress64_b2_o32(x, out2)
  out = torch.cat([out8, out4, out2],0)
  return out, data.numel()


def decompress_ps_availqty(data, original_size):
  out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
  if DEBUG:
    torch.save(data[((original_size + 3) // 4) + ((original_size + 7) // 8) :], kernel_dir + 'decomp_bitpack_ps_availqty_data1.pt')
    torch.save(data[((original_size + 3) // 4):((original_size + 3) // 4) + ((original_size + 7) // 8)], kernel_dir + 'decomp_bitpack_ps_availqty_data2.pt')
    torch.save(data[:((original_size + 3) // 4)], kernel_dir + 'decomp_bitpack_ps_availqty_data3.pt')
    torch.save(out, kernel_dir + 'decomp_bitpack_ps_availqty_out.pt')
  zipflow.ops.decomp_bitpack_ps_availqty( \
    data[((original_size + 3) // 4) + ((original_size + 7) // 8) :],  \
    data[((original_size + 3) // 4):((original_size + 3) // 4) + ((original_size + 7) // 8)], \
    data[:((original_size + 3) // 4)], out)
  return out

def compress_ps_partkey(data):
  x = data.to(zipflow.device()).view(-1)
  outline, count = rle_compress(x)
  count_outline, count_count = rle_compress(count)
  outline2, count2 = delta_compress(outline)
  out = torch.cat([count_outline, count_count, outline2, count2],0)
  return out, [count_outline.numel(), count_count.numel(), outline2.numel(), outline2.numel(), count2.numel(), count.numel(), x.numel()]

def decompress_ps_partkey(data, original_size):
  count_outline = data[:original_size[0]]
  count_comp = data[original_size[0]:original_size[0]+original_size[1]]
  outline2 = data[original_size[0]+original_size[1]:original_size[0]+original_size[1]+original_size[2]]
  count2 = data[original_size[0]+original_size[1]+original_size[2]:]
  count = rle_decompress_ps_partkey2(count_outline, count_comp, original_size[5])
  outline = delta_decompress_ps_partkey(outline2, count2, original_size[5])
  out = rle_decompress_ps_partkey1(outline, count, original_size[6])
  return out


def compress_ps_suppkey(data):
  x = data.to(zipflow.device()).view(-1)

  deltaout = delta_tensor_compress(x)
  dictionary, indices = deltaout.unique(return_inverse=True)
  out_i = torch.zeros((indices.numel() + 3)//4, dtype = torch.int, device = zipflow.device())
  zipflow.ops.compress64_b8_o32(indices, out_i)

  d,i = out_i.unique(return_inverse=True)
  out_i2 = torch.zeros((i.numel()+3)//4, dtype = torch.int, device = zipflow.device())
  zipflow.ops.compress64_b8_o32(i, out_i2)
  out = torch.cat([dictionary.to(torch.int), d, out_i2], 0)
  return out, [dictionary.numel(), d.numel(), out_i2.numel(), out_i.numel() ,  data.numel()]


zipflow.export(name='index_as_bitpack_ps_suppkey',ir=
    'final_out[N].set(dictionary[(out_i[N / 4] >> ((N % 4)*8)) & 255])'
    ,inputs=['dictionary=int64[L]','out_i=int32[M]', 'final_out=int64[N]'],  config='~N~:[1,1024,2]') #32,64,1

zipflow.export(name='index_as_bitpack_ps_suppkey2',ir=
    'final_out[N].set(dictionary[(out_i[N / 4] >> ((N % 4)*8)) & 255])'
    ,inputs=['dictionary=int32[L]','out_i=int32[M]', 'final_out=int32[N]'],  config='~N~:[1,512,1]') #32,64,1 

zipflow.export(name='index_as_bitpack_ps_suppkeyX',ir=
    'final_out[N].set(dictionary[(dictionary2[(out_i[(N/4) / 4] >> (((N/4) % 4)*8)) & 255] >> ((N % 4)*8)) & 255])'
    ,inputs=['dictionary=int64[L]','dictionary2=int32[I]','out_i=int32[M]', 'final_out=int64[N]'],  config='~N~:[1,1024,2]') #32,64,1


def decompress_ps_suppkey(data, original_size):
  dictionary = data[:original_size[0]].to(torch.int64)
  dictionary2 = data[original_size[0]:original_size[1]+original_size[0]]
  out_i2 = data[original_size[0]+original_size[1]:]


  delta_out = torch.empty(original_size[-1], dtype = torch.int64, device = zipflow.device())
  zipflow.ops.index_as_bitpack_ps_suppkeyX(dictionary, dictionary2, out_i2, delta_out)
  out = delta_tensor_decompress(delta_out)
  return out


def compress_ps_supplycost(data):
  x = data
  int_tensor = (x*100).round().to(torch.int64)
  int_tensor16 = int_tensor >> 1
  out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
  out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.compress64_b16_o32(int_tensor16, out16)
  zipflow.ops.compress64_b1_o32(int_tensor, out1)
  out = torch.cat([out16, out1],0)
  return out, data.numel()

def decompress_ps_supplycost(data, original_size):

  out17 =  torch.empty([original_size], dtype=torch.float64, device=zipflow.device())
  if DEBUG:
    torch.save(data[((original_size + 1) // 2):], kernel_dir + 'decomp_float2int_ps_supplycost_data1.pt')
    torch.save(data[:((original_size + 1) // 2)], kernel_dir + 'decomp_float2int_ps_supplycost_data2.pt')
    torch.save(out17, kernel_dir + 'decomp_float2int_ps_supplycost_out.pt')
  zipflow.ops.decomp_float2int_ps_supplycost(data[((original_size + 1) // 2):], data[:((original_size + 1) // 2)], out17)

  return out17

def compress_o_totalprice(data):
  # Using a single int32 to store 32 elements
  x = data*100
  int_tensor = x.round().to(torch.int64)

  
  int_tensor8 = int_tensor >> 2
  int_tensor16 = int_tensor >> 10
  out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
  out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
  out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.compress64_b16_o32(int_tensor16, out16)
  zipflow.ops.compress64_b8_o32(int_tensor8, out8)
  zipflow.ops.compress64_b2_o32(int_tensor, out2)
  out = torch.cat([out16, out8, out2],0)
  return out, data.numel()

def decompress_o_totalprice(data, original_size):
  out26 =  torch.empty([original_size], dtype=torch.float64, device=zipflow.device())

  if DEBUG:
    torch.save(data[:((original_size + 1) // 2)], kernel_dir + 'decomp_float2int_o_totalprice_data1.pt')
    torch.save(data[((original_size + 1) // 2) + ((original_size + 3) // 4):], kernel_dir + 'decomp_float2int_o_totalprice_data2.pt')
    torch.save(data[((original_size + 1) // 2):((original_size + 1) // 2) + ((original_size + 3) // 4)], kernel_dir + 'decomp_float2int_o_totalprice_data3.pt')
    torch.save(out26, kernel_dir + 'decomp_float2int_o_totalprice_out.pt')

  zipflow.ops.decomp_float2int_o_totalprice(data[:((original_size + 1) // 2)], 
    data[((original_size + 1) // 2) + ((original_size + 3) // 4):],
    data[((original_size + 1) // 2):((original_size + 1) // 2) + ((original_size + 3) // 4)], out26)
  return out26

def compress_l_shipinstruct(data):
	# Using a single int32 to store 32 elements
	x = data.to(zipflow.device())
	out = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_i8_b2(x, out)
	return out, data.numel()

def decompress_l_shipinstruct(data, original_size):
  out = torch.empty([original_size], dtype=torch.int8, device=zipflow.device())
  if DEBUG:
    torch.save(data, kernel_dir + 'decomp_bitpack_l_shipinstruct_data.pt')
    torch.save(out, kernel_dir + 'decomp_bitpack_l_shipinstruct_out.pt')
  zipflow.ops.decomp_bitpack_l_shipinstruct(data, out)
  return out

def compress_l_shipmode(data):
  # Using a single int32 to store 32 elements
  x = data.to(zipflow.device()).view(-1)
  x1 = x&1
  x2 = x >> 1
  out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
  out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.compress_i8(x1, out1)
  zipflow.ops.compress_i8_b2(x2, out2)
  out = torch.cat([out1, out2],0)
  return out, data.numel()


def decompress_l_shipmode(data, original_size):
  out = torch.empty([original_size], dtype=torch.int8, device=zipflow.device())
  out1 = data[:((original_size + 31) // 32)]
  out2 = data[((original_size + 31) // 32):]
  if DEBUG:
    torch.save(out1, kernel_dir + 'decomp_bitpack_l_shipmode_data1.pt')
    torch.save(out2, kernel_dir + 'decomp_bitpack_l_shipmode_data2.pt')
    torch.save(out, kernel_dir + 'decomp_bitpack_l_shipmode_out.pt')
  zipflow.ops.decomp_bitpack_l_shipmode(out1, out2, out)
  return out


def compress_o_shippriority(data):
  x = data.to(zipflow.device()).view(-1)
  rle_outline, rle_count = rle_compress(x)
  out = torch.cat([rle_outline, rle_count],0)
  # print(rle_outline, rle_count)
  return out, [rle_outline.numel(), rle_count.numel(), x.numel()]

def decompress_o_shippriority(data, original_size):
  rle_outline = data[:original_size[0]]
  rle_count = data[original_size[0]:]
  out = rle_decompress_o_shippriority(rle_outline, rle_count, original_size[2])
  return out


def compress_o_comment_codes(data):
  x = data.to(zipflow.device()).view(-1)
  x4 = x & 15
  x16 = x >> 12
  x8 = x >> 4
  out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
  out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
  out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.compress32_b16_o32(x16, out16)
  zipflow.ops.compress32_b8_o32(x8, out8)
  zipflow.ops.compress32_b4_o32(x4, out4)
  out = torch.cat([out16, out8, out4],0)
  return out, data.numel()


def decompress_o_comment_codes(data, original_size):
  out = torch.empty([original_size], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.decompress_o_comment_codes( \
    data[:((original_size + 1) // 2)], \
    data[((original_size + 1) // 2) + ((original_size + 3) // 4):], \
    data[((original_size + 1) // 2):((original_size + 1) // 2) + ((original_size + 3) // 4)], out)
  return out

def compress_ans(data):
  data = data.view(-1).view(torch.int8).view(-1)
  params = rans.aransParams(data, name="temp.npy")
  encoder = rans.aransEncoder(params)
  t0 = zipflow.wait()
  compressed_data, meta_data = encoder.encode()
  return compressed_data , meta_data

def decompress_ans(data, meta, file_name):
  decoder = rans.aransDecoder()
  decompressed_data = decoder.decode(data, meta, file_name)
  return decompressed_data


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


def compress_l_commitdate(data):
  return compress_l_shipdate(data)
def decompress_l_commitdate(data, original_size):
  return decompress_l_shipdate(data, original_size)
def compress_l_receiptdate(data):
  return compress_l_shipdate(data)
def decompress_l_receiptdate(data, original_size):
  return decompress_l_shipdate(data, original_size)
def compress_o_orderdate(data):
  return compress_l_shipdate(data)
def decompress_o_orderdate(data, original_size):
  return decompress_l_shipdate(data, original_size)
def compress_l_tax(data):
  return compress_l_discount(data)
def decompress_l_tax(data, original_size):
  return decompress_l_discount(data, original_size)
def compress_o_comment(data):
  return compress_o_comment_deep(data)
def decompress_o_comment(data, original_size, return_value=True):
  out = decompress_o_comment_deep(data, original_size)
  if return_value:
    return out
  else:
      return torch.empty(1, device = zipflow.device(), dtype = torch.int64)
def compress_l_returnflag(data):
  return compress_ans(data)
def decompress_l_returnflag(data, original_size):
  func = zipflow.ops.decode_fn_parallel_l_returnflag
  return decompress_ans(data, original_size, func)

def measure_column(file ,compress, decompress):
    if file == "O_COMMENT":
      file = "O_COMMENT_full"
    
    if SCALE == 'sf10':
      dir_path = "/mnt/sql_nfs/sf10/"
    elif SCALE == 'sf100':
      dir_path = "/host/data01/gwangoo/tpch_data/"
    elif SCALE == 'sf1000':
      dir_path = "/mnt/sql_nfs/sf1000/"
    
    
    column = zipflow.from_npy(dir_path + file + ".npy").cpu()
    
    if not file == "O_COMMENT_full":
      column = column.to(zipflow.device())
    column_comp, column_const = compress(column)
    decomp_latency = 1
    del column
    torch.cuda.empty_cache()

    if not DEBUG:
      decomp_latency = torch.perform(lambda: decompress(column_comp, column_const))

    torch.cuda.empty_cache()

    if file == "O_COMMENT_full" or file == "L_ORDERKEY" or file == "L_QUANTITY":
      column_decomp = decompress(column_comp, column_const, return_value=True)
    else:
      column_decomp = decompress(column_comp, column_const)


    ##compare sainity
    sainity = True
    column = zipflow.from_npy(dir_path + file + ".npy").view(-1)
    is_match = (column_decomp.view(-1)[:5000] == column.view(-1)[:5000].to(zipflow.device())).all().item()
    print(is_match)

    if not is_match:
      index_start = 0
      block = column.numel() // 1
      while index_start < column.numel():
        index_end = index_start + block
        if index_end > column.numel():
          index_end = column.numel()
        comp_column = column[index_start:index_end].to(device=zipflow.device())
        temp_san = torch.equal(comp_column, column_decomp.view(-1)[index_start:index_end])
        if not temp_san:
          diff_indices = (comp_column != column_decomp.view(-1)[index_start:index_end]).nonzero(as_tuple=True)[0]
          print(diff_indices.numel())
          if diff_indices.numel() > 0:
              diff_index = diff_indices[0].item()
              start_diff = max(0, diff_index - 10)
          end_diff = min(comp_column.numel(), diff_index + 10)
          print("Difference found at index:", diff_index+index_start)
          print("Original values:", comp_column[start_diff:end_diff])
          print("Decompressed values:", column_decomp.view(-1)[index_start:index_end][start_diff:end_diff])
        # print(comp_column, column_decomp.view(-1)[index_start:index_end])
        sainity = sainity and temp_san
        index_start = index_end
      
    decomp_speed_gb_s = (column.nbytes / (1000 ** 3)) / decomp_latency
    
    print(f"filename: {file}, match: {sainity}, ratio: {(column_comp.nbytes*100/column.nbytes)}%, decomp_speed: {decomp_speed_gb_s} GB/s")
    file_name = file.split("/")[-1]
    print_string = f"{file_name}| {sainity} | {(column_comp.nbytes*100/column.nbytes)} | {decomp_speed_gb_s}"
    del column, column_comp, column_const, column_decomp
    return print_string


def main():

  file_name = sys.argv[1]
  if file_name != "all":
    compress_func = globals().get(f"compress_{file_name.lower()}")
    decompress_func = globals().get(f"decompress_{file_name.lower()}")
    if compress_func and decompress_func:
      measure_column(file_name, compress_func, decompress_func)
    else:
      print(f"No compression functions found for {file_name}")
  
  if file_name == "all":
    measure_column("L_DISCOUNT", compress_l_discount, decompress_l_discount)
    measure_column("L_EXTENDEDPRICE", compress_l_extendedprice, decompress_l_extendedprice)
    measure_column("L_LINESTATUS", compress_l_linestatus, decompress_l_linestatus)
    measure_column("L_QUANTITY", compress_l_quantity, decompress_l_quantity)
    measure_column("L_SHIPDATE", compress_l_shipdate, decompress_l_shipdate)
    measure_column("L_TAX", compress_l_discount, decompress_l_discount)
    measure_column("L_ORDERKEY", compress_l_orderkey, decompress_l_orderkey)
    measure_column("L_PARTKEY", compress_l_partkey, decompress_l_partkey)
    measure_column("L_SUPPKEY", compress_l_suppkey, decompress_l_suppkey)
    measure_column("O_COMMENT", compress_o_comment, decompress_o_comment)
    measure_column("O_CUSTKEY", compress_o_custkey, decompress_o_custkey)
    measure_column("O_ORDERKEY", compress_o_orderkey, decompress_o_orderkey)
    measure_column("O_ORDERDATE", compress_l_shipdate, decompress_l_shipdate)
    measure_column("L_COMMITDATE", compress_l_shipdate, decompress_l_shipdate)
    measure_column("L_RECEIPTDATE", compress_l_shipdate, decompress_l_shipdate)
    measure_column("PS_AVAILQTY", compress_ps_availqty, decompress_ps_availqty)
    measure_column("PS_PARTKEY", compress_ps_partkey, decompress_ps_partkey)
    measure_column("PS_SUPPKEY", compress_ps_suppkey, decompress_ps_suppkey)
    measure_column("PS_SUPPLYCOST", compress_ps_supplycost, decompress_ps_supplycost)
    measure_column("O_TOTALPRICE", compress_o_totalprice, decompress_o_totalprice)
    measure_column("L_SHIPINSTRUCT", compress_l_shipinstruct, decompress_l_shipinstruct)
    measure_column("O_SHIPPRIORITY", compress_o_shippriority, decompress_o_shippriority)
    measure_column("L_RETURNFLAG", compress_l_returnflag, decompress_l_returnflag)
    measure_column("L_SHIPMODE", compress_l_shipmode, decompress_l_shipmode)



if __name__ == "__main__":
  main()

import argparse
import zipflow
import torch
import compressors.ans_kernels.rans_decomp as rans
import os
import json

zipflow.export(ir='decompress_quant_b_mi50[N].set((((data4[N / 8] >> ((N % 8)*4)) & 15)<<2) + ((data2[N / 16] >> ((N % 16)*2)) & 3))',flags=['type=dump', 'index_type=int64'], inputs=['data4=int32[M]','data2=int32[M]', 'decompress_quant_b_mi50=int64[N]'], config='~N~:[1,512,2]')
zipflow.export(ir='decompress_quant_b_a100[N].set((((data4[N / 8] >> ((N % 8)*4)) & 15)<<2) + ((data2[N / 16] >> ((N % 16)*2)) & 3))',flags=['type=dump', 'index_type=int64'], inputs=['data4=int32[M]','data2=int32[M]', 'decompress_quant_b_a100=int64[N]'], config='~N~:[1,512,1]')
zipflow.export(ir='decompress_quant_b_mi300x[N].set((((data4[N / 8] >> ((N % 8)*4)) & 15)<<2) + ((data2[N / 16] >> ((N % 16)*2)) & 3))',flags=['type=dump', 'index_type=int64'], inputs=['data4=int32[M]','data2=int32[M]', 'decompress_quant_b_mi300x=int64[N]'], config='~N~:[16,1024,1]')
zipflow.export(ir='decompress_quant_b_h100[N].set((((data4[N / 8] >> ((N % 8)*4)) & 15)<<2) + ((data2[N / 16] >> ((N % 16)*2)) & 3))',flags=['type=dump', 'index_type=int64'], inputs=['data4=int32[M]','data2=int32[M]', 'decompress_quant_b_h100=int64[N]'], config='~N~:[2,256,1]')


zipflow.export(name='delta_decode_from_outline_i64_l_orderkey_mi50',
  ir='final_out[presum[N] + J].set(outline[N] + J) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[N]', 'final_out=int64[L]'], flags=['type=dump'] , config='~N~:[1024,1024,4]')

zipflow.export(name='delta_decode_from_outline_i64_l_orderkey_a100',
  ir='final_out[presum[N] + J].set(outline[N] + J) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[N]', 'final_out=int64[L]'], flags=['type=dump'] , config='~N~:[512,256,4]') # 32,64,2

zipflow.export(name='delta_decode_from_outline_i64_l_orderkey_mi300x',
  ir='final_out[presum[N] + J].set(outline[N] + J) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[N]', 'final_out=int64[L]'], flags=['type=dump'] , config='~N~:[1024,256,4]') # 32,64,2

zipflow.export(name='delta_decode_from_outline_i64_l_orderkey_h100',
  ir='final_out[presum[N] + J].set(outline[N] + J) where J in (presum[N + 1] - presum[N])',
  inputs=['presum=int64[N]', 'outline=int64[N]', 'final_out=int64[L]'], flags=['type=dump'] , config='~N~:[64,32,2]') # 32,64,2


zipflow.export(name= 'decode_fn_parallel_mi50', source=r'''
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

zipflow.export(name= 'decode_fn_parallel_a100', source=r'''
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

zipflow.export(name= 'decode_fn_parallel_mi300x', source=r'''
        @DEF_FUNC: alphabet:int8[N], bitarray:int16[B], cum_freq:int32[N], cum_freq_table:int8[M], freq:int32[N], offset:int32[WN], state:int32[PN] -> symbols:int8[PS, PN]
        @DEF_BIND: ~PN~:''' + '512' + r''', ~%~:''' + '512' + r'''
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

zipflow.export(name= 'decode_fn_parallel_h100', source=r'''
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


zipflow.export(name='rle_compare_diff_i64',
  ir='mask[N] = (data[N + 1] != data[N]).int8()',flags=['type=dump', 'index_type=int64'],
  inputs=['data=int64[N]'])
zipflow.export(ir='compress_quant_b2[(N / 16)] +=! (data[N] & 3) << ((N % 16)*2)', flags=['type=dump', 'index_type=int64'], inputs=['data=int64[N]', 'compress_quant_b2=int32[M]'])
zipflow.export(ir='compress_quant_b4[(N / 8)] +=! ((data[N]>>2) & 15) << ((N % 8)*4)',flags=['type=dump', 'index_type=int64'], inputs=['data=int64[N]', 'compress_quant_b4=int32[M]'])
zipflow.export(name='delta_compare_increase_i64',
  ir='mask[N] = (data[N + 1] - data[N] != data[N].like(1)).int8()',
  inputs=['data=int64[N]'])


def compress_l_quantity(data):
  x = data.to(zipflow.device())
  out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.compress_quant_b2(x, out2)
  out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
  zipflow.ops.compress_quant_b4(x, out4)
  out = torch.cat([out4, out2],0)
  return out, data.numel()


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
      # print("start_index",start_index)
      end_index = start_index + block
      if end_index > tensor.numel() - 1 :
        end_index = tensor.numel() - 1 
      mask = torch.empty([end_index - start_index], dtype=torch.bool, device=tensor.device)
      # mask[0], mask[-1] = True, True
      zipflow.ops.rle_compare_diff_i64(tensor[start_index:end_index], out=mask)
      # print(mask.numel(), tensor[start_index:end_index].numel())  
      temp_ids = torch.nonzero(mask).view(-1).to(torch.int64) + start_index + 1
      ids = torch.cat((ids, temp_ids))
      start_index = end_index
      del temp_ids
    ids = torch.cat((ids, torch.tensor([tensor.numel()], dtype=torch.int64, device=tensor.device)))
    # print("ids", ids.numel(), "tensor", tensor.numel())
  del mask
  return torch.index_select(tensor, 0, ids[:-1]), ids[1:] - ids[:-1]



def delta_compress(tensor):
  mask = torch.empty([tensor.numel() + 1], dtype=torch.bool, device=tensor.device)
  mask[0], mask[-1] = True, True
  zipflow.ops.delta_compare_increase_i64(tensor[:-1], out=mask[1:-1])
  ids = torch.nonzero(mask).view(-1).to(torch.int64)
  return torch.index_select(tensor, 0, ids[:-1]), ids[1:] - ids[:-1]

def compress_l_orderkey(data):
  x = data.to(zipflow.device()).view(-1)
  outline, count = rle_compress(x)
  outline2, count2 = delta_compress(outline)

  return outline2, count2, outline.numel()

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

def main():
    parser = argparse.ArgumentParser(description="Run compression benchmarks.")
    parser.add_argument("-t", "--target_directory", type=str, required=True, help="Directory for input tensors")
    parser.add_argument("-l", "--log_file", type=str, default="./log/fig22.json", help="Path to log file")
    args = parser.parse_args()
    if not args.log_file.endswith('.json'):
        raise ValueError("Log file must have a .json extension.")

    os.makedirs("./log", exist_ok=True)
    tensor_dir = args.target_directory + "/"
    log_file = args.log_file
    
    l_quantity = zipflow.from_npy(tensor_dir + "L_QUANTITY.npy", zipflow.device())
    out, size = compress_l_quantity(l_quantity)
    out6 = torch.empty([size], dtype=torch.int64, device=zipflow.device())
    data4 = out[:((size + 7) // 8)]
    data2 = out[((size + 7) // 8):]
    l_quantity_mi50_config_latency = zipflow.perform(lambda: zipflow.ops.decompress_quant_b_mi50(data2, data4, out6), 100)
    l_quantity_a100_config_latency = zipflow.perform(lambda: zipflow.ops.decompress_quant_b_a100(data2, data4, out6), 100)
    l_quantity_mi300x_config_latency = zipflow.perform(lambda: zipflow.ops.decompress_quant_b_mi300x(data2, data4, out6), 100)
    l_quantity_h100_config_latency = zipflow.perform(lambda: zipflow.ops.decompress_quant_b_h100(data2, data4, out6), 100)
    print("L_QUANTITY decompression latency (mi50, a100, mi300x, h100):", l_quantity_mi50_config_latency, l_quantity_a100_config_latency, l_quantity_mi300x_config_latency, l_quantity_h100_config_latency)

    ## make data for delta
    l_orderkey = zipflow.from_npy(tensor_dir + "L_ORDERKEY.npy", zipflow.device())
    outline, count, size = compress_l_orderkey(l_orderkey)
    count_size = count.numel()
    presum = torch.empty([count_size+1], dtype=count.dtype, device=count.device)
    torch.zeros(1,  dtype=count.dtype, device=zipflow.device(), out = presum[0])
    torch.cumsum(count, 0, dtype=count.dtype, out=presum[1:])
    final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

    l_orderkey_mi50_config_latency = zipflow.perform(lambda: zipflow.ops.delta_decode_from_outline_i64_l_orderkey_mi50(outline, presum[:-1], final_out), 100)
    l_orderkey_a100_config_latency = zipflow.perform(lambda: zipflow.ops.delta_decode_from_outline_i64_l_orderkey_a100(outline, presum[:-1], final_out), 100)
    l_orderkey_mi300x_config_latency = zipflow.perform(lambda: zipflow.ops.delta_decode_from_outline_i64_l_orderkey_mi300x(outline, presum[:-1], final_out), 100)
    l_orderkey_h100_config_latency = zipflow.perform(lambda: zipflow.ops.delta_decode_from_outline_i64_l_orderkey_h100(outline, presum[:-1], final_out), 100)
    print("L_ORDERKEY decompression latency (mi50, a100, mi300x, h100):", l_orderkey_mi50_config_latency, l_orderkey_a100_config_latency, l_orderkey_mi300x_config_latency, l_orderkey_h100_config_latency)


    ## make data for ans
    l_returnflag = zipflow.from_npy(tensor_dir + "L_RETURNFLAG.npy", zipflow.device())
    data, meta = compress_ans(l_returnflag)
    l_returnflag_mi50_config_latency = zipflow.perform(lambda: decompress_ans(data, meta, zipflow.ops.decode_fn_parallel_mi50), 100)
    l_returnflag_a100_config_latency = zipflow.perform(lambda: decompress_ans(data, meta, zipflow.ops.decode_fn_parallel_a100), 100)
    l_returnflag_mi300x_config_latency = zipflow.perform(lambda: decompress_ans(data, meta, zipflow.ops.decode_fn_parallel_mi300x), 100)
    l_returnflag_h100_config_latency = zipflow.perform(lambda: decompress_ans(data, meta, zipflow.ops.decode_fn_parallel_h100), 100)
    print("L_RETURNFLAG decompression latency (mi50, a100, mi300x, h100):", l_returnflag_mi50_config_latency, l_returnflag_a100_config_latency, l_returnflag_mi300x_config_latency, l_returnflag_h100_config_latency)


    current_gpu = torch.cuda.get_device_name(torch.cuda.current_device()) if torch.cuda.is_available() else "cpu"
    latency_entry = {
        "bitpack_fully_parallel": {
            "config_mi50": l_quantity_mi50_config_latency,
            "config_a100": l_quantity_a100_config_latency,
            "config_mi300x": l_quantity_mi300x_config_latency,
            "config_h100": l_quantity_h100_config_latency,
        },
        "delta_group_parallel": {
            "config_mi50": l_orderkey_mi50_config_latency,
            "config_a100": l_orderkey_a100_config_latency,
            "config_mi300x": l_orderkey_mi300x_config_latency,
            "config_h100": l_orderkey_h100_config_latency,
        },
        "ans_non_parallel": {
            "config_mi50": l_returnflag_mi50_config_latency,
            "config_a100": l_returnflag_a100_config_latency,
            "config_mi300x": l_returnflag_mi300x_config_latency,
            "config_h100": l_returnflag_h100_config_latency,
        }
    }

    # Load existing log if exists
    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            latency_log = json.load(f)
    else:
        latency_log = {}

    # Append or update entry for current GPU
    latency_log[current_gpu] = latency_entry

    with open(log_file, "w") as f:
        json.dump(latency_log, f, indent=2)

if __name__ == "__main__":
    main()
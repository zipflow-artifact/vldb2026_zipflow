import torch
import zipflow
from torch import Tensor
import os
import math
import random
import numpy as np
import time
from typing import  List
device = zipflow.device()
random.seed(42)
torch.manual_seed(42)

RED = "\033[31m"
GREEN = "\033[32m"
RESET = "\033[0m"

BATCH_NUM = 2e9     # 2G symbols in a batch
# BATCH_NUM = 5e8     # 2G symbols in a batch

data_types = {8: torch.int8, 16: torch.int16, 32: torch.int32, 64: torch.int64}
data_type_reverse = {torch.int8: 8, torch.int16: 16, torch.int32: 32, torch.int64: 64}

def time_decorator(func):
    def wrapper(*args, **kwargs):
        t0 = time.time()
        result = func(*args, **kwargs)
        t1 = time.time()
        # print(f"Elapsed time for {func.__name__}: {t1 - t0} s")
        return result
    return wrapper

def total_bytes(compressed_data: List[Tensor]) -> int:
    # return the total number of bytes of compressed data
    result = [data.numel() * data.element_size() for data in compressed_data]
    return sum(result)

zipflow.export(name='normalize_freqs', source=r'''
@DEF_FUNC: freq:int64[NS], cum_freq:int64[NSS] -> cum_freq_table:int8[M]

void main() {
    int TARGET_M = size_of_M();
    uint64_t sum = 0;
    #pragma unroll
    for (int i = 0; i <= size_of_NS(); i++) {
        cum_freq(i) = sum;
        sum += freq(i);
    }
    #pragma unroll
    for (int i = 1; i < size_of_NS(); i++) {
        cum_freq(i) = ((uint64_t)TARGET_M * cum_freq(i)) / sum;
    }
    cum_freq(size_of_NS()) = TARGET_M;
    #pragma unroll
    for (int i = 0; i < size_of_NS(); i++) {
        if (freq(i) && cum_freq(i) == cum_freq(i + 1)) {
            uint64_t best_freq = ~0u;
            int best_steal = -1;
            for (int j = 0; j < size_of_NS(); j++) {
                uint64_t freq = cum_freq(j + 1) - cum_freq(j);
                if (freq > 1 && freq < best_freq) {
                    best_freq = freq;
                    best_steal = j;
                }
            }
            
            if (best_steal < i) {
                for (int j = best_steal + 1; j <= i; j++)
                    cum_freq(j)--;
            } else {
                for (int j = i + 1; j <= best_steal; j++)
                    cum_freq(j)++;
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < size_of_NS(); i++) {
        freq(i) = cum_freq(i + 1) - cum_freq(i);
    }
    int idx = 0;
    #pragma unroll
    for (int i = 0; i < size_of_NS(); i++) {
        for (int j = 0; j < freq(i); j++) {
            cum_freq_table(idx++) = i;
        }
    }
}
''')

zipflow.export(name='encode_fn_parallel_1024', source=r'''
@DEF_FUNC: cum_freq:int32[NS], freq:int32[NS], offset:int32[WN], state:int32[PN], symbols:int8[PS, PN] -> bitarray:int16[WN, B]
@DEF_BIND: ~PN~:256, ~%~:256

#define NUM_BITS_M 10
#define PAGE_SIZE 1024

void main() {
    int pid = BLOCK_X * THREAD_X_SIZE + THREAD_X;       // page id
    if (pid >= size_of_PN()) return;

    int accum = 0;
    int x = state(pid);

    #pragma unroll
    for (int i = 0; i < PAGE_SIZE; i++) {
        int id = (unsigned char)symbols(i, pid);
        bool write = (x >= (freq(id) << 21));
        stream_flush(write, total, rank) {
            accum += total;
            if (write)
                bitarray(pid >> 5, accum - total + rank) = x & 0xffff, x >>= 16;
            x = ((x / freq(id)) << NUM_BITS_M) + cum_freq(id) + (x % freq(id));
        }
    }
    
    state(pid) = x;
    offset(pid >> 5) = accum;
}
''')

class aransParams:
    '''
    Parameters for alias rANS
    '''
    def __init__(self, data, name, PAGE_SIZE=1024, TARGET_M=(1<<10)):
        self.PAGE_SIZE = PAGE_SIZE
        self.STATE_BITS = 31
        self.ENCODED_BITS = 16
        self.M = TARGET_M
        self.get_frequency(data)
        self.NUM_BITS_M = self.num_bits(self.M)
        self.L = 1 << (self.STATE_BITS - self.ENCODED_BITS)
        self.INITIAL_STATE = self.L
        self.file_size = data.numel()
        self.name = name

    @staticmethod
    def num_bits(x):
        '''
        Actually the number of bits to represent x-1.
        >>> num_bits(4) = 2
        >>> num_bits(1) = 1
        '''
        return math.ceil(math.log2(x))

    @time_decorator
    def get_frequency(self, data):
        self.alphabet, self.ids, self.freq = torch.unique(data, sorted=True, return_inverse=True, return_counts=True)
        self.alphabet = self.alphabet.to(torch.int8).to(device)
        self.ids = self.ids.to(torch.int8).to(device)
        self.freq = self.freq.to(torch.int64).to(device)
        self.n = self.freq.numel()

        # TODO: better strategy to normalize frequency
        self.cum_freq = torch.empty((self.n + 1,), dtype=torch.int64, device=device)
        self.cum_freq_table = torch.empty((self.M,), dtype=torch.int8, device=device)
        zipflow.ops.normalize_freqs(self.freq, self.cum_freq, self.cum_freq_table)
        self.cum_freq = self.cum_freq[:-1].to(torch.int32)
        self.freq = self.freq.to(torch.int32)
        assert(sum(self.freq).item() == self.M)

class aransEncoder:
    def __init__(self, params: aransParams):
        self.freq = params.freq
        self.cum_freq = params.cum_freq
        self.INITIAL_STATE = params.INITIAL_STATE
        self.PAGE_SIZE = params.PAGE_SIZE
        self.ids = params.ids
        self.params = params

    def encode(self):
    #   for _ in range(5):
        symbol_num = self.ids.shape[0]
        page_num = math.ceil(symbol_num / self.PAGE_SIZE)
        warp_num = math.ceil(page_num / 32) # 32 threads in a warp
        page_num = warp_num * 32
        padding_num = page_num * self.PAGE_SIZE - symbol_num
        #TODO: less padding

        ids = torch.cat((self.ids, torch.zeros((padding_num,), dtype=torch.int8, device=device))) # append padding
        ids = ids.view(self.PAGE_SIZE, page_num).contiguous()
        # Haha, the above line seems straightforward, but actually not.
        # In this way, a single thread will NOT read consecutive symbols.

        state = torch.full((page_num,), self.INITIAL_STATE, dtype=torch.int32, device=device)
        offset = torch.empty((warp_num,), dtype=torch.int32, device=device)
        bitarray = torch.empty((warp_num, self.PAGE_SIZE * 32), dtype=torch.int16, device=device)
        # print(f"page_num: {page_num}, warp_num: {warp_num}")

        t0 = zipflow.wait()
        zipflow.ops.encode_fn_parallel_1024(self.cum_freq, self.freq, offset, state, ids, bitarray)
        t1 = zipflow.wait()
        # concat bitarray to 1d
        offset = offset + 1
        end_offset = torch.cumsum(offset, dim=0, dtype=torch.int32) - 1
        result = torch.empty((end_offset[-1].item() + 1,), dtype=torch.int16, device=device)
        for i in range(warp_num):
            result[end_offset[i] - offset[i] + 1 : end_offset[i] + 1] = bitarray[i, :offset[i]]
        # print(f"Encoding time: {t1 - t0} s")
        del bitarray, offset, ids
        #     int32[]    num      int32[]    int16[]
        # symbol_num, state_len, offset_len,  bin_len
        final_out = torch.empty([8 + state.numel() + end_offset.numel() +
            (result.numel() + 1) // 2 +
            (self.params.alphabet.numel() + 3) // 4 +
            (self.params.cum_freq_table.numel() + 3) // 4 +
            self.params.freq.numel() +
            self.cum_freq.numel()
        ], dtype=torch.int32, device=zipflow.device())

        final_out[0] = symbol_num
        final_out[1] = state.numel()
        final_out[2] = end_offset.numel()
        final_out[3] = result.numel()
        final_out[4] = self.params.alphabet.numel()
        final_out[5] = self.params.cum_freq_table.numel()
        final_out[6] = self.params.freq.numel()
        final_out[7] = self.params.cum_freq.numel()

        final_out[8:8 + state.numel()].copy_(state)
        address = 8 + state.numel() + end_offset.numel()
        final_out[8 + state.numel():address].copy_(end_offset)
        final_out[address:].view(torch.int16).view(-1)[:result.numel()].copy_(result)

        address += (result.numel() + 1) // 2
        final_out[address:].view(torch.int8).view(-1)[:self.params.alphabet.numel()].copy_(self.params.alphabet)
        address += (self.params.alphabet.numel() + 3) // 4
        final_out[address:].view(torch.int8).view(-1)[:self.params.cum_freq_table.numel()].copy_(self.params.cum_freq_table)
        address += (self.params.cum_freq_table.numel() + 3) // 4
        final_out[address:address + self.params.freq.numel()].copy_(self.params.freq)
        address += self.params.freq.numel()
        final_out[address:address + self.params.cum_freq.numel()].copy_(self.params.cum_freq)
        os.makedirs('comp/', exist_ok=True)
        zipflow.to_npy(final_out, 'comp/' + self.params.name + '.comp')
        meta_data = final_out[:8].cpu()
        return final_out , meta_data#, state, symbol_num, end_offset, result

option = str(1024)
zipflow.export(name='decode_fn_parallel', source=r'''
@DEF_FUNC: alphabet:int8[N], bitarray:int16[B], cum_freq:int32[N], cum_freq_table:int8[M], freq:int32[N], offset:int32[WN], state:int32[PN] -> symbols:int8[PS, PN]
@DEF_BIND: ~PN~:''' + option + r''', ~%~:''' + option + r'''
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


class aransDecoder:

    def decode(self, compressed_data, meta_data, func, outbuffer = None):
        symbol_num, state_len, offset_len, bitarray_len, alphabet_len, cum_freq_tblen, freq_len, cum_freq_len = meta_data.numpy()
        # symbol_num, state_len, offset_len, bitarray_len, alphabet_len, cum_freq_tblen, freq_len, cum_freq_len = compressed_data[:8].cpu().numpy()
        final_state = self.final_state = compressed_data[8:8 + state_len]
        offset = self.offset = compressed_data[8 + state_len:8 + symbol_num + offset_len]
        address = 8 + state_len + offset_len
        bitarray = self.bitarray = compressed_data[address:address + (bitarray_len + 1) // 2].view(torch.int16).view(-1)
        address += (bitarray_len + 1) // 2

        self.alphabet = compressed_data[address:address + (alphabet_len + 3) // 4].view(torch.int8).view(-1)
        address += (alphabet_len + 3) // 4

        self.cum_freq_table = compressed_data[address:address + (cum_freq_tblen + 3) // 4].view(torch.int8).view(-1)
        address += (cum_freq_tblen + 3) // 4

        self.freq = compressed_data[address:address + freq_len]
        address += freq_len

        self.cum_freq = compressed_data[address:address + cum_freq_len]

        self.PAGE_SIZE = 1024
        page_num = math.ceil(symbol_num / self.PAGE_SIZE)
        warp_num = math.ceil(page_num / 32) # 32 threads in a warp
        page_num = warp_num * 32
        if outbuffer is not None:
            symbols = outbuffer[:self.PAGE_SIZE*page_num].view(self.PAGE_SIZE, page_num)
        else:
            symbols = torch.empty((self.PAGE_SIZE, page_num), dtype=torch.int8, device=device)
        func(self.alphabet, bitarray, self.cum_freq, self.cum_freq_table, self.freq, offset, final_state, symbols)
        # zipflow.ops.decode_fn_parallel(self.alphabet, bitarray, self.cum_freq, self.cum_freq_table, self.freq, offset, final_state, symbols)

        # decode_kernel = getattr(zipflow.ops, "decode_fn_parallel_"+str(config).lower())
        # decode_kernel(self.alphabet, bitarray, self.cum_freq, self.cum_freq_table, self.freq, offset, final_state, symbols)
        return symbols.view(-1).narrow(0, 0, symbol_num)
    
    # def decode(self, compressed_data, meta_data, config):
    #     # symbol_num, state_len, offset_len, bitarray_len, alphabet_len, cum_freq_tblen, freq_len, cum_freq_len = meta_data.numpy()
    #     symbol_num, state_len, offset_len, bitarray_len, alphabet_len, cum_freq_tblen, freq_len, cum_freq_len = compressed_data[:8].cpu().numpy()
    #     final_state = self.final_state = compressed_data[8:8 + state_len]
    #     offset = self.offset = compressed_data[8 + state_len:8 + symbol_num + offset_len]
    #     address = 8 + state_len + offset_len
    #     bitarray = self.bitarray = compressed_data[address:address + (bitarray_len + 1) // 2].view(torch.int16).view(-1)
    #     address += (bitarray_len + 1) // 2

    #     self.alphabet = compressed_data[address:address + (alphabet_len + 3) // 4].view(torch.int8).view(-1)
    #     address += (alphabet_len + 3) // 4

    #     self.cum_freq_table = compressed_data[address:address + (cum_freq_tblen + 3) // 4].view(torch.int8).view(-1)
    #     address += (cum_freq_tblen + 3) // 4

    #     self.freq = compressed_data[address:address + freq_len]
    #     address += freq_len

    #     self.cum_freq = compressed_data[address:address + cum_freq_len]

    #     self.PAGE_SIZE = 1024
    #     page_num = math.ceil(symbol_num / self.PAGE_SIZE)
    #     warp_num = math.ceil(page_num / 32) # 32 threads in a warp
    #     page_num = warp_num * 32
    #     symbols = torch.empty((self.PAGE_SIZE, page_num), dtype=torch.int8, device=device)
    #     zipflow.ops.decode_fn_parallel(self.alphabet, bitarray, self.cum_freq, self.cum_freq_table, self.freq, offset, final_state, symbols)

    #     # decode_kernel = getattr(zipflow.ops, "decode_fn_parallel_"+str(config).lower())
    #     # decode_kernel(self.alphabet, bitarray, self.cum_freq, self.cum_freq_table, self.freq, offset, final_state, symbols)
    #     return symbols.view(-1).narrow(0, 0, symbol_num)

def load_all(folder):
  return [zipflow.from_npy(os.path.join(folder, x), 'cpu') for x in sorted(os.listdir(folder)) if x.endswith('.npy')]


def normal(xs):
  for x in xs:
    for _ in range(bandwidth_drop):
      x.to('cuda', non_blocking=True)
  return x.view(torch.int8).view(-1)

def pipeline(xs, enable=True):
  another_stream = torch.cuda.default_stream()
  default_stream = torch.cuda.Stream() if enable else another_stream
  decoder = aransDecoder()

  ys = [None] * len(xs)
  for i, x in enumerate(xs):
    with torch.cuda.stream(default_stream):
      for _ in range(bandwidth_drop):
        ys[i] = xs[i].to(device, non_blocking=True)
    another_stream.wait_stream(default_stream)
    with torch.cuda.stream(another_stream):
      ys[i] = decoder.decode(ys[i])
  default_stream.wait_stream(another_stream)
  return ys[-1].view(torch.int8).view(-1)



def chunk_data(data, batch_size=BATCH_NUM):
    num_batches = math.ceil(data.numel() / batch_size)
    data_list = torch.chunk(data, num_batches)
    return data_list

if __name__ == "__main__":
# zipflow.perform(lambda: normal(xs0), text='RawCopy')
# zipflow.perform(lambda: normal(xs1), text='CompCopy')

    # xs0 = load_all('data')
    xs1 = load_all('comp')

    bandwidth_drop = int(os.environ.get('DROP', 1))
    zipflow.perform(lambda: pipeline(xs1, enable=False), text='CompCopyDecomp')
    zipflow.perform(lambda: pipeline(xs1), text='CompCopyPipelinedDecomp')
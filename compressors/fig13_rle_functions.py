import zipflow
import torch

def zipflow_rle_decompress_chunk_even_2( count, outline, size, chunk_counts):

    presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
    # presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
    presum[0] = 0
    torch.cumsum(count, 0, out=presum[1:])
    final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

    chunk_num = torch.empty([count.numel()], dtype=count.dtype, device=count.device)
    zipflow.ops.rle_chunk_expend_even_2(chunk_counts[:-1], chunk_num)
    zipflow.ops.rle_decode_chunk_even_2(chunk_num, outline, presum[:-1], final_out)
    return final_out

def zipflow_rle_decompress_chunk_even_16( count, outline, size, chunk_counts):

    presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
    # presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
    presum[0] = 0
    torch.cumsum(count, 0, out=presum[1:])
    final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

    chunk_num = torch.empty([count.numel()], dtype=count.dtype, device=count.device)
    zipflow.ops.rle_chunk_expend_even_16(chunk_counts[:-1], chunk_num)
    zipflow.ops.rle_decode_chunk_even_16(chunk_num, outline, presum[:-1], final_out)
    return final_out

def zipflow_rle_decompress_chunk_even_128( count, outline, size, chunk_counts):

    presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
    # presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
    presum[0] = 0
    torch.cumsum(count, 0, out=presum[1:])
    final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

    chunk_num = torch.empty([count.numel()], dtype=count.dtype, device=count.device)
    zipflow.ops.rle_chunk_expend_even_128(chunk_counts[:-1], chunk_num)
    zipflow.ops.rle_decode_chunk_even_128(chunk_num, outline, presum[:-1], final_out)
    return final_out

def zipflow_rle_decompress_chunk_even_1024( count, outline, size, chunk_counts):

    presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
    # presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
    presum[0] = 0
    torch.cumsum(count, 0, out=presum[1:])
    final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

    chunk_num = torch.empty([count.numel()], dtype=count.dtype, device=count.device)
    zipflow.ops.rle_chunk_expend_even_1024(chunk_counts[:-1], chunk_num)
    zipflow.ops.rle_decode_chunk_even_1024(chunk_num, outline, presum[:-1], final_out)
    return final_out

def zipflow_rle_decompress_chunk_random_1_3( count, outline, size, chunk_counts):

    presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
    # presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
    presum[0] = 0
    torch.cumsum(count, 0, out=presum[1:])
    final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

    chunk_num = torch.empty([count.numel()], dtype=count.dtype, device=count.device)
    zipflow.ops.rle_chunk_expend_random_1_3(chunk_counts[:-1], chunk_num)
    zipflow.ops.rle_decode_chunk_random_1_3(chunk_num, outline, presum[:-1], final_out)
    return final_out

def zipflow_rle_decompress_chunk_random_1_31( count, outline, size, chunk_counts):

    presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
    # presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
    presum[0] = 0
    torch.cumsum(count, 0, out=presum[1:])
    final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

    chunk_num = torch.empty([count.numel()], dtype=count.dtype, device=count.device)
    zipflow.ops.rle_chunk_expend_random_1_31(chunk_counts[:-1], chunk_num)
    zipflow.ops.rle_decode_chunk_random_1_31(chunk_num, outline, presum[:-1], final_out)
    return final_out

def zipflow_rle_decompress_chunk_random_1_255( count, outline, size, chunk_counts):

    presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
    # presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
    presum[0] = 0
    torch.cumsum(count, 0, out=presum[1:])
    final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

    chunk_num = torch.empty([count.numel()], dtype=count.dtype, device=count.device)
    zipflow.ops.rle_chunk_expend_random_1_255(chunk_counts[:-1], chunk_num)
    zipflow.ops.rle_decode_chunk_random_1_255(chunk_num, outline, presum[:-1], final_out)
    return final_out

def zipflow_rle_decompress_chunk_random_1_2047( count, outline, size, chunk_counts):

    presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
    # presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
    presum[0] = 0
    torch.cumsum(count, 0, out=presum[1:])
    final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

    chunk_num = torch.empty([count.numel()], dtype=count.dtype, device=count.device)
    zipflow.ops.rle_chunk_expend_random_1_2047(chunk_counts[:-1], chunk_num)
    zipflow.ops.rle_decode_chunk_random_1_2047(chunk_num, outline, presum[:-1], final_out)
    return final_out

def zipflow_rle_decompress_chunk_outlier_even1_outlier1024_freq512( count, outline, size, chunk_counts):

    presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
    # presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
    presum[0] = 0
    torch.cumsum(count, 0, out=presum[1:])
    final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

    chunk_num = torch.empty([count.numel()], dtype=count.dtype, device=count.device)
    zipflow.ops.rle_chunk_expend_outlier_even1_outlier1024_freq512(chunk_counts[:-1], chunk_num)
    zipflow.ops.rle_decode_chunk_outlier_even1_outlier1024_freq512(chunk_num, outline, presum[:-1], final_out)
    return final_out

def zipflow_rle_decompress_chunk_outlier_even1_outlier1024_freq128( count, outline, size, chunk_counts):

    presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
    # presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
    presum[0] = 0
    torch.cumsum(count, 0, out=presum[1:])
    final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

    chunk_num = torch.empty([count.numel()], dtype=count.dtype, device=count.device)
    zipflow.ops.rle_chunk_expend_outlier_even1_outlier1024_freq128(chunk_counts[:-1], chunk_num)
    zipflow.ops.rle_decode_chunk_outlier_even1_outlier1024_freq128(chunk_num, outline, presum[:-1], final_out)
    return final_out

def zipflow_rle_decompress_chunk_outlier_even1_outlier1024_freq64( count, outline, size, chunk_counts):

    presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
    # presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
    presum[0] = 0
    torch.cumsum(count, 0, out=presum[1:])
    final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

    chunk_num = torch.empty([count.numel()], dtype=count.dtype, device=count.device)
    zipflow.ops.rle_chunk_expend_outlier_even1_outlier1024_freq64(chunk_counts[:-1], chunk_num)
    zipflow.ops.rle_decode_chunk_outlier_even1_outlier1024_freq64(chunk_num, outline, presum[:-1], final_out)
    return final_out
def zipflow_rle_decompress_chunk_concat_even_2_outlier_even1_outlier1024_freq512( count, outline, size, chunk_counts):

    presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
    # presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
    presum[0] = 0
    torch.cumsum(count, 0, out=presum[1:])
    final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

    chunk_num = torch.empty([count.numel()], dtype=count.dtype, device=count.device)
    zipflow.ops.rle_chunk_expend_concat_even_2_outlier_even1_outlier1024_freq512(chunk_counts[:-1], chunk_num)
    zipflow.ops.rle_decode_chunk_concat_even_2_outlier_even1_outlier1024_freq512(chunk_num, outline, presum[:-1], final_out)
    return final_out

def zipflow_rle_decompress_chunk_concat_random_1_255_outlier_even1_outlier1024_freq512( count, outline, size, chunk_counts):

    presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
    # presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
    presum[0] = 0
    torch.cumsum(count, 0, out=presum[1:])
    final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

    chunk_num = torch.empty([count.numel()], dtype=count.dtype, device=count.device)
    zipflow.ops.rle_chunk_expend_concat_random_1_255_outlier_even1_outlier1024_freq512(chunk_counts[:-1], chunk_num)
    zipflow.ops.rle_decode_chunk_concat_random_1_255_outlier_even1_outlier1024_freq512(chunk_num, outline, presum[:-1], final_out)
    return final_out
def zipflow_rle_decompress_chunk_concat_even_2_random_1_255( count, outline, size, chunk_counts):

    presum = torch.empty([count.numel() + 1], dtype=count.dtype, device=count.device)
    # presum[0] = torch.zeros(1,  dtype=count.dtype, device=zipflow.device())
    presum[0] = 0
    torch.cumsum(count, 0, out=presum[1:])
    final_out = torch.empty([size], dtype=outline.dtype, device=outline.device)

    chunk_num = torch.empty([count.numel()], dtype=count.dtype, device=count.device)
    zipflow.ops.rle_chunk_expend_concat_even_2_random_1_255(chunk_counts[:-1], chunk_num)
    zipflow.ops.rle_decode_chunk_concat_even_2_random_1_255(chunk_num, outline, presum[:-1], final_out)
    return final_out

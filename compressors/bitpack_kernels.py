import torch
import zipflow

zipflow.export(ir='compress_b2[(N / 16)] +=! (data[N] & 3) << ((N % 16)*2)', flags=['type=dump', 'index_type=int64'], inputs=['data=int64[N]', 'compress_b2=int32[M]'])
zipflow.export(ir='compress_b4[(N / 8)] +=! (data[N] & 15) << ((N % 8)*4)',flags=['type=dump', 'index_type=int64'], inputs=['data=int64[N]', 'compress_b4=int32[M]'])
zipflow.export(\
    ir='compress_b1[(N / 32)] +=! (data[N] & 1) << ((N % 32) * 1)',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['data=int64[N]', 'compress_b1=int32[M]']\
)

zipflow.export(\
    ir='compress_b8[(N / 4)] +=! (data[N] & 255) << ((N % 4) * 8)',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['data=int64[N]', 'compress_b8=int32[M]']\
)

zipflow.export(\
    ir='compress_b16[(N / 2)] +=! (data[N] & 65535) << ((N % 2) * 16)',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['data=int64[N]', 'compress_b16=int32[M]']\
)

zipflow.export(\
    ir='compress_b32[N].set(data_1[N] & 4294967295)', \
    flags=['type=dump', 'index_type=int32'],\
    inputs=['data_1=int64[N]', 'compress_b32=int32[N]']\
) 

zipflow.export(\
    ir='decompress_b1[N].set(((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['f_data1=int32[M]', 'decompress_b1=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b2[N].set(((e_data2[N / 16] >> ((N % 16) * 2)) & 3))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['e_data2=int32[M]', 'decompress_b2=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b3[N].set((((e_data2[N / 16] >> ((N % 16) * 2)) & 3) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['e_data2=int32[M]', 'f_data1=int32[M]', 'decompress_b3=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b4[N].set(((d_data4[N / 8] >> ((N % 8) * 4)) & 15))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['d_data4=int32[M]', 'decompress_b4=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b5[N].set((((d_data4[N / 8] >> ((N % 8) * 4)) & 15) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['d_data4=int32[M]', 'f_data1=int32[M]', 'decompress_b5=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b6[N].set((((d_data4[N / 8] >> ((N % 8)*4)) & 15)<<2) + ((e_data2[N / 16] >> ((N % 16)*2)) & 3))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['d_data4=int32[M]','e_data2=int32[M]', 'decompress_b6=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b7[N].set((((d_data4[N / 8] >> ((N % 8) * 4)) & 15) << 3) + (((e_data2[N / 16] >> ((N % 16) * 2)) & 3) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['d_data4=int32[M]', 'e_data2=int32[M]', 'f_data1=int32[M]', 'decompress_b7=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b8[N].set(((c_data8[N / 4] >> ((N % 4) * 8)) & 255))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['c_data8=int32[M]', 'decompress_b8=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b9[N].set((((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['c_data8=int32[M]', 'f_data1=int32[M]', 'decompress_b9=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b10[N].set((((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 2) + ((e_data2[N / 16] >> ((N % 16) * 2)) & 3))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['c_data8=int32[M]', 'e_data2=int32[M]', 'decompress_b10=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b11[N].set((((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 3) + (((e_data2[N / 16] >> ((N % 16) * 2)) & 3) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['c_data8=int32[M]', 'e_data2=int32[M]', 'f_data1=int32[M]', 'decompress_b11=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b12[N].set((((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 4) + ((d_data4[N / 8] >> ((N % 8) * 4)) & 15))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['c_data8=int32[M]', 'd_data4=int32[M]', 'decompress_b12=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b13[N].set((((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 5) + (((d_data4[N / 8] >> ((N % 8) * 4)) & 15) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['c_data8=int32[M]', 'd_data4=int32[M]', 'f_data1=int32[M]', 'decompress_b13=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b14[N].set((((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 6) + (((d_data4[N / 8] >> ((N % 8) * 4)) & 15) << 2) + ((e_data2[N / 16] >> ((N % 16) * 2)) & 3))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['c_data8=int32[M]', 'd_data4=int32[M]', 'e_data2=int32[M]', 'decompress_b14=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b15[N].set((((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 7) + (((d_data4[N / 8] >> ((N % 8) * 4)) & 15) << 3) + (((e_data2[N / 16] >> ((N % 16) * 2)) & 3) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['c_data8=int32[M]', 'd_data4=int32[M]', 'e_data2=int32[M]', 'f_data1=int32[M]', 'decompress_b15=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b16[N].set(((b_data16[N / 2] >> ((N % 2) * 16)) & 65535))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['b_data16=int32[M]', 'decompress_b16=int64[N]'],\
    config='~N~:[32,64,1]'\
)
zipflow.export(\
    ir='decompress_b1[N].set(((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['f_data1=int32[M]', 'decompress_b1=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b2[N].set(((e_data2[N / 16] >> ((N % 16) * 2)) & 3))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['e_data2=int32[M]', 'decompress_b2=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b3[N].set((((e_data2[N / 16] >> ((N % 16) * 2)) & 3) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['e_data2=int32[M]', 'f_data1=int32[M]', 'decompress_b3=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b4[N].set(((d_data4[N / 8] >> ((N % 8) * 4)) & 15))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['d_data4=int32[M]', 'decompress_b4=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b5[N].set((((d_data4[N / 8] >> ((N % 8) * 4)) & 15) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['d_data4=int32[M]', 'f_data1=int32[M]', 'decompress_b5=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b6[N].set((((d_data4[N / 8] >> ((N % 8)*4)) & 15)<<2) + ((e_data2[N / 16] >> ((N % 16)*2)) & 3))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['d_data4=int32[M]','e_data2=int32[M]', 'decompress_b6=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b7[N].set((((d_data4[N / 8] >> ((N % 8) * 4)) & 15) << 3) + (((e_data2[N / 16] >> ((N % 16) * 2)) & 3) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['d_data4=int32[M]', 'e_data2=int32[M]', 'f_data1=int32[M]', 'decompress_b7=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b8[N].set(((c_data8[N / 4] >> ((N % 4) * 8)) & 255))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['c_data8=int32[M]', 'decompress_b8=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b9[N].set((((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['c_data8=int32[M]', 'f_data1=int32[M]', 'decompress_b9=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b10[N].set((((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 2) + ((e_data2[N / 16] >> ((N % 16) * 2)) & 3))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['c_data8=int32[M]', 'e_data2=int32[M]', 'decompress_b10=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b11[N].set((((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 3) + (((e_data2[N / 16] >> ((N % 16) * 2)) & 3) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['c_data8=int32[M]', 'e_data2=int32[M]', 'f_data1=int32[M]', 'decompress_b11=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b12[N].set((((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 4) + ((d_data4[N / 8] >> ((N % 8) * 4)) & 15))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['c_data8=int32[M]', 'd_data4=int32[M]', 'decompress_b12=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b13[N].set((((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 5) + (((d_data4[N / 8] >> ((N % 8) * 4)) & 15) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['c_data8=int32[M]', 'd_data4=int32[M]', 'f_data1=int32[M]', 'decompress_b13=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b14[N].set((((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 6) + (((d_data4[N / 8] >> ((N % 8) * 4)) & 15) << 2) + ((e_data2[N / 16] >> ((N % 16) * 2)) & 3))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['c_data8=int32[M]', 'd_data4=int32[M]', 'e_data2=int32[M]', 'decompress_b14=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b15[N].set((((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 7) + (((d_data4[N / 8] >> ((N % 8) * 4)) & 15) << 3) + (((e_data2[N / 16] >> ((N % 16) * 2)) & 3) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['c_data8=int32[M]', 'd_data4=int32[M]', 'e_data2=int32[M]', 'f_data1=int32[M]', 'decompress_b15=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b16[N].set(((b_data16[N / 2] >> ((N % 2) * 16)) & 65535))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['b_data16=int32[M]', 'decompress_b16=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b17[N].set((((b_data16[N / 2] >> ((N % 2) * 16)) & 65535) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['b_data16=int32[M]', 'f_data1=int32[M]', 'decompress_b17=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b18[N].set((((b_data16[N / 2] >> ((N % 2) * 16)) & 65535) << 2) + ((e_data2[N / 16] >> ((N % 16) * 2)) & 3))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['b_data16=int32[M]', 'e_data2=int32[M]', 'decompress_b18=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b19[N].set((((b_data16[N / 2] >> ((N % 2) * 16)) & 65535) << 3) + (((e_data2[N / 16] >> ((N % 16) * 2)) & 3) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['b_data16=int32[M]', 'e_data2=int32[M]', 'f_data1=int32[M]', 'decompress_b19=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b20[N].set((((b_data16[N / 2] >> ((N % 2) * 16)) & 65535) << 4) + ((d_data4[N / 8] >> ((N % 8) * 4)) & 15))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['b_data16=int32[M]', 'd_data4=int32[M]', 'decompress_b20=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b21[N].set((((b_data16[N / 2] >> ((N % 2) * 16)) & 65535) << 5) + (((d_data4[N / 8] >> ((N % 8) * 4)) & 15) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['b_data16=int32[M]', 'd_data4=int32[M]', 'f_data1=int32[M]', 'decompress_b21=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b22[N].set((((b_data16[N / 2] >> ((N % 2) * 16)) & 65535) << 6) + (((d_data4[N / 8] >> ((N % 8) * 4)) & 15) << 2) + ((e_data2[N / 16] >> ((N % 16) * 2)) & 3))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['b_data16=int32[M]', 'd_data4=int32[M]', 'e_data2=int32[M]', 'decompress_b22=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b23[N].set((((b_data16[N / 2] >> ((N % 2) * 16)) & 65535) << 7) + (((d_data4[N / 8] >> ((N % 8) * 4)) & 15) << 3) + (((e_data2[N / 16] >> ((N % 16) * 2)) & 3) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['b_data16=int32[M]', 'd_data4=int32[M]', 'e_data2=int32[M]', 'f_data1=int32[M]', 'decompress_b23=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b24[N].set((((b_data16[N / 2] >> ((N % 2) * 16)) & 65535) << 8) + ((c_data8[N / 4] >> ((N % 4) * 8)) & 255))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['b_data16=int32[M]', 'c_data8=int32[M]', 'decompress_b24=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b25[N].set((((b_data16[N / 2] >> ((N % 2) * 16)) & 65535) << 9) + (((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['b_data16=int32[M]', 'c_data8=int32[M]', 'f_data1=int32[M]', 'decompress_b25=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b26[N].set((((b_data16[N / 2] >> ((N % 2) * 16)) & 65535) << 10) + (((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 2) + ((e_data2[N / 16] >> ((N % 16) * 2)) & 3))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['b_data16=int32[M]', 'c_data8=int32[M]', 'e_data2=int32[M]', 'decompress_b26=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b27[N].set((((b_data16[N / 2] >> ((N % 2) * 16)) & 65535) << 11) + (((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 3) + (((e_data2[N / 16] >> ((N % 16) * 2)) & 3) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['b_data16=int32[M]', 'c_data8=int32[M]', 'e_data2=int32[M]', 'f_data1=int32[M]', 'decompress_b27=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b28[N].set((((b_data16[N / 2] >> ((N % 2) * 16)) & 65535) << 12) + (((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 4) + ((d_data4[N / 8] >> ((N % 8) * 4)) & 15))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['b_data16=int32[M]', 'c_data8=int32[M]', 'd_data4=int32[M]', 'decompress_b28=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b29[N].set((((b_data16[N / 2] >> ((N % 2) * 16)) & 65535) << 13) + (((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 5) + (((d_data4[N / 8] >> ((N % 8) * 4)) & 15) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['b_data16=int32[M]', 'c_data8=int32[M]', 'd_data4=int32[M]', 'f_data1=int32[M]', 'decompress_b29=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b30[N].set((((b_data16[N / 2] >> ((N % 2) * 16)) & 65535) << 14) + (((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 6) + (((d_data4[N / 8] >> ((N % 8) * 4)) & 15) << 2) + ((e_data2[N / 16] >> ((N % 16) * 2)) & 3))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['b_data16=int32[M]', 'c_data8=int32[M]', 'd_data4=int32[M]', 'e_data2=int32[M]', 'decompress_b30=int64[N]'],\
    config='~N~:[32,64,1]'\
)

zipflow.export(\
    ir='decompress_b31[N].set((((b_data16[N / 2] >> ((N % 2) * 16)) & 65535) << 15) + (((c_data8[N / 4] >> ((N % 4) * 8)) & 255) << 7) + (((d_data4[N / 8] >> ((N % 8) * 4)) & 15) << 3) + (((e_data2[N / 16] >> ((N % 16) * 2)) & 3) << 1) + ((f_data1[N / 32] >> ((N % 32) * 1)) & 1))',\
    flags=['type=dump', 'index_type=int64'],\
    inputs=['b_data16=int32[M]', 'c_data8=int32[M]', 'd_data4=int32[M]', 'e_data2=int32[M]', 'f_data1=int32[M]', 'decompress_b31=int64[N]'],\
    config='~N~:[32,64,1]'\
)
zipflow.export(
	ir='decompress_b32[N].set(a_data32[N] +((a_data32[N] >> 31) & 1).int64() * ((1 << 32)))',
	# ir='decompress_b32[N].set(a_data32[N] + ((a_data32[N] >> 31) & 1) * (1<< 12) )',
	flags=['type=dump'],
	inputs=['a_data32=int32[M]', 'decompress_b32=int64[N]'],
	config='~N~:[32,64,1]'
)

def compress_bit1(data):
	x = data.to(zipflow.device())
	out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b1(x, out1)
	return out1, data.numel()

def compress_bit2(data):
	x = data.to(zipflow.device())
	out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b2(x, out2)
	return out2, data.numel()

def compress_bit3(data):
	x = data.to(zipflow.device())
	out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b1(x, out1)
	x = x >> 1
	out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b2(x, out2)
	return torch.cat([out2, out1], 0), data.numel()

def compress_bit4(data):
	x = data.to(zipflow.device())
	out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b4(x, out4)
	return out4, data.numel()

def compress_bit5(data):
	x = data.to(zipflow.device())
	out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b1(x, out1)
	x = x >> 1
	out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b4(x, out4)
	return torch.cat([out4, out1], 0), data.numel()

def compress_bit6(data):
	x = data.to(zipflow.device())
	out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b2(x, out2)
	x = x >> 2
	out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b4(x, out4)
	return torch.cat([out4, out2], 0), data.numel()

def compress_bit7(data):
	x = data.to(zipflow.device())
	out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b1(x, out1)
	x2 = x >> 1
	out2 = torch.zeros([(x2.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b2(x2, out2)
	x4 = x >> 3
	out4 = torch.zeros([(x4.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b4(x4, out4)
	return torch.cat([out4, out2, out1], 0), data.numel()

def compress_bit8(data):
	x = data.to(zipflow.device())
	out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b8(x, out8)
	return out8, data.numel()

def compress_bit9(data):
	x = data.to(zipflow.device())
	out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b1(x, out1)
	x = x >> 1
	out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b8(x, out8)
	return torch.cat([out8, out1], 0), data.numel()

def compress_bit10(data):
	x = data.to(zipflow.device())
	out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b2(x, out2)
	x = x >> 2
	out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b8(x, out8)
	return torch.cat([out8, out2], 0), data.numel()

def compress_bit11(data):
	x = data.to(zipflow.device())
	out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b1(x, out1)
	x = x >> 1
	out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b2(x, out2)
	x = x >> 2
	out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b8(x, out8)
	return torch.cat([out8, out2, out1], 0), data.numel()

def compress_bit12(data):
	x = data.to(zipflow.device())
	out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b4(x, out4)
	x = x >> 4
	out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b8(x, out8)
	return torch.cat([out8, out4], 0), data.numel()

def compress_bit13(data):
	x = data.to(zipflow.device())
	out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b1(x, out1)
	x = x >> 1
	out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b4(x, out4)
	x = x >> 4
	out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b8(x, out8)
	return torch.cat([out8, out4, out1], 0), data.numel()

def compress_bit14(data):
	x = data.to(zipflow.device())
	out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b2(x, out2)
	x = x >> 2
	out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b4(x, out4)
	x = x >> 4
	out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b8(x, out8)
	return torch.cat([out8, out4, out2], 0), data.numel()

def compress_bit15(data):
	x = data.to(zipflow.device())
	out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b1(x, out1)
	x = x >> 1
	out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b2(x, out2)
	x = x >> 2
	out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b4(x, out4)
	x = x >> 4
	out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b8(x, out8)
	return torch.cat([out8, out4, out2, out1], 0), data.numel()

def compress_bit16(data):
	x = data.to(zipflow.device())
	out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b16(x, out16)
	return out16, data.numel()
def compress_bit17(data):
	x = data.to(zipflow.device())
	out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b1(x, out1)
	x = x >> 1
	out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b16(x, out16)
	return torch.cat([out16, out1], 0), data.numel()

def compress_bit18(data):
	x = data.to(zipflow.device())
	out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b2(x, out2)
	x = x >> 2
	out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b16(x, out16)
	return torch.cat([out16, out2], 0), data.numel()

def compress_bit19(data):
	x = data.to(zipflow.device())
	out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b1(x, out1)
	x = x >> 1
	out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b2(x, out2)
	x = x >> 2
	out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b16(x, out16)
	return torch.cat([out16, out2, out1], 0), data.numel()

def compress_bit20(data):
	x = data.to(zipflow.device())
	out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b4(x, out4)
	x = x >> 4
	out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b16(x, out16)
	return torch.cat([out16, out4], 0), data.numel()

def compress_bit21(data):
	x = data.to(zipflow.device())
	out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b1(x, out1)
	x = x >> 1
	out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b4(x, out4)
	x = x >> 4
	out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b16(x, out16)
	return torch.cat([out16, out4, out1], 0), data.numel()

def compress_bit22(data):
	x = data.to(zipflow.device())
	out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b2(x, out2)
	x = x >> 2
	out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b4(x, out4)
	x = x >> 4
	out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b16(x, out16)
	return torch.cat([out16, out4, out2], 0), data.numel()

def compress_bit23(data):
	x = data.to(zipflow.device())
	out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b1(x, out1)
	x = x >> 1
	out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b2(x, out2)
	x = x >> 2
	out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b4(x, out4)
	x = x >> 4
	out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b16(x, out16)
	return torch.cat([out16, out4, out2, out1], 0), data.numel()

def compress_bit24(data):
	x = data.to(zipflow.device())
	out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b8(x, out8)
	x = x >> 8
	out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b16(x, out16)
	return torch.cat([out16, out8], 0), data.numel()

def compress_bit25(data):
	x = data.to(zipflow.device())
	out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b1(x, out1)
	x = x >> 1
	out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b8(x, out8)
	x = x >> 8
	out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b16(x, out16)
	return torch.cat([out16, out8, out1], 0), data.numel()

def compress_bit26(data):
	x = data.to(zipflow.device())
	out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b2(x, out2)
	x = x >> 2
	out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b8(x, out8)
	x = x >> 8
	out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b16(x, out16)
	return torch.cat([out16, out8, out2], 0), data.numel()

def compress_bit27(data):
	x = data.to(zipflow.device())
	out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b1(x, out1)
	x = x >> 1
	out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b2(x, out2)
	x = x >> 2
	out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b8(x, out8)
	x = x >> 8
	out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b16(x, out16)
	return torch.cat([out16, out8, out2, out1], 0), data.numel()

def compress_bit28(data):
	x = data.to(zipflow.device())
	out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b4(x, out4)
	x = x >> 4
	out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b8(x, out8)
	x = x >> 8
	out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b16(x, out16)
	return torch.cat([out16, out8, out4], 0), data.numel()

def compress_bit29(data):
	x = data.to(zipflow.device())
	out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b1(x, out1)
	x = x >> 1
	out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b4(x, out4)
	x = x >> 4
	out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b8(x, out8)
	x = x >> 8
	out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b16(x, out16)
	return torch.cat([out16, out8, out4, out1], 0), data.numel()

def compress_bit30(data):
	x = data.to(zipflow.device())
	out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b2(x, out2)
	x = x >> 2
	out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b4(x, out4)
	x = x >> 4
	out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b8(x, out8)
	x = x >> 8
	out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b16(x, out16)
	return torch.cat([out16, out8, out4, out2], 0), data.numel()

def compress_bit31(data):
	x = data.to(zipflow.device())
	out1 = torch.zeros([(x.numel() + 31) // 32], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b1(x, out1)
	x = x >> 1
	out2 = torch.zeros([(x.numel() + 15) // 16], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b2(x, out2)
	x = x >> 2
	out4 = torch.zeros([(x.numel() + 7) // 8], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b4(x, out4)
	x = x >> 4
	out8 = torch.zeros([(x.numel() + 3) // 4], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b8(x, out8)
	x = x >> 8
	out16 = torch.zeros([(x.numel() + 1) // 2], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b16(x, out16)
	return torch.cat([out16, out8, out4, out2, out1], 0), data.numel()\


def compress_bit32(data):
	x = data.to(zipflow.device())
	out32 = torch.zeros([x.numel()], dtype=torch.int32, device=zipflow.device())
	zipflow.ops.compress_b32(x, out32)
	return out32, data.numel()

# ======================
# DECOMPRESS FUNCTIONS
# ======================

def decompress_bit1(data, original_size):
	out1 = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	zipflow.ops.decompress_b1(data, out1)
	return out1

def decompress_bit2(data, original_size):
	out2 = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	zipflow.ops.decompress_b2(data, out2)
	return out2

def decompress_bit3(data, original_size):
	offset2 = (original_size + 15) // 16
	data2 = data[:offset2]
	data1 = data[offset2:]
	out3 = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	zipflow.ops.decompress_b3(data2, data1, out3)
	return out3

def decompress_bit4(data, original_size):
	out4 = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	zipflow.ops.decompress_b4(data, out4)
	return out4

def decompress_bit5(data, original_size):
	offset4 = (original_size + 7) // 8
	data4 = data[:offset4]
	data1 = data[offset4:]
	out5 = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	zipflow.ops.decompress_b5(data4, data1, out5)
	return out5

def decompress_bit6(data, original_size):
	out6 = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	data4 = data[:((original_size + 7) // 8)]
	data2 = data[((original_size + 7) // 8):]
	zipflow.ops.decompress_b6(data4, data2, out6)
	return out6

def decompress_bit7(data, original_size):
	out7 = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset4 = (original_size + 7) // 8
	offset2 = offset4 + (original_size + 15) // 16
	data4 = data[:offset4]
	data2 = data[offset4:offset2]
	data1 = data[offset2:]
	zipflow.ops.decompress_b7(data4, data2, data1, out7)
	return out7

def decompress_bit8(data, original_size):
	out8 = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	zipflow.ops.decompress_b8(data, out8)
	return out8


def decompress_bit9(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset8 = (original_size + 3) // 4
	data8 = data[:offset8]
	data1 = data[offset8:]
	zipflow.ops.decompress_b9(data8, data1, out)
	return out

def decompress_bit10(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset8 = (original_size + 3) // 4
	data8 = data[:offset8]
	data2 = data[offset8:]
	zipflow.ops.decompress_b10(data8, data2, out)
	return out

def decompress_bit11(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset8 = (original_size + 3) // 4
	offset2 = offset8 + (original_size + 15) // 16
	data8 = data[:offset8]
	data2 = data[offset8:offset2]
	data1 = data[offset2:]
	zipflow.ops.decompress_b11(data8, data2, data1, out)
	return out

def decompress_bit12(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset8 = (original_size + 3) // 4
	data8 = data[:offset8]
	data4 = data[offset8:]
	zipflow.ops.decompress_b12(data8, data4, out)
	return out

def decompress_bit13(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset8 = (original_size + 3) // 4
	offset4 = offset8 + (original_size + 7) // 8
	data8 = data[:offset8]
	data4 = data[offset8:offset4]
	data1 = data[offset4:]
	zipflow.ops.decompress_b13(data8, data4, data1, out)
	return out

def decompress_bit14(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset8 = (original_size + 3) // 4
	offset4 = offset8 + (original_size + 7) // 8
	offset2 = offset4 + (original_size + 15) // 16
	data8 = data[:offset8]
	data4 = data[offset8:offset4]
	data2 = data[offset4:offset2]
	zipflow.ops.decompress_b14(data8, data4, data2, out)
	return out

def decompress_bit15(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset8 = (original_size + 3) // 4
	offset4 = offset8 + (original_size + 7) // 8
	offset2 = offset4 + (original_size + 15) // 16
	offset1 = offset2 + (original_size + 31) // 32
	data8 = data[:offset8]
	data4 = data[offset8:offset4]
	data2 = data[offset4:offset2]
	data1 = data[offset2:]
	zipflow.ops.decompress_b15(data8, data4, data2, data1, out)
	return out

def decompress_bit16(data, original_size):
	out16 = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	zipflow.ops.decompress_b16(data, out16)
	return out16

def decompress_bit17(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset16 = (original_size + 1) // 2
	data16 = data[:offset16]
	data1 = data[offset16:]
	zipflow.ops.decompress_b17(data16, data1, out)
	return out

def decompress_bit18(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset16 = (original_size + 1) // 2
	data16 = data[:offset16]
	data2 = data[offset16:]
	zipflow.ops.decompress_b18(data16, data2, out)
	return out

def decompress_bit19(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset16 = (original_size + 1) // 2
	offset2 = offset16 + (original_size + 15) // 16
	data16 = data[:offset16]
	data2 = data[offset16:offset2]
	data1 = data[offset2:]
	zipflow.ops.decompress_b19(data16, data2, data1, out)
	return out

def decompress_bit20(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset16 = (original_size + 1) // 2
	data16 = data[:offset16]
	data4 = data[offset16:]
	zipflow.ops.decompress_b20(data16, data4, out)
	return out

def decompress_bit21(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset16 = (original_size + 1) // 2
	offset4 = offset16 + (original_size + 7) // 8
	data16 = data[:offset16]
	data4 = data[offset16:offset4]
	data1 = data[offset4:]
	zipflow.ops.decompress_b21(data16, data4, data1, out)
	return out

def decompress_bit22(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset16 = (original_size + 1) // 2
	offset4 = offset16 + (original_size + 7) // 8
	offset2 = offset4 + (original_size + 15) // 16
	data16 = data[:offset16]
	data4 = data[offset16:offset4]
	data2 = data[offset4:offset2]
	zipflow.ops.decompress_b22(data16, data4, data2, out)
	return out

def decompress_bit23(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset16 = (original_size + 1) // 2
	offset4 = offset16 + (original_size + 7) // 8
	offset2 = offset4 + (original_size + 15) // 16
	offset1 = offset2 + (original_size + 31) // 32
	data16 = data[:offset16]
	data4 = data[offset16:offset4]
	data2 = data[offset4:offset2]
	data1 = data[offset2:]
	zipflow.ops.decompress_b23(data16, data4, data2, data1, out)
	return out

def decompress_bit24(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset16 = (original_size + 1) // 2
	data16 = data[:offset16]
	data8 = data[offset16:]
	zipflow.ops.decompress_b24(data16, data8, out)
	return out

def decompress_bit25(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset16 = (original_size + 1) // 2
	offset8 = offset16 + (original_size + 3) // 4
	data16 = data[:offset16]
	data8 = data[offset16:offset8]
	data1 = data[offset8:]
	zipflow.ops.decompress_b25(data16, data8, data1, out)
	return out

def decompress_bit26(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset16 = (original_size + 1) // 2
	offset8 = offset16 + (original_size + 3) // 4
	offset2 = offset8 + (original_size + 15) // 16
	data16 = data[:offset16]
	data8 = data[offset16:offset8]
	data2 = data[offset8:offset2]
	zipflow.ops.decompress_b26(data16, data8, data2, out)
	return out

def decompress_bit27(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset16 = (original_size + 1) // 2
	offset8 = offset16 + (original_size + 3) // 4
	offset2 = offset8 + (original_size + 15) // 16
	offset1 = offset2 + (original_size + 31) // 32
	data16 = data[:offset16]
	data8 = data[offset16:offset8]
	data2 = data[offset8:offset2]
	data1 = data[offset2:]
	zipflow.ops.decompress_b27(data16, data8, data2, data1, out)
	return out

def decompress_bit28(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset16 = (original_size + 1) // 2
	offset8 = offset16 + (original_size + 3) // 4
	offset4 = offset8 + (original_size + 7) // 8
	data16 = data[:offset16]
	data8 = data[offset16:offset8]
	data4 = data[offset8:offset4]
	zipflow.ops.decompress_b28(data16, data8, data4, out)
	return out

def decompress_bit29(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset16 = (original_size + 1) // 2
	offset8 = offset16 + (original_size + 3) // 4
	offset4 = offset8 + (original_size + 7) // 8
	offset1 = offset4 + (original_size + 31) // 32
	data16 = data[:offset16]
	data8 = data[offset16:offset8]
	data4 = data[offset8:offset4]
	data1 = data[offset4:]
	zipflow.ops.decompress_b29(data16, data8, data4, data1, out)
	return out

def decompress_bit30(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset16 = (original_size + 1) // 2
	offset8 = offset16 + (original_size + 3) // 4
	offset4 = offset8 + (original_size + 7) // 8
	offset2 = offset4 + (original_size + 15) // 16
	data16 = data[:offset16]
	data8 = data[offset16:offset8]
	data4 = data[offset8:offset4]
	data2 = data[offset4:offset2]
	zipflow.ops.decompress_b30(data16, data8, data4, data2, out)
	return out

def decompress_bit31(data, original_size, return_value=False):
	out = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	offset16 = (original_size + 1) // 2
	offset8 = offset16 + (original_size + 3) // 4
	offset4 = offset8 + (original_size + 7) // 8
	offset2 = offset4 + (original_size + 15) // 16
	offset1 = offset2 + (original_size + 31) // 32
	data16 = data[:offset16]
	data8 = data[offset16:offset8]
	data4 = data[offset8:offset4]
	data2 = data[offset4:offset2]
	data1 = data[offset2:]
	zipflow.ops.decompress_b31(data16, data8, data4, data2, data1, out)
	return out

def decompress_bit32(data, original_size):
	out32 = torch.empty([original_size], dtype=torch.int64, device=zipflow.device())
	zipflow.ops.decompress_b32(data, out32)
	return out32

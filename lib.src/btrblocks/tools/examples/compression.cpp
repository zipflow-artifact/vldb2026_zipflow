// ------------------------------------------------------------------------------
// Simple Example: Compress Columns with btrblocks
// ------------------------------------------------------------------------------
#include "btrblocks.hpp"
#include "common/Log.hpp"
#include "storage/MMapVector.hpp"
#include "storage/Relation.hpp"
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include "cnpy.h"
#include "scheme/SchemePool.hpp"


// ------------------------------------------------------------------------------
template<typename T>
btrblocks::Vector<T> generateData(size_t size, size_t unique, size_t runlength, int seed = 42) {
    btrblocks::Vector<T> data(size);
    std::mt19937 gen(seed);
    for (auto i = 0u; i < size - runlength; ++i) {
        auto number = static_cast<T>(gen() % unique);
        for (auto j = 0u; j != runlength; ++j,++i) {
            data[i] = number;
        }
    }

    return data;
}

btrblocks::Vector<double> read_npy_file_dbls(const std::string& file_path) {
    cnpy::NpyArray arr = cnpy::npy_load(file_path);
    double* data = arr.data<double>();
    size_t size = arr.shape[0];
    size = 640000;
    btrblocks::Vector<double> vec(size);
    for (size_t i = 0; i < size; i++) {
        vec[i] = data[i];
    }
    for (int i = 0; i< 10 ; i++) {
        std::cout << data[i] << std::endl;
    }
    return vec;
}



btrblocks::Vector<int32_t> read_npy_file_int(const std::string& file_path) {
    cnpy::NpyArray arr = cnpy::npy_load(file_path);
    int64_t* data = arr.data<int64_t>();
    size_t size = arr.shape[0];
    size = 640000;
    btrblocks::Vector<int64_t> vec(size);
    for (size_t i = 0; i < size; i++) {
        vec[i] = data[i];
    }
    for (int i = 0; i< 10 ; i++) {
        std::cout << data[i] << std::endl;
    }


    btrblocks::Vector<int32_t> vec32(size);
    for (size_t i = 0; i < size; i++) {
        vec32[i] = data[i];
    }
    return vec32;
}

btrblocks::Vector<int32_t> read_npy_file_int8(const std::string& file_path) {
    cnpy::NpyArray arr = cnpy::npy_load(file_path);
    int8_t* data = arr.data<int8_t>();
    size_t size = arr.shape[0];
    // size = 640000;
    btrblocks::Vector<int8_t> vec(size);
    for (size_t i = 0; i < size; i++) {
        vec[i] = data[i];
    }
    for (int i = 0; i< 10 ; i++) {
        std::cout << data[i] << std::endl;
    }


    btrblocks::Vector<int32_t> vec32(size);
    for (size_t i = 0; i < size; i++) {
        vec32[i] = (data[i]);
    }
    return vec32;
}
void read_npy_file_str(const std::string& file_path) {
    cnpy::NpyArray arr = cnpy::npy_load(file_path);
    uint8_t* data = arr.data<uint8_t>();
    size_t size = arr.shape[0];
    // size = 640000;
    std::vector<btrblocks::STRING> vec(size);
    for (size_t i = 0; i < size; i++) {
        for (size_t j = 0; j < arr.shape[1]; j++) {
            // // vec[i] = data[i * arr.shape[1] + j];
            // if (data[i * arr.shape[1] + j] != 32) {
            //     vec[i].push_back(65);
            // }else{
            vec[i].push_back(data[i * arr.shape[1] + j]);
            // }
            // vec[i].push_back(65);
        }
        // vec_out[i] = std::string_view(vec[i]);
    }
    for (int i = 0; i< 10 ; i++) {
        std::cout << vec[i] << std::endl;
    }

    // vector<STRING> strings;
    std::vector<btrblocks::BITMAP> bitmap = std::vector<btrblocks::BITMAP>(size, 1);
    btrblocks::writeBinary(TEST_DATASET("./str_binary2.string"), vec);
    btrblocks::writeBinary(TEST_DATASET("./str_binary2.bitmap"), bitmap);
    std::cout << "done" << std::endl;
    // btrblocks::writeBinary("./str_binary1.bin", vec);
    // btrblocks::Vector<std::string_view> vec_out("/mnt/sql_nfs/sf100/O_COMMENT_full.npy");
    // btrblocks::Vector<btrblocks::str> vecx("./str_binary1.bin");
    // vecx.readBinary("./str_binary.bin");
    return;
}


// ------------------------------------------------------------------------------
template <typename T>
bool validateData(size_t size, T* input, T* output) {
    for (auto i = 0u; i != size; ++i) {
        if (input[i] != output[i]) {
            std::cout << "value @" << i << " does not match; in " << input[i] << " vs out"
                      << output[i] << std::endl;
            return false;
        }
    }
    return true;
}
// ------------------------------------------------------------------------------
int main(int argc, char *argv[]) {
    using namespace btrblocks;
    // required before interacting with btrblocks
    // the passed function is optional and can be used to modify the
    // configuration before BtrBlocks initializes itself
    BtrBlocksConfig::configure([&](BtrBlocksConfig &config){
        if (argc > 1) {
            auto max_depth  = std::atoi(argv[1]);
            std::cout << "setting max cascade depth to " << max_depth << std::endl;
            config.integers.max_cascade_depth = max_depth;
            config.doubles.max_cascade_depth = max_depth;
            config.strings.max_cascade_depth = max_depth;
        }
        config.doubles.schemes.enable(DoubleSchemeType::DOUBLE_BP);
    });
    SchemePool::available_schemes = make_unique<SchemesCollection>();
    // If compiled with BTR_FLAG_LOGGING (cmake -DWITH_LOGGING=ON ..),
    // this will set the log level to info; otherwise, it is a no-op.
    // For even more info, set it to 'debug'.
    Log::set_level(Log::level::info);

    // -------------------------------------------------------------------------------------
    // compression
    // -------------------------------------------------------------------------------------


    Relation to_compress;
    // to_compress.addColumn({"ints", generateData<int32_t>(size, unique, runlength, 42)});
    // to_compress.addColumn({"dbls", generateData<double>(size, unique, runlength, 69)});

    // doubles
    // std::string file_path = "/mnt/sql_nfs/sf100/L_EXTENDEDPRICE.npy";
    // to_compress.addColumn( {"dbls" , read_npy_file_dbls(file_path)});

    // integers
    // std::string file_path = "/mnt/sql_nfs/sf100/L_QUANTITY.npy";
    // to_compress.addColumn( {"ints" , read_npy_file_int(file_path)});
    
    // int8 integers
    std::string file_path = "/mnt/sql_nfs/sf100/L_SHIPMODE.npy";
    std::cout << argv[3] << std::endl;
    int tp = std::atoi(argv[3]);
    if (tp == 1){
        std::cout << argv[3] << std::endl;
        to_compress.addColumn( {"ints" , read_npy_file_int8(argv[2])});
    }else if (tp == 2){
        to_compress.addColumn( {"ints" , read_npy_file_int(argv[2])});
    }else if (tp == 3){
        to_compress.addColumn( {"dbls" , read_npy_file_dbls(argv[2])});
    }


    // string store
    std::string asdf = "/mnt/sql_nfs/sf100/O_COMMENT_full.npy";
    // std::string asdf = "/mnt/sql_nfs/sf100/S_COMMENT_dict.npy";
    // read_npy_file_str(asdf);

    // std::string file_path = "/mnt/sql_nfs/sf100/S_COMMENT_dict.npy";
    // to_compress.addColumn({"strs", read_npy_file_str(file_path)});
    // to_compress.addColumn("./test-dataset/str_binary2.string");

    // size_t size = data.size();



    // usually we would split up the data into multiple chunks here using Relation::getRanges
    // and then compress each one individually (in parallel).
    // Here, we just compress the whole column at once.
    Range range(0, to_compress.tuple_count);
    Chunk input = to_compress.getChunk({range}, 0);
    Datablock compressor(to_compress);

    // allocate some memory for the output; if this is passed as null,
    // the compressor will allocate the memory itself, estimating required space
    // passing too little memory here can lead to a crash/UB; memory bounds are not checked.
    std::unique_ptr<uint8_t[]> output(new uint8_t[input.tuple_count * sizeof(double) * 2]);

    // compress the data; return value contains some statistics about the
    // overall compression, used schemes and individual columns
    auto stats = compressor.compress(input, output);

    // compile with BTR_FLAG_LOGGING (cmake -DWITH_LOGGING=ON ..) to
    // get more insights into the compression process
    // the
    std::cout << "Stats:" <<  std::endl
        << "- input size " << input.size_bytes() << std::endl
        << "- output size " << stats.total_data_size << std::endl
        << "- compression ratio " << stats.compression_ratio << std::endl
        ;

    double compratio = 1;
    if (tp == 1){
        compratio = 1/ (stats.compression_ratio/4);
    }else if (tp == 2){
        compratio = (1/ (stats.compression_ratio))/2;
    }else if (tp == 3){
        compratio = 1/ (stats.compression_ratio);
    }

    FILE *f = fopen("./log.txt", "ab");
    if (f == NULL)
    {
        printf("Error opening file!\n");
        exit(1);
    }

    /* print some text */
    const char *text = "Write this to the file";
    fprintf(f, argv[2]);
    fprintf(f, " | %f \n",compratio);

    fclose(f);
    // -------------------------------------------------------------------------------------
    // decompression
    // -------------------------------------------------------------------------------------
    // Chunk decompressed = compressor.decompress(output);

    // // check if the decompressed data is the same as the original data
    // bool check;
    // for (auto col = 0u; col != to_compress.columns.size(); ++col) {
    //     auto& orig = input.columns[col];
    //     auto& decomp = decompressed.columns[col];
    //     switch (to_compress.columns[col].type) {
    //         case ColumnType::INTEGER:
    //           check = validateData(size, reinterpret_cast<int32_t*>(orig.get()),
    //                                reinterpret_cast<int32_t*>(decomp.get()));
    //           break;
    //         case ColumnType::DOUBLE:
    //           check = validateData(size, reinterpret_cast<double*>(orig.get()),
    //                                reinterpret_cast<double*>(decomp.get()));
    //           break;
    //         default:
    //           UNREACHABLE();
    //     }
    // }
    // std::cout << (check ? "decompressed data matches original data" : "decompressed data does not match original data") << std::endl;
    // return !check;
}
// ------------------------------------------------------------------------------

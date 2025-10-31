#include <random>
#include <assert.h>
#include <iostream>
#include <map>

#include "nvcomp/lz4.hpp"
#include "nvcomp/bitcomp.hpp"
#include "nvcomp.hpp"
#include "nvcomp/nvcompManagerFactory.hpp"
#include "util.h"


#include <fstream>
#include <vector>
/* 
  To build, execute
  
  mkdir build
  cd build
  cmake -DBUILD_EXAMPLES=ON ..
  make -j

  To execute, 
  bin/high_level_quickstart_example
*/

using namespace nvcomp;


std::pair<float, float> comp_decomp_with_single_alg(std::string algorithm , uint8_t* device_input_ptrs, const size_t input_buffer_len, const nvcompType_t data_type)
{
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  const int chunk_size = 1 << 16;
  cudaEvent_t start, stop;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  float throughput, compression_ratio;
  bool is_equal;

  // We are introducing a scope, so that nvcomp_manager is destructed
  // before we destroy the stream.
  {
    uint8_t* comp_buffer;
    uint8_t* res_decomp_buffer;
    size_t compressed_size;


    if(algorithm == "lz4"){
      nvcompBatchedLZ4Opts_t format_opts{NVCOMP_TYPE_CHAR};
      LZ4Manager nvcomp_manager{chunk_size, format_opts, stream};
      CompressionConfig comp_config = nvcomp_manager.configure_compression(input_buffer_len);

      CUDA_CHECK(cudaMalloc(&comp_buffer, comp_config.max_compressed_buffer_size));
      
      try {
        nvcomp_manager.compress(device_input_ptrs, comp_buffer, comp_config);
      } catch (const std::exception& e) {
        CUDA_CHECK(cudaFree(comp_buffer));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return std::make_pair(0, 0);
      }

      DecompressionConfig decomp_config = nvcomp_manager.configure_decompression(comp_buffer);
      CUDA_CHECK(cudaMalloc(&res_decomp_buffer, decomp_config.decomp_data_size));
      CUDA_CHECK(cudaEventRecord(start, stream));
      try {
        nvcomp_manager.decompress(res_decomp_buffer, comp_buffer, decomp_config);
      } catch (const std::exception& e) {
        CUDA_CHECK(cudaFree(comp_buffer));
        CUDA_CHECK(cudaFree(res_decomp_buffer));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return std::make_pair(0, 0);
      }
      CUDA_CHECK(cudaEventRecord(stop, stream));

      compressed_size = nvcomp_manager.get_compressed_output_size(comp_buffer);
    }else if(algorithm == "bitcomp"){
      nvcompBatchedBitcompFormatOpts format_opts{1,data_type};
      BitcompManager nvcomp_manager{chunk_size, format_opts, stream};
      CompressionConfig comp_config = nvcomp_manager.configure_compression(input_buffer_len);

      CUDA_CHECK(cudaMalloc(&comp_buffer, comp_config.max_compressed_buffer_size));
      
      try {
        nvcomp_manager.compress(device_input_ptrs, comp_buffer, comp_config);
      } catch (const std::exception& e) {
        CUDA_CHECK(cudaFree(comp_buffer));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return std::make_pair(0, 0);
      }
      DecompressionConfig decomp_config = nvcomp_manager.configure_decompression(comp_buffer);
      CUDA_CHECK(cudaMalloc(&res_decomp_buffer, decomp_config.decomp_data_size));
      try {
        CUDA_CHECK(cudaEventRecord(start, stream));
        nvcomp_manager.decompress(res_decomp_buffer, comp_buffer, decomp_config);
        CUDA_CHECK(cudaEventRecord(stop, stream));
      } catch (const std::exception& e) {
        CUDA_CHECK(cudaFree(comp_buffer));
        CUDA_CHECK(cudaFree(res_decomp_buffer));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return std::make_pair(0, 0);
      }

      compressed_size = nvcomp_manager.get_compressed_output_size(comp_buffer);
    }else if(algorithm == "zstd"){
      nvcompBatchedZstdOpts_t format_opts{0};
      ZstdManager nvcomp_manager{chunk_size, format_opts, stream};
      CompressionConfig comp_config = nvcomp_manager.configure_compression(input_buffer_len);

      CUDA_CHECK(cudaMalloc(&comp_buffer, comp_config.max_compressed_buffer_size));

      try {
        nvcomp_manager.compress(device_input_ptrs, comp_buffer, comp_config);
      } catch (const std::exception& e) {
        CUDA_CHECK(cudaFree(comp_buffer));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return std::make_pair(0, 0);
      }
      DecompressionConfig decomp_config = nvcomp_manager.configure_decompression(comp_buffer);
      CUDA_CHECK(cudaMalloc(&res_decomp_buffer, decomp_config.decomp_data_size));
      CUDA_CHECK(cudaEventRecord(start, stream));

      try {
        nvcomp_manager.decompress(res_decomp_buffer, comp_buffer, decomp_config);
      } catch (const std::exception& e) {
        CUDA_CHECK(cudaFree(comp_buffer));
        CUDA_CHECK(cudaFree(res_decomp_buffer));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return std::make_pair(0, 0);
      }
      compressed_size = nvcomp_manager.get_compressed_output_size(comp_buffer);
      CUDA_CHECK(cudaEventRecord(stop, stream));
      compressed_size = nvcomp_manager.get_compressed_output_size(comp_buffer);
    }else if(algorithm == "snappy"){
      nvcompBatchedSnappyOpts_t format_opts{0};
      SnappyManager nvcomp_manager{chunk_size, format_opts, stream};
      CompressionConfig comp_config = nvcomp_manager.configure_compression(input_buffer_len);

      CUDA_CHECK(cudaMalloc(&comp_buffer, comp_config.max_compressed_buffer_size));
      
      try {
        nvcomp_manager.compress(device_input_ptrs, comp_buffer, comp_config);
      } catch (const std::exception& e) {
        CUDA_CHECK(cudaFree(comp_buffer));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return std::make_pair(0, 0);
      }
      DecompressionConfig decomp_config = nvcomp_manager.configure_decompression(comp_buffer);
      CUDA_CHECK(cudaMalloc(&res_decomp_buffer, decomp_config.decomp_data_size));
      CUDA_CHECK(cudaEventRecord(start, stream));

      try {
        nvcomp_manager.decompress(res_decomp_buffer, comp_buffer, decomp_config);
      } catch (const std::exception& e) {
        CUDA_CHECK(cudaFree(comp_buffer));
        CUDA_CHECK(cudaFree(res_decomp_buffer));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return std::make_pair(0, 0);
      }
      CUDA_CHECK(cudaEventRecord(stop, stream));
      compressed_size = nvcomp_manager.get_compressed_output_size(comp_buffer);
    }else if(algorithm == "cascaded"){
      nvcompBatchedCascadedOpts_t format_opts{4096, data_type, 2,1,1};
      CascadedManager nvcomp_manager{chunk_size, format_opts, stream};
      CompressionConfig comp_config = nvcomp_manager.configure_compression(input_buffer_len);

      CUDA_CHECK(cudaMalloc(&comp_buffer, comp_config.max_compressed_buffer_size));
      
      try {
        nvcomp_manager.compress(device_input_ptrs, comp_buffer, comp_config);
      } catch (const std::exception& e) {
        CUDA_CHECK(cudaFree(comp_buffer));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return std::make_pair(0, 0);
      }
      DecompressionConfig decomp_config = nvcomp_manager.configure_decompression(comp_buffer);
      CUDA_CHECK(cudaMalloc(&res_decomp_buffer, decomp_config.decomp_data_size));
      CUDA_CHECK(cudaEventRecord(start, stream));

      try {
        nvcomp_manager.decompress(res_decomp_buffer, comp_buffer, decomp_config);
      } catch (const std::exception& e) {
        CUDA_CHECK(cudaFree(comp_buffer));
        CUDA_CHECK(cudaFree(res_decomp_buffer));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return std::make_pair(0, 0);
      }

      CUDA_CHECK(cudaEventRecord(stop, stream));
      compressed_size = nvcomp_manager.get_compressed_output_size(comp_buffer);
    }else if(algorithm == "deflate"){
      nvcompBatchedDeflateOpts_t format_opts{1};
      DeflateManager nvcomp_manager{chunk_size, format_opts, stream};
      CompressionConfig comp_config = nvcomp_manager.configure_compression(input_buffer_len);

      CUDA_CHECK(cudaMalloc(&comp_buffer, comp_config.max_compressed_buffer_size));

      try {
        nvcomp_manager.compress(device_input_ptrs, comp_buffer, comp_config);
      } catch (const std::exception& e) {
        CUDA_CHECK(cudaFree(comp_buffer));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return std::make_pair(0, 0);
      }
      DecompressionConfig decomp_config = nvcomp_manager.configure_decompression(comp_buffer);
      CUDA_CHECK(cudaMalloc(&res_decomp_buffer, decomp_config.decomp_data_size));
      CUDA_CHECK(cudaEventRecord(start, stream));

      try {
        nvcomp_manager.decompress(res_decomp_buffer, comp_buffer, decomp_config);
      } catch (const std::exception& e) {
        CUDA_CHECK(cudaFree(comp_buffer));
        CUDA_CHECK(cudaFree(res_decomp_buffer));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return std::make_pair(0, 0);
      }      CUDA_CHECK(cudaEventRecord(stop, stream));
      compressed_size = nvcomp_manager.get_compressed_output_size(comp_buffer);
    }else if(algorithm == "gdeflate"){
      nvcompBatchedGdeflateOpts_t format_opts{1};
      GdeflateManager nvcomp_manager{chunk_size, format_opts, stream};
      CompressionConfig comp_config = nvcomp_manager.configure_compression(input_buffer_len);

      CUDA_CHECK(cudaMalloc(&comp_buffer, comp_config.max_compressed_buffer_size));
      
      try {
        nvcomp_manager.compress(device_input_ptrs, comp_buffer, comp_config);
      } catch (const std::exception& e) {
        CUDA_CHECK(cudaFree(comp_buffer));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return std::make_pair(0, 0);
      }
      DecompressionConfig decomp_config = nvcomp_manager.configure_decompression(comp_buffer);
      CUDA_CHECK(cudaMalloc(&res_decomp_buffer, decomp_config.decomp_data_size));
      CUDA_CHECK(cudaEventRecord(start, stream));
      try {
        nvcomp_manager.decompress(res_decomp_buffer, comp_buffer, decomp_config);
      } catch (const std::exception& e) {
        CUDA_CHECK(cudaFree(comp_buffer));
        CUDA_CHECK(cudaFree(res_decomp_buffer));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return std::make_pair(0, 0);
      }      CUDA_CHECK(cudaEventRecord(stop, stream));
      compressed_size = nvcomp_manager.get_compressed_output_size(comp_buffer);
    }else if(algorithm == "ans"){
      nvcompBatchedANSOpts_t format_opts{nvcomp_rANS, uint8};

      ANSManager nvcomp_manager{chunk_size, format_opts, stream};
      CompressionConfig comp_config = nvcomp_manager.configure_compression(input_buffer_len);

      CUDA_CHECK(cudaMalloc(&comp_buffer, comp_config.max_compressed_buffer_size));

      try {
        nvcomp_manager.compress(device_input_ptrs, comp_buffer, comp_config);
      } catch (const std::exception& e) {
        CUDA_CHECK(cudaFree(comp_buffer));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return std::make_pair(0, 0);
      }
      DecompressionConfig decomp_config = nvcomp_manager.configure_decompression(comp_buffer);
      CUDA_CHECK(cudaMalloc(&res_decomp_buffer, decomp_config.decomp_data_size));
      CUDA_CHECK(cudaEventRecord(start, stream));
      try {
        nvcomp_manager.decompress(res_decomp_buffer, comp_buffer, decomp_config);
      } catch (const std::exception& e) {
        CUDA_CHECK(cudaFree(comp_buffer));
        CUDA_CHECK(cudaFree(res_decomp_buffer));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return std::make_pair(0, 0);
      }      CUDA_CHECK(cudaEventRecord(stop, stream));
      compressed_size = nvcomp_manager.get_compressed_output_size(comp_buffer);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint8_t> host_decomp_data(input_buffer_len);
    CUDA_CHECK(cudaMemcpy(host_decomp_data.data(), res_decomp_buffer, input_buffer_len, cudaMemcpyDeviceToHost));
    std::vector<uint8_t> host_input_data(input_buffer_len);
    CUDA_CHECK(cudaMemcpy(host_input_data.data(), device_input_ptrs, input_buffer_len, cudaMemcpyDeviceToHost));
    is_equal = std::equal(host_input_data.begin(), host_input_data.end(), host_decomp_data.begin());

    CUDA_CHECK(cudaFree(comp_buffer));
    CUDA_CHECK(cudaFree(res_decomp_buffer));

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    // Calculate and print decompression throughput in GB/s
    throughput = (input_buffer_len / (1000.0 * 1000.0 * 1000.0)) / (milliseconds / 1000.0);

    compression_ratio =  compressed_size/ static_cast<float>(input_buffer_len);

    // std::cout << "Decompression throughput: " << throughput << " GB/s" << std::endl;
    // std::cout << "Compression ratio: " << compression_ratio << std::endl;


  }

  CUDA_CHECK(cudaStreamDestroy(stream));

  if (!is_equal){
    return std::make_pair(0, 0);
  }
  return std::make_pair(throughput, compression_ratio);
}


std::pair<float, float> comp_decomp_with_single_alg_iter(std::string algorithm , uint8_t* device_input_ptrs, const size_t input_buffer_len, const nvcompType_t data_type, int iter){
  std::pair<float, float> result = std::make_pair(0, 0);
  std::pair<float, float> temp_result;
  // do wram up
  comp_decomp_with_single_alg(algorithm, device_input_ptrs, input_buffer_len, data_type);
  // run iterations for measurement
  for (int i = 0; i < iter; i++){
    temp_result = comp_decomp_with_single_alg(algorithm, device_input_ptrs, input_buffer_len, data_type);
    result.first = result.first + temp_result.first;
    result.second = result.second + temp_result.second;
  }
  return std::make_pair(result.first / static_cast<float>(iter), result.second / static_cast<float>(iter));
}

int main(int argc, const char * argv[])
{
  int iter = 30;
  std::vector<std::string> algorithms = {
                                    // "lz4",
                                    // "zstd", 
                                    // "snappy",
                                    // "deflate",
                                    // "gdeflate",
                                    "ans"
                                    };
  std::vector<std::string> type_algorithms = {
                                    "bitcomp",
                                    // "cascaded"
                                    };
  std::vector<std::string> files = {
                                // "L_COMMITDATE",
                                // "L_DISCOUNT",
                                // "L_EXTENDEDPRICE",
                                // "L_LINESTATUS",
                                // "L_ORDERKEY",
                                // "L_PARTKEY",
                                // "L_QUANTITY",
                                // "L_RECEIPTDATE",
                                // "L_RETURNFLAG",
                                // "L_SHIPDATE",
                                "L_SHIPINSTRUCT",
                                // "L_SHIPMODE",
                                // "L_SUPPKEY",
                                // "L_TAX",
                                // "O_COMMENT",
                                // "O_CUSTKEY",
                                // "O_ORDERDATE",
                                // "O_ORDERKEY",
                                // "O_ORDERPRIORITY",
                                // "O_SHIPPRIORITY",
                                // "O_TOTALPRICE",
                                // "PS_AVAILQTY",
                                // "PS_PARTKEY",
                                // "PS_SUPPKEY",
                                // "PS_SUPPLYCOST"
  };
  std::map<std::string, std::map<std::string, std::pair<float, float>>> results;

  for (auto file_name : files){
    std::cout << file_name <<  std::endl;
    std::string input_file_path = "/mnt/sql_nfs/sf100/" + file_name + ".npy";
    std::ifstream input_file(input_file_path, std::ios::binary);
    if (!input_file) {
      std::cerr << "Error: Could not open file " << input_file_path << std::endl;
      return 1;
    }

    input_file.seekg(0, std::ios::end);
    size_t input_buffer_len = input_file.tellg();
    input_file.seekg(0, std::ios::beg);

    // if(input_buffer_len % 4){
    //   input_buffer_len += 4 - (input_buffer_len % 4);
    // }

    std::vector<uint8_t> uncompressed_data(input_buffer_len);
    input_file.read(reinterpret_cast<char*>(uncompressed_data.data()), input_buffer_len);
    input_file.close();

    // std::cout << "Input file size: " << static_cast<double>(input_buffer_len) / (1024 * 1024 * 1024) << " GB" << std::endl;
    // Single buffer examples
    {


      uint8_t* device_input_ptrs;
      CUDA_CHECK(cudaMalloc(&device_input_ptrs, input_buffer_len));
      CUDA_CHECK(cudaMemcpy(device_input_ptrs, uncompressed_data.data(), input_buffer_len, cudaMemcpyDefault));

      for (auto algorithm : algorithms){
        // std::cout << "Running " << algorithm << " compression/decompression..." << std::endl;
        comp_decomp_with_single_alg_iter(algorithm, device_input_ptrs, input_buffer_len, NVCOMP_TYPE_CHAR, 5);
        results[file_name][algorithm] = comp_decomp_with_single_alg_iter(algorithm, device_input_ptrs, input_buffer_len, NVCOMP_TYPE_CHAR, iter);
        std::cout << algorithm << " | " << results[file_name][algorithm].first << " | " << results[file_name][algorithm].second << std::endl;
      }

      for (auto algorithm : type_algorithms){
        for (auto data_type : {NVCOMP_TYPE_CHAR, NVCOMP_TYPE_SHORT, NVCOMP_TYPE_INT, NVCOMP_TYPE_LONGLONG, NVCOMP_TYPE_UCHAR, NVCOMP_TYPE_USHORT, NVCOMP_TYPE_UINT, NVCOMP_TYPE_ULONGLONG}){
          // std::cout << "Running " << algorithm << " compression/decompression..." << std::endl;
          std::string key;
          if (data_type == NVCOMP_TYPE_CHAR){
            key = algorithm + "_char";
          }else if (data_type == NVCOMP_TYPE_SHORT){
            key = algorithm + "_short";
          }else if (data_type == NVCOMP_TYPE_INT){
            key = algorithm + "_int";
          }else if (data_type == NVCOMP_TYPE_LONGLONG){
            key = algorithm + "_longlong";
          }else if (data_type == NVCOMP_TYPE_UCHAR){
            key = algorithm + "_uchar";
          }else if (data_type == NVCOMP_TYPE_USHORT){
            key = algorithm + "_ushort";
          }else if (data_type == NVCOMP_TYPE_UINT){
            key = algorithm + "_uint";
          }else if (data_type == NVCOMP_TYPE_ULONGLONG){
            key = algorithm + "_ulonglong";
          }

          results[file_name][key] = comp_decomp_with_single_alg_iter(algorithm, device_input_ptrs, input_buffer_len, data_type, iter);
          // results[file_name][key] = comp_decomp_with_single_alg_iter(algorithm, device_input_ptrs, input_buffer_len, data_type, iter);
          std::cout << key << " | " << results[file_name][key].first << " | " << results[file_name][key].second << std::endl;
        }
      }
      CUDA_CHECK(cudaFree(device_input_ptrs));
    }
  }


  // Store results in a JSON file
  std::ofstream json_file("./results.json");
  if (!json_file) {
    std::cerr << "Error: Could not open results.json for writing" << std::endl;
    return 1;
  }

  json_file << "{\n";
  for (auto file_it = results.begin(); file_it != results.end(); ++file_it) {
    json_file << "  \"" << file_it->first << "\": {\n";
    for (auto alg_it = file_it->second.begin(); alg_it != file_it->second.end(); ++alg_it) {
      json_file << "    \"" << alg_it->first << "\": {\n";
      json_file << "      \"decomp_throughput\": " << alg_it->second.first << ",\n";
      json_file << "      \"compression_ratio\": " << alg_it->second.second << "\n";
      json_file << "    }";
      if (std::next(alg_it) != file_it->second.end()) {
        json_file << ",";
      }
      json_file << "\n";
    }
    json_file << "  }";
    if (std::next(file_it) != results.end()) {
      json_file << ",";
    }
    json_file << "\n";
  }
  json_file << "}\n";
  json_file.close();
  std::cout << "All examples finished successfully." << std::endl;

  return 0;
}
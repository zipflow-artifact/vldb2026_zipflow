/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2024 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 *
 * NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
 * property and proprietary rights in and to this material, related
 * documentation and any modifications thereto. Any use, reproduction,
 * disclosure or distribution of this material and related documentation
 * without an express license agreement from NVIDIA CORPORATION or
 * its affiliates is strictly prohibited.
*/

#include "measure_template_chunked.cuh"
#include "nvcomp/bitcomp.h"

static nvcompBatchedBitcompFormatOpts nvcompBatchedBitcompOpts
    = {0, NVCOMP_TYPE_UCHAR};

static bool handleCommandLineArgument(
    const std::string& arg,
    const char* const* additionalArgs,
    size_t& additionalArgsUsed)
{
  if (arg == "--type" || arg == "-t") {
    const char* const typeArg = *additionalArgs;
    additionalArgsUsed = 1;
    bool valid;
    nvcompBatchedBitcompOpts.data_type = string_to_data_type(typeArg, valid);
    return valid;
  }
  if (arg == "--algorithm" || arg == "-a") {
    int algorithm_type = atoi(*additionalArgs);
    additionalArgsUsed = 1;
    if (algorithm_type < 0 || algorithm_type > 1) {
      std::cerr << "ERROR: Bitcomp algorithm must be 0 or 1, but it is "
                << algorithm_type << std::endl;
      return false;
    }
    nvcompBatchedBitcompOpts.algorithm_type = algorithm_type;
    return true;
  }
  return false;
}

static bool isBitcompInputValid(const std::vector<std::vector<char>>& data)
{

  // Find the type size, to check that all chunk sizes are a multiple of it.
  size_t typeSize = 1;
  auto type = nvcompBatchedBitcompOpts.data_type;
  switch (type) {
  case NVCOMP_TYPE_CHAR:
  case NVCOMP_TYPE_UCHAR:
    // Type size is 1 byte, so chunk sizes are always a multiple of it.
    return true;
  case NVCOMP_TYPE_SHORT:
  case NVCOMP_TYPE_USHORT:
    typeSize = sizeof(uint16_t);
    break;
  case NVCOMP_TYPE_INT:
  case NVCOMP_TYPE_UINT:
    typeSize = sizeof(uint32_t);
    break;
  case NVCOMP_TYPE_LONGLONG:
  case NVCOMP_TYPE_ULONGLONG:
    typeSize = sizeof(uint64_t);
    break;
  default:
    std::cerr << "ERROR: Bitcomp data type must be 0-7 (CHAR, UCHAR, SHORT, "
                 "USHORT, INT, UINT, LONGLONG, or ULONGLONG), "
                 "but it is "
              << int(type) << std::endl;
    return false;
  }

  for (const auto& chunk : data) {
    if ((chunk.size() % typeSize) != 0) {
      std::cerr << "ERROR: Input data must have a length and chunk size that "
                   "are a multiple of "
                << typeSize << ", the size of the specified data type."
                << std::endl;
      return false;
    }
  }
  return true;
}

// void measure_decomp(
//     const std::vector<std::vector<char>>& data,
//     const size_t count)
// {
// //   measure_decomp_benchmark(
// //       nvcompBatchedBitcompCompressGetTempSize,
// //       nvcompBatchedBitcompCompressGetMaxOutputChunkSize,
// //       nvcompBatchedBitcompCompressAsync,
// //       nvcompBatchedBitcompDecompressGetTempSize,
// //       nvcompBatchedBitcompDecompressAsync,
// //       nvcompBatchedBitcompGetDecompressSizeAsync,
// //       isBitcompInputValid,
// //       nvcompBatchedBitcompOpts,
// //       data,
// //       count);
//   measure_decomp_files_benchmark(
//       // nvcompBatchedBitcompCompressGetTempSize,
//       // nvcompBatchedBitcompCompressGetMaxOutputChunkSize,
//       // nvcompBatchedBitcompCompressAsync,
//       // nvcompBatchedBitcompDecompressGetTempSize,
//       // nvcompBatchedBitcompDecompressAsync,
//       // nvcompBatchedBitcompGetDecompressSizeAsync,
//       // isBitcompInputValid,
//       // nvcompBatchedBitcompOpts,
//       data,
//       count);
// }



int main(int argc, char** argv)
{

  // args_type args = parse_args(argc, argv);
  CUDA_CHECK(cudaSetDevice(0));
  
  std::string query = argv[1];
  std::string alg = argv[2];
  std::string path = argv[3];

  std::vector<std::string> queries;
  std::vector<std::string> algs;
 

  std::istringstream queryStream(query);
  std::istringstream algStream(alg);
  std::string segment;

  while (std::getline(queryStream, segment, '|')) {
    segment.erase(std::remove(segment.begin(), segment.end(), ' '), segment.end());
    queries.push_back(segment);
  }

  while (std::getline(algStream, segment, '|')) {
    segment.erase(std::remove(segment.begin(), segment.end(), ' '), segment.end());
    algs.push_back(segment);
  }
  // queries = {"L_SHIPINSTRUCT", "L_ORDERKEY", "L_DISCOUNT", "C_CUSTKEY", "C_NATIONKEY"};
  // algs = {"bitcomp, ushort", "cascaded, longlong", "gdeflate","none", "none"};
  // queries = {"L_RETURNFLAG"};
  // algs = {"ans"};

  std::vector<size_t> extra_file_bytes;
  std::vector<std::string> filenames;
  filenames.clear();
  for (const auto& query : queries) {
    filenames.push_back(path + query + ".npy");
  }
  std::vector<CompressionAlgorithm> algorithms;
  std::vector<std::string> data_types;
  std::vector< std::tuple<int, int, int>> configs;
  bool valid;
  for (const auto& alg : algs) {
    size_t pos = alg.find(',');
    size_t pos2 = alg.find(',', pos+1);
    if (pos != std::string::npos & pos2 != std::string::npos){
      std::string algorithm = alg.substr(0, pos);
      std::string data_type = alg.substr(pos + 1, pos2 - pos - 1);
      std::string config = alg.substr(pos2 + 1);
      std::cout << "config: " << config << std::endl;

      std::istringstream configStream(config);
      int configx = 0;
      configStream >> configx;
      int config1 = configx / 100;
      int config2 = (configx % 100) / 10;
      int config3 = configx % 10;
      configs.push_back(std::make_tuple(config1, config2, config3));

      data_type.erase(std::remove(data_type.begin(), data_type.end(), ' '), data_type.end());
      algorithms.push_back(string_to_compression_algorithm(algorithm, valid));
      if (!valid) {
          std::cerr << "ERROR: Invalid algorithm: " << algorithm << std::endl;
          return 1;
      }
      data_types.push_back(data_type);
    }else if (pos != std::string::npos) {
      std::string algorithm = alg.substr(0, pos);
      std::string data_type = alg.substr(pos + 1);
      data_type.erase(std::remove(data_type.begin(), data_type.end(), ' '), data_type.end());
      algorithms.push_back(string_to_compression_algorithm(algorithm, valid));
      if (!valid) {
          std::cerr << "ERROR: Invalid algorithm: " << algorithm << std::endl;
          return 1;
      }
      data_types.push_back(data_type);
      configs.push_back(std::make_tuple(0, 0, 0));
    } else {
      algorithms.push_back(string_to_compression_algorithm(alg, valid));
      if (!valid) {
          std::cerr << "ERROR: Invalid algorithm: " << alg << std::endl;
          return 1;
      }
      data_types.push_back("char");
      configs.push_back(std::make_tuple(0, 0, 0));
    }
  }
  std::cout << "Algorithms: ";
  for (const auto& algorithm : algorithms) {
    std::cout << algorithm << " ";
  }
  std::cout << std::endl;

  std::cout << "Data Types: ";
  for (const auto& data_type : data_types) {
    std::cout << data_type << " ";
  }
  std::cout << std::endl;

  std::cout << "Configs: ";
  for (const auto& config : configs) {
    std::cout << "(" << std::get<0>(config) << ", " << std::get<1>(config) << ", " << std::get<2>(config) << ") ";
  }
  std::cout << std::endl;

  for (size_t j = 0; j < algorithms.size(); ++j) {
    if (algorithms[j] == CompressionAlgorithm::NONE) {
    // Read the file size
    std::ifstream file(filenames[j], std::ios::binary | std::ios::ate);
    if (!file) {
      std::cerr << "ERROR: Unable to open file: " << filenames[j] << std::endl;
      return 1;
    }
    size_t fileSize = file.tellg();
    file.close();

    // Add the file size to extra_file_bytes
    extra_file_bytes.push_back(fileSize);

    // Remove the algorithm and filename
    algorithms.erase(algorithms.begin() + j);
    data_types.erase(data_types.begin() + j);
    configs.erase(configs.begin() + j);
    filenames.erase(filenames.begin() + j);
    --j; // Adjust index after removal
    }
  }

  std::vector<std::vector<std::vector<char>>> datas(filenames.size());
  for(int f = 0; f < filenames.size(); f++){
      std::cout << "do file read " << f  << std::endl;
      datas[f] = multi_file({filenames[f]}, 65536, false, 1, 0);
      // datas.push_back(data);
  }

  std::cout << "Extra File Bytes: ";
  for (const auto& bytes : extra_file_bytes) {
    std::cout << bytes << " ";
  }
  std::cout << std::endl;
  // measure_decomp(data, 5);
  // measure_decomp(data, 30);
  measure_decomp_files_benchmark( algorithms, data_types, configs, extra_file_bytes, datas, 1, true);
  measure_decomp_files_benchmark( algorithms, data_types, configs, extra_file_bytes, datas, 1, false);


  return 0;
}

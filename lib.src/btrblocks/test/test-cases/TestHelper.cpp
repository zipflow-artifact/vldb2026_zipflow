#include "TestHelper.hpp"
// -------------------------------------------------------------------------------------

// -------------------------------------------------------------------------------------
void TestHelper::CheckRelationCompression(Relation &relation, RelationCompressor &compressor, const vector<u8> expected_compression_schemes)
{
   auto ranges = relation.getRanges(btrblocks::SplitStrategy::SEQUENTIAL, 999999);
   vector<BytesArray> compressed_chunks;
   compressed_chunks.resize(ranges.size());
   int x = 0;
   double acc = 0;
   for ( u32 chunk_i = 0; chunk_i < ranges.size(); chunk_i++ ) {
      auto chunk = relation.getChunk(ranges, chunk_i);
      auto db_meta = compressor.compress(chunk, compressed_chunks[chunk_i]);
      if ( expected_compression_schemes.size()) {
         //auto scheme_cnt = 0;
         //for (auto e : expected_compression_schemes) {
         //   for (auto x : db_meta.used_compression_schemes) {
         //      scheme_cnt += e == x;
         //   }
         //}
         //EXPECT_EQ(scheme_cnt, expected_compression_schemes.size());
      }
      ASSERT_GE(db_meta.compression_ratio, 0.95);
      cout << "db_meta.compression_ratio  = " << db_meta.compression_ratio << endl;
      acc += db_meta.compression_ratio;
      x ++;
      auto decompressed_chunk = compressor.decompress(compressed_chunks[chunk_i]);
      ASSERT_TRUE(decompressed_chunk == chunk);
   }
   std::cout << "AVG comp ratio : " << acc/x << std::endl;
   // FILE *f = fopen("./log.txt", "ab");
   //  if (f == NULL)
   //  {
   //      printf("Error opening file!\n");
   //      exit(1);
   //  }

   //  /* print some text */
   //  const char *text = "Write this to the file";
   //  fprintf(f, "O_COMMMENT");
   //  fprintf(f, " | %f \n",acc/x);

   //  fclose(f);
}
// -------------------------------------------------------------------------------------

// -------------------------------------------------------------------------------------

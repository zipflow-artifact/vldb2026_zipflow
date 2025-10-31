import duckdb
import sys

sf = 100

con = duckdb.connect(f"tpch_sf{sf}.db")
con.execute("INSTALL 'tpch'")
con.execute("LOAD 'tpch'")
con.execute(f"CALL dbgen(sf={sf})")
con.close()

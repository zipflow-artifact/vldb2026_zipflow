"""
Tests for tpc-h queries for performance
"""
from contextlib import contextmanager
import sys
import os
import time
import statistics
import duckdb
import json

N_WARMUP_RUNS = 10
N_RUNS = 10
N_CORES = 24
SF = 100
print(f"SF={SF}")

duck = duckdb.connect(database=f"tpch_sf{SF}.db", read_only=False)
#duck.execute(f"PRAGMA threads={N_CORES};")
duck.execute(f"SET threads TO {N_CORES};")

duck_tables_cache = {}


class Logger(object):
    def __init__(self):
        self.terminal = sys.stdout
        self.log = open(f"tpch_sf_{SF}_duck_nthreads_{N_CORES}.txt", "w")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        # This flush method is needed for python 3 compatibility
        pass


@contextmanager
def suppress_stdout():
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout


def tpch_1():

    query = """SELECT
                    l_returnflag,
                    l_linestatus,
                    sum(l_quantity) as sum_qty,
                    sum(l_extendedprice) as sum_base_price,
                    sum(l_extendedprice * (1 - l_discount)) as sum_disc_price,
                    sum(l_extendedprice * (1 - l_discount) * (1 + l_tax)) as sum_charge,
                    avg(l_quantity) as avg_qty,
                    avg(l_extendedprice) as avg_price,
                    avg(l_discount) as avg_disc,
                    count(*) as count_order
                FROM
                    lineitem
                WHERE
                    l_shipdate <= date '1998-12-01' - interval '90' day
                GROUP BY
                    l_returnflag,
                    l_linestatus
                ORDER BY
                    l_returnflag,
                    l_linestatus"""

    print("TPC-H Q1")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-1"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_2():

    query = """ SELECT
                    s_acctbal,
                    s_name,
                    n_name,
                    p_partkey,
                    p_mfgr,
                    s_address,
                    s_phone,
                    s_comment
                FROM
                    part,
                    supplier,
                    partsupp,
                    nation,
                    region
                WHERE
                    p_partkey = ps_partkey
                    and s_suppkey = ps_suppkey
                    and p_size = 15
                    and p_type like '%BRASS'
                    and s_nationkey = n_nationkey
                    and n_regionkey = r_regionkey
                    and r_name = 'EUROPE'
                    and ps_supplycost = (
                        SELECT min(ps_supplycost)
                        FROM
                            partsupp, supplier,
                            nation, region
                        WHERE
                            p_partkey = ps_partkey
                            and s_suppkey = ps_suppkey
                            and s_nationkey = n_nationkey
                            and n_regionkey = r_regionkey
                            and r_name = 'EUROPE'
                        )
                ORDER BY
                    s_acctbal DESC,
                    n_name,
                    s_name,
                    p_partkey
                LIMIT 100"""

    print("TPC-H Q2")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-2"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_3():

    query = """SELECT
                    l_orderkey, sum(l_extendedprice*(1-l_discount)) as revenue, o_orderdate, o_shippriority
                FROM
                    customer,
                    orders,
                    lineitem
                WHERE
                    c_mktsegment = 'BUILDING'
                    and c_custkey = o_custkey
                    and l_orderkey = o_orderkey
                    and o_orderdate < date '1995-03-15'
                    and l_shipdate > date '1995-03-15'
                GROUP BY
                    l_orderkey,
                    o_orderdate,
                    o_shippriority
                ORDER BY
                    revenue DESC,
                    o_orderdate
                LIMIT 10"""

    print("TPC-H Q3")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-3"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_4():

    query = """ SELECT
                    o_orderpriority,
                    count(*) as order_count
                FROM
                    orders
                WHERE
                    o_orderdate >= date '1993-07-01'
                    AND o_orderdate < date '1993-07-01' + interval '3' month
                    AND EXISTS (
                        SELECT *
                        FROM
                            lineitem
                        WHERE
                            l_orderkey = o_orderkey
                            AND l_commitdate < l_receiptdate
                        )
                    GROUP BY
                        o_orderpriority
                    ORDER BY
                        o_orderpriority"""

    print("TPC-H Q4")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-4"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_5():

    query = """SELECT
                    n_name,
                    sum(l_extendedprice * (1 - l_discount)) as revenue
                FROM
                    customer,
                    orders,
                    lineitem,
                    supplier,
                    nation,
                    region
                WHERE
                    c_custkey = o_custkey
                    and l_orderkey = o_orderkey
                    and l_suppkey = s_suppkey
                    and c_nationkey = s_nationkey
                    and s_nationkey = n_nationkey
                    and n_regionkey = r_regionkey
                    and r_name = 'ASIA'
                    and o_orderdate >= date '1994-01-01'
                    and o_orderdate < date '1994-01-01' + interval '1' year
                GROUP BY
                    n_name
                ORDER BY
                    revenue DESC"""

    print("TPC-H Q5")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-5"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_6():

    query = """SELECT
                sum(l_extendedprice * l_discount) as revenue
            FROM lineitem
            WHERE
                l_shipdate >= date '1994-01-01'
                and l_shipdate < date '1994-01-01' + interval '1' year
                and l_discount between .06 - 0.01 and .06 + 0.01
                and l_quantity < 24"""

    print("TPC-H Q6")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-6"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_7():

    query = """ SELECT
                    supp_nation,
                    cust_nation,
                    l_year,
                    sum(volume) as revenue
                FROM (
                    SELECT
                        n1.n_name as supp_nation,
                        n2.n_name as cust_nation,
                        extract(year FROM l_shipdate) as l_year,
                        l_extendedprice * (1 - l_discount) as volume
                    FROM
                        supplier,
                        lineitem,
                        orders,
                        customer,
                        nation n1,
                        nation n2
                    WHERE
                        s_suppkey = l_suppkey
                        and o_orderkey = l_orderkey
                        and c_custkey = o_custkey
                        and s_nationkey = n1.n_nationkey
                        and c_nationkey = n2.n_nationkey
                        and (
                        (n1.n_name = 'FRANCE' and n2.n_name = 'GERMANY')
                        or (n1.n_name = 'GERMANY' and n2.n_name = 'FRANCE')
                        )
                        and l_shipdate between date '1995-01-01' and date '1996-12-31'
                    ) as shipping
                GROUP BY
                    supp_nation,
                    cust_nation,
                    l_year
                ORDER BY
                    supp_nation,
                    cust_nation,
                    l_year """

    print("TPC-H Q7")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-7"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_8():

    query = """SELECT
                    o_year,
                    sum(case
                        when nation = 'BRAZIL'
                        then volume
                        else 0
                    end) / sum(volume) as mkt_share
                FROM (
                    SELECT
                        extract(year FROM o_orderdate) as o_year,
                        l_extendedprice * (1-l_discount) as volume,
                        n2.n_name as nation
                    FROM
                        part,
                        supplier,
                        lineitem,
                        orders,
                        customer,
                        nation n1,
                        nation n2,
                        region
                    WHERE
                        p_partkey = l_partkey
                        and s_suppkey = l_suppkey
                        and l_orderkey = o_orderkey
                        and o_custkey = c_custkey
                        and c_nationkey = n1.n_nationkey
                        and n1.n_regionkey = r_regionkey
                        and r_name = 'AMERICA'
                        and s_nationkey = n2.n_nationkey
                        and o_orderdate between date '1995-01-01' and date '1996-12-31'
                        and p_type = 'ECONOMY ANODIZED STEEL'
                    ) as all_nations
                GROUP BY
                    o_year
                ORDER BY
                    o_year"""

    print("TPC-H Q8")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-8"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_9():

    query = """SELECT
                    nation,
                    o_year,
                    sum(amount) as sum_profit
                FROM (
                        SELECT
                            n_name as nation,
                            extract(year FROM o_orderdate) as o_year,
                            l_extendedprice * (1 - l_discount) - ps_supplycost * l_quantity as amount
                        FROM
                            part,
                            supplier,
                            lineitem,
                            partsupp,
                            orders,
                            nation
                        WHERE
                            s_suppkey = l_suppkey
                            and ps_suppkey = l_suppkey
                            and ps_partkey = l_partkey
                            and p_partkey = l_partkey
                            and o_orderkey = l_orderkey
                            and s_nationkey = n_nationkey
                            and p_name like '%green%'
                    ) as profit
                GROUP BY
                    nation,
                    o_year
                ORDER BY
                    nation,
                    o_year DESC"""

    print("TPC-H Q9")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-9"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_10():

    query = """SELECT
                    c_custkey,
                    c_name,
                    sum(l_extendedprice * (1 - l_discount)) as revenue,
                    c_acctbal,
                    n_name,
                    c_address,
                    c_phone,
                    c_comment
                FROM
                    customer,
                    orders,
                    lineitem,
                    nation
                WHERE
                    c_custkey = o_custkey
                    and l_orderkey = o_orderkey
                    and o_orderdate >= date '1993-10-01'
                    and o_orderdate < date '1993-10-01' + interval '3' month
                    and l_returnflag = 'R'
                    and c_nationkey = n_nationkey
                GROUP BY
                    c_custkey,
                    c_name,
                    c_acctbal,
                    c_phone,
                    n_name,
                    c_address,
                    c_comment
                ORDER BY
                    revenue DESC
                LIMIT 20"""

    print("TPC-H Q10")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-10"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_11():

    query = f"""SELECT
                    ps_partkey,
                    sum(ps_supplycost * ps_availqty) as value
                FROM
                    partsupp, supplier, nation
                WHERE
                    ps_suppkey = s_suppkey
                    and s_nationkey = n_nationkey
                    and n_name = 'GERMANY'
                GROUP BY
                    ps_partkey
                HAVING
                    sum(ps_supplycost * ps_availqty) > (
                        SELECT
                            sum(ps_supplycost * ps_availqty) *  0.0001 / {SF}
                        FROM
                            partsupp,
                            supplier,
                            nation
                        WHERE
                            ps_suppkey = s_suppkey
                            and s_nationkey = n_nationkey and n_name = 'GERMANY'
                    )
                ORDER BY
                value DESC"""

    print("TPC-H Q11")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-11"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_12():

    query = """SELECT
                    l_shipmode,
                    sum(case
                        when o_orderpriority ='1-URGENT'
                        or o_orderpriority ='2-HIGH'
                        then 1
                        else 0
                    end) as high_line_count,
                    sum(case
                        when o_orderpriority <> '1-URGENT'
                        and o_orderpriority <> '2-HIGH'
                        then 1
                        else 0
                    end) as low_line_count
                FROM
                    orders,
                    lineitem
                WHERE
                    o_orderkey = l_orderkey
                    and l_shipmode in ('MAIL', 'SHIP')
                    and l_commitdate < l_receiptdate
                    and l_shipdate < l_commitdate
                    and l_receiptdate >= date '1994-01-01'
                    and l_receiptdate < date '1994-01-01' + interval '1' year
                GROUP BY
                    l_shipmode
                ORDER BY
                    l_shipmode"""

    print("TPC-H Q12")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-12"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_13():

    query = """SELECT
                        c_count,
                        count(*) as custdist
                    FROM (
                        SELECT
                            c_custkey,
                            count(o_orderkey)
                        FROM
                            customer left outer join orders
                                on c_custkey = o_custkey
                                and o_comment not like '%special%requests%'
                        GROUP BY
                            c_custkey
                        ) as c_orders (c_custkey, c_count)
                    GROUP BY
                        c_count
                    ORDER BY
                        custdist DESC,
                        c_count DESC"""

    print("TPC-H Q13")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-13"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_14():

    query = """
        SELECT
            100.00 * sum(case
                when p_type like 'PROMO%'
                then l_extendedprice*(1-l_discount)
                else 0
            end) / sum(l_extendedprice * (1 - l_discount)) as promo_revenue
        FROM
            lineitem,
            part
        WHERE
            l_partkey = p_partkey
            and l_shipdate >= date '1995-09-01'
            and l_shipdate < date '1995-09-01' + interval '1' month"""

    print("TPC-H Q14")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-14"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_15():

    view = """create temporary view revenue
                (supplier_no, total_revenue) as
                    SELECT
                        l_suppkey,
                        sum(l_extendedprice * (1 - l_discount))
                    FROM
                        lineitem
                    WHERE
                        l_shipdate >= date '1996-01-01'
                        and l_shipdate < date '1996-01-01' + interval '3' month
                    GROUP BY
                        l_suppkey
            """
    query = """SELECT
                    s_suppkey,
                    s_name,
                    s_address,
                    s_phone,
                    total_revenue
                FROM
                    supplier,
                    revenue
                WHERE
                    s_suppkey = supplier_no
                    and total_revenue = (
                        SELECT
                            max(total_revenue)
                        FROM
                            revenue
                    )
                ORDER BY
                    s_suppkey
            """

    print("TPC-H Q15")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            duck.execute("DROP VIEW IF EXISTS revenue;")
            start = time.time()
            duck.execute(view)
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-15"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_16():

    query = """SELECT
                    p_brand,
                    p_type,
                    p_size,                   count(distinct ps_suppkey) as supplier_cnt
                FROM
                    partsupp,
                    part
                WHERE
                    p_partkey = ps_partkey
                    and p_brand <> 'Brand#45'
                    and p_type not like 'MEDIUM POLISHED%'
                    and p_size in (49, 14, 23, 45, 19, 3, 36, 9)
                    and ps_suppkey not in (
                        SELECT
                            s_suppkey
                        FROM
                            supplier
                        WHERE
                            s_comment like '%Customer%Complaints%'
                        )
                GROUP BY
                    p_brand,
                    p_type,
                    p_size
                ORDER BY
                    supplier_cnt DESC,
                    p_brand,
                    p_type,
                    p_size"""

    print("TPC-H Q16")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-16"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_17():

    query = """
        SELECT
            sum(l_extendedprice) / 7.0 as avg_yearly
        FROM
            lineitem,
            part
        WHERE
            p_partkey = l_partkey
            and p_brand = 'Brand#23'
            and p_container = 'MED BOX'
            and l_quantity < (
                SELECT
                    0.2 * avg(l_quantity)
                FROM
                    lineitem
                WHERE
                    l_partkey = p_partkey
            )"""

    print("TPC-H Q17")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-17"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_18():

    query = """SELECT
                    c_name,
                    c_custkey,
                    o_orderkey,
                    o_orderdate,
                    o_totalprice,
                    sum(l_quantity)
                FROM
                    customer,
                    orders,
                    lineitem
                WHERE
                    o_orderkey in (
                        SELECT
                            l_orderkey
                        FROM
                            lineitem
                        GROUP BY
                            l_orderkey 
                        HAVING
                            sum(l_quantity) > 300
                    )
                    and c_custkey = o_custkey
                    and o_orderkey = l_orderkey
                GROUP BY
                    c_name,
                    c_custkey,
                    o_orderkey,
                    o_orderdate,
                    o_totalprice
                ORDER BY
                    o_totalprice DESC,
                    o_orderdate
              LIMIT 100"""

    print("TPC-H Q18")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-18"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_19():

    query = """
        SELECT
            sum(l_extendedprice * (1 - l_discount) ) as revenue
        FROM lineitem, part
        WHERE
            p_partkey = l_partkey
            and (
                    (
                        p_brand = 'Brand#12'
                        and p_container in ('SM CASE', 'SM BOX', 'SM PACK', 'SM PKG')
                        and l_quantity >= 1 and l_quantity <= 1 + 10
                        and p_size between 1 and 5
                        and l_shipmode in ('AIR', 'REG AIR')
                        and l_shipinstruct = 'DELIVER IN PERSON'
                    )
                    or
                    (
                        p_brand = 'Brand#23'
                        and p_container in ('MED BAG', 'MED BOX', 'MED PKG', 'MED PACK')
                        and l_quantity >= 10 and l_quantity <= 10 + 10
                        and p_size between 1 and 10
                        and l_shipmode in ('AIR', 'REG AIR')
                        and l_shipinstruct = 'DELIVER IN PERSON'
                    )
                    or
                    (
                        p_partkey = l_partkey
                        and p_brand = 'Brand#34'
                        and p_container in ( 'LG CASE', 'LG BOX', 'LG PACK', 'LG PKG')
                        and l_quantity >= 20 and l_quantity <= 20 + 10
                        and p_size between 1 and 15
                        and l_shipmode in ('AIR', 'REG AIR')
                        and l_shipinstruct = 'DELIVER IN PERSON'
                    )
                )"""

    print("TPC-H Q19")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-19"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_20():

    query = """SELECT
                    s_name,
                    s_address
                FROM
                    supplier,
                    nation
                WHERE
                    s_suppkey in (
                        SELECT
                            ps_suppkey
                        FROM
                            partsupp
                        WHERE
                            ps_partkey in (
                                SELECT
                                    p_partkey
                                FROM
                                    part
                                WHERE
                                    p_name like 'forest%'
                            )
                            and ps_availqty > (
                                SELECT
                                    0.5 * sum(l_quantity)
                               FROM
                                    lineitem
                                WHERE
                                    l_partkey = ps_partkey
                                    and l_suppkey = ps_suppkey
                                    and l_shipdate >= date '1994-01-01'
                                    and l_shipdate < date '1994-01-01' + interval '1' year
                            )
                    )
                    and s_nationkey = n_nationkey
                    and n_name = 'CANADA'
                ORDER BY
                    s_name"""

    print("TPC-H Q20")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-20"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_21():

    query = """SELECT
                    s_name,
                    count(*) as numwait
                FROM
                    supplier,
                    lineitem l1,
                    orders,
                    nation
                WHERE
                    s_suppkey = l1.l_suppkey
                    and o_orderkey = l1.l_orderkey
                    and o_orderstatus = 'F'
                    and l1.l_receiptdate > l1.l_commitdate
                    and exists (
                        SELECT
                            *
                        FROM
                            lineitem l2
                        WHERE
                            l2.l_orderkey = l1.l_orderkey
                            and l2.l_suppkey <> l1.l_suppkey
                        )
                    and not exists (
                        SELECT
                            *
                        FROM
                            lineitem l3
                        WHERE
                            l3.l_orderkey = l1.l_orderkey
                            and l3.l_suppkey <> l1.l_suppkey
                            and l3.l_receiptdate > l3.l_commitdate
                        )
                    and s_nationkey = n_nationkey
                    and n_name = 'SAUDI ARABIA'
                GROUP BY
                        s_name
                ORDER BY
                    numwait DESC,
                    s_name
                LIMIT 100"""

    print("TPC-H Q21")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-21"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


def tpch_22():

    query = """
            SELECT
                cntrycode,
                count(*) as numcust,
                sum(c_acctbal) as totacctbal
            FROM (
                SELECT
                    substring(c_phone, 1, 2) as cntrycode,
                    c_acctbal
                FROM
                    customer
                WHERE
                    substring(c_phone, 1, 2) in ('13', '31', '23', '29', '30', '18', '17')
                    and c_acctbal > (
                        SELECT
                            avg(c_acctbal)
                        FROM
                            customer
                        WHERE
                            c_acctbal > 0.00
                            and substring (c_phone FROM 1 for 2) in ('13', '31', '23', '29', '30', '18', '17')
                        )
                    and not exists (
                        SELECT
                            *
                        FROM
                            orders
                        WHERE
                            o_custkey = c_custkey
                    )
                ) as custsale
            GROUP BY
                cntrycode
            ORDER BY
                cntrycode """

    print("TPC-H Q22")

    runtimes = []
    for n in range(N_RUNS + N_WARMUP_RUNS):
        try:
            start = time.time()
            duck.execute(query)
            duck.fetchnumpy()
            end = time.time()
        except Exception as e:
            print(f"ERROR: DuckDB {e}")
            start = 0
            end = 1000000000
        runtimes.append(end - start)

    print("DuckDB: median end-to-end query time: {}".format(statistics.median(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: mean end-to-end query time: {}".format(statistics.mean(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: min end-to-end query time: {}".format(min(runtimes[N_WARMUP_RUNS:])))
    print("DuckDB: max end-to-end query time: {}".format(max(runtimes[N_WARMUP_RUNS:])))
    print("")

    called_dir = os.getcwd()
    query_name = "TPCH-22"
    # Construct the file path
    log_dir = os.path.join(called_dir, "log")
    os.makedirs(log_dir, exist_ok=True)
    file_path = os.path.join(log_dir, "fig19.json")
    if not os.path.exists(file_path):
        data = {}
    else:
        # Read existing data safely
        with open(file_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                data = {}
    # Ensure the "TPCH-3" key exists
    if query_name not in data:
        data[query_name] = {}

    # Access the key query_name and add new key "DuckDB" with value 0
    data[query_name]["DuckDB"] = statistics.mean(runtimes[N_WARMUP_RUNS:])

    # Write the updated data back to the JSON file
    with open(file_path, "w") as f:
        json.dump(data, f, indent=4)


if __name__ == "__main__":
    sys.stdout = Logger()

    tpch_1()
    tpch_2()
    tpch_3()
    tpch_4()
    tpch_5()
    tpch_6()
    tpch_7()
    tpch_8()
    tpch_9()
    tpch_10()
    tpch_11()
    tpch_12()
    tpch_13()
    tpch_14()
    tpch_15()
    tpch_16()
    tpch_17()
    tpch_18()
    tpch_19()
    tpch_20()
    tpch_21()
    tpch_22()

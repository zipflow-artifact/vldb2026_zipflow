#!/bin/bash

if [ -z "$1" ]; then
    echo "Error: No local directory path provided."
    echo "Usage: $0 <local_dir>"
    exit 1
fi

local_dir="$1"

hf download zipflow/tpch-sf100 --repo-type dataset --local-dir "$local_dir" 

## Initial Setup

To get started, make the setup script executable and run it:

```sh
make
```

## Reproduce for A100 80GB:


```sh
./downloads.sh

python3 fig_12.py -t ../sf100.download && cat log/fig12.json
python3 fig_13.py -t ../sf100.download && cat log/fig13.json
python3 fig_14.py -t ../sf100.download && cat log/fig14.json
python3 fig_15.py -t ../sf100.download && cat log/fig15.json
python3 fig_16.py -t ../sf100.download && cat log/fig16.json
python3 fig_17.py -t ../sf100.download && cat log/fig17.json
python3 fig_18.py -t ../sf100.download && cat log/fig18.json
./fig_19.sh -t ../sf100.download && cat log/fig19.json
python3 fig_22.py -t ../sf100.download && cat log/fig22.json

```


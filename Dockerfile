FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel

WORKDIR /app

ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

RUN apt-get update && apt-get install -y build-essential cmake git && \
    python3 -m pip install --upgrade pip setuptools wheel

RUN pip install --no-cache-dir \
    pandas==2.3.2 \
    pyarrow==21.0.0 \
    huggingface-hub==0.34.4


COPY lib.src /zipflow

RUN cd /zipflow/zipflow/lib && tar xzvf eval-cuda-linux-x86_64.exe.tar.gz
RUN cd /zipflow && ./make_btrblocks.sh
RUN cd /zipflow && ./make_nvcomp.sh
RUN cd /zipflow && ./make_nvcomp_query.sh
RUN python3 -m pip install duckdb==1.4.1

# RUN python3 -m pip install "https://github.com/microsoft/antares/releases/download/v0.9.6/zipflow-0.9.6.4.4+cuda.zip"

CMD ["python", "run.py"]

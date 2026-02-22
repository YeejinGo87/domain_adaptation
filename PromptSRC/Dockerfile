FROM nvidia/cuda:11.3.1-cudnn8-devel-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# System packages
RUN apt-get update && apt-get install -y --no-install-recommends \
        git wget curl ca-certificates bc \
        libjpeg-dev libpng-dev libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Miniconda (Python 3.8)
ENV CONDA_DIR=/opt/conda
RUN wget -q https://repo.anaconda.com/miniconda/Miniconda3-py38_23.11.0-2-Linux-x86_64.sh -O /tmp/miniconda.sh \
    && bash /tmp/miniconda.sh -b -p $CONDA_DIR \
    && rm /tmp/miniconda.sh
ENV PATH=$CONDA_DIR/bin:$PATH

# PyTorch 1.12.1 + CUDA 11.3
RUN pip install --no-cache-dir \
        torch==1.12.1+cu113 \
        torchvision==0.13.1+cu113 \
        --extra-index-url https://download.pytorch.org/whl/cu113

# Dassl.pytorch
RUN git clone https://github.com/KaiyangZhou/Dassl.pytorch.git /opt/dassl \
    && pip install --no-cache-dir -r /opt/dassl/requirements.txt \
    && pip install --no-cache-dir -e /opt/dassl

# Additional packages
RUN pip install --no-cache-dir \
        beautifulsoup4 \
        pandas==2.0.3 \
        numpy==1.24.3 \
        pillow==10.4.0 \
        tensorboard

# Project code
WORKDIR /workspace
COPY . /workspace/

# Default: bash
ENV PYTHON=/opt/conda/bin/python
CMD ["/bin/bash"]

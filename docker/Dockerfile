FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
ENV OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
    NUMEXPR_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
COPY requirements.lock /opt/requirements.lock
RUN python -m pip install --only-binary=:all: --require-hashes -r /opt/requirements.lock \
 && python -c "import numpy, scipy; assert numpy.__version__ == '1.26.4' and scipy.__version__ == '1.14.1'" \
 && mkdir -p /workspace/output /logs/verifier
WORKDIR /workspace

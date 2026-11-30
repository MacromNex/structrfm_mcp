FROM condaforge/miniforge3:24.11.3-2

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# structRFM source (scripts import repo/structRFM/{scripts,tasks}; the fine-tuned
# SSP head needs the bundled Python-3.8 interface*.so), pinned commit
ARG STRUCTRFM_COMMIT=6d020897bec2cc018cabad62645b2e45f849e2f1
RUN for i in 1 2 3; do git clone https://github.com/heqin-zhu/structRFM /app/repo/structRFM && break || sleep 10; done \
    && git -C /app/repo/structRFM checkout ${STRUCTRFM_COMMIT} \
    && rm -rf /app/repo/structRFM/.git

# Main env (/app/env, Python 3.10): MCP server + six of the seven job scripts.
# PyTorch CUDA wheels bundle their own CUDA runtime; run with `--gpus all`.
RUN mamba create -y -p /app/env python=3.10 pip && mamba clean -afy
RUN /app/env/bin/pip install --no-cache-dir \
      torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
RUN /app/env/bin/pip install --no-cache-dir \
      fastmcp==4.1.8 mcp==2.3.0 loguru \
      numpy==1.24.3 pandas==2.0.3 pyyaml scikit-learn==1.3.0 scipy \
      transformers==4.45.1 tokenizers==0.20.3 safetensors==0.5.2 datasets==3.1.0 \
      accelerate einops==0.7.0 tqdm BPfold==0.3.1 matplotlib seaborn \
    && /app/env/bin/pip install --no-cache-dir --no-deps /app/repo/structRFM

# Legacy env (/app/env_py3.8): server.py runs predict_secondary_structure_finetuned.py
# with MCP_ROOT/env_py3.8/bin/python (its folding head is a cpython-38 extension).
RUN mamba create -y -p /app/env_py3.8 python=3.8 pip && mamba clean -afy
RUN /app/env_py3.8/bin/pip install --no-cache-dir \
      torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
RUN /app/env_py3.8/bin/pip install --no-cache-dir \
      numpy==1.24.3 pandas==2.0.3 pyyaml scikit-learn==1.3.0 scipy \
      transformers==4.45.1 tokenizers==0.20.3 safetensors==0.5.2 datasets==3.1.0 \
      einops==0.7.0 tqdm BPfold==0.3.1 \
    && /app/env_py3.8/bin/pip install --no-cache-dir --no-deps /app/repo/structRFM

# Bake weights (GitHub release v0.0.8) at the paths scripts/lib/structrfm_utils.py expects:
# weights/structRFM_checkpoint/ (base model) and weights/structRFM_SSP_bpRNA1m.pt (SSP head)
ARG REL=https://github.com/heqin-zhu/structRFM/releases/download/v0.0.8
RUN mkdir -p /app/weights && cd /app/weights \
    && wget -q --tries=3 -O structRFM_checkpoint.tar.gz ${REL}/structRFM_checkpoint.tar.gz \
    && wget -q --tries=3 -O structRFM_SSP_bpRNA1m.pt ${REL}/structRFM_SSP_bpRNA1m.pt \
    && echo "244c58199dde85e2860c135fb6ec9f9e2d763acee1270a04aaf9019dd83e8868  structRFM_checkpoint.tar.gz" | sha256sum -c - \
    && echo "689e09e0ad3b51af19b03cb32ea3be5237384c3c9aa5716dff29989098e12145  structRFM_SSP_bpRNA1m.pt" | sha256sum -c - \
    && tar -xzf structRFM_checkpoint.tar.gz && rm structRFM_checkpoint.tar.gz \
    && echo "f6fb2c0770e5d4f5b19bdc899572d36b0d0873776b720c973ca508de6b56adfb  structRFM_checkpoint/model.safetensors" | sha256sum -c - \
    && chmod -R a+rX /app/weights

COPY --chmod=a+rX src/ ./src/
COPY --chmod=a+rX scripts/ ./scripts/
COPY --chmod=a+rX examples/ ./examples/

RUN mkdir -p /app/jobs /app/results /app/tmp \
    && chmod a+rwx /app/jobs /app/results /app/tmp

# Scripts confine file paths to MCP_ROOT (/app) unless STRUCTRFM_ALLOWED_ROOTS widens it;
# inside the container the user's mounted `pwd` must be reachable.
ENV HOME=/tmp \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    TORCHINDUCTOR_CACHE_DIR=/tmp/torch_cache \
    HF_HOME=/tmp/hf \
    STRUCTRFM_ALLOWED_ROOTS=/ \
    PATH=/app/env/bin:$PATH
ENTRYPOINT []
CMD ["/app/env/bin/python", "src/server.py"]

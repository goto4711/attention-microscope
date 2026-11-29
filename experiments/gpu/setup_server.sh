#!/usr/bin/env bash
# One-off setup on the GPU server, run inside the work folder (made private by sync).
# Everything lives in this folder: the Python environment (.venv), the Hugging Face cache
# (data/hf_cache) and the uv cache (.uv-cache), so cleanup_server.sh removes all of it.
set -euo pipefail
# keep every cache inside the work folder, so cleanup_server.sh removes it all
export HF_HOME="$PWD/data/hf_cache" XDG_CACHE_HOME="$PWD/.cache" TRITON_CACHE_DIR="$PWD/.cache/triton" TORCH_HOME="$PWD/.cache/torch"
export UV_CACHE_DIR="$PWD/.uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/.uv-python"
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install -r experiments/requirements.txt
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0)); x=torch.randn(512,512,device='cuda'); print('matmul ok', float((x@x).sum())!=0)"

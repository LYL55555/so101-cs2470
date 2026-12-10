#!/usr/bin/env bash
# Run on Colab Linux only. No changes to the Mac environments.
set -euo pipefail
PI05_CLOUD_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
[[ "$(uname -s)" = Linux ]] || { echo 'Colab Linux only'; exit 1; }
python3 -m pip install 'uv>=0.8,<1'
uv venv --python 3.12 "$PI05_CLOUD_ROOT/.venv"
uv pip install --python "$PI05_CLOUD_ROOT/.venv/bin/python" \
  torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$PI05_CLOUD_ROOT/.venv/bin/python" \
  -e "$PI05_CLOUD_ROOT/vendor/hiwonder-SoArm-101[pi]" \
  torch==2.10.0 torchvision==0.25.0 torchcodec==0.10.0 transformers==5.3.0 \
  accelerate==1.15.0 datasets==4.8.5 numpy==2.2.6 safetensors==0.8.0 \
  'google-api-python-client>=2,<3'
uv pip check --python "$PI05_CLOUD_ROOT/.venv/bin/python"
"$PI05_CLOUD_ROOT/.venv/bin/python" -c 'import torch; from torchcodec.decoders import VideoDecoder; from lerobot.policies.pi05 import PI05Policy; assert torch.cuda.is_available(); assert torch.cuda.is_bf16_supported(); print(torch.__version__,torch.cuda.get_device_name(0))'

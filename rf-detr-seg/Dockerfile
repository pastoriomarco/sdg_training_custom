# RF-DETR-Seg training on NVIDIA's NGC PyTorch (arm64 build runs on Jetson Thor; amd64 on x86 GPUs).
# The NGC torch/torchvision/numpy are pinned so pip does not replace them with generic wheels.
ARG BASE=nvcr.io/nvidia/pytorch:26.10-py3
FROM ${BASE}
RUN pip freeze | grep -i -E "^(torch|torchvision|numpy|triton)==" > /tmp/ngc-pins.txt && cat /tmp/ngc-pins.txt \
    && pip install --no-cache-dir -c /tmp/ngc-pins.txt "rfdetr[train,onnx]==1.12.1" \
    && python -c "import torch, rfdetr; print('torch', torch.__version__, 'rfdetr', rfdetr.__version__ if hasattr(rfdetr, '__version__') else 'ok')"
WORKDIR /work

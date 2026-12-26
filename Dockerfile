# MAGIC (ICRA 2025): scooping, hanging and hooking in SAPIEN 2 with DINOv2 features and curvature.
#
# 1. Assets of the authors (49 MB, Google Drive link of the README):
#      bash docker/fetch_assets.sh ./magic_data        # gives ./magic_data/assets
# 2. Build:
#      docker build -t magic:demo .
# 3. Demo (one README case per task, FG and Arm; about 10 min):
#      mkdir -p out && chmod 777 out
#      docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all \
#        -v "$PWD/magic_data/assets:/magic/assets:ro" -v "$PWD/out:/out" magic:demo
#    Without a GPU (slower): see docker/cpu/Dockerfile.
# 4. Table I of the paper (hours; can be stopped and started again):
#      ... magic:demo python3 docker/benchmark.py scooping_fg hanging_fg hooking_fg \
#          scooping_arm hanging_arm hooking_arm
#      ... magic:demo python3 docker/summarize.py
#    Scores for the tool choice in hooking (about 25 min on the CPU): ... python3 docker/tool_scores.py run, then table
FROM python:3.10-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
      git curl ca-certificates libvulkan1 libgl1 libegl1 libglib2.0-0 \
      libx11-6 libxext6 libsm6 libxrender1 libgomp1 libtk8.6 \
    && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
# --no-deps: pip rejects the typing-extensions file of the PyTorch index (inconsistent name); it comes from PyPI below
RUN pip install --no-deps torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121

# requirements.txt without jupyter, and without diffusers/accelerate (only for DIFT and SD-DINO).
# uv finds the versions before it downloads, and can go on after a broken download.
COPY requirements.txt docker/constraints.txt /tmp/req/
RUN pip install uv==0.5.29
RUN --mount=type=cache,target=/root/.cache/uv \
    grep -vE '^(jupyter|diffusers|accelerate)' /tmp/req/requirements.txt > /tmp/req/r.txt \
    && export UV_HTTP_TIMEOUT=600 UV_LINK_MODE=copy UV_CONCURRENT_DOWNLOADS=6 \
    && for i in 1 2 3 4 5; do \
         uv pip install --system --prerelease=allow --exclude-newer 2025-03-15 -r /tmp/req/r.txt -c /tmp/req/constraints.txt && break; \
         [ "$i" = 5 ] && exit 1; sleep 10; done

# DINOv2 ViT-B/14 in the torch.hub cache: code of October 2024 and the public weights
ENV TORCH_HOME=/opt/torch
RUN mkdir -p /opt/torch/hub/checkpoints \
    && git clone -q https://github.com/facebookresearch/dinov2 /opt/torch/hub/facebookresearch_dinov2_main \
    && git -C /opt/torch/hub/facebookresearch_dinov2_main checkout -q 85a24602099d397264d5b30461ad7f3bfd726ca1 \
    && curl -fL --retry 10 -C - -o /opt/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth \
         https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth

WORKDIR /magic
COPY env env
COPY image_features/*.py image_features/
COPY image_features/utils image_features/utils
COPY magic magic
COPY manipulation_utils manipulation_utils
COPY reference reference
COPY scripts scripts
COPY utils utils
COPY docker docker
RUN mkdir -p /out && useradd -m magic && chown magic /out /opt/torch/hub
ENV PYTHONPATH=/magic MPLBACKEND=Agg PYTHONUNBUFFERED=1 MAGIC_OUT=/out
# SAPIEN 2.2 looks for Vulkan drivers only in /usr/share; the NVIDIA runtime puts its file in /etc
ENV VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
USER magic
CMD ["python3", "docker/demo.py"]

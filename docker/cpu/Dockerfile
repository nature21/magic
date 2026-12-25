# MAGIC without a GPU: SAPIEN 2.2 on the software Vulkan driver lavapipe (Mesa 25.0 of Debian 13), DINOv2 on the CPU.
#
#   docker build -t magic:demo .                                  # the image of the main Dockerfile first
#   docker build -t magic:cpu --build-arg BASE=magic:demo docker/cpu
#   docker run --rm -v "$PWD/magic_data/assets:/magic/assets:ro" -v "$PWD/out:/out" magic:cpu
#
# lavapipe has every Vulkan extension that SAPIEN 2.2 asks for, but not VK_KHR_external_semaphore_fd, which
# only serves CUDA. The small layer in lavapipe_layer.c takes it out of the request.
ARG BASE=magic:demo
FROM ${BASE}
USER root
RUN sed -i 's/bookworm/trixie/g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends mesa-vulkan-drivers libvulkan-dev gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY lavapipe_layer.c lavapipe_layer.json /opt/lavapipe/
RUN gcc -shared -fPIC -O2 -Wall -fvisibility=hidden -o /opt/lavapipe/liblavapipe_layer.so /opt/lavapipe/lavapipe_layer.c
ENV VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json VK_LAYER_PATH=/opt/lavapipe \
    VK_INSTANCE_LAYERS=VK_LAYER_MAGIC_lavapipe LP_NUM_THREADS=3
USER magic

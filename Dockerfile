# The segmentation pipeline in a container, for a workstation or a cluster.
#
#   docker build -t cell-seg .
#   docker run --rm -v "$PWD/data:/data" cell-seg segment_3d.py /data/stack.czi -o /data/results
#   docker run --rm -v "$PWD/data:/data" cell-seg segment_3d.py /data/stack.czi --unet models/unet3d_synthetic.pt -o /data/results
#
# PyTorch (for the 3D U-Net, unet_3d.py) comes from TORCH_INDEX: by default the
# CPU build. For a GPU image, a CUDA build, e.g.
#   docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128 -t cell-seg:gpu .
# and run it with --gpus all, or on a cluster convert it for Apptainer:
#   apptainer build cell-seg.sif docker-daemon://cell-seg:gpu   then   apptainer exec --nv cell-seg.sif python ...
# TORCH_INDEX="" leaves PyTorch out.
FROM python:3.13-slim-trixie

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

WORKDIR /app
COPY pyproject.toml poetry.lock ./
RUN pip install "poetry==2.5.3" \
 && poetry config virtualenvs.create false \
 && poetry install --only main --no-root --no-interaction \
 && if [ -n "$TORCH_INDEX" ]; then pip install "torch>=2.5" --index-url "$TORCH_INDEX"; fi \
 && rm -rf /root/.cache

COPY . .
ENTRYPOINT ["python"]
CMD ["segment_3d.py", "--help"]

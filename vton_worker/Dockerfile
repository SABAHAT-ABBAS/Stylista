FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VTON_WEIGHTS_DIR=/weights \
    VTON_DTYPE=auto \
    VTON_PRELOAD=1 \
    VTON_ALLOW_CPU=0

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Clone FASHN VTON v1.5 and install its non-torch dependencies without overwriting CUDA PyTorch
RUN git clone --depth 1 https://github.com/fashn-AI/fashn-vton-1.5.git /opt/fashn-vton-1.5 && \
    python -c "import tomllib, subprocess, sys; \
    deps = tomllib.loads(open('/opt/fashn-vton-1.5/pyproject.toml', 'rb').read().decode())['project']['dependencies']; \
    filtered = [d for d in deps if not d.lower().lstrip().startswith(('torch==', 'torch>', 'torch<', 'torch~', 'torch ', 'torchvision')) and d.lower().strip() not in ('torch', 'torchvision')]; \
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', *filtered], check=True)" && \
    pip install --no-cache-dir --no-deps -e /opt/fashn-vton-1.5

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY server.py /app/server.py
COPY LICENSES.md /app/LICENSES.md

VOLUME ["/weights"]
EXPOSE 8001

# Download weights into /weights once before starting (or mount a persistent /weights volume):
#   docker run --gpus all -v vton_weights:/weights <image> \
#     python /opt/fashn-vton-1.5/scripts/download_weights.py --weights-dir /weights
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8001"]

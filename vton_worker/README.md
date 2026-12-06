# Stylista Independent Mannequin VTON GPU Worker (`vton_worker/`)

Standalone FastAPI GPU microservice that runs Apache-2.0 **FASHN VTON v1.5** independently of Kaggle and independently of Stylista's main backend database.

> **Important Status Note**: This worker has been statically verified and tested via mocked backend integration tests, but **has not yet been executed on a dedicated non-Kaggle GPU host**. Run the smoke test below on your target CUDA GPU server before enabling it for end users.
>
> **Licensing Notice**: Read [LICENSES.md](./LICENSES.md) before any commercial deployment — `fashn-human-parser` carries a **non-commercial research/evaluation** licence (NVIDIA SegFormer).

---

## Hardware Requirements

- **GPU**: NVIDIA CUDA GPU with **≥ 8 GB VRAM** (Stage 1–3 benchmarks on Tesla T4 15 GB measured **`3.68 GB` peak reserved VRAM** in `torch.float16`).
- **Disk**: ~4–5 GB for Docker image + downloaded model weights in `/weights`.
- **Expected Latency (30 steps, FP16/BF16)**:
  - Tesla T4 (FP16): `~68 s` per garment step (`~3.4 min` for 3 garments: `shirt → trousers → jacket`)
  - L4 / A10G (BF16): `~15–25 s` per garment step
  - A100 / H100 (BF16): `~5–10 s` per garment step

---

## Option 1: Docker GPU Deployment (Recommended)

1. **Build the image** (on any host with NVIDIA Container Toolkit):
   ```bash
   cd vton_worker
   docker build -t stylista-vton-worker:latest .
   ```

2. **Download model weights once into a persistent Docker volume** (never stored on your laptop):
   ```bash
   docker run --rm --gpus all -v stylista_vton_weights:/weights stylista-vton-worker:latest \
     python /opt/fashn-vton-1.5/scripts/download_weights.py --weights-dir /weights
   ```

3. **Start the worker**:
   ```bash
   docker run -d --name stylista-vton-worker \
     --gpus all \
     -p 8001:8001 \
     -v stylista_vton_weights:/weights \
     -e VTON_WORKER_TOKEN="your-strong-shared-secret" \
     -e VTON_DTYPE="auto" \
     -e VTON_PRELOAD="1" \
     stylista-vton-worker:latest
   ```

4. **Verify health**:
   ```bash
   curl -H "Authorization: Bearer your-strong-shared-secret" http://<gpu-host>:8001/health
   ```
   Expected response once loaded:
   ```json
   {"status":"ready","model_loaded":true,"device":"cuda","gpu_name":"Tesla T4","dtype":"torch.float16"}
   ```

---

## Option 2: Bare-Metal Linux / Windows CUDA Server

1. Create a Python 3.11/3.12 virtual environment with CUDA PyTorch installed.
2. Clone `fashn-AI/fashn-vton-1.5`, install non-torch deps + `pip install --no-deps -e /path/to/fashn-vton-1.5`.
3. Install worker dependencies: `pip install -r vton_worker/requirements.txt`.
4. Download weights once: `python /path/to/fashn-vton-1.5/scripts/download_weights.py --weights-dir /path/to/weights`.
5. Copy `vton_worker/.env.example` to `.env`, set `VTON_WEIGHTS_DIR` and `VTON_WORKER_TOKEN`, and start:
   ```bash
   uvicorn server:app --host 0.0.0.0 --port 8001
   ```

---

## Connect Stylista Backend to the Worker

In `backend/.env`:
```env
VTON_WORKER_URL=http://<gpu-host>:8001
VTON_WORKER_TOKEN=your-strong-shared-secret
VTON_WORKER_TIMEOUT_SEC=240
```
Restart the Stylista FastAPI backend. Keep `VTON_WORKER_URL` blank when no GPU host is running — **Board view continues to work normally**, and Mannequin view cleanly reports `unavailable`.

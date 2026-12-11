FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

WORKDIR /workspace
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Default: run CPU-safe verification suite (override CMD for T4 GPU benchmarks)
CMD ["python", "-m", "carrykv.phase3_security"]

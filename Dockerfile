# Pramana hosted demo for a free Hugging Face CPU Space (2 vCPU, 16 GB RAM).
# AyurParam runs on the CPU in bfloat16 (~1 token/s), so answers prepared on a GPU are reused
# (GENERATION=cache_first) and re-verified live; see docs/technical_report.md, section 10.
#   docker build -t pramana . && docker run -p 7860:7860 pramana
FROM python:3.11-slim

# Hugging Face runs Docker Spaces as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
WORKDIR /home/user/app

COPY --chown=user backend/requirements.txt backend/requirements-space.txt backend/
RUN pip install --no-cache-dir --user torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r backend/requirements-space.txt

# Models (~14 GB): this layer depends only on the download script, so it is reused when
# code or data change.
COPY --chown=user backend/scripts/fetch_space_models.py backend/scripts/
RUN python backend/scripts/fetch_space_models.py download

COPY --chown=user backend/pramana backend/pramana
COPY --chown=user data data
COPY --chown=user frontend frontend
ENV GENERATION=cache_first
RUN python backend/scripts/fetch_space_models.py index

ENV LLM_BACKEND=transformers AYURPARAM_CPU_DTYPE=bfloat16 LIVE_MAX_NEW_TOKENS=96 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
EXPOSE 7860
WORKDIR /home/user/app/backend
CMD ["python", "-m", "uvicorn", "pramana.main:app", "--host", "0.0.0.0", "--port", "7860"]

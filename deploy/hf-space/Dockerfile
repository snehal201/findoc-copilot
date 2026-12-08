# Hugging Face Space (Docker SDK) for the retrieval-only public demo.
# The Space repo only needs this file and README.md: the code is pulled from GitHub at build time
# and the index is built from the fictional sample documents in data/sample.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# Spaces run the container as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    DEMO_MODE=true RETRIEVAL_MODE=hybrid HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user

ARG REPO=https://github.com/snehal201/findoc-copilot.git
ARG REF=main
RUN git clone --depth 1 --branch ${REF} ${REPO} app
WORKDIR /home/user/app

RUN pip install --user torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --user -r requirements.txt \
    && pip install --user -e .

# Build the index (and download the embedding model) at build time so the Space starts fast
RUN python -m findoc.cli ingest

EXPOSE 7860
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]

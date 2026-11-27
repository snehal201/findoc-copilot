FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1

# CPU-only torch keeps the image small
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml .
COPY src ./src
COPY app ./app
RUN pip install -e .

EXPOSE 8000 8501
CMD ["uvicorn", "findoc.api:app", "--host", "0.0.0.0", "--port", "8000"]

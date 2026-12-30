FROM python:3.11-slim

ENV OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt \
    && pip install --no-cache-dir waitress

COPY . .

WORKDIR /app/NST_Code
EXPOSE 7860

CMD ["sh", "-c", "waitress-serve --host=0.0.0.0 --port=${PORT:-7860} --threads=4 app:app"]

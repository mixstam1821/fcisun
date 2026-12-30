# fcisun service (CPU only: a forecast needs no GPU)
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install "fcicube[all] @ https://github.com/mixstam1821/fcicube/archive/refs/heads/main.zip"
COPY pyproject.toml README.md LICENSE /src/
COPY src /src/src
RUN pip install /src && useradd -m -u 1000 fcisun && mkdir -p /data /work /config && chown fcisun /data /work
USER fcisun
WORKDIR /work
ENTRYPOINT ["fcisun"]
CMD ["--help"]

FROM python:3.12-slim

# Single layer, no recommends, lists removed — every MiB counts against the
# 4 GiB image cap in DOCKER_SUBMISSION.md.
RUN apt-get update && \
    apt-get install --no-install-recommends -y \
        tesseract-ocr \
        tesseract-ocr-eng \
        poppler-utils \
        libgl1 \
        libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies before source so source edits don't bust the pip layer.
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# One COPY per directory with an explicit destination path. A single
# multi-source `COPY mib/ rules/ run.sh ./` splices the *contents* of both
# directories into /app, leaving no `mib` package for `python3 -m mib.cli`
# and no rules/policy.yaml to load.
COPY mib/ /app/mib/
COPY rules/ /app/rules/
COPY run.sh /app/run.sh
RUN chmod +x /app/run.sh

# The scoring container runs --read-only with only /tmp writable, so everything
# transient must land under TMPDIR. The thread caps stop BLAS from
# oversubscribing the 4 vCPUs we parallelise across ourselves.
ENV PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONDONTWRITEBYTECODE=1 \
    TMPDIR=/tmp \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

ENTRYPOINT ["/app/run.sh"]

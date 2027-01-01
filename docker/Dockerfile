# Interactive incremental learning / TP-KMP (RA-L 2025, 10.1109/LRA.2025.3542209): headless image, CPU only.
# Build from the root of the repository:
#
#   docker build -t loci:demo -f docker/Dockerfile .
#   docker run --rm --init loci:demo                                          # the four experiments, checked
#   docker run --rm --init loci:demo python -m pytest -q tests                # your tests
#   docker run --rm --init loci:demo python docker/demo/extra_checks.py       # causes, seeds, leave-one-out
#   docker run --rm --init loci:demo python docker/demo/frame_checks.py       # remarks on experiments 0 to 3
#
# To keep the figures and numbers: mkdir -p out && chmod 777 out, and add -e OUT_DIR=/out -v "$PWD/out:/out".
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/mpl \
    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && useradd --create-home --uid 1000 demo
COPY --chown=demo:demo . /opt/loci
RUN pip install --no-cache-dir --no-deps -e /opt/loci
WORKDIR /opt/loci
USER demo
CMD ["python", "docker/demo/run_demo.py"]

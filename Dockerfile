# Image for the web demo (demo/) and nothing else. Training does not use Docker: see docs/RUNBOOK.md.
#
# The build context is the repo root, because the server imports mgpt/. The weights file is not in git:
# put it at demo/weights/r4-mla.pt before building (demo/README.md says where it comes from).
#
#   gcloud run deploy mgpt-demo --source . ...      the full command is in demo/README.md
#   docker build -t mgpt-demo . && docker run --rm -p 8080:8080 mgpt-demo      then open http://localhost:8080

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TIKTOKEN_CACHE_DIR=/app/.tiktoken

WORKDIR /app

# torch from the CPU-only index: the default Linux wheel bundles CUDA and is several GB. Same version as uv.lock.
COPY demo/requirements.txt demo/requirements.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 \
 && pip install -r demo/requirements.txt

# The GPT-2 vocabulary is a download. Fetch it now so the running container needs no internet.
RUN python -c "import tiktoken; tiktoken.get_encoding('gpt2')"

COPY mgpt/ mgpt/
COPY demo/__init__.py demo/server.py demo/index.html demo/
COPY demo/weights/ demo/weights/
RUN ls demo/weights/*.pt >/dev/null 2>&1 \
 || { echo "No weights file in demo/weights/. See demo/README.md, step 1." >&2; exit 1; }

RUN useradd --system --no-create-home demo
USER demo

# MGPT_WEIGHTS picks the file; PORT is what Cloud Run sets anyway.
ENV MGPT_WEIGHTS=demo/weights/r4-mla.pt \
    PORT=8080
EXPOSE 8080
CMD ["python", "-m", "demo.server", "--host", "0.0.0.0"]

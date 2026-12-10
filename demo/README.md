# Demo: talk to a trained model in a browser

A small web page that sends what you type to one of the ladder's models and streams back what it writes.
By default it serves `r4-mla`, the top rung (RoPE, RMSNorm, SwiGLU and MLA; validation loss 3.180).

These are base language models. They continue text; nothing taught them to answer or to take turns. The page
has two modes: **Ask** writes your message as `Q: ... A:` and lets the model write the answer line, and
**Continue** feeds your text as it is. Expect fluent, confident, unreliable text. The page says so.

## What is here

| File | What it is |
|---|---|
| `server.py` | The server: loads one model, serves the page, streams replies. Standard-library HTTP, no web framework. |
| `index.html` | The page. One file, no build step, no outside scripts. |
| `export_weights.py` | Turns a 1.4 GB training checkpoint into a 475 MB weights file (drops the optimizer state). |
| `requirements.txt` | The image's packages beside torch. |
| `weights/` | Where the weights file goes. Not in git (`*.pt` is ignored, and GitHub refuses files over 100 MB). |
| `../Dockerfile`, `../.gcloudignore`, `../.dockerignore` | The container image, and what gets uploaded to build it. They sit in the repo root because the image needs `mgpt/` too. |

Tests: `uv run pytest tests/test_demo.py` (26 tests, offline, about 6 seconds).

## Run it on a laptop

From the repo root, with the weights file in place (step 1 below):

```bash
uv run python -m demo.server --weights demo/weights/r4-mla.pt
```

Then open http://127.0.0.1:8765. If you have fetched checkpoints in `results/`, any rung works without an
export: `uv run python -m demo.server --run r1-rope`.

## Put it on Cloud Run

### 1. Get the weights file

Get `r4-mla.pt` from Matthew (475 MB) and put it at `demo/weights/r4-mla.pt`. Check that it arrived whole:

```bash
shasum -a 256 demo/weights/r4-mla.pt
# ef11edd837d58e7a4c02d73557111a60470510ec3741ef6f4056de26a06d7189
```

You can also build it yourself, if the bucket still holds the checkpoints and you can read it. This downloads
all six runs (about 16 GB):

```bash
cloud/fetch_results.sh --with-checkpoints
uv run python -m demo.export_weights          # writes demo/weights/r4-mla.pt and prints its sha256
```

### 2. Try on your machine what the container will run

```bash
uv run python -m demo.server --weights demo/weights/r4-mla.pt --device cpu
```

Open http://127.0.0.1:8765 and ask it something. If this works, the code and the weights file are fine, and
anything that goes wrong later is about the cloud.

### 3. Deploy

From the repo root, signed in to gcloud (`gcloud auth login`), with your project id filled in:

```bash
gcloud run deploy mgpt-demo \
  --project YOUR_PROJECT_ID \
  --region us-central1 \
  --source . \
  --memory 4Gi --cpu 4 --cpu-boost \
  --concurrency 4 --max-instances 1 --timeout 300 \
  --allow-unauthenticated
```

This uploads the `Dockerfile`, `mgpt/` and `demo/` (weights included, so about 475 MB) to Cloud Build, builds
the image there, deploys it, and prints the service URL. The first time in a project it asks to enable the
Cloud Run, Cloud Build and Artifact Registry APIs and to create an image repository. Say yes.

Why these settings:

| Setting | Why |
|---|---|
| `--source .` | Cloud Build makes the image on x86-64. An image built on an Apple-silicon Mac would be arm64 and would not start on Cloud Run. |
| `--memory 4Gi` | The server process used 1.8 GB on the laptop. 2 GiB is too close. |
| `--cpu 4` | Generation is all CPU and there is no KV cache: every new token reruns the whole context. |
| `--max-instances 1` | Caps the cost at one instance. With no visitors it scales to zero and costs nothing. |
| `--concurrency 4` | One reply is written at a time; the rest is for page loads. A second person asking at the same moment waits up to 15 seconds, then is told the model is busy. |
| `--timeout 300` | Room for a long reply on a slow CPU. |
| `--allow-unauthenticated` | Makes the URL public, so a grader can open it without a Google account. |

### 4. Check it

Open the URL. The header should read `r4-mla`, `118.6M parameters`, `validation loss 3.180`, `Running on a CPU`.
Ask it something, then look at the server's own log, which has one line per reply with its speed:

```bash
gcloud run services logs read mgpt-demo --project YOUR_PROJECT_ID --region us-central1 --limit 20
```

Two places in the repo still say there is no Cloud Run service: the "About deployment" paragraph in the root
`README.md`, and `deploy_url` in `submission.json`, which points at the repository. If this service is to be
the project's deployment, put its URL in both.

### Taking it down

```bash
gcloud run services delete mgpt-demo --project YOUR_PROJECT_ID --region us-central1
```

The built image stays in Artifact Registry (repository `cloud-run-source-deploy`) and the uploaded source in a
Cloud Storage bucket named after the project. Both are about half a gigabyte; delete them in the console if
you want the project back to zero.

## What has been verified, and what has not

Verified on Matthew's laptop, 2026-12-09:

- The server and the export pass their tests.
- The exported file holds exactly the checkpoint's weights: the export reads the file back and compares every
  tensor, bit for bit.
- The server runs from the weights file, on CPU, in a fresh environment holding only the image's packages and
  only the files the image copies (`mgpt/`, `demo/`).
- torch 2.14.1 from the CPU-only index and the pinned packages resolve for Linux x86-64 and Python 3.12.

Not verified by anyone yet:

- **The Docker build.** The laptop has no Docker, so the `Dockerfile` has never been built.
- **The deploy.** The gcloud command above has never been run. Its flags were checked against gcloud's help
  text (SDK 586), nothing more.
- **Speed and cold start in the cloud.** On two M4 cores it wrote 31 tokens per second after a short
  question and 7 after 300 tokens of context. Cloud Run's cores are slower. A cold start loaded in 4 seconds
  on the laptop; in the cloud, add the time to start the container.

Please update this section after the first deploy, whichever way it goes.

## If something goes wrong

| What you see | Likely cause | What to do |
|---|---|---|
| The deploy ends with a warning about setting the IAM policy, or the URL answers `403 Forbidden` | The project sits under the columbia.edu organisation, which may forbid public services. We hit an organisation policy once before (research log, 2026-12-01). | The service is running, just not public. Reach it from your machine with `gcloud run services proxy mgpt-demo --project YOUR_PROJECT_ID --region us-central1 --port 8080`, then open http://localhost:8080. For a public link, deploy in a personal project. |
| The build stops at `No weights file in demo/weights/` | The file is missing, or it was not uploaded. | Step 1. Also check that `.gcloudignore` is in the repo root: without it gcloud skips `*.pt`. |
| The build fails at `pip install` | A pinned version is not on the index for Linux. | Read the pip error. The pins are in the `Dockerfile` (torch) and `requirements.txt`; they should match `uv.lock`. |
| The service deploys but never becomes ready, or restarts | Out of memory while loading, or the weights file is not the one `MGPT_WEIGHTS` names. | Read the logs (step 4). The server prints one clear line when it cannot find or read the file. |
| Replies are much slower than expected | torch started more threads than the instance has cores. | Add `--set-env-vars MGPT_THREADS=4` to the deploy command. |
| "The model is busy writing another reply" | Someone else is mid-reply. | Wait and ask again. |

## Serving a different rung

Export it and point the service at it. Every `.pt` in `demo/weights/` goes into the image, so remove the ones
you do not need.

```bash
uv run python -m demo.export_weights --run r1-rope
gcloud run deploy mgpt-demo ... --set-env-vars MGPT_WEIGHTS=demo/weights/r1-rope.pt
```

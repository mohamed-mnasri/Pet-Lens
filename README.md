# PetLens

**Local ML system with VLM data screening and human-in-the-loop evaluation**

Python · PyTorch · PostgreSQL / pgvector · dbt · Ollama · FastAPI

```bash
make up && make demo      # Postgres in Docker, a seeded demo database, the page opens
```

---

PetLens is an end-to-end machine learning system that runs entirely on one laptop (Windows, RTX 2060 with 6 GB). It has five parts:

- a versioned, licence-tracked image data pipeline
- a calibrated classifier that abstains when it isn't sure
- a human-in-the-loop review loop that feeds retraining
- model promotion gated by statistical tests
- a local vision-language model used as a measured data-quality screener

The domain is pet breed recognition. The engineering patterns are the ones production teams use for document classification, defect inspection and content moderation: selective prediction, label lineage, and champion vs challenger evaluation.

## What it demonstrates

| Area | What's built |
| --- | --- |
| **Data engineering** | Reproducible dataset builds from Oxford-IIIT Pet, Wikimedia Commons and Openverse. Every image carries its licence and attribution. Near-duplicates are clustered, splits are grouped so nothing leaks between train and test, and manifests are versioned. An operational PostgreSQL schema with Alembic migrations, append-only label and identity events, a Postgres-backed job queue, and dbt marts with incremental models, snapshots, contracts and unit tests. |
| **ML engineering** | DINOv2 embeddings with linear and MLP heads, then partial fine-tuning in fp16 on a 6 GB GPU. Temperature calibration, open-set rejection with kNN in pgvector, and decision thresholds tuned on held-out real-world data. |
| **Evaluation** | Metrics reported separately for in-domain, unseen-source, domestic-cat and unknown-breed test sets and a frozen golden set, with per-class intervals, a false breed claim rate as the headline safety metric, and a paired bootstrap before any model is promoted. |
| **Human-in-the-loop** | A swipe review app with blind audits and reviewer-accuracy checks. Only reviewed labels ever reach training, and every label keeps its origin. |
| **Local AI** | A vision-language model (`qwen3-vl:4b` on Ollama) screens images with schema-validated output. Its tags are scored against human review (Cohen's kappa), not trusted, and they never set a label. |
| **Backend and real time** | FastAPI with Pydantic contracts, input hardening, upload limits with compression, a dead-letter table, a background worker, and a live webcam page with per-animal smoothing and measured FPS. |

Everything runs on one machine: **no cloud services, no paid APIs, €0 to build and run.**

## What it does

PetLens takes a photo, a 10-second clip or a live webcam feed, finds each cat and dog, and suggests the breed it *looks most like*, with a calibrated confidence. It never claims to *identify* a breed. Most cats have no breed, so "domestic cat, no clear breed" is a trained answer, and "not sure" is a valid one.

Around each prediction:

- **It abstains on purpose.** A kNN distance to the training set flags photos unlike anything seen, and a decision policy chooses between *accept*, *no clear breed* and *review*, tuned against how often an ordinary cat gets called a pedigree.
- **Evidence, not just a label.** Every answer shows the training photos it looks most like, and look-alike pairs (Ragdoll and Birman) are shown side by side.
- **Review feeds the data.** I swipe answers right or wrong; reviewed labels go into the next dataset version with their origin recorded.
- **Promotion is earned.** A new model replaces the champion only if it beats it on a frozen golden set and on sources it never trained on, no breed's recall falls by more than 10 points, and false breed claims don't rise.
- **Pet profiles.** My own pets are recognised across uploads by appearance; I can name, merge and split them, and every change is logged.
- **Numbers you can audit.** The Model health tab reads only dbt marts; the app never computes a dashboard number itself.

## Results

Measured on my machine (Windows, RTX 2060 6 GB) on dataset version `2026-11-23-53389f37`. The serving model is DINOv2 ViT-S/14 with linear heads; full numbers are in [MODEL_CARD.md](MODEL_CARD.md) and [docs/results](docs/results).

**Dataset:** 14,427 photos (7,346 Oxford-IIIT Pet, 5,686 Wikimedia Commons, 1,339 Openverse, 56 other licensed), grouped into 10,021 near-duplicate clusters so no animal appears in two splits. See [DATASET_CARD.md](DATASET_CARD.md).

| Test set | Cats top-1 | Dogs top-1 |
| --- | ---: | ---: |
| Same sources as training | 90.3% | 95.8% |
| Sources never trained on | 48.1% | 29.7% |
| Frozen golden set (359 hand-checked photos) | 93.9% (both species) | |

| What | Result |
| --- | --- |
| False breed claims on ordinary cats | **0.6%** of 174 domestic cats (target: 10% or lower) |
| Unknown breeds correctly rejected | 89.4% |
| Photo analysis, RTX 2060 | about 0.1 s per photo, 0.7 s for a 6-frame clip |
| Promotion gate | **rejected all 3 challengers** (ViT-B/14 frozen, ViT-S/14 and ViT-B/14 with the last 2 blocks fine-tuned). ViT-B/14 gained +1.4% on the golden set, but the 90% bootstrap interval crossed zero, false breed claims rose to 1.7% and one breed's recall fell 10 points. [Ablation report](docs/results/ablation-2026-11-23-53389f37.md) |
| VLM as a screener | `qwen3-vl:4b` tagged 1,500 web photos (99.4% valid JSON, 7.1 s per photo). Agreement with my reviews was at chance level (Cohen's kappa 0.00 to 0.23), so it only filters candidates out of training and never sets a label. [Report](docs/results/vlm-screen-screen-v1.md) |
| VLM naming breeds directly | 68% top-1 on the golden set vs 98% for the classifier (50 photos), but 50% vs 44% on unseen sources. [Report](docs/results/vlm-breeds-2026-11-23-53389f37.md) |
| dbt | 33 data tests plus unit tests, built in CI against fixtures |

**The honest reading:** the model is strong on photos like its training data and at refusing to over-claim, but accuracy on web photos from new sources is low (48% cats, 30% dogs). That gap is exactly what the review loop and the promotion gate are there to measure, and it is the main thing a next iteration would work on.

## Screenshots

| Identify | Swipe review |
| --- | --- |
| ![Identify tab](docs/images/ui-identify.png) | ![Review tab](docs/images/ui-review.png) |

Screenshots are from `make demo`, which seeds a database with synthetic placeholder images so the app runs without the dataset or a GPU.

## Architecture

```mermaid
flowchart LR
    subgraph Inputs
        U[Photo or 10 s clip]
        W[Webcam]
    end
    U --> I[FastAPI ingest<br/>size, type, pixel limits<br/>1024 px WebP]
    W --> L[/live page<br/>plain HTML + JS/]
    L --> P
    I -->|single files| P
    I -->|folders| Q[(Postgres job queue)] --> K[Worker]
    K --> P
    P[Detect: RF-DETR<br/>people blurred] --> E[DINOv2 embedding<br/>frozen or fine-tuned]
    E --> H[Per-species head<br/>temperature-scaled]
    E --> N[kNN open-set score<br/>+ evidence, pgvector]
    H --> D{Decision policy}
    N --> D
    D --> DB[(PostgreSQL 16<br/>+ pgvector)]
    DB --> R[Swipe review<br/>append-only label events]
    DB --> M[Pet matching<br/>identity events]
    DB --> T[dbt Core marts]
    V[VLM screener<br/>qwen3-vl:4b, batch only] --> DB
    R --> DS[Next dataset version] --> TR[Train] --> G{Promotion gate} --> DB
    T --> S[Streamlit page<br/>Identify · Pets · Review · Model health]
```

The camera and the VLM never share the 6 GB of VRAM: the camera refuses frames while a VLM job runs, and the VLM job waits while the camera page is open.

## Data model

```mermaid
erDiagram
    upload ||--o{ frame : "has"
    frame ||--o{ detection : "has"
    upload ||--o{ prediction : "gets"
    detection ||--o{ prediction : "gets"
    pet ||--o{ detection : "is seen in"
    pet ||--o{ identity_event : "history"
    detection ||--o{ identity_event : "about"
    review_card ||--o{ label_event : "answered by"
    detection ||--o{ label_event : "labelled by"
    dataset_version ||--o{ model_registry : "trains"
    eval_run ||--o{ eval_metric : "has"
    eval_run ||--o{ eval_class_metric : "has"
    eval_run ||--o{ eval_image : "has"
    job
    dead_letter
    vlm_tag
    train_image
    dataset_count
```

`label_event` and `identity_event` are append-only (a trigger refuses updates and deletes): the current label or pet of anything is derived from its events, so every change can be audited and replayed. Migrations are Alembic (`0001` to `0008`), and a test checks the tables against the Pydantic contracts the API uses.

## dbt lineage

```mermaid
flowchart LR
    subgraph sources
        s1[eval_run / eval_metric / eval_image]
        s2[prediction / upload]
        s3[label_event / review_card]
        s4[model_registry]
        s5[dataset_count]
        s6[vlm_tag]
        s7[pet / detection / frame / identity_event]
    end
    s1 --> stg_eval[stg_eval_*]
    s2 --> stg_p[stg_predictions, stg_uploads] --> int_p[int_predictions]
    s3 --> stg_l[stg_label_events, stg_review_cards] --> int_l[int_label_events]
    s4 --> stg_r[stg_model_registry]
    s5 --> stg_d[stg_dataset_counts]
    s6 --> stg_v[stg_vlm_tags]
    s7 --> stg_pets[stg_pets, stg_detections, stg_identity_events]
    stg_eval --> acc[mart_accuracy] --> reg[mart_model_registry]
    stg_r --> reg
    stg_eval --> conf[mart_confused_pairs]
    stg_eval --> fail[mart_failure_slices]
    stg_eval --> abst[mart_abstention]
    int_p --> abst
    int_l --> thr[mart_review_throughput]
    stg_d --> comp[mart_dataset_composition]
    stg_d --> src[mart_label_sources]
    stg_v --> vlm[mart_vlm_screening]
    stg_pets --> pets[mart_pets]
```

Snapshots (`snap_label_status`, `snap_pet_assignment`, `snap_pets`) keep the history of labels and pet assignments. `dbt build` runs in CI against fixtures, with contracts enforced and unit tests on the trickier marts.

## Stack

| Layer | Technology |
| --- | --- |
| Detection | RF-DETR (Apache 2.0 sizes) |
| Classification | DINOv2 ViT-S/14 and ViT-B/14 (timm), linear and MLP heads, partial fine-tuning in fp16, PyTorch CUDA |
| Image and video | Pillow (WebP), PyAV |
| Local VLM | Ollama, `qwen3-vl:4b` with JSON-schema output validated by Pydantic |
| API | FastAPI, Pydantic v2 |
| Storage | PostgreSQL 16 + pgvector, SQLAlchemy 2, Alembic, a Postgres-backed job queue |
| Transformation | dbt Core + dbt-postgres: incremental models, snapshots, contracts, unit tests |
| UI | Streamlit, plus a plain HTML and JavaScript live camera page |
| Quality | pytest, Ruff, mypy (strict), GitHub Actions with Postgres and a dbt build |
| Tooling | uv, Docker (Postgres only), GNU Make |

## Try it

### The demo (no dataset, no GPU)

Needs [uv](https://docs.astral.sh/uv/), Docker and GNU Make.

```bash
git clone https://github.com/mohamed-mnasri/petlens.git
cd petlens
make up      # installs packages, starts Postgres + pgvector, migrates
make demo    # seeds a separate petlens_demo database, builds the marts, opens the page
```

The demo never touches the main database. It fills `petlens_demo` with a small synthetic evaluation, a champion model entry, review answers and two made-up pets, builds the dbt marts on it, then starts the API on port 8100 and the page on port 8601. Model health, Pets, Review history and Batch jobs all work; identifying a photo says there is no trained model until you train one.

### The full pipeline

```bash
cp .env.example .env          # set DATA_DIR (D:/petlens-data on my machine)
make install-ml               # torch, timm, RF-DETR
make data                     # Oxford-IIIT Pet + Commons, grouped splits, manifest
make data-quality             # flag weak photos
make embed train              # DINOv2 embeddings, heads, calibration, policy
make golden register promote  # freeze the golden set, record the run, make it champion
make db-index                 # evidence vectors into pgvector
make api                      # http://127.0.0.1:8000 (live camera at /live)
make ui                       # http://127.0.0.1:8501
make eval dbt                 # metrics into Postgres, then the marts
make cards                    # MODEL_CARD.md, DATASET_CARD.md, ATTRIBUTION.md
```

Optional: `make finetune`, `make ablation`, `make vlm-pull vlm-screen vlm-report`, `make pets-eval`. Every target is listed with a comment in the [Makefile](Makefile).

`make check` runs Ruff, mypy and pytest. Tests that need Postgres run when `DATABASE_URL` is set.

## Data

- **Training:** the [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) (12 cat and 25 dog breeds, CC BY-SA 4.0), plus openly licensed [Wikimedia Commons](https://commons.wikimedia.org/) and Openverse photos with author and licence recorded per file.
- **Held out:** domestic cats (to count false breed claims), breeds the model doesn't know (to check it says so), sources it never trained on, and a frozen golden set of hand-checked photos.
- **Never committed:** images, weights and footage. The manifests are committed, so every dataset version can be rebuilt.

See [DATASET_CARD.md](DATASET_CARD.md), [ATTRIBUTION.md](ATTRIBUTION.md) and [docs/DATASET.md](docs/DATASET.md).

## Decisions

The main design decisions and their trade-offs are recorded as ADRs in [docs/adr](docs/adr): local-first on Windows, Postgres over DuckDB, the job queue in Postgres, a DINOv2 linear probe before fine-tuning, the VLM as a screener rather than a labeller, appearance grouping instead of a tracker, the paired promotion gate, and the live page as plain HTML.

## Limitations

- "Looks like" is a visual judgement, not ancestry. Mixed-breed dogs get the breed they resemble most.
- 12 cat breeds and 25 dog breeds. Anything else should come back as "not sure", and sometimes won't.
- Look-alike pairs (Ragdoll and Birman, British Shorthair and Russian Blue) cause most of the mistakes.
- Webcam frames in poor light are harder than photos; the live page averages over 5 frames to steady the answer.
- Some breeds have few openly licensed photos, so their numbers have wide intervals.
- Pet matching is by appearance only: two very similar cats can be merged by mistake, which is why merge and split are one click.

## Responsible use

Breed identification from a photo is uncertain, even for experts. PetLens shows top-3 suggestions with calibrated probabilities and abstains when unsure. It should **not** be used for adoption, sale, legal, veterinary or insurance decisions. People in frames are blurred before anything is stored, and the live camera keeps at most one frame every 10 seconds while an animal is in view.

## Project docs

- [docs/SPEC.md](docs/SPEC.md): the full design
- [docs/PLAN.md](docs/PLAN.md): the build plan, step by step, with implementation notes
- [CHANGELOG.md](CHANGELOG.md): what landed in each step
- [docs/WRITEUP.md](docs/WRITEUP.md): what I built, what worked, what didn't
- [MODEL_CARD.md](MODEL_CARD.md) and [DATASET_CARD.md](DATASET_CARD.md)

## Licence

No open-source licence is currently provided. All rights to the original Pet-Lens source code are reserved by the author. Reuse, redistribution, or modification requires prior permission.

Third-party datasets, APIs, libraries, and other external resources remain subject to their respective licences and terms of use.

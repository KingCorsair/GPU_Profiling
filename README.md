# GPU Profiling

How much does visual-token pruning help a vision-language model under concurrent
HTTP traffic, and what accuracy does it cost? This project measures LLaVA-1.5-7B
with the existing VisPruner implementation, comparing the unpruned **576 visual
tokens** with **128 tokens** on an NVIDIA A40.

The October 1 campaign measured **13.95% more successful completions within a
90-second arrival window at 3 requests/second**. This is a finite-window result
for the recorded batch-one serving path. Matching validated accuracy is still
pending, so the accuracy-versus-throughput conclusion is not complete.

## Inspect the current results

Start with the [October findings](csnbs/measure/OCT01_RESULTS.md),
[measurement status](csnbs/MEASUREMENT_STATUS.md), or the local dashboard:

```sh
# From the repository root; Node 20.19.x, 22.12+, or 24.
npm --prefix csnbs/frontend ci
npm --prefix csnbs/frontend run dev
```

Open **http://127.0.0.1:5173**. The default project overview includes a clearly
labeled explorer with synthetic placeholder data. Separate October and September
study pages and the run archive retain the real recorded evidence.
The dashboard uses saved local evidence and needs no GPU, model, API server,
database, or credentials.

To verify the dashboard and create a local production build:

```sh
npm --prefix csnbs/frontend test
npm --prefix csnbs/frontend run build
```

The build refreshes saved evidence, typechecks the UI, and writes a static build.
See the [frontend guide](csnbs/frontend/README.md) for contracts and downloads, or
the [measurement guide](csnbs/measure/README.md) for CPU integration checks and
separately budgeted GPU collection.

## What the October evidence supports

All seven saved campaigns completed **58 trials and 8,820 measured requests**,
plus 580 warmups, with zero request failures. The primary comparison used five
paired blocks at each of 1 and 3 requests/second. The intervals below resample
those whole paired blocks; they do not treat requests as independent trials.

| Primary study result | Median paired change | 95% paired-block bootstrap interval |
|---|---:|---:|
| Successful completions within the window at 3 RPS | +13.95% | +13.70% to +14.73% |
| Full-HTTP p50 latency at 1 RPS | 9.95% lower | 8.40% to 12.06% lower |
| Successful completions within the window at 1 RPS | 0.00% | 0.00% to 0.00% |

At 1 RPS both variants completed the offered traffic. At 3 RPS both retained
outstanding requests when arrivals stopped, so the improvement does not prove
sustainable 3-RPS capacity. Five paired blocks give limited uncertainty
resolution. GPU p99 is not claimed.

The frozen primary revision did not record actual output lengths. A later
long-instruction workload produced a median of one output token, so it did not
establish long-output behavior. Results apply to the recorded instrumentation,
batch-one execution, and 90-question dev workload; they do not demonstrate
continuous batching, unchanged accuracy, or a general production speedup.

Evidence: [fixed protocol](csnbs/measure/OCT01_PROTOCOL.md),
[verified primary report](results/campaigns/2026-10-01/llava-oct01-primary/report/report.md),
[storage verification](results/campaigns/2026-10-01/llava-oct01-primary/report/storage-verification.json),
and [collection provenance](results/provenance/2026-10-01/collection-index.json).

## How the pieces fit

```mermaid
flowchart LR
    W["Fixed workload + campaign controls"] --> H["Rithvik: open-loop HTTP harness"]
    H --> S["Amay: LLaVA serving path"]
    S --> H
    H --> R["Raw requests, manifests, resource samples"]
    R --> V["Canonical verification + reports"]
    V --> D["Benchmark dashboard + PostgreSQL archive"]
    V --> J["Accuracy/throughput join"]
    A["Sribhav: validated accuracy + identity evidence"] -. "pending" .-> J
    J --> C["Matched chart when evidence is ready"]
```

| Owner | Component |
|---|---|
| Rithvik | Controlled traffic, measurement, percentiles/comparisons, provenance, storage, deployment, CI, and benchmark dashboard |
| Amay | Serving implementation, token removal, batching, scheduling, KV cache, kernels, and Playground UI |
| Sribhav | Evaluation design, scoring/validation, compression methods, and accuracy UI |

The serving path uses Python/PyTorch/FastAPI, the accuracy service uses
Java/Spring Boot, and measurement/dashboard code uses TypeScript/React with
PostgreSQL storage. Read [AGENTS.md](AGENTS.md) before editing an owner's slice.

## Next evidence to collect

1. **Matched accuracy.** Sribhav supplies validated aggregates for both measured
   execution identities, including per-category scores and scorer/split evidence.
   The [primary-campaign handoff](csnbs/measure/accuracy-handoff.md) contains the
   exact identities and join commands. Until then, no numeric accuracy point is
   substituted from unrelated evaluations.
2. **A budgeted capacity study.** The [draft follow-up](csnbs/measure/FOLLOWUP_PROTOCOL.md)
   proposes longer repeated rate windows and actual output-length preflight.
   It is unexecuted; a latency target and GPU budget must be fixed before launch.
3. **Serving observations.** Queue admission, batching/padding, GPU stage
   boundaries, and exact KV-cache allocation remain Amay's inputs. Client
   outstanding requests are not server queue depth.

## Research context

The project asks what pruning achieves under its measured serving conditions;
it does not claim that concurrent-load pruning has never been studied. A broader
novelty claim would require a current literature review.

FastV's official repository provides both a masking-based evaluation path and
an [in-place token-dropping latency experiment](https://github.com/pkunlp-icler/FastV#latency-experiment-reproduction).
A masked control must identify that specific implementation and revision; it
does not represent every released FastV implementation. The current October
campaign compares two configurations of the vendored VisPruner path and is not
a completed FastV-versus-VisPruner comparison.

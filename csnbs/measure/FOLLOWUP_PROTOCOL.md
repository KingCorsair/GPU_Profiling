# Draft: throughput under a latency target

**Unexecuted proposal, not a frozen collection protocol.** No GPU time is
reserved, no spending budget or latency SLO has been supplied, and no campaign
configuration is launched by this document. Rithvik owns this measurement plan;
serving changes and accuracy remain with Amay and Sribhav.

## Question and decision

For the same declared workload and serving implementation, what is the highest
tested offered rate at which each visual-token setting meets a chosen full-HTTP
latency target without growing outstanding work? Compare 576 with 128 tokens,
changing only `visual_token_num`.

Before collection, fix the p95 latency limit, maximum failure rate, dispatch
lateness tolerance, outstanding-work growth tolerance, GPU-hours/spend ceiling,
request/startup/drain timeouts, and workload identity. Those values are **unset**.
Choose them for the intended use; do not derive a favorable target from the
observed comparison. Translate the frozen decision rule into reviewed campaign
controls/reporting only after the budget and SLO are fixed.

## Preliminary fixed design

| Item | Proposed value, subject to freezing before collection |
|---|---|
| Hardware | One exclusively reserved A40, same GPU UUID throughout |
| Settings | 576 and 128 visual tokens; fixed importance ratio and all other effective controls |
| Offered rates | 1, 2, 2.5, and 3 requests/second |
| Arrival window | 360 seconds per trial, longer than the October primary 90-second stress window |
| Measured budgets | Respectively 360, 720, 900, and 1,080 arrivals per trial |
| Replication | Five paired blocks per rate; saved randomized rate-block order and balanced paired leg order |
| Warmup | Ten completed requests, then settling, before every trial |

This is **40 trials, 30,600 measured requests, 400 warmups, and four hours of
arrival windows alone**. Model startup, preflight, warmup, settling, and drain
cost extra. Confirm a full wall-time/spend allowance or revise and freeze a
smaller design before collecting any comparison data. This proposed grid is
coarse; do not interpolate an exact capacity ceiling between rates.

Use the existing 90-question dev population for the initial short-response
comparison, with complete balanced cycles and identical seeded replay across
each pair. Long-output or mixed-output populations are separate studies with
their own fixed budgets; they are not silently added to this campaign.

## Preflight and provenance

1. Reserve the GPU and confirm no unrelated compute process is using it. Keep
   owned servers and results separate from the shared checkout. Record clean
   immutable serving/harness commits, checkpoint file hashes, runtime/driver,
   GPU UUID, effective settings, and container digest when available. Missing
   provenance stays unknown rather than being guessed.
2. Check the actual output-ID observation contract on both settings. Inspect
   one complete 90-question replay per setting for generated-token distributions,
   EOS/cap termination, and unavailable observations. This adds **180 preflight
   requests**, separately labeled and excluded from comparison trials. The
   October long-instruction condition had median output length one; a larger
   cap or a longer prompt is not evidence of longer responses.
3. Freeze the workload and observations after preflight. If a separate study
   requires long outputs, declare its observed-length acceptance rule before
   preflight and revise the workload if it fails. Preflight may design a future
   dev workload; it is not a held-out accuracy evaluation.
4. Use identical instrumentation for both settings. New queue/GPU-stage/KV
   observations require Amay's contract and their own overhead characterization.
   A newer serving revision creates a new study; do not merge its runs with the
   frozen October comparison or relabel the old accuracy handoff.

## Readout and stopping

The primary output is a table of each tested rate and setting, its five trial
outcomes, and whether **all** trials satisfy the frozen latency, failure,
arrival-delivery, and outstanding-work criteria. Mixed outcomes are inconclusive.
If a higher rate passes while a lower one fails, investigate and retain the
nonmonotonic evidence instead of selecting the favorable point.

Retain per-trial p50 and eligible p95, failures, successful completions within
the window, outstanding requests at its end, outstanding-work trend, and drain
time. Apply existing sample gates and paired-block analysis without pooling
requests across trials as independent repetitions. No new GPU p99 claim is part
of this proposal. Report all prescribed cells and inconclusive results.

Client outstanding requests include transport and service; they are **not server
queue depth**. A passing finite window supports the specified workload, duration,
and SLO screen. It does not prove indefinite stability or a production-wide
capacity ceiling. Sustained-capacity language requires separately budgeted
longer validation at the candidate operating point.

Stop at the frozen trial/time/spend budget even if the result is unfavorable.
Stop for diagnosis on a failed campaign, changed controls, GPU contention, or a
failed observation contract. Retain partial trials and every attempt; do not
silently replace failures or add trials until significance appears. Any retry
or extension needs a separately recorded decision and budget.

Reverify raw artifacts, export the reports and storage verification, and update
the [measurement status](../MEASUREMENT_STATUS.md) only after collection. Join
accuracy only through the [owner handoff](accuracy-handoff.md). Until then, the
[October findings](OCT01_RESULTS.md) remain the current completed evidence.

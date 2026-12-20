# Joining accuracy to serving measurements

`csnbs/join_accuracy_throughput.py` joins owner-supplied aggregate scores to an already verified canonical campaign report. It never reads answers or implements a scorer, evaluation split, or compression method. The current target is the completed **October 1 primary campaign**, comparing 576 and 128 visual tokens at 1 and 3 RPS. Matching validated accuracy remains pending. The [example](campaigns/accuracy-handoff.example.json) contains no numeric scores.

Existing `sribhav/evaluation_results_*.json` and `sribhav/evaluation_with_baseline.json` are unmatched evaluation evidence. They include aggregates/predictions and a same-category random-answer baseline, but lack the matching server revision, checkpoint-file provenance, locked split hash and validated per-category handoff required here. Preserve those files; their existence does not supply a matched accuracy point for this campaign.

## Current handoff

Give Sribhav the saved [pending primary handoff](../../results/campaigns/2026-10-01/llava-oct01-primary/accuracy-handoff/accuracy-throughput.json). Its `requiredExecutionIdentities` contains two complete identities: `baseline-A` (576 tokens) and `pruned-128` (128 tokens), each associated with ten serving trials. Both use clean server commit `356df7d66f7cf4c7524c93d7c9d373e2b920fbfc`, `important_ratio=0.5`, batch size one, greedy decoding, natural EOS, a 64-token output cap, and the recorded checkpoint/runtime. Copy the complete identity objects only after confirming that the evaluated implementation matches; this summary is not a substitute for them.

Sribhav supplies one owner-approved validated aggregate artifact covering **both** identities, the same locked evaluation population and scorer, per-category results, and retained validation/random-control references. Rithvik verifies the serving report and joins the supplied evidence. Neither owner should relabel a newer implementation as the frozen October revision to force a match; changed serving identity requires new matched measurements.

From the repository root, reverify raw evidence into a fresh temporary directory so the archived report is preserved. Node dependencies for `csnbs/measure` must already be installed with `npm --prefix csnbs/measure ci`:

```sh
handoff_dir="$(mktemp -d)"
npm --prefix csnbs/measure run report -- \
  ../../results/campaigns/2026-10-01/llava-oct01-primary/campaign.json \
  "$handoff_dir/report"
python3 csnbs/join_accuracy_throughput.py \
  --report "$handoff_dir/report/report.json" --output "$handoff_dir/pending"

# Once Sribhav supplies the completed aggregate, replace the --accuracy path:
python3 csnbs/join_accuracy_throughput.py --report "$handoff_dir/report/report.json" \
  --accuracy path/to/owner-accuracy.json --output "$handoff_dir/joint-results"
```

The first join should return `status:"pending"` and zero points. A complete matching aggregate should return `status:"ready"` and **20 trial points**; repeated serving trials reuse the two aggregate accuracy estimates. Keep rates distinct when plotting those points and show per-category results beside the overall score. Review and retain the owner artifact, joined JSON/CSV, and exact report together before making a final chart.

The JSON records hashes of its exact report/accuracy inputs. Without accuracy, it contains the required execution identities and no points; the CSV contains only column headings. A pending input must have an empty `evaluations` array. The tool never produces a placeholder chart. Existing output directories are refused. It checks input structure and matching identities; it does not repeat the canonical raw timing verification or independently adjudicate the owner's validation evidence.

## Owner aggregate contract

Use `schema:"owner-aggregate-accuracy"`, `schemaVersion:1`, `status:"validated"` and one `evaluations` entry per distinct measured execution identity. All fields below are required. No numbers in the integration tests are real accuracy evidence.

| Field in each evaluation | Required content |
|---|---|
| `evaluationId`, `scope` | Unique evaluation identity; `research` for model campaigns or `integration-only` for synthetic integration artifacts. Mixing scopes is rejected. |
| `executionIdentity` | Exactly the corresponding `identity` object emitted in the pending JSON, confirmed against the actual evaluated implementation. Never relabel different evaluation settings to make them match. |
| `evaluationGitCommit` | Full immutable 40-character evaluation-code commit. |
| `split` | `{datasetId, name, sha256, locked:true}` identifying the owner's locked evaluation population. Serving workload identity remains separate. |
| `scorer` | `{id, gitCommit, validated:true, validationMethod, validationEvidence:[{reference,sha256}]}`. References identify retained validation/agreement/hand-check evidence; a boolean without evidence is rejected. |
| `randomControl` | `{evaluationId, reference, sha256, validated:true}` identifying the owner's validated random-scoring control artifact. This join retains its provenance, not an invented control score. |
| `overall` | `{sampleCount, accuracy}`: positive integer count and the owner's reported accuracy fraction in `[0,1]`. |
| `perCategory` | Nonempty array of `{category,sampleCount,accuracy}` with unique names, positive counts no larger than the overall count, and reported fractions in `[0,1]`. Include the required project categories in the owner's evaluation; this helper does not design them. |
| `categorySemantics` | Explanation of whether categories overlap or form a partition. Scores are preserved; category scores are not pooled. |

Execution identity matches model, checkpoint revision, every checkpoint file's SHA-256/size, clean server commit, PyTorch/Transformers versions and effective configuration. This includes implementation, visual-token count, importance ratio, prompt template, decoding/EOS policy, dtype, batching and any extra effective controls. Only the local checkpoint path and download-provenance envelope are excluded; the checkpoint file inventory remains matched exactly. Input evaluation identities must retain canonical field structure and file ordering. Missing or mismatched identities are rejected, including an extra unmatched evaluation. Select one owner-approved locked artifact per identity; the tool does not choose the most favorable score.

All evaluations in a joint result must share the locked split, evaluation/scorer revisions, sample population and category-count semantics. A different split/scorer is a separate analysis. Scorer and random-control references must identify existing owner evidence; the tool validates their shape and retains their hashes, but does not retrieve them.

## Output interpretation

`accuracy-throughput.json` retains complete supplied evaluations, per-category aggregates, validation references and one point per serving run. `accuracy-throughput.csv` contains those chart-ready trial points, reported accuracy/sample count, within-window throughput, run kind, offered rate, p50, evaluation/split identity and request hash. Isolated trials report serial completion rate and have no offered load; offered rate also remains null when an older report does not identify its run kind. Repeated speed trials that reuse an aggregate score are not independent accuracy repetitions. There is no pooled percentile, accuracy confidence interval or significance claim.

Within-window throughput describes the offered workload and observation window, not maximum sustainable capacity. The primary campaign has matched baseline/candidate serving trials at two rates, but both configurations retained outstanding work at 3 RPS. Its 13.95% paired improvement applies to completions within that window; adding accuracy does not turn it into a sustainable-capacity result. The older baseline pilot, which has only one serving configuration, cannot establish a pruning tradeoff by itself. See the [October interpretation](OCT01_RESULTS.md) and [methodology](methodology.md).

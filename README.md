# TokenScope

**Version 0.2 — GPT-2 Small intervention explorer.** Does a circuit diagram tell us which changes actually matter? This release establishes the measured activation-patching baseline for that question. Testing attribution-graph predictions on held-out prompts, and extending to multimodal models, are future work.

### Explore the recorded runs

Open the [original hosted explorer](https://tokenscope.brave-skink-9516.chatgpt.site) or open `site/index.html` locally for this version. The cross-year table compares mean absolute effects and ranks across the two prompt templates. These statistics summarize the existing sweeps; no new model inference is involved. Switch prompt templates, scrub through start years, inspect the effect of patching each MLP layer, or export the selected comparison as CSV. The app loads recorded results locally and does not call a model.

For static deployment, publish only the `site/` directory with no build command. It contains the explorer and its recorded data, not the experiment source.

The two baseline CSVs and graph-audit summary are included below alongside the runnable experiment scripts.

## Reproduce the original-model baseline

The experiment sweeps the last two digits of the start year in
`The war lasted from the year 17YY to 17`, including Goodfire's discovery
prompt at YY=11. It measures the probability of valid completion suffixes
minus the probability of invalid suffixes, using the full-vocabulary softmax.
It also measures cutoff sharpness, P(YY+1) − P(YY−1). Each patch replaces one
MLP's output vector at the final position with the same vector from the 1701
prompt and measures the change on the original GPT-2 model. The corrupted
run is scored using the clean input's cutoff in every row. Layer indices are
zero-based.

Use Python 3.12 in a fresh environment:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.55.4
python baseline.py --start 11 --end 11 --output smoke.csv
python baseline.py --output baseline.csv
python baseline.py --variant published-graph --output published-graph-baseline.csv
python audit_graph.py > graph-audit.json
```

This is a single-template, single-component patching benchmark. The published
Hanna et al. reference circuit includes attention heads and edges and was
identified using a more extensive dataset and intervention protocol.

## Results from the CPU run

| Prompt variant | Mean probability difference | Mean cutoff sharpness | Most sensitive MLP blocks, descending |
|---|---:|---:|---|
| Writeup, no BOS | 0.9001 | 0.1614 | 9, 10, 8, 11 |
| Embedded graph, with BOS | 0.9128 | 0.0932 | 9, 10, 8, 11 |

Each run contains 97 clean prompts and 1,164 single-layer patches.
The MLP ordering uses mean absolute change in probability difference.
For the embedded-graph variant, patching MLP 9 reduced the score by
0.4132 on average, followed by 0.4032 for MLP 10. These are descriptive
results on one noun template. They establish a reference for the graph test.

The downloaded Goodfire export contained 160 nodes and 4,846 edges.
Reconstruction-error nodes accounted for 21.7% of summed absolute weight
on direct edges into the exported logits. This is a graph-export statistic
for a single prompt and depends on the selected edges. It is distinct
from the paper's graph scores and from intervention effects.

## Test new prompt wording

See [the 24-year prompt-wording check](experiments/prompt-wording/README.md) for a matched comparison of “war,” “festival,” and “trial.” This tests transfer of the patching baseline, not the graph ranking.

## Generate a new graph

Use a GPU and a separate virtual environment for the tracer. This command is
a tooling smoke test on Gemma with a public cross-layer transcoder. It uses
the same text prompt to exercise graph generation. The GPT-2 patching CSV
must only be compared with a graph from the matching GPT-2 model.

```bash
python -m pip install 'git+https://github.com/decoderesearch/circuit-tracer.git@255d989e93be1299d53d67b59e9fd76a0e274b14'
circuit-tracer attribute \
  --model google/gemma-2-2b \
  --transcoder_set mntss/clt-gemma-2-2b-426k \
  --prompt 'The war lasted from the year 1711 to 17' \
  --batch_size 16 --max_feature_nodes 2000 --offload cpu \
  --slug gemma-clt-smoke --graph_file_dir graphs \
  --graph_output_path gemma-clt-smoke.pt
```

Gemma weights may require accepting the model's terms and authenticating
with Hugging Face. Record the resolved checkpoint revision and GPU memory
before interpreting the run.

For GPT-2, use the publicly released
[CLT-Forge checkpoint](https://huggingface.co/flodraye/gpt2-clt-example/tree/bdf0df1351a91d9b24b91abdb26958b71fb1623c)
(6.8 GB of weights). The command below uses the loading and graph APIs from
CLT-Forge's source. It still needs GPU validation. Start with one prompt
before allocating time for the sweep. Use a separate Python 3.11 environment.

```bash
python -m pip install 'git+https://github.com/LLM-Interp/CLT-Forge.git@c92d83d199899ac88f636310cd90e5c5173c379e'
python - <<'PYTHON'
from huggingface_hub import snapshot_download
from clt_forge.attribution.attribution import AttributionRunner

snapshot = snapshot_download(
    "flodraye/gpt2-clt-example",
    revision="bdf0df1351a91d9b24b91abdb26958b71fb1623c",
    allow_patterns="middle_22137856/*",
)
runner = AttributionRunner(f"{snapshot}/middle_22137856", model_name="gpt2")
runner.run(
    "The war lasted from the year 1711 to the year 17",
    folder_name="graphs",
    graph_name="gpt2-clt-smoke.pt",
    batch_size=16,
    max_feature_nodes=2000,
    run_interventions=False,
)
PYTHON
```

The checkpoint is a separate training run from Goodfire's. Before comparing
the graph with the baseline, verify the base model, both MLP hooks, and
the tracer's BOS, year suffix, and final-token positions. Goodfire's
[embedded graph](https://embed-goodfire-attr-graph.netlify.app/?slug=gpt2%252FThe-war-lasted-from-the-year-1711-to-the-year-17)
uses the words “the year” in the second clause and prepends a BOS token.
Use the matching CSV for comparisons. CLT-Forge's runner saves its
processed graph. For raw graphs and explicit target logits, call the
lower-level attribution API after the smoke test.

## Test graph faithfulness

1. **Measure output agreement separately.** Run the ordinary base model and
   the global CLT replacement without reconstruction-error corrections.
   Report top-1 agreement, KL divergence, and greater-than probability difference.
   Check that the error-corrected local model reproduces the unperturbed
   reference logits as an implementation sanity check.
2. **Target a controlled quantity.** On 1711, trace the logit of a valid
   continuation, such as 18, and an invalid continuation, such as 10. For the
   cross-prompt study, fix the target to the signed difference between mean
   logits of YY+1…YY+4 and YY−4…YY−1 on YY=04…95. Keep the probability-difference
   task metric as a separate outcome. Export raw and pruned graphs and report
   the attribution assigned to reconstruction errors.
3. **Compare at an agreed level.** For each feature, use its decoder writes
   to assign influence to the final-position MLP outputs. A feature's encoder
   layer alone does not identify which blocks it influences. Aggregate
   absolute contributions by destination block using a fixed rule and compare
   ranks with absolute clean-minus-patched effects from the original model.
   Report rank correlation and top-k overlap against a random ranking and a
   simple late-layer ranking. This phase only tests MLP block recovery.
4. **Test the graph's causal predictions.** Select graph-ranked blocks and
   matched controls before looking at held-out outcomes. Patch their original
   GPT-2 activations with the 01 donor, individually and as sets. Compare
   effects across held-out year bands and prompt nouns. Keep intervention
   direction, patch positions, and target constant across methods. Sweep
   pruning thresholds and report variation rather than selecting a flattering
   graph. If using CLT-directed residual edits, inject the decoded
   perturbations at the same original-model hook points and compare them
   against norm-matched directions.
5. **Add a known-circuit control.** Use a hand-wired toy comparator with
   documented causal nodes and a decoy feature correlated with the label.
   Define the graph-to-reference mapping before scoring precision and recall.
   Use counterfactuals that break the feature–label correlation. GPT-2's
   documented greater-than circuit is an empirical reference. Extra GPT-2
   nodes require causal testing before they can be called spurious.

The first research question is whether CLT graph rankings predict held-out
original-model intervention effects better than simple baselines. Keep
parameter decomposition for a follow-up once both methods can be scored
against identical original-model interventions.

### References

- [Ameisen et al., Circuit Tracing](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)
- [Hanna et al., How does GPT-2 compute greater-than?](https://arxiv.org/abs/2305.00586)
- [Goodfire, Replicating Circuit Tracing for a Simple Known Mechanism](https://www.goodfire.com/research/replicating-circuit-tracing-for-a-simple-mechanism)
- [Draye et al., CLT-Forge](https://arxiv.org/html/2603.21014v1)

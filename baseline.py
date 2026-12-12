"""Measure GPT-2 Small year-span behavior and final-position MLP patch effects."""
import argparse
import csv
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
PROMPT = "The war lasted from the year 17{year:02d} to 17"


def year_scores(logits, year_ids, years):
    probabilities = logits.float().softmax(dim=-1).index_select(-1, year_ids)
    suffixes = torch.arange(100, device=logits.device)
    signs = torch.where(suffixes > years[:, None], 1, -1)
    difference = (signs * probabilities).sum(dim=-1)
    sharpness = (
        probabilities.gather(1, (years + 1)[:, None])
        - probabilities.gather(1, (years - 1)[:, None])
    ).squeeze(1)
    return difference, sharpness


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=REVISION
    ).eval().to(args.device)
    suffix_tokens = [tokenizer.encode(f"{year:02d}") for year in range(100)]
    if any(len(ids) != 1 for ids in suffix_tokens):
        raise ValueError("Every output suffix must tokenize as one token.")
    year_ids = torch.tensor([ids[0] for ids in suffix_tokens], device=args.device)
    prompt = PROMPT.replace("The war ", f"The {args.noun} ")
    if args.variant == "published-graph":
        prompt = prompt.replace(" to 17", " to the year 17")
    bos = [] if args.variant == "writeup" else [tokenizer.bos_token_id]
    control_ids = bos + tokenizer.encode(prompt.format(year=1))
    rows = []
    for years in torch.arange(args.start, args.end + 1, args.step).split(args.batch_size):
        encoded = [bos + tokenizer.encode(prompt.format(year=year)) for year in years.tolist()]
        for year, ids in zip(years.tolist(), encoded, strict=True):
            differing = [i for i, (a, b) in enumerate(zip(ids, control_ids)) if a != b]
            if (len(ids) != len(control_ids) or len(differing) != 1
                    or ids[differing[0]] != suffix_tokens[year][0]
                    or control_ids[differing[0]] != suffix_tokens[1][0]):
                raise ValueError(f"Year {year:02d} does not align with the 01 control.")
        clean_ids = torch.tensor(encoded, device=args.device)
        corrupt_ids = torch.tensor([control_ids], device=args.device)
        years = years.to(args.device)
        clean = model(clean_ids, use_cache=False).logits[:, -1]
        clean_score, sharpness = year_scores(clean, year_ids, years)

        # Collect donor activations in the original model on the 01 prompt.
        donors = {}
        def cache_donor(layer):
            def hook(_module, _inputs, output):
                donors[layer] = output[:, -1].clone()
            return hook

        blocks = model.transformer.h
        handles = [
            block.mlp.register_forward_hook(cache_donor(layer))
            for layer, block in enumerate(blocks)
        ]
        try:
            corrupt = model(corrupt_ids, use_cache=False).logits[:, -1]
        finally:
            for handle in handles:
                handle.remove()

        corrupt_score, _ = year_scores(
            corrupt.expand(len(years), -1), year_ids, years
        )
        rows.extend(
            {
                "start_suffix": year,
                "intervention": "clean",
                "layer": "",
                "probability_difference": score,
                "cutoff_sharpness": cutoff,
                "clean_minus_patched": 0.0,
                "corrupt_probability_difference": corrupt_value,
            }
            for year, score, cutoff, corrupt_value in zip(
                years.tolist(), clean_score.tolist(), sharpness.tolist(),
                corrupt_score.tolist(), strict=True
            )
        )

        if args.clean_only:
            continue

        for layer, block in enumerate(blocks):
            donor = donors[layer]
            def patch_mlp(_module, _inputs, output):
                patched = output.clone()
                patched[:, -1] = donor
                return patched

            handle = block.mlp.register_forward_hook(patch_mlp)
            try:
                patched = model(clean_ids, use_cache=False).logits[:, -1]
            finally:
                handle.remove()
            scores, cutoffs = year_scores(patched, year_ids, years)
            rows.extend(
                {
                    "start_suffix": year,
                    "intervention": "patch_mlp_output_from_01",
                    "layer": layer,
                    "probability_difference": score,
                    "cutoff_sharpness": cutoff,
                    "clean_minus_patched": delta,
                    "corrupt_probability_difference": corrupt_value,
                }
                for year, score, cutoff, delta, corrupt_value in zip(
                    years.tolist(), scores.tolist(), cutoffs.tolist(),
                    (clean_score - scores).tolist(), corrupt_score.tolist(),
                    strict=True
                )
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL, help="Model ID or a local snapshot.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--start", type=int, default=2)
    parser.add_argument("--end", type=int, default=98)
    parser.add_argument("--variant", choices=["writeup", "published-graph"], default="writeup")
    parser.add_argument("--noun", default="war", help="Event noun in the year-span template.")
    parser.add_argument("--step", type=int, default=1, help="Stride between tested start years.")
    parser.add_argument("--clean-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("baseline.csv"))
    args = parser.parse_args()
    if not (2 <= args.start <= args.end <= 98):
        parser.error("Require 2 <= start <= end <= 98.")
    if min(args.threads, args.batch_size, args.step) < 1:
        parser.error("Threads, batch size, and step must be positive.")
    if not re.fullmatch(r"[a-z]+", args.noun):
        parser.error("Require a single lowercase English word for --noun.")
    run(args)

# Does the patching baseline transfer to new wording?

GPT-2 Small saw “The [noun] lasted from the year 17YY to 17”. We swapped just one token: “war” (baseline), “festival”, or “trial”. We used the same 24 start years (1704–1796 in four-year steps), the same model revision and score, and a same-noun 1701 donor. We verified the single-token noun substitution for all years and reproduced the recorded “war” result at 1704 across the 12 patches before running the new nouns.

| Noun | Mean unpatched score | Positive scores | Top layers by mean absolute effect | Rank correlation with war |
|---|---:|---:|---|---:|
| war | 0.912 | 24/24 | 9, 10, 8, 11 | 1.000 |
| festival | 0.879 | 24/24 | 9, 10, 8, 11 | 0.986 |
| trial | 0.896 | 24/24 | 9, 10, 8, 11 | 1.000 |

The layer ranking transferred under these two word substitutions, while the unpatched score fell slightly on average. A positive score means the total probability mass on valid later years exceeded that on earlier or equal years; it is not a top-1 accuracy measure. The gaps between layers 9 and 10 on the two new nouns are small. The stable ranking is descriptive and does not show that those layers are uniquely responsible or that a graph predicted them. In particular, the very simple rule “choose the four deepest MLPs” picks the same set, without their ordering.

## Reproduce from the repository root

Use the dependencies and pinned GPT-2 revision in the main README. A verified local snapshot can be supplied with the optional --model flag.

```bash
for noun in festival trial; do
  python baseline.py --noun "$noun" --start 4 --end 96 --step 4 \
    --output "experiments/prompt-wording/$noun.csv"
done
python experiments/prompt-wording/summarize.py
```

The two new CSVs each include 24 clean scores and 288 patch scores. The matched “war” rows are selected from the original baseline.csv.

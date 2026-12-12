import csv
import json
from pathlib import Path
from statistics import mean

SUFFIXES = set(range(4, 97, 4))

def extract(path):
    clean, effects = {}, {}
    with Path(path).open() as fp:
        for row in csv.DictReader(fp):
            year = int(row['start_suffix'])
            if year not in SUFFIXES:
                continue
            if row['intervention'] == 'clean':
                assert year not in clean
                clean[year] = float(row['probability_difference'])
            else:
                assert row['intervention'] == 'patch_mlp_output_from_01'
                layer = int(row['layer'])
                per_layer = effects.setdefault(layer, {})
                assert year not in per_layer
                change = float(row['clean_minus_patched'])
                assert abs(clean[year] - float(row['probability_difference']) - change) < 1e-6
                per_layer[year] = abs(change)
    assert set(clean) == SUFFIXES and set(effects) == set(range(12))
    assert all(set(d) == SUFFIXES for d in effects.values())
    summary = {layer: mean(d.values()) for layer, d in effects.items()}
    ranks = sorted(summary, key=lambda layer: (-summary[layer], layer))
    return {'n': len(clean), 'mean_clean_score': mean(clean.values()),
            'positive_clean_count': sum(x > 0 for x in clean.values()),
            'layers_ranked': ranks, 'mean_absolute_effect': summary}

if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    paths = {'war': here.parents[1] / 'baseline.csv',
             'festival': here / 'festival.csv', 'trial': here / 'trial.csv'}
    result = {noun: extract(path) for noun, path in paths.items()}
    baseline = set(result['war']['layers_ranked'][:4])
    for row in result.values():
        ranks = row['layers_ranked']
        row['top4_overlap_with_war'] = len(set(ranks[:4]) & baseline)
        row['spearman_with_war'] = 1 - 6 * sum(
            (ranks.index(l) - result['war']['layers_ranked'].index(l)) ** 2
            for l in range(12)
        ) / (12 * (12 ** 2 - 1))
    print(json.dumps(result, indent=2))

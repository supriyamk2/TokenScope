"""Summarize the public Goodfire attribution-graph export."""
import argparse
from collections import Counter
import json
from pathlib import Path
from urllib.request import urlopen

GRAPH_URL = (
    "https://embed-goodfire-attr-graph.netlify.app/graph_data/"
    "gpt2%2FThe-war-lasted-from-the-year-1711-to-the-year-17.json"
)


def summarize(graph):
    metadata = graph["metadata"]
    nodes = {node["node_id"]: node for node in graph["nodes"]}
    links = graph["links"]
    if len(nodes) != len(graph["nodes"]):
        raise ValueError("Duplicate node IDs.")
    direct_logit_mass = Counter()
    for link in links:
        source = nodes[link["source"]]
        target = nodes[link["target"]]
        if target["feature_type"] == "logit":
            direct_logit_mass[source["feature_type"]] += abs(link["weight"])
    return {
        "prompt": metadata["prompt"],
        "prompt_tokens": metadata["prompt_tokens"],
        "nodes_by_type": dict(Counter(node["feature_type"] for node in nodes.values())),
        "edge_count": len(links),
        "absolute_direct_logit_edge_weight_by_source_type": dict(direct_logit_mass),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Use a local graph JSON export.")
    args = parser.parse_args()
    if args.input:
        graph = json.loads(args.input.read_text())
    else:
        with urlopen(GRAPH_URL, timeout=30) as response:
            graph = json.load(response)
    print(json.dumps(summarize(graph), indent=2))

import argparse
import csv
import itertools
import json
import math
import random
from pathlib import Path
from statistics import mean, median, stdev




import gudhi
import networkx as nx
import numpy as np
from gudhi.wasserstein import wasserstein_distance








METRICS = (
    "density",
    "modularity",
    "avg_clustering",
    "n_components",
    "lambda_2",
    "lambda_2_unweighted",
)
PERTURBATIONS = (
    "Cross-edge removal",
    "Within-community addition",
    "Degree-preserving swaps",
)








def persistence_diagram(graph, max_dimension=2):
    simplex_tree = gudhi.SimplexTree()
    for vertex in graph.nodes:
        simplex_tree.insert([vertex], filtration=0.0)
    for u, v, data in graph.edges(data=True):
        simplex_tree.insert([u, v], filtration=1.0 - data["weight"])




    simplex_tree.expansion(max_dimension)
    return simplex_tree.persistence(persistence_dim_max=True)








def diagram_in_dimension(persistence_pairs, dimension, max_filt=1.0):
    intervals = [
        interval
        for pair_dimension, interval in persistence_pairs
        if pair_dimension == dimension
    ]
    if not intervals:
        return np.empty((0, 2), dtype=float)




    diagram = np.asarray(intervals, dtype=float)
    diagram[:, 1] = np.where(np.isinf(diagram[:, 1]), max_filt, diagram[:, 1])
    return diagram




def _essential_interval_count(persistence_pairs, dimension):
    return sum(
        pair_dimension == dimension and math.isinf(float(interval[1]))
        for pair_dimension, interval in persistence_pairs
    )






def basic_metrics(graph):
    communities = list(nx.community.greedy_modularity_communities(graph, weight="weight"))
    adjacency = nx.to_numpy_array(graph, weight="weight", dtype=float)
    laplacian = np.diag(adjacency.sum(axis=1)) - adjacency
    eigenvalues = np.linalg.eigvalsh(laplacian)
    unweighted_adjacency = nx.to_numpy_array(graph, weight=None, dtype=float)
    unweighted_laplacian = (
        np.diag(unweighted_adjacency.sum(axis=1)) - unweighted_adjacency
    )
    unweighted_eigenvalues = np.linalg.eigvalsh(unweighted_laplacian)




    return {
        "density": nx.density(graph),
        "modularity": nx.community.modularity(graph, communities, weight="weight"),
        "avg_clustering": nx.average_clustering(graph, weight="weight"),
        "n_components": nx.number_connected_components(graph),
        "lambda_2": float(eigenvalues[1]),
        "lambda_2_unweighted": float(unweighted_eigenvalues[1]),
    }








def generate_sbm_community_graph(seed=42):
    rng = np.random.RandomState(seed)
    graph = nx.stochastic_block_model(
        sizes=[10, 10],
        p=[[0.7, 0.08], [0.08, 0.7]],
        seed=seed,
    )
    for u, v in graph.edges():
        graph[u][v]["weight"] = rng.uniform(0.5, 0.95)
    return graph








def _edge_key(edge):
    return tuple(sorted(edge))








def _sample_edges(candidates, count, rng, previously_used):
    selected = tuple(sorted(rng.sample(candidates, count)))
    key = tuple(selected)
    attempts = 0
    while key in previously_used and attempts < 100:
        selected = tuple(sorted(rng.sample(candidates, count)))
        key = tuple(selected)
        attempts += 1
    previously_used.add(key)
    return selected








def _json_intervals(pairs, dimension):
    intervals = []
    for pair_dimension, (birth, death) in pairs:
        if pair_dimension == dimension:
            intervals.append(
                [
                    float(birth),
                    "inf" if math.isinf(float(death)) else float(death),
                ]
            )
    return json.dumps(intervals, separators=(",", ":"), allow_nan=False)








def _format_intervals(encoded_intervals):
    intervals = json.loads(encoded_intervals)
    if not intervals:
        return "none"
    return "; ".join(
        f"[{birth:.3f}, {'inf' if death == 'inf' else f'{death:.3f}'}]"
        for birth, death in intervals
    )








def _describe_edge_changes(before, after):
    before_edges = {_edge_key(edge) for edge in before.edges()}
    after_edges = {_edge_key(edge) for edge in after.edges()}
    return {
        "removed": sorted(before_edges - after_edges),
        "added": sorted(after_edges - before_edges),
    }




def _cross_community_edge_count(graph):
    return sum((u < 10) != (v < 10) for u, v in graph.edges())






def _make_swap_graph(graph, seed, swaps_per_variant):
    rewired = graph.copy()
    nx.double_edge_swap(
        rewired,
        nswap=swaps_per_variant,
        max_tries=max(1000, swaps_per_variant * 100),
        seed=seed,
    )




    original_degrees = dict(graph.degree())
    if dict(rewired.degree()) != original_degrees or rewired.number_of_edges() != graph.number_of_edges():
        raise RuntimeError("Double-edge swap did not preserve the degree sequence and edge count.")




    # Keep the original weight distribution while changing only edge endpoints.
    weights = [data["weight"] for _, _, data in graph.edges(data=True)]
    random.Random(seed).shuffle(weights)
    for edge, weight in zip(rewired.edges(), weights):
        rewired.edges[edge]["weight"] = weight
    return rewired, swaps_per_variant








def _measure_variant(
    seed,
    replicate,
    perturbation,
    before,
    after,
    before_metrics,
    before_pairs,
    edits,
    successful_swaps=None,
):
    after_metrics = basic_metrics(after)
    after_pairs = persistence_diagram(after)
    edge_changes = _describe_edge_changes(before, after)
    before_diagrams = {
        dimension: diagram_in_dimension(before_pairs, dimension)
        for dimension in (0, 1)
    }
    after_diagrams = {
        dimension: diagram_in_dimension(after_pairs, dimension)
        for dimension in (0, 1)
    }
    row = {
        "seed": seed,
        "replicate": replicate,
        "perturbation": perturbation,
        "edges_changed": edits,
        "edges_before": before.number_of_edges(),
        "edges_after": after.number_of_edges(),
        "removed_edges": json.dumps(edge_changes["removed"]),
        "added_edges": json.dumps(edge_changes["added"]),
        "unique_edges_removed": len(edge_changes["removed"]),
        "unique_edges_added": len(edge_changes["added"]),
        "successful_swaps": successful_swaps,
        "cross_community_edges_before": _cross_community_edge_count(before),
        "cross_community_edges_after": _cross_community_edge_count(after),
        "cross_community_edges_change": (
            _cross_community_edge_count(after)
            - _cross_community_edge_count(before)
        ),
    }




    for metric in METRICS:
        row[f"{metric}_before"] = before_metrics[metric]
        row[f"{metric}_after"] = after_metrics[metric]
        row[f"{metric}_change"] = after_metrics[metric] - before_metrics[metric]




    for dimension, homology in ((0, "h0"), (1, "h1")):
        row[f"{homology}_intervals_before"] = _json_intervals(before_pairs, dimension)
        row[f"{homology}_intervals_after"] = _json_intervals(after_pairs, dimension)
        row[f"{homology}_essential_before"] = _essential_interval_count(
            before_pairs, dimension
        )
        row[f"{homology}_essential_after"] = _essential_interval_count(
            after_pairs, dimension
        )
        row[f"{homology}_capped_before"] = row[f"{homology}_essential_before"]
        row[f"{homology}_capped_after"] = row[f"{homology}_essential_after"]
        row[f"{homology}_bottleneck"] = gudhi.bottleneck_distance(
            before_diagrams[dimension], after_diagrams[dimension]
        )
        row[f"{homology}_wasserstein"] = wasserstein_distance(
            before_diagrams[dimension],
            after_diagrams[dimension],
            order=2,
            internal_p=float("inf"),
        )
    return row








def run_task4_experiments(
    seeds=range(1, 31),
    replicates=5,
    edits_per_variant=3,
    swaps_per_variant=3,
):
    results = []
    for seed in seeds:
        base = generate_sbm_community_graph(seed=seed)
        base_metrics = basic_metrics(base)
        base_pairs = persistence_diagram(base)
        cross_edges = [
            _edge_key(edge)
            for edge in base.edges()
            if (edge[0] < 10) != (edge[1] < 10)
        ]
        within_non_edges = [
            (u, v)
            for u, v in itertools.combinations(base.nodes(), 2)
            if (u < 10) == (v < 10) and not base.has_edge(u, v)
        ]
        edit_count = min(edits_per_variant, len(cross_edges), len(within_non_edges))
        if edit_count == 0:
            raise RuntimeError(
                f"Seed {seed} has too few eligible edges for a matched perturbation."
            )




        used_cross_sets = set()
        used_within_sets = set()
        for replicate in range(1, replicates + 1):
            cross_rng = random.Random(seed * 100_003 + replicate)
            cross_selection = _sample_edges(
                cross_edges, edit_count, cross_rng, used_cross_sets
            )
            removed = base.copy()
            removed.remove_edges_from(cross_selection)
            results.append(
                _measure_variant(
                    seed,
                    replicate,
                    PERTURBATIONS[0],
                    base,
                    removed,
                    base_metrics,
                    base_pairs,
                    edit_count,
                )
            )




            within_rng = random.Random(seed * 100_019 + replicate)
            within_selection = _sample_edges(
                within_non_edges, edit_count, within_rng, used_within_sets
            )
            added = base.copy()
            added.add_edges_from((u, v, {"weight": 0.85}) for u, v in within_selection)
            results.append(
                _measure_variant(
                    seed,
                    replicate,
                    PERTURBATIONS[1],
                    base,
                    added,
                    base_metrics,
                    base_pairs,
                    edit_count,
                )
            )




            rewired, successful_swaps = _make_swap_graph(
                base,
                seed=seed * 100_043 + replicate,
                swaps_per_variant=swaps_per_variant,
            )
            results.append(
                _measure_variant(
                    seed,
                    replicate,
                    PERTURBATIONS[2],
                    base,
                    rewired,
                    base_metrics,
                    base_pairs,
                    swaps_per_variant,
                    successful_swaps=successful_swaps,
                )
            )
    return results








def _sample_stats(values):
    return {
        "mean": mean(values),
        "median": median(values),
        "sd": stdev(values) if len(values) > 1 else 0.0,
    }








def _summary_table(rows, conditions):
    lines = [
        "| Perturbation | Measure | Before (mean) | After (mean) | Change (mean) | Change (median) | Change (SD) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in conditions:
        subset = [row for row in rows if row["perturbation"] == condition]
        for metric in METRICS:
            before = mean(row[f"{metric}_before"] for row in subset)
            after = mean(row[f"{metric}_after"] for row in subset)
            changes = _sample_stats([row[f"{metric}_change"] for row in subset])
            lines.append(
                f"| {condition} | {metric} | {before:.5f} | {after:.5f} | "
                f"{changes['mean']:.5f} | {changes['median']:.5f} | {changes['sd']:.5f} |"
            )
        for homology in ("h0", "h1"):
            for distance in ("bottleneck", "wasserstein"):
                stats = _sample_stats(
                    [row[f"{homology}_{distance}"] for row in subset]
                )
                lines.append(
                    f"| {condition} | {homology.upper()} {distance} | — | — | "
                    f"{stats['mean']:.5f} | {stats['median']:.5f} | {stats['sd']:.5f} |"
                )
    return "\n".join(lines)




def _swap_replicate_table(rows):
    columns = (
        "seed",
        "replicate",
        "successful_swaps",
        "unique_edges_removed",
        "unique_edges_added",
        "cross_community_edges_before",
        "cross_community_edges_after",
        "cross_community_edges_change",
        "lambda_2_change",
        "lambda_2_unweighted_change",
    )
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---:" for _ in columns) + " |",
    ]
    for row in rows:
        if row["perturbation"] != PERTURBATIONS[2]:
            continue
        values = [str(row[column]) for column in columns[:8]]
        values.extend(f"{row[column]:.5f}" for column in columns[8:])
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)




def _essential_interval_summary(rows):
    lines = [
        "| Perturbation | Dimension | Essential before (total; range/row) | "
        "Essential after (total; range/row) | Clipped to 1 (before/after totals) | "
        "After cap: infinite |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for condition in PERTURBATIONS:
        subset = [row for row in rows if row["perturbation"] == condition]
        for homology, dimension in (("h0", 0), ("h1", 1)):
            before = [row[f"{homology}_essential_before"] for row in subset]
            after = [row[f"{homology}_essential_after"] for row in subset]
            lines.append(
                f"| {condition} | H{dimension} | "
                f"{sum(before)} ({min(before)}-{max(before)}/row) | "
                f"{sum(after)} ({min(after)}-{max(after)}/row) | "
                f"{sum(before)}/{sum(after)} | 0 |"
            )
    return "\n".join(lines)








def _example_svg(before_pairs, after_pairs, path, title):
    width, height = 900, 420
    panel_width, panel_height = 390, 320
    margin_x, top = 60, 65
    plot_bottom = top + panel_height
    colors = {"before": "#2457a7", "after": "#df6b22"}
    dimensions = (0, 1)




    def coordinate(value, origin, size):
        return origin + min(max(value, 0.0), 1.0) * size




    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-family="sans-serif" font-size="18">{title}</text>',
    ]
    for panel_index, dimension in enumerate(dimensions):
        x0 = margin_x + panel_index * 445
        y0 = top
        svg.append(
            f'<text x="{x0 + panel_width / 2}" y="52" text-anchor="middle" font-family="sans-serif" font-size="15">H{dimension}</text>'
        )
        svg.extend(
            [
                f'<line x1="{x0}" y1="{plot_bottom}" x2="{x0 + panel_width}" y2="{plot_bottom}" stroke="#333"/>',
                f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{plot_bottom}" stroke="#333"/>',
                f'<line x1="{x0}" y1="{plot_bottom}" x2="{x0 + panel_width}" y2="{y0}" stroke="#aaa" stroke-dasharray="5,5"/>',
                f'<text x="{x0 + panel_width / 2}" y="{plot_bottom + 34}" text-anchor="middle" font-family="sans-serif" font-size="12">Birth</text>',
                f'<text x="{x0 - 38}" y="{y0 + panel_height / 2}" text-anchor="middle" transform="rotate(-90 {x0 - 38} {y0 + panel_height / 2})" font-family="sans-serif" font-size="12">Death (infinity capped at 1)</text>',
            ]
        )
        for name, pairs in (("before", before_pairs), ("after", after_pairs)):
            for pair_dimension, (birth, death) in pairs:
                if pair_dimension != dimension:
                    continue
                death = 1.0 if math.isinf(float(death)) else float(death)
                cx = coordinate(float(birth), x0, panel_width)
                cy = plot_bottom - coordinate(death, 0, panel_height)
                svg.append(
                    f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="4" fill="{colors[name]}" fill-opacity="0.72"/>'
                )
    svg.extend(
        [
            '<circle cx="370" cy="400" r="5" fill="#2457a7"/><text x="382" y="404" font-family="sans-serif" font-size="12">Before</text>',
            '<circle cx="470" cy="400" r="5" fill="#df6b22"/><text x="482" y="404" font-family="sans-serif" font-size="12">After</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(svg), encoding="utf-8")








def _render_report(rows, output_dir, seeds, replicates, edits_per_variant, swaps_per_variant):
    edge_conditions = PERTURBATIONS[:2]
    swap_condition = PERTURBATIONS[2]
    by_seed_replicate = {}
    for row in rows:
        by_seed_replicate.setdefault((row["seed"], row["replicate"]), {})[
            row["perturbation"]
        ] = row
    paired_lambda_differences = [
        abs(pair[edge_conditions[0]]["lambda_2_change"])
        - abs(pair[edge_conditions[1]]["lambda_2_change"])
        for pair in by_seed_replicate.values()
        if all(condition in pair for condition in edge_conditions)
    ]
    paired_unweighted_lambda_differences = [
        abs(pair[edge_conditions[0]]["lambda_2_unweighted_change"])
        - abs(pair[edge_conditions[1]]["lambda_2_unweighted_change"])
        for pair in by_seed_replicate.values()
        if all(condition in pair for condition in edge_conditions)
    ]
    lambda_stats = _sample_stats(paired_lambda_differences)
    unweighted_lambda_stats = _sample_stats(paired_unweighted_lambda_differences)
    removal_larger = sum(value > 0 for value in paired_lambda_differences)
    unweighted_removal_larger = sum(
        value > 0 for value in paired_unweighted_lambda_differences
    )
    swap_rows = [row for row in rows if row["perturbation"] == swap_condition]
    swap_cross_changes = [row["cross_community_edges_change"] for row in swap_rows]
    swap_unique_removed = [row["unique_edges_removed"] for row in swap_rows]
    swap_unique_added = [row["unique_edges_added"] for row in swap_rows]




    edge_example = max(
        (row for row in rows if row["perturbation"] in edge_conditions),
        key=lambda row: row["h1_bottleneck"],
    )
    swap_example = max(
        (row for row in rows if row["perturbation"] == swap_condition),
        key=lambda row: row["h1_bottleneck"],
    )




    diagrams = {}
    for row, filename, title in (
        (
            edge_example,
            "persistence_example_edge_edit.svg",
            f"{edge_example['perturbation']} (seed {edge_example['seed']}, replicate {edge_example['replicate']})",
        ),
        (
            swap_example,
            "persistence_example_degree_swap.svg",
            f"Degree-preserving swaps (seed {swap_example['seed']}, replicate {swap_example['replicate']})",
        ),
    ):
        base = generate_sbm_community_graph(row["seed"])
        if row["perturbation"] == PERTURBATIONS[0]:
            edited = base.copy()
            edited.remove_edges_from(json.loads(row["removed_edges"]))
        elif row["perturbation"] == PERTURBATIONS[1]:
            edited = base.copy()
            edited.add_edges_from(
                (u, v, {"weight": 0.85}) for u, v in json.loads(row["added_edges"])
            )
        else:
            edited, _ = _make_swap_graph(
                base,
                row["seed"] * 100_043 + row["replicate"],
                swaps_per_variant,
            )
        _example_svg(
            persistence_diagram(base),
            persistence_diagram(edited),
            output_dir / filename,
            title,
        )
        diagrams[filename] = row












def write_outputs(rows, output_dir, seeds, replicates, edits_per_variant, swaps_per_variant):
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "task4_experiment.csv"
    columns = list(rows[0])
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    _render_report(rows, output_dir, seeds, replicates, edits_per_variant, swaps_per_variant)
    return csv_path








def main():
    parser = argparse.ArgumentParser(description="Run the expanded Task 4 graph experiment.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--replicates", type=int, default=5)
    parser.add_argument("--edits", type=int, default=3)
    parser.add_argument("--swaps", type=int, default=3)
    args = parser.parse_args()
    if args.seeds < 30:
        parser.error("--seeds must be at least 30 for the Task 4 experiment.")
    if min(args.replicates, args.edits, args.swaps) < 1:
        parser.error("--replicates, --edits, and --swaps must all be positive.")




    seeds = tuple(range(1, args.seeds + 1))
    rows = run_task4_experiments(
        seeds=seeds,
        replicates=args.replicates,
        edits_per_variant=args.edits,
        swaps_per_variant=args.swaps,
    )
    csv_path = write_outputs(
        rows,
        args.output_dir,
        seeds,
        args.replicates,
        args.edits,
        args.swaps,
    )
    print(f"Wrote {len(rows)} comparisons to {csv_path}")
    print(f"Report: {args.output_dir / 'task4_report.md'}")








if __name__ == "__main__":
    main()












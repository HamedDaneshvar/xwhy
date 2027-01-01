"""Standalone benchmark test for GraphExplainer across graph models."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"

import networkx as nx
import numpy as np
from xwhy.core.config import GraphConfig, ModelAdapterConfig
from xwhy.explainers.graph import GraphExplainer
from xwhy.metrics.graph import (
    AdditionMode,
    CorrelationMethod,
    _extract_gt_fragments,
    _unpack_ground_truth_graphs,
    attribution_accuracy,
    attribution_consistency,
    attribution_distribution_shift,
    attribution_faithfulness,
    attribution_fidelity,
    attribution_stability,
)
from xwhy.plots.graph import (
    plot_networkx_graphs,
    plot_smile_explanation_suite,
)
from xwhy.utils.graph import set_random_seed
from xwhy.distance.types import DistanceType
from xwhy.logger import logger
from xwhy.surrogate.types import SurrogateType

from ga_benchmark_runner import prepare_benchmark_runtime
from ga_legacy_compat import (
    _DEFAULT_ROOT,
    load_graph_attribution_runtime,
    set_active_benchmark_seed,
)

logger.setLevel(logging.INFO)
if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    logger.addHandler(handler)


def _to_nx_graphs(x_container: Any) -> list[nx.Graph]:  # noqa: ANN401
    """Convert ``x_test`` (``GraphsTuple`` or graph sequence) into ``nx.Graph`` list.

    Args:
        x_container: Test graph container from benchmark runtime.

    Returns:
        list[nx.Graph]: Extracted NetworkX graphs.

    Raises:
        TypeError: If ``x_container`` has an unsupported container type.

    """
    if x_container is None:
        return []
    if isinstance(x_container, (list, tuple)) and not hasattr(x_container, "n_node"):
        return [g for g in x_container if isinstance(g, nx.Graph)]
    if hasattr(x_container, "n_node") and hasattr(x_container, "nodes"):
        runtime = load_graph_attribution_runtime()
        gn_utils_np = runtime["graph_nets"].utils_np
        return list(gn_utils_np.graphs_tuple_to_networkxs(x_container))
    raise TypeError(f"Unsupported x_test container type: {type(x_container).__name__}")


def _surrogate_name(res: Any) -> str:  # noqa: ANN401
    """Return a readable surrogate method name from a ``GraphXWhyResult``.

    Args:
        res: Explanation result object.

    Returns:
        str: Surrogate method name or ``"unknown"``.

    """
    raw = getattr(res, "raw_data", None) or {}
    method = raw.get("surrogate_method")
    if method is not None:
        return method.value if hasattr(method, "value") else str(method)

    surrogate = getattr(res, "surrogate", None)
    if surrogate is not None:
        for attr in ("method", "surrogate_type", "name"):
            val = getattr(surrogate, attr, None)
            if val is not None:
                return val.value if hasattr(val, "value") else str(val)
        return type(surrogate).__name__

    return "unknown"


def _select_test_samples(
    all_test_graphs: list[nx.Graph],
    all_att_items: list[Any],  # noqa: ANN401
    attribution_num_samples: int,
    *,
    require_node_gt: bool,
) -> list[tuple[int, nx.Graph, Any]]:  # noqa: ANN401
    """Select test graphs and their ground-truth items for evaluation.

    Args:
        all_test_graphs: Full list of test NetworkX graphs.
        all_att_items: Unpacked ground-truth attribution items.
        attribution_num_samples: Maximum number of samples to select.
        require_node_gt: Whether to filter samples to those with node motifs.

    Returns:
        list[tuple[int, nx.Graph, Any]]: Selected ``(orig_idx, graph, gt_item)`` tuples.

    """
    selected_pairs: list[tuple[int, nx.Graph, Any]] = []
    for idx, graph in enumerate(all_test_graphs):
        gt_item = all_att_items[idx] if idx < len(all_att_items) else None
        if require_node_gt and all_att_items and not _extract_gt_fragments(
            gt_item, "nodes", graph.number_of_nodes()
        ):
            continue
        selected_pairs.append((idx, graph, gt_item))
        if len(selected_pairs) >= attribution_num_samples:
            break

    if not selected_pairs:
        selected_pairs = [
            (
                idx,
                graph,
                all_att_items[idx] if idx < len(all_att_items) else None,
            )
            for idx, graph in enumerate(all_test_graphs[:attribution_num_samples])
        ]

    return selected_pairs


def _print_explanation_summary(
    orig_idx: int,
    graph: nx.Graph,
    res: Any,  # noqa: ANN401
) -> None:
    """Print explanation metadata and fidelity metrics for a single graph.

    Args:
        orig_idx: Original index of the graph in ``x_test``.
        graph: Evaluated NetworkX graph.
        res: Explanation result from ``GraphExplainer.explain``.

    """
    print(
        f"\n--- Graph #{orig_idx} "
        f"(nodes={graph.number_of_nodes()}, edges={graph.number_of_edges()}) ---"
    )
    print(
        "Node surrogate:",
        _surrogate_name(res),
        "| Node coeff shape:",
        res.coefficients.shape,
        "| top_features:",
        res.top_features,
    )
    print("[Node Fidelity Metrics]")
    print(res.metrics)

    if res.edge_result is not None:
        print(
            "Edge surrogate:",
            _surrogate_name(res.edge_result),
            "| Edge coeff shape:",
            res.edge_result.coefficients.shape,
            "| edge top_features:",
            res.edge_result.top_features,
        )
        print("[Edge Fidelity Metrics]")
        print(res.edge_result.metrics)


def _run_pre_metric_smile_visuals(
    selected_graphs: list[nx.Graph],
    collected_results: list[Any],  # noqa: ANN401
    collected_gt_nodes: list[Any],  # noqa: ANN401
    run_dir: Path,
    file_prefix: str,
    seed: int,
    show_plot: bool,
) -> None:
    """Plot sample graphs and SMILE explanation views using computed results.

    Args:
        selected_graphs: Selected NetworkX graphs.
        collected_results: Explanation results aligned with ``selected_graphs``.
        collected_gt_nodes: Ground-truth items aligned with ``selected_graphs``.
        run_dir: Output directory for generated plots.
        file_prefix: Filename prefix for saved SVG/suite assets.
        seed: Random seed passed to visualization helpers.
        show_plot: Whether to display plots interactively.

    """
    if not selected_graphs or not collected_results:
        return

    plot_networkx_graphs(
        graphs=selected_graphs[:8],
        caption=f"{file_prefix} Sample",
        show_plot=show_plot,
        save_path=str(run_dir / f"{file_prefix}_graph.svg"),
    )

    chosen_idx = 0
    chosen_gt_nodes: np.ndarray | None = None
    chosen_gt_edges: np.ndarray | None = None
    for idx, (graph, gt_item) in enumerate(
        zip(selected_graphs, collected_gt_nodes, strict=False)
    ):
        n_frags = _extract_gt_fragments(gt_item, "nodes", graph.number_of_nodes())
        e_frags = _extract_gt_fragments(gt_item, "edges", graph.number_of_edges())
        if n_frags or e_frags:
            chosen_idx = idx
            chosen_gt_nodes = n_frags[-1] if n_frags else None
            chosen_gt_edges = e_frags[-1] if e_frags else None
            break

    plot_smile_explanation_suite(
        result=collected_results[chosen_idx],
        graph=selected_graphs[chosen_idx],
        gt_nodes=chosen_gt_nodes,
        gt_edges=chosen_gt_edges,
        run_dir=run_dir,
        file_prefix=file_prefix,
        seed=seed,
        show_plot=show_plot,
    )


def _has_any_motif(gt_item: Any, graph: nx.Graph) -> bool:  # noqa: ANN401
    """Return ``True`` if ``gt_item`` contains a non-trivial node or edge motif.

    Args:
        gt_item: Ground-truth attribution entry.
        graph: Corresponding NetworkX graph.

    Returns:
        bool: Whether at least one node or edge motif fragment exists.

    """
    has_nodes = bool(
        _extract_gt_fragments(gt_item, "nodes", graph.number_of_nodes())
    )
    has_edges = bool(
        _extract_gt_fragments(gt_item, "edges", graph.number_of_edges())
    )
    return has_nodes or has_edges


def _pick_first_motif_pair(
    selected_pairs: list[tuple[int, nx.Graph, Any]],
) -> tuple[int, nx.Graph, Any]:  # noqa: ANN401
    """Return the first sample with a node or edge motif, else the first sample.

    Args:
        selected_pairs: Non-empty list of ``(orig_idx, graph, gt_item)`` tuples.

    Returns:
        tuple[int, nx.Graph, Any]: Selected sample tuple.

    """
    for orig_idx, graph, gt_item in selected_pairs:
        if _has_any_motif(gt_item, graph):
            return orig_idx, graph, gt_item
    return selected_pairs[0]


def _collect_explanations(
    explainer: GraphExplainer,
    model: Any,  # noqa: ANN401
    selected_pairs: list[tuple[int, nx.Graph, Any]],
    *,
    num_perturbations: int,
    calculate_fidelity: bool,
    single_sample_only: bool,
) -> tuple[list[Any], list[Any], list[nx.Graph]]:  # noqa: ANN401
    """Run ``GraphExplainer`` once per target graph without duplicate executions.

    Args:
        explainer: Initialized ``GraphExplainer`` instance.
        model: Target model, callable, or ``BaseGraphModelAdapter``.
        selected_pairs: Selected ``(orig_idx, graph, gt_item)`` tuples.
        num_perturbations: Number of perturbation masks per explanation.
        calculate_fidelity: Whether to compute and export fidelity CSV reports.
        single_sample_only: Whether to explain only a single representative graph.

    Returns:
        tuple[list[Any], list[Any], list[nx.Graph]]: Collected results, ground-truth
            items, and graphs.

    """
    if not selected_pairs:
        return [], [], []

    target_pairs = (
        [_pick_first_motif_pair(selected_pairs)]
        if single_sample_only
        else selected_pairs
    )

    results: list[Any] = []
    gt_nodes: list[Any] = []
    graphs: list[nx.Graph] = []

    for orig_idx, graph, gt_item in target_pairs:
        res = explainer.explain(
            instance=graph,
            model=model,
            explain_mode="both",
            num_perturbations=num_perturbations,
            calculate_fidelity=calculate_fidelity,
        )
        _print_explanation_summary(orig_idx=orig_idx, graph=graph, res=res)
        results.append(res)
        gt_nodes.append(gt_item)
        graphs.append(graph)

    return results, gt_nodes, graphs


def run_benchmark_explainer_test(
    dataset_name: str = "logic7",
    model_type: str = "gcn",
    load_model_path: str | None = None,
    num_perturbations: int = 5000,
    attribution_num_samples: int = 15,
    random_seed: int = 42,
    compare_baselines: bool = False,
    enable_accuracy: bool = True,
    enable_consistency: bool = True,
    consistency_num_runs: int = 5,
    consistency_correlation: CorrelationMethod = "pearson",
    enable_stability: bool = True,
    stability_num_perturbations: int = 4,
    stability_top_k_ratio: float = 0.25,
    stability_addition_mode: AdditionMode = "both",
    enable_distribution_shift: bool = True,
    perturbation_mode: Literal["soft", "hard"] = "hard",
    enable_fidelity: bool = True,
    enable_faithfulness: bool = True,
    faithfulness_correlation: CorrelationMethod = "kendall",
    show_plot: bool = False,
    model: Any = None,  # noqa: ANN401
    exp: Any = None,  # noqa: ANN401
    model_adapter: ModelAdapterConfig | None = None,
) -> None:
    """Run ``GraphExplainer`` benchmark and toggle evaluation metrics.

    Args:
        dataset_name: Benchmark dataset name (e.g., ``"logic7"`` or ``"benzene"``).
        model_type: Graph model identifier (e.g., ``"gcn"``, ``"gat"``, ``"mpnn"``).
        load_model_path: Optional checkpoint directory path.
        num_perturbations: Number of perturbation masks per explanation.
        attribution_num_samples: Number of test samples evaluated.
        random_seed: Random seed for reproducibility.
        compare_baselines: Whether to include baseline comparison vectors.
        enable_accuracy: Whether to compute attribution accuracy.
        enable_consistency: Whether to compute attribution consistency.
        consistency_num_runs: Number of repeated runs for consistency.
        consistency_correlation: Correlation metric for consistency.
        enable_stability: Whether to compute structural-addition stability.
        stability_num_perturbations: Number of stability perturbations.
        stability_top_k_ratio: Top-k feature ratio for stability.
        stability_addition_mode: Node/edge addition mode for stability.
        enable_distribution_shift: Whether to compute distribution shift.
        perturbation_mode: Perturbation strategy (``"soft"`` or ``"hard"``).
        enable_fidelity: Whether to compute fidelity metrics and reports.
        enable_faithfulness: Whether to compute attribution faithfulness.
        faithfulness_correlation: Correlation metric for faithfulness.
        show_plot: Whether to display plots interactively.
        model: Optional pre-built model or adapter override.
        exp: Optional pre-built experiment runtime container.
        model_adapter: Optional ``ModelAdapterConfig`` consolidating adapter
            batch size, target class, output key, and input spec.

    Raises:
        RuntimeError: If no test graphs are available in ``exp.x_test``.

    """
    output_root = _DEFAULT_ROOT / "test_outputs"
    run_dir = output_root / f"run_{dataset_name}_{model_type}_seed{random_seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    benchmark_cfg = SimpleNamespace(
        dataset_name=dataset_name,
        graph_model_type=model_type,
        load_model_path=load_model_path,
        load_evaluation_path=None,
        random_seed=random_seed,
        compare_baselines=compare_baselines,
        enable_faithfulness=enable_faithfulness,
    )

    baseline_vectors: dict[str, np.ndarray] = {}
    if model is None or exp is None:
        bench_model, bench_exp, _, _, bench_baselines = prepare_benchmark_runtime(
            config=benchmark_cfg,
            run_dir=run_dir,
            seed=random_seed,
            faithfulness_num_steps=attribution_num_samples,
        )
        if model is None:
            model = bench_model
        if exp is None:
            exp = bench_exp
        baseline_vectors = bench_baselines

    all_test_graphs = _to_nx_graphs(exp.x_test)
    if not all_test_graphs:
        raise RuntimeError("No test graphs found in exp.x_test.")

    all_att_items = _unpack_ground_truth_graphs(getattr(exp, "att_test", None))
    selected_pairs = _select_test_samples(
        all_test_graphs=all_test_graphs,
        all_att_items=all_att_items,
        attribution_num_samples=attribution_num_samples,
        require_node_gt=(enable_accuracy or enable_faithfulness),
    )

    y_test_arr = (
        np.asarray(exp.y_test)
        if getattr(exp, "y_test", None) is not None
        else np.empty(0)
    )

    set_random_seed(random_seed)
    set_active_benchmark_seed(random_seed)

    adapter_cfg = (
        model_adapter if model_adapter is not None else ModelAdapterConfig()
    )
    graph_cfg = GraphConfig(
        output_dir=str(run_dir / "explainer_reports"),
        device="cpu",
        model_adapter=adapter_cfg,
        perturbation_mode=perturbation_mode,
        explain_mode="both",
        distance_type=DistanceType.WASSERSTEIN,
        spectral_target_idx=4,
        spectral_sign_reduction="min",
        find_best_linear_surrogate=True,
        surrogate_type=SurrogateType.LIME,
        num_top_features=10,
        num_perturbations=num_perturbations,
        seed=random_seed,
    )

    explainer = GraphExplainer(config=graph_cfg, model=model)

    any_metric_enabled = any([
        enable_accuracy,
        enable_consistency,
        enable_stability,
        enable_distribution_shift,
        enable_fidelity,
        enable_faithfulness,
    ])
    single_sample_only = not any_metric_enabled

    collected_results, collected_gt_nodes, selected_graphs = _collect_explanations(
        explainer=explainer,
        model=model,
        selected_pairs=selected_pairs,
        num_perturbations=num_perturbations,
        calculate_fidelity=enable_fidelity,
        single_sample_only=single_sample_only,
    )

    _run_pre_metric_smile_visuals(
        selected_graphs=selected_graphs,
        collected_results=collected_results,
        collected_gt_nodes=collected_gt_nodes,
        run_dir=run_dir,
        file_prefix=f"{dataset_name}_{model_type}",
        seed=random_seed,
        show_plot=show_plot,
    )

    if enable_accuracy:
        df_acc = attribution_accuracy(
            collected_results,
            gt_nodes=collected_gt_nodes,
            config=graph_cfg,
            save_path=run_dir / f"{dataset_name}_{model_type}_att_accuracy.csv",
        )
        print("\n[Attribution Accuracy Summary]")
        print(df_acc.to_string(index=False))

    if enable_consistency:
        df_cons = attribution_consistency(
            collected_results,
            consistency_num_runs=consistency_num_runs,
            show_plot=show_plot,
            correlation_method=consistency_correlation,
            explainer=explainer,
            model=model,
            graphs=selected_graphs,
            config=graph_cfg,
            run_dir=run_dir,
            dataset_name=dataset_name,
            model_type=model_type,
            num_perturbations=num_perturbations,
            save_path=run_dir / f"{dataset_name}_{model_type}_att_consistency.csv",
        )
        print("\n[Attribution Consistency Summary]")
        print(df_cons.to_string(index=False))

    if enable_stability:
        df_stab = attribution_stability(
            collected_results,
            stability_num_perturbations=stability_num_perturbations,
            top_k_ratio=stability_top_k_ratio,
            show_plot=show_plot,
            explainer=explainer,
            model=model,
            graphs=selected_graphs,
            stability_addition_mode=stability_addition_mode,
            config=graph_cfg,
            run_dir=run_dir,
            dataset_name=dataset_name,
            model_type=model_type,
            num_perturbations=num_perturbations,
            save_path=run_dir / f"{dataset_name}_{model_type}_att_stability.csv",
        )
        print("\n[Attribution Stability Summary]")
        print(df_stab.to_string(index=False))

    if enable_distribution_shift:
        df_shift = attribution_distribution_shift(
            collected_results,
            show_plot=show_plot,
            explainer=explainer,
            graphs=selected_graphs,
            config=graph_cfg,
            perturbation_mode=perturbation_mode,
            distance_type=graph_cfg.distance_type,
            run_dir=run_dir,
            dataset_name=dataset_name,
            model_type=model_type,
            save_path=run_dir
            / f"{dataset_name}_{model_type}_att_distribution_shift.csv",
        )
        print("\n[Attribution Distribution Shift Summary]")
        print(df_shift.to_string(index=False))

    if enable_fidelity:
        df_fid = attribution_fidelity(
            collected_results,
            show_plot=show_plot,
            explainer=explainer,
            graphs=selected_graphs,
            config=graph_cfg,
            run_dir=run_dir,
            dataset_name=dataset_name,
            model_type=model_type,
            num_perturbations=num_perturbations,
            # per_graph_fidelity_dir=run_dir / "fidelity_per_graph",
            save_path=run_dir / f"{dataset_name}_{model_type}_att_fidelity.csv",
        )
        print("\n[Attribution Fidelity Summary]")
        print(df_fid.to_string(index=False))

    selected_indices = [orig_idx for orig_idx, _, _ in selected_pairs]

    if enable_faithfulness:
        df_faith = attribution_faithfulness(
            collected_results,
            gt_nodes=collected_gt_nodes,
            gt_edges=None,
            y_true=y_test_arr,
            sample_indices=selected_indices,
            all_graphs=all_test_graphs,
            explainer=explainer,
            model=model,
            graphs=selected_graphs,
            correlation_method=faithfulness_correlation,
            allow_full_split_fallback=True,
            compare_baselines=compare_baselines,
            baseline_vectors=baseline_vectors if compare_baselines else None,
            config=graph_cfg,
            run_dir=run_dir,
            dataset_name=dataset_name,
            model_type=model_type,
            num_perturbations=num_perturbations,
            show_plot=show_plot,
            save_path=run_dir / f"{dataset_name}_{model_type}_att_faithfulness.csv",
        )
        print("\n[Attribution Faithfulness Summary]")
        print(df_faith.to_string(index=False))


if __name__ == "__main__":
    run_benchmark_explainer_test(
        dataset_name="logic7",
        model_type="gcn",
        # load_model_path="./logic7_gcn",
        num_perturbations=5000,
        attribution_num_samples=15,
        random_seed=42,
        compare_baselines=True,
        enable_accuracy=True,
        enable_consistency=True,
        consistency_num_runs=5,
        consistency_correlation="pearson",
        enable_stability=True,
        stability_num_perturbations=4,
        stability_top_k_ratio=0.25,
        stability_addition_mode="both",
        enable_distribution_shift=True,
        perturbation_mode="hard",
        enable_fidelity=True,
        enable_faithfulness=True,
        faithfulness_correlation="pearson",
        show_plot=False,
    )

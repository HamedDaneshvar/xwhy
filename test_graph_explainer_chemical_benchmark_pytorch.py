"""Benchmark and chemical-plot runner for PyTorch GCN via xwhy adapters."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Literal

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"

import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from xwhy.core.config import GraphConfig, ModelAdapterConfig
from xwhy.explainers.graph import GraphExplainer
from xwhy.metrics.graph import (
    AdditionMode,
    CorrelationMethod,
    _extract_gt_fragments,
    attribution_accuracy,
    attribution_consistency,
    attribution_distribution_shift,
    attribution_faithfulness,
    attribution_fidelity,
    attribution_stability,
)
from xwhy.models.graph.adapters.instance import (
    AdaptedInstance,
    adapt_instance_to_graph,
)
from xwhy.models.graph.adapters.models import PyTorchModelAdapter
from xwhy.plots.graph import (
    plot_chemical_explanation,
    plot_networkx_graphs,
    plot_smile_explanation_suite,
)
from xwhy.utils.graph import set_random_seed
from rdkit import Chem, RDLogger
from xwhy.distance.types import DistanceType
from xwhy.logger import logger
from xwhy.surrogate.types import SurrogateType

RDLogger.DisableLog("rdApp.*")
logger.setLevel(logging.INFO)
if not any(isinstance(h, logging.StreamHandler) for h in logger.handlers):
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    logger.addHandler(_handler)

ATOMS: list[str] = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "Se"]
N_FEATURES: int = len(ATOMS) + 6


def load_task(
    task: str = "benzene",
    root: str | Path = "graph-attribution",
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """Load SMILES strings, labels, official split, and ground-truth atom masks.

    Args:
        task: Benchmark task name under ``<root>/data/``.
        root: Path to the cloned ``graph-attribution`` repository.

    Returns:
        tuple[list[str], np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
            Tuple of ``(smiles, labels, train_idx, test_idx, truth_masks)``.

    """
    folder = Path(root) / "data" / task
    df = pd.read_csv(folder / f"{task}_smiles.csv")
    split = np.load(folder / f"{task}_traintest_indices.npz", allow_pickle=True)
    raw = np.load(folder / "true_raw_attribution_datadicts.npz", allow_pickle=True)
    nodes = raw["datadict_list"].reshape(-1)
    smiles = df["smiles"].tolist()
    labels = df["label"].to_numpy(dtype=np.float32)
    truth = [np.asarray(d["nodes"]).max(axis=1) > 0 for d in nodes]
    return smiles, labels, split["train_index"], split["test_index"], truth


def atom_features(atom: Chem.Atom) -> list[float]:
    """Compute atom feature vector aligned with the reference GCN script.

    Args:
        atom: RDKit atom object.

    Returns:
        list[float]: Float feature vector of length ``N_FEATURES``.

    """
    onehot = [float(atom.GetSymbol() == s) for s in ATOMS]
    return onehot + [
        float(atom.GetSymbol() not in ATOMS),
        atom.GetDegree() / 4.0,
        atom.GetTotalNumHs() / 4.0,
        float(atom.GetFormalCharge()),
        float(atom.GetIsAromatic()),
        float(atom.IsInRing()),
    ]


def smiles_to_graph(smiles: str) -> tuple[np.ndarray, np.ndarray]:
    """Convert a SMILES string into node features and self-looped adjacency.

    Args:
        smiles: Input SMILES string.

    Returns:
        tuple[np.ndarray, np.ndarray]: Tuple of ``(node_features, adj_matrix)``.

    Raises:
        ValueError: If ``smiles`` is invalid or yields zero atoms.

    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    x = np.array([atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)
    adj = np.eye(mol.GetNumAtoms(), dtype=np.float32)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        adj[i, j] = adj[j, i] = 1.0
    return x, adj


def make_batch(
    smiles_list: list[str],
    max_atoms: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Pad SMILES graphs into batched tensors for PyTorch GCN training.

    Args:
        smiles_list: Sequence of SMILES strings.
        max_atoms: Optional fixed padding length across molecules.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]: Tuple of
            ``(x_batch, adj_batch, mask_batch, valid_row_indices)``.

    """
    mols = [Chem.MolFromSmiles(s) for s in smiles_list]
    rows = [k for k, m in enumerate(mols) if m is not None]
    resolved_max = max_atoms or max(mols[k].GetNumAtoms() for k in rows)
    n_rows = len(rows)
    x_arr = np.zeros((n_rows, resolved_max, N_FEATURES), dtype=np.float32)
    a_arr = np.zeros((n_rows, resolved_max, resolved_max), dtype=np.float32)
    m_arr = np.zeros((n_rows, resolved_max), dtype=np.float32)
    for k, row in enumerate(rows):
        x, adj = smiles_to_graph(smiles_list[row])
        n = len(x)
        x_arr[k, :n], a_arr[k, :n, :n], m_arr[k, :n] = x, adj, 1.0
    return (
        torch.tensor(x_arr),
        torch.tensor(a_arr),
        torch.tensor(m_arr),
        rows,
    )


class GCN(nn.Module):
    """Three-layer PyTorch GCN matching the graph-attribution reference."""

    def __init__(self, in_dim: int = N_FEATURES, hidden: int = 64) -> None:
        """Initialize GCN layers and classification head.

        Args:
            in_dim: Input node feature dimension.
            hidden: Hidden channel width.

        """
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.Linear(in_dim, hidden)] + [nn.Linear(hidden, hidden) for _ in range(2)]
        )
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run masked message passing and global mean pooling.

        Args:
            x: Dense node features of shape ``(B, N, F)``.
            adj: Adjacency tensor of shape ``(B, N, N)``.
            mask: Node validity mask of shape ``(B, N)``.

        Returns:
            torch.Tensor: Logit predictions of shape ``(B,)``.

        """
        adj = adj * mask.unsqueeze(1) * mask.unsqueeze(2)
        norm = adj.sum(-1, keepdim=True).clamp(min=1.0)
        for layer in self.layers:
            x = torch.relu(layer(adj @ x / norm)) * mask.unsqueeze(-1)
        pooled = x.sum(1) / mask.sum(1, keepdim=True).clamp(min=1.0)
        return self.head(pooled).squeeze(-1)


def save_pytorch_model(model: GCN, filepath: str | Path) -> Path:
    """Save a trained PyTorch GCN checkpoint to disk.

    Args:
        model: Trained ``GCN`` module.
        filepath: Destination file path (e.g., ``.pt`` or ``.pth``).

    Returns:
        Path: Resolved output path.

    """
    out_path = Path(filepath)
    if str(out_path.parent) not in ("", "."):
        out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_dim": model.layers[0].in_features,
            "hidden": model.layers[0].out_features,
        },
        out_path,
    )
    logger.info("Saved PyTorch GCN checkpoint to: %s", out_path)
    return out_path


def load_pytorch_model(
    filepath: str | Path,
    *,
    device: str = "cpu",
) -> GCN:
    """Load a saved PyTorch GCN checkpoint from disk.

    Args:
        filepath: Checkpoint path created by :func:`save_pytorch_model`.
        device: Target PyTorch device string.

    Returns:
        GCN: Restored ``GCN`` module in eval mode.

    Raises:
        FileNotFoundError: If ``filepath`` does not exist.

    """
    ckpt_path = Path(filepath)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"PyTorch model checkpoint not found: {ckpt_path}")

    dev = torch.device(device)
    payload = torch.load(ckpt_path, map_location=dev)
    if isinstance(payload, dict) and "state_dict" in payload:
        in_dim = int(payload.get("in_dim", N_FEATURES))
        hidden = int(payload.get("hidden", 64))
        model = GCN(in_dim=in_dim, hidden=hidden).to(dev)
        model.load_state_dict(payload["state_dict"])
    else:
        model = GCN().to(dev)
        model.load_state_dict(payload)
    model.eval()
    logger.info("Loaded PyTorch GCN checkpoint from: %s", ckpt_path)
    return model


def train_pytorch_gcn(
    smiles_all: list[str],
    y_all: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 1e-3,
    device: str = "cpu",
) -> GCN:
    """Train the PyTorch GCN using the official benchmark split.

    Args:
        smiles_all: All dataset SMILES strings.
        y_all: Target label array.
        train_idx: Training split indices.
        test_idx: Test split indices.
        epochs: Training epoch count.
        batch_size: Mini-batch size.
        lr: Adam learning rate.
        device: Target PyTorch device string.

    Returns:
        GCN: Trained ``GCN`` module.

    """
    xa, aa, ma, rows = make_batch(smiles_all)
    ya = torch.tensor(y_all[rows], dtype=torch.float32)
    pos = {row: k for k, row in enumerate(rows)}
    train_t = torch.tensor([pos[int(r)] for r in train_idx if int(r) in pos])
    test_t = torch.tensor([pos[int(r)] for r in test_idx if int(r) in pos])

    dev = torch.device(device)
    model = GCN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        loss = torch.tensor(0.0, device=dev)
        for b in train_t[torch.randperm(len(train_t))].split(batch_size):
            opt.zero_grad()
            loss = loss_fn(
                model(xa[b].to(dev), aa[b].to(dev), ma[b].to(dev)),
                ya[b].to(dev),
            )
            loss.backward()
            opt.step()
        if epoch % 10 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                preds = model(
                    xa[test_t].to(dev), aa[test_t].to(dev), ma[test_t].to(dev)
                )
                acc = ((preds > 0).float() == ya[test_t].to(dev)).float().mean()
            logger.info(
                "epoch %3d | loss %.3f | test acc %.3f",
                epoch,
                loss.item(),
                acc.item(),
            )
    return model


def _build_graph_with_features(
    smiles: str,
    config: GraphConfig,
) -> tuple[AdaptedInstance, nx.Graph]:
    """Adapt a SMILES instance and attach reference atom features to its graph.

    Args:
        smiles: Molecule SMILES string.
        config: Runtime ``GraphConfig``.

    Returns:
        tuple[AdaptedInstance, nx.Graph]: Adapted instance and normalized graph.

    """
    adapted = adapt_instance_to_graph(smiles, config=config)
    x_feat, adj_mat = smiles_to_graph(smiles)
    graph = adapted.graph
    for node_id in graph.nodes():
        idx = int(node_id)
        if 0 <= idx < x_feat.shape[0]:
            graph.nodes[node_id]["features"] = x_feat[idx]
    graph.graph["adj"] = adj_mat
    return adapted, graph


def _select_valid_samples(
    smiles_all: list[str],
    y_all: np.ndarray,
    test_idx: np.ndarray,
    truth_all: list[np.ndarray],
    graph_cfg: GraphConfig,
    attribution_num_samples: int,
    *,
    require_valid_gt: bool,
) -> tuple[list[int], list[AdaptedInstance], list[nx.Graph], list[np.ndarray]]:
    """Select test samples, preferring valid non-trivial GT masks aligned to graphs.

    Args:
        smiles_all: Full list of dataset SMILES strings.
        y_all: Dataset labels array.
        test_idx: Official test split row indices.
        truth_all: Per-molecule ground-truth boolean atom masks.
        graph_cfg: Runtime ``GraphConfig``.
        attribution_num_samples: Target number of samples to collect.
        require_valid_gt: Filter to positive rows with valid GT fragments when
            ``True``.

    Returns:
        tuple[list[int], list[AdaptedInstance], list[nx.Graph], list[np.ndarray]]:
            Selected indices, adapted instances, graphs, and GT masks.

    """
    selected_indices: list[int] = []
    adapted_instances: list[AdaptedInstance] = []
    selected_graphs: list[nx.Graph] = []
    collected_gt_nodes: list[np.ndarray] = []

    skipped_label = 0
    skipped_gt = 0

    for row in test_idx:
        r_idx = int(row)
        if r_idx < 0 or r_idx >= len(smiles_all) or r_idx >= len(truth_all):
            continue
        gt_mask = np.asarray(truth_all[r_idx], dtype=np.float64).ravel()
        adapted, graph = _build_graph_with_features(smiles_all[r_idx], graph_cfg)
        n_nodes = graph.number_of_nodes()

        if require_valid_gt:
            if y_all[r_idx] == 0:
                skipped_label += 1
                continue
            gt_frags = _extract_gt_fragments(gt_mask, "nodes", n_nodes)
            if not gt_frags:
                skipped_gt += 1
                continue

        selected_indices.append(r_idx)
        adapted_instances.append(adapted)
        selected_graphs.append(graph)
        collected_gt_nodes.append(gt_mask)
        if len(selected_indices) >= attribution_num_samples:
            break

    # Fallback when a task has fewer than attribution_num_samples valid GT rows.
    if not selected_indices:
        for row in test_idx[:attribution_num_samples]:
            r_idx = int(row)
            gt_mask = np.asarray(truth_all[r_idx], dtype=np.float64).ravel()
            adapted, graph = _build_graph_with_features(smiles_all[r_idx], graph_cfg)
            selected_indices.append(r_idx)
            adapted_instances.append(adapted)
            selected_graphs.append(graph)
            collected_gt_nodes.append(gt_mask)

    logger.info(
        "Selected %d test samples (indices=%s, skipped_label=%d, skipped_gt=%d).",
        len(selected_indices),
        selected_indices,
        skipped_label,
        skipped_gt,
    )
    return selected_indices, adapted_instances, selected_graphs, collected_gt_nodes


def _pick_plot_anchor_index(
    selected_graphs: list[nx.Graph],
    collected_gt_nodes: list[np.ndarray],
) -> int:
    """Return the first index whose GT mask is valid and non-empty for its graph.

    Args:
        selected_graphs: Selected NetworkX graphs.
        collected_gt_nodes: GT arrays aligned with ``selected_graphs``.

    Returns:
        int: Index of the first graph with a valid GT motif, or ``0`` as fallback.

    """
    for idx, (graph, gt_mask) in enumerate(
        zip(selected_graphs, collected_gt_nodes, strict=False)
    ):
        if _extract_gt_fragments(gt_mask, "nodes", graph.number_of_nodes()):
            return idx
    return 0


def run_task_benchmark(
    *,
    task: str = "benzene",
    repo_root: str | Path = "graph-attribution",
    load_model_path: str | Path | None = None,
    save_model_path: str | Path | None = None,
    epochs: int = 40,
    num_perturbations: int = 5000,
    attribution_num_samples: int = 15,
    random_seed: int = 42,
    perturbation_mode: Literal["soft", "hard"] = "hard",
    enable_accuracy: bool = True,
    enable_consistency: bool = False,
    consistency_num_runs: int = 5,
    consistency_correlation: CorrelationMethod = "pearson",
    enable_stability: bool = False,
    stability_num_perturbations: int = 4,
    stability_top_k_ratio: float = 0.25,
    stability_addition_mode: AdditionMode = "both",
    enable_distribution_shift: bool = False,
    enable_fidelity: bool = False,
    enable_faithfulness: bool = False,
    faithfulness_correlation: CorrelationMethod = "kendall",
    enable_chemical_plot: bool = True,
    ring_padding_px: float = 12.0,
    show_plot: bool = False,
    device: str = "cpu",
    model_adapter: ModelAdapterConfig | None = None,
) -> None:
    """Run GraphExplainer on a SMILES task with PyTorchModelAdapter and toggles.

    Args:
        task: Benchmark task name (e.g., ``"benzene"`` or ``"logic7"``).
        repo_root: Path to ``graph-attribution`` data directory parent.
        load_model_path: Optional checkpoint path to skip training and restore weights.
        save_model_path: Optional checkpoint path to save trained weights after training.
        epochs: Training epochs for the PyTorch GCN.
        num_perturbations: Perturbation samples per explanation.
        attribution_num_samples: Number of test samples to explain.
        random_seed: Random seed for reproducibility.
        perturbation_mode: Perturbation mode (``"soft"`` or ``"hard"``).
        enable_accuracy: Toggle attribution accuracy evaluation.
        enable_consistency: Toggle attribution consistency evaluation.
        consistency_num_runs: Repeated runs for consistency.
        consistency_correlation: Correlation metric for consistency.
        enable_stability: Toggle structural stability evaluation.
        stability_num_perturbations: Structural additions per graph.
        stability_top_k_ratio: Top-k ratio for Jaccard stability.
        stability_addition_mode: Addition mode for stability.
        enable_distribution_shift: Toggle distribution shift evaluation.
        enable_fidelity: Toggle surrogate fidelity evaluation.
        enable_faithfulness: Toggle faithfulness evaluation.
        faithfulness_correlation: Correlation metric for faithfulness.
        enable_chemical_plot: Toggle ``plot_chemical_explanation`` output.
        ring_padding_px: Ring padding in pixels for chemical highlights.
        show_plot: Display plots interactively if ``True``.
        device: Target PyTorch device string.
        model_adapter: Optional ``ModelAdapterConfig`` overriding batch size,
            reference index, output key, or input spec.

    """
    set_random_seed(random_seed)
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    smiles_all, y_all, train_idx, test_idx, truth_all = load_task(
        task=task, root=repo_root
    )

    run_dir = Path("test_outputs") / f"run_{task}_pytorch_gcn_seed{random_seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    if load_model_path is not None:
        logger.info("Skipping training. Loading PyTorch model from: %s", load_model_path)
        model = load_pytorch_model(load_model_path, device=device)
    else:
        model = train_pytorch_gcn(
            smiles_all, y_all, train_idx, test_idx, epochs=epochs, device=device
        )
        ckpt_target = (
            Path(save_model_path)
            if save_model_path is not None
            else run_dir / f"{task}_pytorch_gcn_seed{random_seed}.pt"
        )
        save_pytorch_model(model, ckpt_target)

    adapter_cfg = (
        model_adapter
        if model_adapter is not None
        else ModelAdapterConfig(input_spec="dense")
    )
    graph_cfg = GraphConfig(
        output_dir=str(run_dir / "explainer_reports"),
        device=device,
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
    adapter = PyTorchModelAdapter(
        model=model,
        batch_size=adapter_cfg.batch_size,
        output_key=adapter_cfg.output_key,
        reference_idx=adapter_cfg.reference_idx,
        device=device,
        input_spec=adapter_cfg.input_spec,
        builder_name=adapter_cfg.builder_name,
    )
    explainer = GraphExplainer(config=graph_cfg, model=adapter)

    selected_indices, adapted_instances, selected_graphs, collected_gt_nodes = (
        _select_valid_samples(
            smiles_all=smiles_all,
            y_all=y_all,
            test_idx=test_idx,
            truth_all=truth_all,
            graph_cfg=graph_cfg,
            attribution_num_samples=attribution_num_samples,
            require_valid_gt=(enable_accuracy or enable_faithfulness),
        )
    )

    collected_results: list[Any] = [  # noqa: ANN401
        explainer.explain(
            instance=inst,
            model=adapter,
            explain_mode="both",
            num_perturbations=num_perturbations,
            calculate_fidelity=enable_fidelity,
        )
        for inst in adapted_instances
    ]

    prefix = f"{task}_pytorch_gcn"
    if collected_results:
        anchor_idx = _pick_plot_anchor_index(selected_graphs, collected_gt_nodes)
        anchor_graph = selected_graphs[anchor_idx]
        anchor_gt = collected_gt_nodes[anchor_idx]
        anchor_res = collected_results[anchor_idx]

        plot_networkx_graphs(
            graphs=selected_graphs[:8],
            caption=f"{prefix} Sample",
            show_plot=show_plot,
            save_path=str(run_dir / f"{prefix}_graph.svg"),
        )
        plot_smile_explanation_suite(
            result=anchor_res,
            graph=anchor_graph,
            gt_nodes=anchor_gt,
            run_dir=run_dir,
            file_prefix=prefix,
            seed=random_seed,
            show_plot=show_plot,
        )
        if enable_chemical_plot:
            highlight_atoms = [
                int(i)
                for i, v in enumerate(anchor_gt.ravel())
                if float(v) > 0 and int(i) < anchor_graph.number_of_nodes()
            ]
            plot_chemical_explanation(
                anchor_res,
                highlight_atom_indices=highlight_atoms or None,
                ring_padding_px=ring_padding_px,
                save_path=str(run_dir / f"{prefix}_chemical_explanation.svg"),
                show_plot=show_plot,
            )

    if enable_accuracy:
        df_acc = attribution_accuracy(
            collected_results,
            gt_nodes=collected_gt_nodes,
            config=graph_cfg,
            save_path=run_dir / f"{prefix}_att_accuracy.csv",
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
            model=adapter,
            graphs=selected_graphs,
            config=graph_cfg,
            run_dir=run_dir,
            dataset_name=task,
            model_type="pytorch_gcn",
            num_perturbations=num_perturbations,
            save_path=run_dir / f"{prefix}_att_consistency.csv",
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
            model=adapter,
            graphs=selected_graphs,
            stability_addition_mode=stability_addition_mode,
            config=graph_cfg,
            run_dir=run_dir,
            dataset_name=task,
            model_type="pytorch_gcn",
            num_perturbations=num_perturbations,
            save_path=run_dir / f"{prefix}_att_stability.csv",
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
            dataset_name=task,
            model_type="pytorch_gcn",
            save_path=run_dir / f"{prefix}_att_distribution_shift.csv",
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
            dataset_name=task,
            model_type="pytorch_gcn",
            num_perturbations=num_perturbations,
            save_path=run_dir / f"{prefix}_att_fidelity.csv",
        )
        print("\n[Attribution Fidelity Summary]")
        print(df_fid.to_string(index=False))

    if enable_faithfulness:
        df_faith = attribution_faithfulness(
            collected_results,
            gt_nodes=collected_gt_nodes,
            gt_edges=None,
            y_true=y_all,
            sample_indices=selected_indices,
            all_graphs=selected_graphs,
            explainer=explainer,
            model=adapter,
            graphs=selected_graphs,
            correlation_method=faithfulness_correlation,
            allow_full_split_fallback=True,
            compare_baselines=False,
            config=graph_cfg,
            run_dir=run_dir,
            dataset_name=task,
            model_type="pytorch_gcn",
            num_perturbations=num_perturbations,
            show_plot=show_plot,
            save_path=run_dir / f"{prefix}_att_faithfulness.csv",
        )
        print("\n[Attribution Faithfulness Summary]")
        print(df_faith.to_string(index=False))


if __name__ == "__main__":
    run_task_benchmark(
        task="benzene",
        load_model_path=None,
        save_model_path=None,
        epochs=40,
        num_perturbations=5000,
        attribution_num_samples=15,
        random_seed=42,
        perturbation_mode="hard",
        enable_accuracy=True,
        enable_consistency=False,
        enable_stability=False,
        enable_distribution_shift=False,
        enable_fidelity=False,
        enable_faithfulness=False,
        enable_chemical_plot=True,
        show_plot=False,
    )

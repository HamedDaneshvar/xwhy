"""Benchmark training and evaluation runners for legacy ``graph-attribution`` models."""

from __future__ import annotations

import collections
from pathlib import Path
import pickle
import re
import time
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from tqdm import tqdm
from xwhy.logger import logger

from ga_legacy_compat import (
    _DEFAULT_ATTR_PATH,
    apply_graph_attribution_determinism_patches,
    load_graph_attribution_runtime,
    set_active_benchmark_seed,
)
from xwhy.utils.graph import (
    derive_deterministic_seed,
    is_regression_task,
    set_random_seed,
)


# ============================================================================
# I/O Utility Functions
# ============================================================================


def save_gnn_model(model: Any, filepath: Path) -> None:
    """Saves a Sonnet/TensorFlow GNN model using standard checkpointing.

    Args:
        model: Trained Sonnet/TensorFlow module instance.
        filepath: Destination checkpoint prefix path.
    """
    import tensorflow as tf

    checkpoint = tf.train.Checkpoint(module=model)
    checkpoint.save(str(filepath))
    logger.info(f"Model successfully saved to: {filepath}")


def load_gnn_model(
    model: Any,
    filepath: Path,
    seed: int | None = None,
) -> Any:
    """Loads weights into an instantiated Sonnet/TensorFlow GNN model.

    Args:
        model: Uninitialized Sonnet/TensorFlow module instance.
        filepath: Directory or file prefix containing saved checkpoints.
        seed: Optional random seed for deterministic restoration and subsequent ops.

    Returns:
        The restored model instance.

    Raises:
        FileNotFoundError: If no checkpoint exists at ``filepath``.
    """
    import tensorflow as tf

    if seed is not None:
        set_random_seed(seed)

    checkpoint = tf.train.Checkpoint(module=model)
    ckpt_dir = filepath if filepath.is_dir() else filepath.parent
    latest = tf.train.latest_checkpoint(str(ckpt_dir))
    if latest is None and filepath.parent != ckpt_dir:
        latest = tf.train.latest_checkpoint(str(filepath.parent))
    if latest is None:
        raise FileNotFoundError(f"No checkpoint found in {ckpt_dir} or {filepath}")

    status = checkpoint.restore(latest)
    status.expect_partial()
    logger.info(f"Model successfully loaded from checkpoint: {latest}")
    return model


def save_to_pickle(data: Any, filepath: Path) -> None:
    """Serializes arbitrary Python data directly to a pickle file.

    Args:
        data: Arbitrary data structure to persist.
        filepath: Destination file path.
    """
    try:
        with open(filepath, "wb") as f:
            pickle.dump(data, f)
        logger.info(f"Data successfully saved to: {filepath}")
    except Exception as exc:
        logger.exception(f"Error saving data to pickle file: {exc}")
        raise


def load_from_pickle(file_path: Path) -> Any:
    """Deserializes data from a pickle file.

    Args:
        file_path: Path to the target pickle file.

    Returns:
        Unpickled Python object.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
    """
    try:
        with open(file_path, "rb") as f:
            loaded_data = pickle.load(f)
        logger.info(f"Data successfully loaded from: {file_path}")
        return loaded_data
    except FileNotFoundError:
        logger.error(f"Error: File not found at {file_path}")
        raise
    except Exception as exc:
        logger.exception(f"Error loading data from pickle file: {exc}")
        raise


def _extract_class_targets_and_preds(
    y_true: np.ndarray,
    y_pred_raw: np.ndarray,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Normalizes ground-truth and predicted arrays across classification schemas.

    Handles:
      - Binary classification (`(N,)` or `(N, 1)` or 2-column `(N, 2)`).
      - Multi-class classification with integer labels (`(N,)` or `(N, 1)`) or
        one-hot labels (`(N, C)`).
      - Multi-label binary classification (`(N, K)` where rows are not one-hot).

    Args:
        y_true: Ground-truth array from the experiment container.
        y_pred_raw: Raw model output array.
        threshold: Decision threshold for binary/multi-label probabilities.

    Returns:
        Tuple of `(y_true_discrete, y_pred_discrete, task_description)`.
    """
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred_raw)

    # Case 1: Multi-column predictions (N, C) with C > 1
    if y_p.ndim == 2 and y_p.shape[1] > 1:
        # Subcase 1a: 1D/column integer class labels (N,) or (N, 1)
        if y_t.ndim == 1 or (y_t.ndim == 2 and y_t.shape[1] == 1):
            y_t_cls = np.round(y_t.ravel()).astype(int)
            y_p_cls = np.argmax(y_p, axis=1).astype(int)
            task_desc = (
                "Binary Classification"
                if y_p.shape[1] == 2 and len(np.unique(y_t_cls)) <= 2
                else "Multi-class Classification"
            )
            return y_t_cls, y_p_cls, task_desc

        # Subcase 1b: 2D labels (N, C) — check if one-hot multi-class vs multi-label
        row_sums = np.sum(y_t > 0, axis=1)
        if np.all(row_sums == 1):
            y_t_cls = np.argmax(y_t, axis=1).astype(int)
            y_p_cls = np.argmax(y_p, axis=1).astype(int)
            return y_t_cls, y_p_cls, "Multi-class Classification (One-Hot)"

        # Multi-label classification
        probs = expit(y_p) if (np.min(y_p) < 0.0 or np.max(y_p) > 1.0) else y_p
        y_t_bin = (y_t > 0).astype(int)
        y_p_bin = (probs >= threshold).astype(int)
        return y_t_bin, y_p_bin, "Multi-label Classification"

    # Case 2: Single-column binary classification
    y_t_cls = np.round(y_t.ravel()).astype(int)
    probs = y_p.ravel()
    if np.min(probs) < 0.0 or np.max(probs) > 1.0:
        probs = expit(probs)
    y_p_cls = (probs >= threshold).astype(int)
    return y_t_cls, y_p_cls, "Binary Classification"


def train_model(
    config: Any,
    model: Any,
    exp: Any,
    task_loss: Any,
    hyper_parameters: Any,
    run_dir: Path,
    seed: int | None = None,
) -> None:
    """Trains the GNN model, plots training history, and saves checkpoints.

    Args:
        config: Runtime configuration namespace containing dataset and model details.
        model: The un-trained Sonnet/TensorFlow GNN model instance.
        exp: Experiment container containing the train and test graph splits.
        task_loss: Loss function applicable to the objective task.
        hyper_parameters: Object tracking learning rate, epochs, and batch size.
        run_dir: Path tracking the operational workspace folder for this execution.
        seed: Optional random seed; falls back to ``config.random_seed`` if omitted.
    """
    import matplotlib.pyplot as plt

    effective_seed = seed if seed is not None else getattr(config, "random_seed", None)
    if effective_seed is not None:
        set_random_seed(effective_seed)

    runtime = load_graph_attribution_runtime()
    graph_attribution_mod = runtime["graph_attribution"]
    ga_models_mod = runtime["ga_models"]
    snt_mod = runtime["sonnet"]

    file_prefix = f"{config.dataset_name}_{config.graph_model_type}"

    ga_models_mod.print_model(model)

    # ============================================================================
    # 3. Train GNN Model
    # ============================================================================
    if effective_seed is not None:
        set_random_seed(derive_deterministic_seed(effective_seed, "train_model"))
    optimizer = snt_mod.optimizers.Adam(hyper_parameters.learning_rate)
    opt_one_epoch = graph_attribution_mod.training.make_tf_opt_epoch_fn(
        exp.x_train,
        exp.y_train,
        hyper_parameters.batch_size,
        model,
        optimizer,
        task_loss,
    )

    losses: Dict[str, list[Any]] = collections.defaultdict(list)
    logger.info("Step 3: Training model...")
    start_time = time.time()

    for _ in tqdm(range(hyper_parameters.epochs), desc="Training"):
        train_loss = opt_one_epoch(exp.x_train, exp.y_train).numpy()
        losses["train"].append(train_loss)
        losses["test"].append(task_loss(exp.y_test, model(exp.x_test)).numpy())

    elapsed = time.time() - start_time
    logger.info(f"Training completed in {elapsed:.2f} seconds.")

    losses_arr = {key: np.array(values) for key, values in losses.items()}
    logger.info(f"Final Losses: {losses_arr}")

    # Save metrics and plot
    save_to_pickle(losses_arr, run_dir / f"{file_prefix}_losses.pkl")

    plt.figure()
    for key, values in losses_arr.items():
        plt.plot(values, label=key)
    plt.ylabel("loss")
    plt.xlabel("epochs")
    plt.legend()
    plt.savefig(run_dir / f"{file_prefix}_losses.svg")
    plt.close()

    # Save the trained model parameters
    save_gnn_model(model, run_dir / file_prefix / "ckpt")


def _normalize_baseline_column_name(method_name: Any) -> str:
    """Normalize a baseline technique label into a ``<Method>_AUC`` column name.

    Args:
        method_name: Raw technique identifier from ``graph-attribution``.

    Returns:
        str: Sanitized column name ending with ``_AUC``.
    """
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", str(method_name).strip()).strip("_")
    base_name = cleaned if cleaned else "Baseline"
    return base_name if base_name.endswith("_AUC") else f"{base_name}_AUC"


def _perturb_graphs_tuple_features(
    x_test: Any,
    sigma: float,
    rng: np.random.Generator,
) -> Any:
    """Return a copy of ``x_test`` with Gaussian noise applied to float features.

    Args:
        x_test: Batched ``GraphsTuple`` or graph container from ``graph-attribution``.
        sigma: Non-negative standard deviation of Gaussian noise.
        rng: Deterministic NumPy random generator for the current sweep step.

    Returns:
        Any: Perturbed copy of ``x_test``, or ``x_test`` unchanged when ``sigma <= 0``.
    """
    if sigma <= 1e-12 or x_test is None:
        return x_test

    nodes = getattr(x_test, "nodes", None)
    edges = getattr(x_test, "edges", None)
    updates: Dict[str, Any] = {}

    if nodes is not None:
        nodes_arr = np.asarray(nodes.numpy() if hasattr(nodes, "numpy") else nodes)
        if np.issubdtype(nodes_arr.dtype, np.floating) and nodes_arr.size > 0:
            noise = rng.normal(0.0, sigma, size=nodes_arr.shape).astype(nodes_arr.dtype)
            updates["nodes"] = nodes_arr + noise

    if edges is not None:
        edges_arr = np.asarray(edges.numpy() if hasattr(edges, "numpy") else edges)
        if np.issubdtype(edges_arr.dtype, np.floating) and edges_arr.size > 0:
            noise = rng.normal(0.0, sigma * 0.5, size=edges_arr.shape).astype(
                edges_arr.dtype
            )
            updates["edges"] = edges_arr + noise

    if updates and hasattr(x_test, "replace"):
        return x_test.replace(**updates)
    return x_test


def evaluate_baseline_faithfulness_sweep(
    config: Any,
    model: Any,
    exp: Any,
    task: Any,
    methods: Dict[str, Any],
    *,
    num_steps: int,
    noise_max: float = 0.80,
    noise_levels: Any = None,
    seed: int | None = None,
) -> Dict[str, np.ndarray]:
    """Evaluate baseline ``ATT AUROC`` vectors across a noise faithfulness sweep.

    Args:
        config: Runtime configuration namespace containing dataset and model metadata.
        model: Trained GNN model evaluated at each noise level.
        exp: Experiment container exposing ``x_test``, ``y_test``, and ``att_test``.
        task: Diagnostic task metadata profile passed to ``generate_result``.
        methods: Mapping of baseline attribution methods to evaluate.
        num_steps: Number of sweep steps matching Graph-SMILE faithfulness.
        noise_max: Upper bound for linear noise schedule when ``noise_levels`` is None.
        noise_levels: Optional explicit sequence of non-negative noise values.
        seed: Optional seed override; falls back to ``config.random_seed``.

    Returns:
        Dict[str, np.ndarray]: Mapping of ``<Technique>_AUC`` names to 1-D
        ``float64`` arrays of length ``num_steps``.

    Raises:
        ValueError: If ``num_steps < 2`` or noise values are invalid.
    """
    if num_steps < 2:
        raise ValueError(f"'num_steps' must be >= 2, got {num_steps}.")
    if not methods:
        return {}

    runtime = load_graph_attribution_runtime()
    ga_experiments_mod = runtime["ga_experiments"]
    effective_seed = int(
        seed if seed is not None else getattr(config, "random_seed", 42)
    )

    if noise_levels is not None:
        schedule = np.asarray(noise_levels, dtype=np.float64).ravel()
        if schedule.size != num_steps:
            raise ValueError(
                f"'noise_levels' length ({schedule.size}) must match 'num_steps' "
                f"({num_steps})."
            )
    else:
        schedule = np.linspace(0.0, float(noise_max), num_steps, dtype=np.float64)

    vectors: Dict[str, list[float]] = {
        _normalize_baseline_column_name(name): [] for name in methods
    }

    logger.info(
        "Baseline faithfulness sweep started (methods=%d, steps=%d, noise_range=[%.4f, %.4f], seed=%s).",
        len(methods),
        len(schedule),
        float(np.min(schedule)),
        float(np.max(schedule)),
        effective_seed,
    )

    for step_idx, sigma in enumerate(
        tqdm(schedule, desc="Baseline Faithfulness Sweep")
    ):
        step_rng = np.random.default_rng(seed=effective_seed + step_idx * 2)
        noisy_x_test = _perturb_graphs_tuple_features(
            exp.x_test, float(sigma), step_rng
        )

        for method_idx, (method_name, method) in enumerate(methods.items()):
            set_active_benchmark_seed(effective_seed)
            set_random_seed(
                derive_deterministic_seed(
                    effective_seed, f"faith_sweep_{step_idx}_{method_idx}_{method_name}"
                )
            )
            row = ga_experiments_mod.generate_result(
                model,
                method,
                task,
                noisy_x_test,
                exp.y_test,
                exp.att_test,
            )
            raw_technique = (
                row.get("Technique", method_name)
                if isinstance(row, dict)
                else method_name
            )
            col_name = _normalize_baseline_column_name(raw_technique)
            att_auroc = (
                float(row.get("ATT AUROC", np.nan))
                if isinstance(row, dict)
                else float("nan")
            )
            vectors.setdefault(col_name, []).append(att_auroc)

            if not np.isfinite(att_auroc):
                logger.warning(
                    "Baseline sweep step=%d method='%s' returned non-finite ATT AUROC (row_type=%s).",
                    step_idx,
                    method_name,
                    type(row).__name__,
                )

    logger.info(
        "Baseline faithfulness sweep completed (vectors=%s).",
        {k: len(v) for k, v in vectors.items()},
    )

    return {
        col: np.asarray(vals, dtype=np.float64)
        for col, vals in vectors.items()
        if len(vals) == len(schedule) and np.any(np.isfinite(vals))
    }


def evaluate_model(
    config: Any,
    model: Any,
    exp: Any,
    task: Any,
    methods: Dict[str, Any],
    run_dir: Path,
    seed: int | None = None,
) -> None:
    """Evaluates model performance and generates baseline model attributions.

    Args:
        config: Runtime configuration namespace containing dataset and model details.
        model: The trained GNN model instance evaluated.
        exp: Experiment container containing target ground truth datasets.
        task: Diagnostic metadata profile tracking loss and output dimensions.
        methods: Collection of baseline attribution approaches to benchmark.
        run_dir: Path tracking the operational workspace folder for this execution.
        seed: Optional random seed; falls back to ``config.random_seed`` if omitted.
    """
    runtime = load_graph_attribution_runtime()
    ga_experiments_mod = runtime["ga_experiments"]

    file_prefix = f"{config.dataset_name}_{config.graph_model_type}"

    # ============================================================================
    # 4. Test & Evaluation
    # ============================================================================
    logger.info("Step 4: Evaluating predictions and baseline attributions...")
    start_time = time.time()
    effective_seed = seed if seed is not None else getattr(config, "random_seed", None)
    if effective_seed is not None:
        set_random_seed(effective_seed)

    raw_out = model(exp.x_test)
    y_pred_raw = (
        raw_out.globals.numpy() if hasattr(raw_out, "globals") else raw_out.numpy()
    )
    y_true = np.asarray(exp.y_test)

    # 1. Dynamically handle Continuous Regression vs. Classification
    if is_regression_task(y_true):
        y_true_reg = y_true.ravel()
        y_pred = y_pred_raw.ravel()
        logger.info("Task Type: Continuous Regression")
        logger.info(f"MSE: {mean_squared_error(y_true_reg, y_pred):.4f}")
        logger.info(f"MAE: {mean_absolute_error(y_true_reg, y_pred):.4f}")
        logger.info(f"R2 Score: {r2_score(y_true_reg, y_pred):.4f}")
    else:
        y_true_cls, y_pred_cls, task_desc = _extract_class_targets_and_preds(
            y_true, y_pred_raw
        )
        logger.info(f"Task Type: {task_desc}")
        logger.info(f"Accuracy score: {accuracy_score(y_true_cls, y_pred_cls):.4f}")
        if y_true_cls.ndim == 1:
            logger.info(
                f"Confusion matrix: \n{confusion_matrix(y_true_cls, y_pred_cls)}"
            )
        logger.info(
            f"Classification report: \n"
            f"{classification_report(y_true_cls, y_pred_cls, zero_division=0)}"
        )

    # 2. Evaluate Google Baseline Attributions
    results = []
    if effective_seed is not None:
        set_active_benchmark_seed(effective_seed)
        set_random_seed(derive_deterministic_seed(effective_seed, "evaluate_model"))

    for method_idx, method in tqdm(
        enumerate(methods.values()),
        total=len(methods),
        desc="Evaluate Google Baseline Attributions",
    ):
        if effective_seed is not None:
            method_key = getattr(method, "name", None) or str(method_idx)
            set_random_seed(
                derive_deterministic_seed(
                    effective_seed, f"baseline_{method_idx}_{method_key}"
                )
            )
        results.append(
            ga_experiments_mod.generate_result(
                model, method, task, exp.x_test, exp.y_test, exp.att_test
            )
        )

    elapsed = time.time() - start_time
    logger.info(f"Evaluation completed in {elapsed:.2f} seconds.")

    results_df = pd.DataFrame(results)
    print(results_df)
    results_df.to_csv(run_dir / f"{file_prefix}_prediction_results.csv", index=False)


def prepare_benchmark_runtime(
    config: Any,
    run_dir: Path,
    seed: int | None = None,
    *,
    faithfulness_num_steps: int = 15,
    faithfulness_noise_max: float = 0.80,
) -> Tuple[Any, Any, Dict[str, Any], Any, Dict[str, np.ndarray]]:
    """Prepares legacy ``graph-attribution`` data, model, and baseline vectors.

    Args:
        config: Runtime configuration namespace.
        run_dir: Run output directory for checkpoints, logs, and reports.
        seed: Optional random seed; falls back to ``config.random_seed``.
        faithfulness_num_steps: Number of sweep steps for baseline faithfulness.
        faithfulness_noise_max: Maximum noise scale for baseline sweep.

    Returns:
        Tuple[Any, Any, Dict[str, Any], Any, Dict[str, np.ndarray]]:
        ``(model, exp_instance, task, methods, baseline_faithfulness_vectors)``.

    Raises:
        FileNotFoundError: If ``load_model_path`` or ``load_evaluation_path``
            does not exist.
        AttributeError: If required attributes are missing from ``config`` or
            ``task``.
    """
    from ga_legacy_compat import _DEFAULT_ATTR_PATH, load_graph_attribution_runtime

    effective_seed = seed if seed is not None else getattr(config, "random_seed", None)
    if effective_seed is not None:
        set_random_seed(effective_seed)

    runtime = load_graph_attribution_runtime()
    apply_graph_attribution_determinism_patches(runtime, base_seed=effective_seed)
    graph_attribution_mod = runtime["graph_attribution"]
    ga_datasets_mod = runtime["ga_datasets"]
    ga_experiments_mod = runtime["ga_experiments"]
    ga_models_mod = runtime["ga_models"]

    ga_datasets_mod.DATA_DIR = str(_DEFAULT_ATTR_PATH / "data")
    logger.info(f"Datasets directory set to: {ga_datasets_mod.DATA_DIR}")

    exp, task, methods = ga_experiments_mod.get_experiment_setup(
        config.dataset_name, config.graph_model_type
    )
    task_act, task_loss = task.get_nn_activation_fn(), task.get_nn_loss_fn()
    logger.info("Step 1 passed: Dataset loaded successfully.")

    hyper_parameters = graph_attribution_mod.hparams.get_hparams({
        "task_type": config.dataset_name,
        "block_type": config.graph_model_type,
        "random_seed": effective_seed,
    })
    logger.info(f"Step 2 passed: Hyper parameters initialized:\n{hyper_parameters}")

    if getattr(config, "model", None) is not None:
        model = config.model
        logger.info("Using pre-supplied model from config.model.")
    else:
        model = ga_experiments_mod.GNN(
            node_size=hyper_parameters.node_size,
            edge_size=hyper_parameters.edge_size,
            global_size=hyper_parameters.global_size,
            y_output_size=task.n_outputs,
            block_type=ga_models_mod.BlockType(hyper_parameters.block_type),
            activation=task_act,
            target_type=task.target_type,
            n_layers=hyper_parameters.n_layers,
        )
        model(exp.x_train)  # Build computational graph shell

    if config.load_model_path:
        logger.info(
            f"Skipping training. Loading model weights from explicit path: "
            f"{config.load_model_path}"
        )
        model = load_gnn_model(model, Path(config.load_model_path), seed=effective_seed)
    elif getattr(config, "model", None) is None:
        logger.info("No checkpoint path provided. Running model training loop sequence.")
        train_model(
            config,
            model,
            exp,
            task_loss,
            hyper_parameters,
            run_dir,
            seed=effective_seed,
        )
    else:
        logger.info("Skipping benchmark train_model because config.model was provided.")

    compare_baselines_flag = bool(getattr(config, "compare_baselines", False))
    enable_faithfulness_flag = bool(getattr(config, "enable_faithfulness", True))
    baseline_faithfulness_vectors: Dict[str, np.ndarray] = {}

    if config.load_evaluation_path:
        logger.info(
            f"Skipping baseline evaluation. Loading target summary datasets from: "
            f"{config.load_evaluation_path}"
        )
        loaded_eval = load_from_pickle(Path(config.load_evaluation_path))
        if isinstance(loaded_eval, dict):
            baseline_faithfulness_vectors = {
                _normalize_baseline_column_name(k): np.asarray(v, dtype=np.float64).ravel()
                for k, v in loaded_eval.items()
            }
    elif compare_baselines_flag:
        logger.info(
            "Running evaluation analysis suite against target test graph variations."
        )
        evaluate_model(
            config,
            model,
            exp,
            task,
            methods,
            run_dir,
            seed=effective_seed,
        )
        if enable_faithfulness_flag:
            baseline_faithfulness_vectors = evaluate_baseline_faithfulness_sweep(
                config=config,
                model=model,
                exp=exp,
                task=task,
                methods=methods,
                num_steps=faithfulness_num_steps,
                noise_max=faithfulness_noise_max,
                seed=effective_seed,
            )
        else:
            logger.info(
                "Skipping baseline faithfulness sweep (enable_faithfulness=False)."
            )
    else:
        logger.info(
            "Skipping baseline evaluation suite (compare_baselines=False) "
            "for faster SMILE execution."
        )

    return model, exp, task, methods, baseline_faithfulness_vectors
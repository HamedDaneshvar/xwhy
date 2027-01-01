"""Legacy compatibility patches and optional bootstrapping for ``graph-attribution``."""

from __future__ import annotations

import importlib
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Dict, Tuple
import warnings

import networkx as nx
import numpy as np

_COMPAT_APPLIED = False
_GA_BOOTSTRAPPED = False
_GA_PATCHED = False
_ACTIVE_BASE_SEED: int | None = None

_DEFAULT_ROOT = Path(__file__).resolve().parent
_DEFAULT_ATTR_PATH = _DEFAULT_ROOT / "graph-attribution"
_DEFAULT_REPO_URL = "https://github.com/google-research/graph-attribution.git"


def configure_legacy_warnings() -> None:
    """Silences noisy warnings and sets deterministic runtime env defaults."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    os.environ.setdefault("TF_CUDNN_DETERMINISTIC", "1")

    warnings.filterwarnings("ignore", category=UserWarning, module="tensorflow")
    warnings.filterwarnings("ignore", category=DeprecationWarning, module="tensorflow")
    logging.getLogger("tensorflow").setLevel(logging.ERROR)

    if hasattr(np, "exceptions") and hasattr(np.exceptions, "VisibleDeprecationWarning"):
        warnings.filterwarnings(
            "ignore",
            category=np.exceptions.VisibleDeprecationWarning,
        )


def set_active_benchmark_seed(seed: int | None) -> None:
    """Store the active benchmark seed used by monkey-patched GA hooks."""
    global _ACTIVE_BASE_SEED
    _ACTIVE_BASE_SEED = int(seed) if seed is not None else None


def ensure_numpy_compatibility() -> None:
    """Restores legacy NumPy aliases expected by older ``graph-attribution`` code."""
    if not hasattr(np, "float"):
        setattr(np, "float", float)


def ensure_networkx_compatibility() -> None:
    """Restores legacy NetworkX aliases expected by ``graph_nets`` utilities."""
    if not hasattr(nx, "OrderedMultiDiGraph"):
        setattr(nx, "OrderedMultiDiGraph", nx.MultiDiGraph)
    if not hasattr(nx, "to_scipy_sparse_matrix") and hasattr(
        nx, "to_scipy_sparse_array"
    ):
        setattr(nx, "to_scipy_sparse_matrix", nx.to_scipy_sparse_array)


def apply_graph_attribution_compat() -> None:
    """Applies legacy warnings and NumPy/NetworkX shims idempotently when needed."""
    global _COMPAT_APPLIED
    if _COMPAT_APPLIED:
        return
    configure_legacy_warnings()
    ensure_numpy_compatibility()
    ensure_networkx_compatibility()
    _COMPAT_APPLIED = True


def ensure_graph_attribution_repo(
    attr_path: Path = _DEFAULT_ATTR_PATH,
    repo_url: str = _DEFAULT_REPO_URL,
) -> Path:
    """Ensures ``graph-attribution`` is cloned locally and added to ``sys.path``.

    Args:
        attr_path: Target directory for the ``graph-attribution`` repository.
        repo_url: Git clone URL for ``graph-attribution``.

    Returns:
        Resolved ``Path`` to the local ``graph-attribution`` directory.
    """
    global _GA_BOOTSTRAPPED
    apply_graph_attribution_compat()

    target_dir = Path(attr_path)
    if not target_dir.exists():
        print(f"Bootstrapping: Cloning {target_dir.name}...")
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(
                ["git", "clone", "--depth=1", repo_url, str(target_dir)],
                check=True,
            )
            shutil.rmtree(target_dir / ".git", ignore_errors=True)
        except Exception as exc:
            warnings.warn(f"Failed to clone {target_dir.name}: {exc}")

    target_str = str(target_dir)
    if target_dir.exists() and target_str not in sys.path:
        sys.path.insert(0, target_str)

    _GA_BOOTSTRAPPED = True
    return target_dir


def apply_graph_attribution_determinism_patches(
    runtime: Dict[str, Any],
    base_seed: int | None = None,
) -> None:
    """Monkey-patch ``graph-attribution`` hooks for reproducible baseline runs.

    Args:
        runtime: Runtime dictionary returned by ``load_graph_attribution_runtime``.
        base_seed: Optional base seed to bind immediately.

    """
    global _GA_PATCHED
    if base_seed is not None:
        set_active_benchmark_seed(base_seed)

    if _GA_PATCHED:
        return

    ga_experiments = runtime.get("ga_experiments")
    if ga_experiments is None or not hasattr(ga_experiments, "generate_result"):
        return

    from xwhy.utils.graph import derive_deterministic_seed, set_random_seed

    original_generate_result = ga_experiments.generate_result
    call_counter = {"count": 0}

    def _deterministic_generate_result(
        model: Any,  # noqa: ANN401
        method: Any,  # noqa: ANN401
        task: Any,  # noqa: ANN401
        x_test: Any,  # noqa: ANN401
        y_test: Any,  # noqa: ANN401
        att_test: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        method_name = getattr(method, "name", None) or str(method)
        idx = call_counter["count"]
        call_counter["count"] += 1

        if _ACTIVE_BASE_SEED is not None:
            derived_seed = derive_deterministic_seed(
                _ACTIVE_BASE_SEED,
                f"ga_baseline:{method_name}:{idx}",
            )
            set_random_seed(derived_seed)

        try:
            return original_generate_result(
                model, method, task, x_test, y_test, att_test
            )
        except TypeError:
            # Some legacy TF operators are incompatible with determinism;
            # safely reverting to normal mode
            os.environ["TF_DETERMINISTIC_OPS"] = "0"
            return original_generate_result(
                model, method, task, x_test, y_test, att_test
            )

    ga_experiments.generate_result = _deterministic_generate_result
    _GA_PATCHED = True


def load_graph_attribution_runtime(
    attr_path: Path = _DEFAULT_ATTR_PATH,
) -> Dict[str, Any]:
    """Applies legacy shims and imports ``graph_nets``, ``sonnet``, ``tf``, and ``ga``.

    Args:
        attr_path: Local directory containing ``graph-attribution``.

    Returns:
        Dictionary of loaded runtime modules for baseline comparison experiments.
    """
    resolved_path = ensure_graph_attribution_repo(attr_path=attr_path)

    graph_nets_mod = importlib.import_module("graph_nets")
    sonnet_mod = importlib.import_module("sonnet")
    tf_mod = importlib.import_module("tensorflow")
    ga_mod = importlib.import_module("graph_attribution")

    return {
        "attr_path": resolved_path,
        "graph_nets": graph_nets_mod,
        "sonnet": sonnet_mod,
        "tf": tf_mod,
        "graph_attribution": ga_mod,
        "ga_datasets": importlib.import_module("graph_attribution.datasets"),
        "ga_experiments": importlib.import_module("graph_attribution.experiments"),
        "ga_models": importlib.import_module("graph_attribution.graphnet_models"),
        "ga_techniques": importlib.import_module("graph_attribution.graphnet_techniques"),
        "ga_graphs": importlib.import_module("graph_attribution.graphs"),
        "ga_tasks": importlib.import_module("graph_attribution.tasks"),
    }


def get_graph_attribution_symbols() -> Tuple[Any, Any, Any, Any, Any, Any, Any]:
    """Convenience helper returning core ``graph-attribution`` submodules."""
    runtime = load_graph_attribution_runtime()
    return (
        runtime["graph_attribution"],
        runtime["ga_datasets"],
        runtime["ga_experiments"],
        runtime["ga_models"],
        runtime["ga_techniques"],
        runtime["ga_graphs"],
        runtime["ga_tasks"],
    )
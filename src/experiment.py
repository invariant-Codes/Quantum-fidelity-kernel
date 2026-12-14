"""Reproducible experiments for a quantum fidelity-kernel classification study."""

from __future__ import annotations

import json
import os
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import zz_feature_map
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


SEED = 2026
SAMPLES_PER_CLASS = 100
TEST_SIZE = 0.25
DATASET_NAME = "Wisconsin Diagnostic Breast Cancer (scikit-learn load_breast_cancer)"
FEATURE_NAMES = ("mean radius", "mean texture")
CV_FOLDS = 5
C_GRID = [0.1, 1.0, 10.0, 100.0]
RBF_GAMMA_GRID = [0.01, 0.1, 1.0, 10.0]
REPETITIONS_GRID = [1, 2, 3, 4]
BANDWIDTH_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]
SHOT_BUDGETS = [128, 512, 2048]
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


@dataclass
class ExperimentData:
    X_train_raw: np.ndarray
    X_test_raw: np.ndarray
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    scaler: StandardScaler


def make_data(seed: int = SEED) -> ExperimentData:
    """Load a real binary diagnostic dataset and select two documented features."""
    dataset = load_breast_cancer()
    feature_indices = [int(np.flatnonzero(dataset.feature_names == name)[0]) for name in FEATURE_NAMES]
    rng = np.random.default_rng(seed)
    selected = np.concatenate([
        rng.choice(np.flatnonzero(dataset.target == label), size=SAMPLES_PER_CLASS, replace=False)
        for label in (0, 1)
    ])
    rng.shuffle(selected)
    X = dataset.data[selected][:, feature_indices]
    y = dataset.target[selected]
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=seed, stratify=y
    )
    scaler = StandardScaler().fit(X_train_raw)
    return ExperimentData(
        X_train_raw=np.asarray(X_train_raw),
        X_test_raw=np.asarray(X_test_raw),
        X_train=scaler.transform(X_train_raw),
        X_test=scaler.transform(X_test_raw),
        y_train=np.asarray(y_train),
        y_test=np.asarray(y_test),
        scaler=scaler,
    )


@lru_cache(maxsize=100_000)
def _cached_state(values: tuple[float, float], reps: int) -> np.ndarray:
    feature_map = zz_feature_map(feature_dimension=2, reps=reps, entanglement="linear")
    bound = feature_map.assign_parameters(dict(zip(feature_map.parameters, values)))
    return Statevector.from_instruction(bound).data.copy()


def clear_state_cache() -> None:
    _cached_state.cache_clear()


def build_feature_map(reps: int = 2) -> QuantumCircuit:
    """Construct the prescribed two-qubit ZZ feature map."""
    if reps < 1:
        raise ValueError("reps must be a positive integer")
    return zz_feature_map(feature_dimension=2, reps=reps, entanglement="linear")


def encode_point(x: Iterable[float], reps: int = 2) -> np.ndarray:
    """Return |phi(x)> = U(x)|00> as an exact statevector."""
    values = tuple(float(v) for v in x)
    if len(values) != 2:
        raise ValueError("This benchmark uses exactly two input features.")
    return _cached_state(values, reps)


def exact_kernel_value(x: Iterable[float], xp: Iterable[float], reps: int = 2) -> float:
    """Return |<phi(xp)|phi(x)>|^2 using Qiskit's Statevector."""
    overlap = np.vdot(encode_point(xp, reps), encode_point(x, reps))
    return float(np.abs(overlap) ** 2)


def exact_kernel_matrix(X: np.ndarray, Y: np.ndarray | None = None, reps: int = 2, bandwidth: float = 1.0) -> np.ndarray:
    """Build K(X,Y); if Y is omitted, exploit symmetry and set the exact diagonal."""
    X = np.asarray(X, dtype=float) * bandwidth
    if Y is None:
        states = [encode_point(row, reps) for row in X]
        K = np.empty((len(X), len(X)), dtype=float)
        for i in range(len(X)):
            K[i, i] = 1.0
            for j in range(i):
                value = float(np.abs(np.vdot(states[j], states[i])) ** 2)
                K[i, j] = K[j, i] = value
        return K
    Y = np.asarray(Y, dtype=float) * bandwidth
    sx = [encode_point(row, reps) for row in X]
    sy = [encode_point(row, reps) for row in Y]
    return np.asarray([[np.abs(np.vdot(y, x)) ** 2 for y in sy] for x in sx], dtype=float)


def validate_kernel(K: np.ndarray, *, symmetric: bool = True) -> dict[str, float | bool]:
    """Check range, symmetry, unit diagonal, and positive semidefiniteness."""
    K = np.asarray(K, dtype=float)
    eig_min = float(np.linalg.eigvalsh((K + K.T) / 2).min()) if K.shape[0] == K.shape[1] else float("nan")
    checks = {
        "range_ok": bool(K.min() >= -1e-10 and K.max() <= 1 + 1e-10),
        "symmetric_ok": bool(not symmetric or np.allclose(K, K.T, atol=1e-10)),
        "diagonal_ok": bool(not symmetric or np.allclose(np.diag(K), 1.0, atol=1e-10)),
        "min_eigenvalue": eig_min,
        "psd_ok": bool(np.isnan(eig_min) or eig_min >= -1e-8),
    }
    if not all(v for k, v in checks.items() if k.endswith("_ok")):
        raise AssertionError(f"Kernel validation failed: {checks}")
    return checks


def make_cv_splits(y: np.ndarray, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y))


def tune_quantum_svm(X_train_raw: np.ndarray, y_train: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]] | None = None, *, reps: int = 2, bandwidth: float = 1.0) -> tuple[SVC, dict, list[float]]:
    """Tune C with fold-local scaling and correctly sliced precomputed kernels.

    Each fold's scaler is fitted only on that fold's training observations.
    The returned estimator is refitted on the full outer-training partition,
    using its corresponding training-only scaler and exact kernel.
    """
    splits = splits or make_cv_splits(y_train)
    X_train_raw = np.asarray(X_train_raw, dtype=float)
    fold_kernels = []
    for train_idx, valid_idx in splits:
        fold_scaler = StandardScaler().fit(X_train_raw[train_idx])
        X_fold_train = fold_scaler.transform(X_train_raw[train_idx])
        X_fold_valid = fold_scaler.transform(X_train_raw[valid_idx])
        K_fold_train = exact_kernel_matrix(X_fold_train, reps=reps, bandwidth=bandwidth)
        K_fold_valid_train = exact_kernel_matrix(X_fold_valid, X_fold_train, reps=reps, bandwidth=bandwidth)
        fold_kernels.append((train_idx, valid_idx, K_fold_train, K_fold_valid_train))
    scores = []
    for C in C_GRID:
        fold_scores = []
        for train_idx, valid_idx, K_fold_train, K_fold_valid_train in fold_kernels:
            model = SVC(kernel="precomputed", C=C)
            model.fit(K_fold_train, y_train[train_idx])
            prediction = model.predict(K_fold_valid_train)
            fold_scores.append(accuracy_score(y_train[valid_idx], prediction))
        scores.append(float(np.mean(fold_scores)))
    best_idx = int(np.argmax(scores))
    outer_scaler = StandardScaler().fit(X_train_raw)
    X_outer_train = outer_scaler.transform(X_train_raw)
    K_outer_train = exact_kernel_matrix(X_outer_train, reps=reps, bandwidth=bandwidth)
    best = SVC(kernel="precomputed", C=C_GRID[best_idx]).fit(K_outer_train, y_train)
    return best, {"C": C_GRID[best_idx]}, scores


def tune_rbf_svm(X_train: np.ndarray, y_train: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]] | None = None) -> tuple[GridSearchCV, dict, list[float]]:
    splits = splits or make_cv_splits(y_train)
    from sklearn.pipeline import Pipeline

    pipeline = Pipeline([("scaler", StandardScaler()), ("svc", SVC(kernel="rbf"))])
    search = GridSearchCV(
        pipeline,
        {"svc__C": C_GRID, "svc__gamma": RBF_GAMMA_GRID},
        cv=splits,
        scoring="accuracy",
        refit=True,
        n_jobs=1,
        return_train_score=False,
    ).fit(X_train, y_train)
    best_params = {"C": search.best_params_["svc__C"], "gamma": search.best_params_["svc__gamma"]}
    return search, best_params, [float(v) for v in search.cv_results_["mean_test_score"]]


def comparison_metrics(
    data: ExperimentData,
    K_train: np.ndarray,
    K_test_train: np.ndarray,
    q_model: SVC,
    rbf_model: GridSearchCV | None,
) -> dict:
    q_pred = q_model.predict(K_test_train)
    metrics = {
        "quantum_accuracy": float(accuracy_score(data.y_test, q_pred)),
        "quantum_confusion_matrix": confusion_matrix(data.y_test, q_pred).tolist(),
        "n_train": int(len(data.y_train)),
        "n_test": int(len(data.y_test)),
        "K_train_shape": list(K_train.shape),
        "K_test_train_shape": list(K_test_train.shape),
    }
    if rbf_model is not None:
        r_pred = rbf_model.predict(data.X_test_raw)
        metrics.update({
            "rbf_accuracy": float(accuracy_score(data.y_test, r_pred)),
            "rbf_confusion_matrix": confusion_matrix(data.y_test, r_pred).tolist(),
        })
    return metrics


def plot_kernel_matrices(K_quantum: np.ndarray, K_rbf: np.ndarray, y_train: np.ndarray, output: Path = RESULTS_DIR / "kernel_matrices.png") -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, matrix, title in zip(axes, (K_quantum, K_rbf), ("Exact quantum fidelity kernel", "Classical RBF kernel")):
        image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1, interpolation="nearest", aspect="auto")
        ax.set(title=title, xlabel="Training observation index", ylabel="Training observation index")
        fig.colorbar(image, ax=ax, label="Kernel value")
    fig.suptitle("Training kernel matrices (same observation order)")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_decision_boundaries(data: ExperimentData, q_model: SVC, rbf_model: GridSearchCV, reps: int = 2, bandwidth: float = 1.0, output: Path = RESULTS_DIR / "decision_boundaries.png", grid_size: int = 100) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    joined = np.vstack([data.X_train, data.X_test])
    margin = 0.5
    x0 = np.linspace(joined[:, 0].min() - margin, joined[:, 0].max() + margin, grid_size)
    x1 = np.linspace(joined[:, 1].min() - margin, joined[:, 1].max() + margin, grid_size)
    xx, yy = np.meshgrid(x0, x1)
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    q_grid = q_model.predict(exact_kernel_matrix(grid, data.X_train, reps=reps, bandwidth=bandwidth)).reshape(xx.shape)
    r_grid = rbf_model.predict(data.scaler.inverse_transform(grid)).reshape(xx.shape)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for ax, labels, title in zip(axes, (q_grid, r_grid), ("Quantum-kernel SVM", "Classical RBF SVM")):
        ax.contourf(xx, yy, labels, levels=[-0.5, 0.5, 1.5], alpha=0.22, cmap="coolwarm")
        for yval, marker, color, label in ((0, "o", "#2878b5", "class 0"), (1, "^", "#d94841", "class 1")):
            ax.scatter(data.X_train[data.y_train == yval, 0], data.X_train[data.y_train == yval, 1], marker=marker, c=color, edgecolors="white", linewidths=0.4, label=f"train {label}")
            ax.scatter(data.X_test[data.y_test == yval, 0], data.X_test[data.y_test == yval, 1], marker=marker, edgecolors=color, linewidths=0.9, facecolors="none", label=f"test {label}")
        ax.set(title=title, xlabel=f"Standardized {FEATURE_NAMES[0]}", ylabel=f"Standardized {FEATURE_NAMES[1]}")
        ax.legend(fontsize=8, loc="best")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def parameter_study(data: ExperimentData, splits: list[tuple[np.ndarray, np.ndarray]]) -> list[dict]:
    rows = []
    for reps in REPETITIONS_GRID:
        for bandwidth in BANDWIDTH_GRID:
            K = exact_kernel_matrix(data.X_train, reps=reps, bandwidth=bandwidth)
            K_test = exact_kernel_matrix(data.X_test, data.X_train, reps=reps, bandwidth=bandwidth)
            model, params, cv_scores = tune_quantum_svm(data.X_train_raw, data.y_train, splits, reps=reps, bandwidth=bandwidth)
            accuracy = accuracy_score(data.y_test, model.predict(K_test))
            offdiag = K[~np.eye(len(K), dtype=bool)]
            rows.append({"reps": reps, "bandwidth": bandwidth, "best_C": params["C"], "cv_accuracy": max(cv_scores), "test_accuracy": float(accuracy), "offdiag_variance": float(np.var(offdiag))})
    return rows


def plot_parameter_study(rows: list[dict], output: Path = RESULTS_DIR / "parameter_study.png") -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    reps = REPETITIONS_GRID
    bandwidths = BANDWIDTH_GRID
    acc = np.array([[next(r["test_accuracy"] for r in rows if r["reps"] == n and r["bandwidth"] == c) for c in bandwidths] for n in reps])
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    im = ax.imshow(acc, cmap="magma", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(bandwidths)), labels=bandwidths)
    ax.set_yticks(range(len(reps)), labels=reps)
    ax.set(xlabel="Bandwidth factor c", ylabel="ZZ feature-map repetitions", title="Quantum SVM test accuracy by feature-map configuration")
    for i in range(len(reps)):
        for j in range(len(bandwidths)):
            ax.text(j, i, f"{acc[i, j]:.2f}", ha="center", va="center", color="white")
    fig.colorbar(im, ax=ax, label="Held-out test accuracy")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def overlap_circuit(x: Iterable[float], xp: Iterable[float], reps: int = 2) -> QuantumCircuit:
    """Measure U†(xp)U(x)|00>; applying U(x) first is essential."""
    fmap = build_feature_map(reps)
    params = list(fmap.parameters)
    circuit = QuantumCircuit(2, 2)
    circuit.compose(fmap.assign_parameters(dict(zip(params, [float(v) for v in x]))), inplace=True)
    circuit.compose(fmap.assign_parameters(dict(zip(params, [float(v) for v in xp]))).inverse(), inplace=True)
    circuit.measure([0, 1], [0, 1])
    return circuit


def shot_kernel_matrix(X: np.ndarray, Y: np.ndarray | None = None, reps: int = 2, shots: int = 512, seed: int = SEED, backend=None) -> tuple[np.ndarray, int]:
    """Estimate overlap probabilities from measured all-zero counts."""
    backend = backend or AerSimulator()
    symmetric = Y is None
    Y_arr = np.asarray(X if symmetric else Y, dtype=float)
    X_arr = np.asarray(X, dtype=float)
    pairs = [(i, j) for i in range(len(X_arr)) for j in (range(i) if symmetric else range(len(Y_arr)))]
    circuits = [overlap_circuit(X_arr[i], Y_arr[j], reps=reps) for i, j in pairs]
    if not circuits:
        return np.eye(len(X_arr)) if symmetric else np.empty((len(X_arr), len(Y_arr))), 0
    compiled = transpile(circuits, backend, seed_transpiler=seed, optimization_level=1)
    job = backend.run(compiled, shots=shots, seed_simulator=seed)
    counts = job.result().get_counts()
    if isinstance(counts, dict):
        counts = [counts]
    K = np.eye(len(X_arr), dtype=float) if symmetric else np.empty((len(X_arr), len(Y_arr)), dtype=float)
    for (i, j), result in zip(pairs, counts):
        zero_count = int(result.get("00", 0))
        estimate = zero_count / shots
        K[i, j] = estimate
        if symmetric:
            K[j, i] = estimate
    return K, len(circuits)


def select_balanced_indices(y: np.ndarray, n: int, seed: int = SEED) -> np.ndarray:
    """Choose a deterministic, approximately class-balanced subset."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    picks = []
    per_class = n // len(classes)
    for cls in classes:
        candidates = np.flatnonzero(y == cls)
        picks.extend(rng.choice(candidates, size=min(per_class, len(candidates)), replace=False).tolist())
    return np.asarray(sorted(picks), dtype=int)


def run_shot_study(data: ExperimentData, shots_grid: list[int] = SHOT_BUDGETS, n_train: int = 40, n_test: int = 16, seeds: list[int] | None = None) -> list[dict]:
    """Repeat finite-shot estimates and report mean/spread against exact results.

    Accuracy matches the exact baseline when it is within one test example
    (1 / n_test) of the exact accuracy. This avoids treating a single
    coincidentally equal score as sufficient evidence.
    """
    seeds = seeds or [SEED, SEED + 1, SEED + 2, SEED + 3, SEED + 4]
    ti = select_balanced_indices(data.y_train, n_train, SEED)
    vi = select_balanced_indices(data.y_test, n_test, SEED + 1)
    Xtr_raw, ytr = data.X_train_raw[ti], data.y_train[ti]
    Xte_raw, yte = data.X_test_raw[vi], data.y_test[vi]
    subset_scaler = StandardScaler().fit(Xtr_raw)
    Xtr = subset_scaler.transform(Xtr_raw)
    Xte = subset_scaler.transform(Xte_raw)
    exact_train = exact_kernel_matrix(Xtr)
    exact_test = exact_kernel_matrix(Xte, Xtr)
    splits = make_cv_splits(ytr)
    exact_model, exact_params, _ = tune_quantum_svm(Xtr_raw, ytr, splits)
    exact_accuracy = accuracy_score(yte, exact_model.predict(exact_test))
    rows = []
    for shot_budget in shots_grid:
        runs = []
        train_circuits = test_circuits = 0
        for run_seed in seeds:
            Ktr, train_circuits = shot_kernel_matrix(Xtr, reps=2, shots=shot_budget, seed=run_seed)
            Kte, test_circuits = shot_kernel_matrix(Xte, Xtr, reps=2, shots=shot_budget, seed=run_seed + 10_000)
            model = SVC(kernel="precomputed", C=exact_params["C"]).fit(Ktr, ytr)
            accuracy = float(accuracy_score(yte, model.predict(Kte)))
            rmse = float(np.sqrt(np.mean((Ktr - exact_train) ** 2)))
            runs.append({"seed": run_seed, "test_accuracy": accuracy, "kernel_rmse": rmse, "matches_within_one_test_example": bool(abs(accuracy - exact_accuracy) <= 1 / len(yte))})
        accs = np.asarray([run["test_accuracy"] for run in runs])
        rmses = np.asarray([run["kernel_rmse"] for run in runs])
        rows.append({
            "shots": shot_budget,
            "repeats": len(runs),
            "train_circuits_per_repeat": train_circuits,
            "test_train_circuits_per_repeat": test_circuits,
            "total_circuits_per_repeat": train_circuits + test_circuits,
            "selected_C_from_exact_training_CV": exact_params["C"],
            "exact_subset_test_accuracy": float(exact_accuracy),
            "accuracy_tolerance": float(1 / len(yte)),
            "accuracy_mean": float(accs.mean()),
            "accuracy_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
            "accuracy_min": float(accs.min()),
            "accuracy_max": float(accs.max()),
            "kernel_rmse_mean": float(rmses.mean()),
            "kernel_rmse_std": float(rmses.std(ddof=1)) if len(rmses) > 1 else 0.0,
            "match_rate_within_tolerance": float(np.mean([r["matches_within_one_test_example"] for r in runs])),
            "runs": runs,
        })
    return rows


def save_json(name: str, value) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(value, indent=2, default=lambda obj: obj.tolist() if isinstance(obj, np.ndarray) else str(obj)), encoding="utf-8")
    return path


def save_csv(name: str, rows: list[dict]) -> Path:
    """Save a non-empty list of similarly shaped dictionaries as a CSV file."""
    if not rows:
        raise ValueError("Cannot save an empty CSV table.")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def select_cv_quantum_configuration(study_rows: list[dict]) -> dict:
    """Select a feature-map setting using training-only CV accuracy.

    ``parameter_study`` records a validation score for every configuration.
    The stable ordering of the study gives a deterministic tie break, so the
    outer test labels never participate in choosing the quantum model.
    """
    if not study_rows:
        raise ValueError("No quantum configurations are available for selection.")
    return max(study_rows, key=lambda row: row["cv_accuracy"]).copy()


def sampler_counts(pub_result) -> dict[str, int]:
    """Return counts from a Runtime sampler result regardless of register name."""
    data = pub_result.data
    for register_name in ("meas", "c"):
        register = getattr(data, register_name, None)
        if register is not None and hasattr(register, "get_counts"):
            return {str(bitstring): int(count) for bitstring, count in register.get_counts().items()}
    raise AttributeError("Sampler result has no readable classical-register counts.")


def recover_hardware_evidence(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    *,
    job_id: str,
    shots: int = 1024,
    reps: int = 2,
    account_name: str | None = None,
    output: Path = RESULTS_DIR / "hardware_evidence.json",
) -> dict:
    """Fetch a completed existing QPU job and save its evidence without resubmitting."""
    from qiskit_ibm_runtime import QiskitRuntimeService

    service = QiskitRuntimeService(name=account_name) if account_name else QiskitRuntimeService()
    job = service.job(job_id)
    result = job.result()

    attempt_path = output.with_name("hardware_attempt.json")
    attempt = json.loads(attempt_path.read_text(encoding="utf-8")) if attempt_path.exists() else {}
    if attempt.get("dataset") not in (None, DATASET_NAME):
        raise ValueError(f"Job attempt dataset {attempt['dataset']!r} does not match current dataset {DATASET_NAME!r}.")
    train_idx = np.asarray(attempt.get("selected_train_indices", select_balanced_indices(y_train, min(10, len(X_train)))), dtype=int)
    test_idx = np.asarray(attempt.get("selected_test_indices", np.arange(min(3, len(X_test)))), dtype=int)
    Xtr = np.asarray(attempt.get("selected_train_points_standardized", X_train[train_idx]), dtype=float)
    Xte = np.asarray(attempt.get("selected_test_points_standardized", X_test[test_idx]), dtype=float)
    pairs = [(i, j) for i in range(len(Xtr)) for j in range(i)]
    pairs += [(len(Xtr) + i, j) for i in range(len(Xte)) for j in range(len(Xtr))]
    all_x = np.vstack([Xtr, Xte])
    rows = []
    for pair, pub_result in zip(pairs, result):
        counts = sampler_counts(pub_result)
        estimate = int(counts.get("00", 0)) / shots
        exact = exact_kernel_value(all_x[pair[0]], all_x[pair[1]], reps=reps)
        rows.append({"i": pair[0], "j": pair[1], "counts": counts, "kernel_estimate": estimate, "exact_reference": exact, "absolute_error": abs(estimate - exact)})

    errors = [row["absolute_error"] for row in rows]
    metadata = {
        "status": "recovered_completed_job",
        "dataset": attempt.get("dataset", DATASET_NAME),
        "features": attempt.get("features", list(FEATURE_NAMES)),
        "backend": attempt.get("backend", "unknown"),
        "execution_time_utc": datetime.now(timezone.utc).isoformat(),
        "job_id": job_id,
        "shots_per_circuit": shots,
        "circuit_count": len(pairs),
        "training_points": int(len(Xtr)),
        "test_points": int(len(Xte)),
        "repetitions": reps,
        "hardware_vs_exact_mae": float(np.mean(errors)),
        "hardware_vs_exact_rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "circuits": rows,
        "note": "Counts recovered from a completed physical QPU job; no new job was submitted.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def run_hardware_subset(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    *,
    shots: int = 1024,
    reps: int = 2,
    bandwidth: float = 1.0,
    output: Path = RESULTS_DIR / "hardware_evidence.json",
) -> dict:
    """Submit a small real-QPU overlap-circuit batch through Runtime Sampler V2.

    Authentication must already be configured with IBM's secure account setup.
    Set RUN_IBM_HARDWARE=1 to authorize submission. This sends 75 circuits
    for 10 train plus 3 test points and consumes QPU execution resources.
    """
    if os.environ.get("RUN_IBM_HARDWARE") != "1":
        raise RuntimeError("Hardware submission disabled. Read the cost/authorization note, then set RUN_IBM_HARDWARE=1 explicitly.")
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    output.parent.mkdir(parents=True, exist_ok=True)
    attempt_path = output.with_name("hardware_attempt.json")
    attempt = {"started_utc": datetime.now(timezone.utc).isoformat(), "dataset": DATASET_NAME, "features": list(FEATURE_NAMES), "shots_per_circuit": shots, "repetitions": reps, "input_bandwidth": bandwidth, "requested_train_points": min(10, len(X_train)), "requested_test_points": min(3, len(X_test)), "status": "attempt_started"}
    attempt_path.write_text(json.dumps(attempt, indent=2), encoding="utf-8")
    try:
        service = QiskitRuntimeService()
        backend = service.least_busy(operational=True, simulator=False, min_num_qubits=2)
        simulator_flag = getattr(backend, "simulator", None)
        if simulator_flag is None and hasattr(backend, "configuration"):
            simulator_flag = backend.configuration().simulator
        if simulator_flag is not False:
            raise RuntimeError(f"Cannot verify backend {backend.name} as a physical processor (simulator={simulator_flag!r}); refusing submission.")
        train_idx = select_balanced_indices(y_train, min(10, len(X_train)))
        test_idx = np.arange(min(3, len(X_test)))
        Xtr, Xte = X_train[train_idx] * bandwidth, X_test[test_idx] * bandwidth
        attempt.update({
            "selected_train_indices": train_idx.tolist(),
            "selected_test_indices": test_idx.tolist(),
            "selected_train_points_standardized": Xtr.tolist(),
            "selected_test_points_standardized": Xte.tolist(),
            "transpilation": {"optimization_level": 1, "seed_transpiler": SEED},
        })
        attempt_path.write_text(json.dumps(attempt, indent=2), encoding="utf-8")
        pairs = [(i, j) for i in range(len(Xtr)) for j in range(i)]
        pairs += [(len(Xtr) + i, j) for i in range(len(Xte)) for j in range(len(Xtr))]
        all_x = np.vstack([Xtr, Xte])
        circuits = [overlap_circuit(all_x[i], all_x[j], reps=reps) for i, j in pairs]
        pm = generate_preset_pass_manager(backend=backend, optimization_level=1, seed_transpiler=SEED)
        isa_circuits = pm.run(circuits)
        job = SamplerV2(mode=backend).run(isa_circuits, shots=shots)
        attempt.update({"status": "job_submitted", "backend": backend.name, "job_id": job.job_id(), "circuit_count": len(circuits)})
        attempt_path.write_text(json.dumps(attempt, indent=2), encoding="utf-8")
        result = job.result()
        rows = []
        for pair, pub_result in zip(pairs, result):
            counts = sampler_counts(pub_result)
            estimate = int(counts.get("00", 0)) / shots
            exact = exact_kernel_value(all_x[pair[0]], all_x[pair[1]], reps=reps)
            rows.append({"i": pair[0], "j": pair[1], "counts": counts, "kernel_estimate": estimate, "exact_reference": exact, "absolute_error": abs(estimate - exact)})
        errors = [row["absolute_error"] for row in rows]
        metadata = {
            "status": "submitted_and_completed",
            "dataset": DATASET_NAME,
            "features": list(FEATURE_NAMES),
            "backend": backend.name,
            "execution_time_utc": datetime.now(timezone.utc).isoformat(),
            "job_id": job.job_id(),
            "shots_per_circuit": shots,
            "circuit_count": len(circuits),
            "training_points": int(len(Xtr)),
            "test_points": int(len(Xte)),
            "repetitions": reps,
            "input_bandwidth": bandwidth,
            "optimization_level": 1,
            "seed_transpiler": SEED,
            "layout": str(getattr(isa_circuits[0], "layout", None)),
            "hardware_vs_exact_mae": float(np.mean(errors)) if errors else None,
            "hardware_vs_exact_rmse": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
            "circuits": rows,
            "note": "Physical status verified from backend.simulator=False before submission.",
        }
        output.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        attempt.update({"status": "completed", "finished_utc": datetime.now(timezone.utc).isoformat()})
        attempt_path.write_text(json.dumps(attempt, indent=2), encoding="utf-8")
        return metadata
    except Exception as exc:
        attempt.update({"status": "failed", "finished_utc": datetime.now(timezone.utc).isoformat(), "error_type": type(exc).__name__, "error": str(exc)})
        attempt_path.write_text(json.dumps(attempt, indent=2), encoding="utf-8")
        raise


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = make_data()
    splits = make_cv_splits(data.y_train)

    # Keep the prescribed two-repetition map as a transparent reference.
    reference_reps, reference_bandwidth = 2, 1.0
    K_reference_train = exact_kernel_matrix(data.X_train, reps=reference_reps, bandwidth=reference_bandwidth)
    K_reference_test = exact_kernel_matrix(data.X_test, data.X_train, reps=reference_reps, bandwidth=reference_bandwidth)
    reference_checks = validate_kernel(K_reference_train)
    reference_model, reference_params, reference_cv = tune_quantum_svm(
        data.X_train_raw, data.y_train, splits, reps=reference_reps, bandwidth=reference_bandwidth
    )
    reference_metrics = comparison_metrics(data, K_reference_train, K_reference_test, reference_model, None)

    # Choose the reported quantum model from validation data only.  The test
    # values in the study remain descriptive and are never used here.
    study = parameter_study(data, splits)
    selected = select_cv_quantum_configuration(study)
    selected_reps = int(selected["reps"])
    selected_bandwidth = float(selected["bandwidth"])
    K_train = exact_kernel_matrix(data.X_train, reps=selected_reps, bandwidth=selected_bandwidth)
    K_test = exact_kernel_matrix(data.X_test, data.X_train, reps=selected_reps, bandwidth=selected_bandwidth)
    selected_checks = validate_kernel(K_train)
    q_model, q_params, q_cv = tune_quantum_svm(
        data.X_train_raw, data.y_train, splits, reps=selected_reps, bandwidth=selected_bandwidth
    )
    q_params.update({"reps": selected_reps, "bandwidth": selected_bandwidth})
    rbf_model, rbf_params, rbf_cv = tune_rbf_svm(data.X_train_raw, data.y_train, splits)
    metrics = comparison_metrics(data, K_train, K_test, q_model, rbf_model)
    # The fixed reps=2, c=1 configuration is the reference comparison. Keep these
    # canonical plot names aligned with the notebook's reference-experiment section.
    K_rbf = np.exp(-rbf_params["gamma"] * ((data.X_train[:, None, :] - data.X_train[None, :, :]) ** 2).sum(axis=2))
    plot_kernel_matrices(K_reference_train, K_rbf, data.y_train)
    plot_decision_boundaries(
        data, reference_model, rbf_model,
        reps=reference_reps, bandwidth=reference_bandwidth,
    )
    # Preserve a separate view of the cross-validation-selected configuration.
    plot_kernel_matrices(
        K_train, K_rbf, data.y_train,
        output=RESULTS_DIR / "selected_kernel_matrices.png",
    )
    plot_decision_boundaries(
        data, q_model, rbf_model, reps=selected_reps,
        bandwidth=selected_bandwidth,
        output=RESULTS_DIR / "selected_decision_boundaries.png",
    )
    plot_parameter_study(study)
    shot = run_shot_study(data)
    comparison = {
        "reference_quantum": {
            "feature_map": {"reps": reference_reps, "bandwidth": reference_bandwidth},
            "best_params": reference_params,
            "cv_accuracy_by_C": dict(zip(C_GRID, reference_cv)),
            "metrics": reference_metrics,
        },
        "cv_selected_quantum": {
            "selection_rule": "highest mean five-fold training CV accuracy across the parameter grid; deterministic first-in-grid tie break",
            "best_params": q_params,
            "cv_accuracy_by_C": dict(zip(C_GRID, q_cv)),
            "metrics": metrics,
        },
        "rbf": {"best_params": rbf_params, "best_cv_accuracy": float(rbf_model.best_score_), "metrics": metrics},
    }
    hardware_status = {"status": "not_run", "reason": "No completed hardware evidence file for this dataset."}
    evidence_path = RESULTS_DIR / "hardware_evidence.json"
    if evidence_path.exists():
        saved_evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
        if saved_evidence.get("status") == "submitted_and_completed" and saved_evidence.get("dataset") == DATASET_NAME:
            hardware_status = {
                "status": "completed",
                "backend": saved_evidence.get("backend"),
                "job_id": saved_evidence.get("job_id"),
                "execution_time_utc": saved_evidence.get("execution_time_utc"),
            }

    payload = {
        "seed": SEED,
        "dataset": {
            "name": DATASET_NAME,
            "source_observations": 569,
            "observations": 2 * SAMPLES_PER_CLASS,
            "sampling": f"deterministic balanced subset, {SAMPLES_PER_CLASS} per class, seed {SEED}",
            "features_used": list(FEATURE_NAMES),
            "class_mapping": {"0": "malignant", "1": "benign"},
        },
        "split": {"test_size": TEST_SIZE, "random_state": SEED, "stratified": True},
        "feature_map": {"type": "ZZFeatureMap", "qubits": 2, "reference_reps": reference_reps, "reference_bandwidth": reference_bandwidth},
        "kernel_checks": {"reference": reference_checks, "cv_selected": selected_checks},
        "quantum": {"best_params": q_params, "cv_accuracy_by_C": dict(zip(C_GRID, q_cv)), "selection": comparison["cv_selected_quantum"]["selection_rule"]},
        "rbf": {"best_params": rbf_params, "cv_scores": rbf_cv},
        "comparison": metrics,
        "reference_comparison": reference_metrics,
        "parameter_study": study,
        "shot_study": shot,
        "hardware": hardware_status,
    }
    save_json("experiment_summary.json", payload)
    save_json("comparison.json", comparison)
    save_json("parameter_study.json", study)
    save_csv("parameter_study.csv", study)
    save_json("shot_study.json", shot)
    save_csv("shot_study.csv", [{key: value for key, value in row.items() if key != "runs"} for row in shot])
    # The generic exact-kernel artifact is the prescribed exact-kernel reference;
    # keep the CV-selected cross-validation-selected matrices under their explicit filename.
    np.savez_compressed(
        RESULTS_DIR / "exact_kernel_matrices.npz",
        K_train=K_reference_train,
        K_test_train=K_reference_test,
    )
    np.savez_compressed(RESULTS_DIR / "reference_kernel_matrices.npz", K_train=K_reference_train, K_test_train=K_reference_test)
    np.savez_compressed(
        RESULTS_DIR / "selected_quantum_kernel_matrices.npz",
        K_train=K_train,
        K_test_train=K_test,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()

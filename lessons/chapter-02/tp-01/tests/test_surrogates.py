"""Student self-check tests for Task 3: Leak-Free Surrogate Pipelines & Benchmarking."""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from chapter02_antenna_ml.dataset import generate_dataset, split_80_20
from chapter02_antenna_ml.simulator import LinearArraySimulator
from chapter02_antenna_ml.surrogates import (
    DualTargetSurrogate,
    benchmark_and_select,
    build_registry,
)


def test_scale_sensitive_models_bundle_standard_scaler_in_pipeline() -> None:
    registry = build_registry(random_state=42, include_optional=False)
    for name in ("KNN", "SVR_RBF", "MLP_ANN"):
        base = registry[name].base_estimator
        assert isinstance(base, Pipeline), f"{name} must wrap preprocessing in a Pipeline"
        assert any(
            isinstance(step, StandardScaler) for _, step in base.steps
        ), f"{name} Pipeline must include StandardScaler"


def test_dual_target_surrogate_and_benchmark_accuracy() -> None:
    sim = LinearArraySimulator(n_elements=12)
    X, Y, _ = generate_dataset(sim, n_samples=250, method="lhs", seed=42)
    X_tr, X_te, Y_tr, Y_te = split_80_20(X, Y, test_size=0.20, seed=42)

    full_reg = build_registry(random_state=42, include_optional=False)
    fast_subset = {k: full_reg[k] for k in ("DecisionTree", "KNN", "SVR_RBF")}

    best_name, best_model, bench_df = benchmark_and_select(
        X_tr, X_te, Y_tr, Y_te, random_state=42, registry=fast_subset
    )

    assert isinstance(best_model, DualTargetSurrogate)
    assert best_name == bench_df.loc[0, "Model"]
    assert bench_df.loc[0, "PSLL_R2"] >= 0.85
    assert bench_df.loc[0, "HPBW_R2"] >= 0.95

    preds = best_model.predict(X_te[:5])
    assert preds.shape == (5, 2)

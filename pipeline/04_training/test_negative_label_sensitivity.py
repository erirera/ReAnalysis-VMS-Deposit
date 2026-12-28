import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

import negative_label_sensitivity as sensitivity
from build_dataset import FEATURE_RASTERS
from negative_label_sensitivity import make_model, remove_training_negatives


def test_removal_preserves_positives_and_validation_and_is_nested():
    labels = np.array([1, 0, 0, 0, 0, 0, 1, 0, 0, 1])
    train = np.array([True, True, True, True, True, True, True, True, False, False])
    keep_10, dropped_10 = remove_training_negatives(train, labels, 0.2, 42)
    keep_20, dropped_20 = remove_training_negatives(train, labels, 0.5, 42)
    assert set(dropped_10).issubset(set(dropped_20))
    assert len(dropped_10) == 1 and len(dropped_20) == 3
    assert keep_20[labels == 1].tolist() == train[labels == 1].tolist()
    assert not keep_10[~train].any() and not keep_20[~train].any()
    np.testing.assert_array_equal(
        dropped_20, remove_training_negatives(train, labels, 0.5, 42)[1]
    )


def test_invalid_removal_rate_is_rejected():
    with pytest.raises(ValueError, match="Removal rate"):
        remove_training_negatives(np.array([True]), np.array([0]), 1.0, 42)


@pytest.mark.parametrize("name", ["random_forest", "xgboost"])
def test_models_fit_with_training_missingness(name):
    X = np.array([[1, np.nan], [2, np.nan], [3, np.nan], [4, np.nan]], dtype=float)
    y = np.array([0, 0, 1, 1])
    model = make_model(name, 42, 2, 2)
    model.fit(X, y)
    assert np.isfinite(model.predict_proba(X)).all()


def test_core_experiment_uses_selected_features_and_separate_outputs(tmp_path, monkeypatch):
    names = [name for name, _ in FEATURE_RASTERS]
    dataset = tmp_path / "training"
    dataset.mkdir()
    pd.Series(names).to_csv(dataset / "feature_names.csv", index=False, header=False)
    frame = pd.DataFrame(np.ones((8, len(names))), columns=names)
    frame["point_id"] = [f"point_{i}" for i in range(8)]
    frame["label"] = [0, 0, 1, 1, 0, 0, 1, 1]
    frame["spatial_fold"] = [0, 0, 0, 0, 1, 1, 1, 1]
    frame["x"] = np.arange(8) * 10000.0
    frame["y"] = 0.0
    frame.to_parquet(dataset / "labelled_feature_matrix.parquet", index=False)
    monkeypatch.setattr(sensitivity, "DATASET_DIR", dataset)
    monkeypatch.setattr(sensitivity, "ROOT", tmp_path)
    monkeypatch.setattr(sensitivity, "N_REPEATS", 1)
    monkeypatch.setattr(sensitivity, "make_model", lambda *args: DummyClassifier(strategy="prior"))
    monkeypatch.setattr("sys.argv", ["negative_label_sensitivity.py", "--core11"])
    sensitivity.main()
    out = tmp_path / "outputs" / "negative_label_sensitivity_core11"
    features = pd.read_csv(out / "feature_names.csv")["feature"].tolist()
    assert len(features) == 45
    assert not any(name.startswith("geochem_bi_") for name in features)
    assert "geochem_pca_pc1" in features and "geochem_fa_factor1" in features
    assert len(pd.read_csv(out / "fold_metrics.csv")) == 12
    assert not (tmp_path / "outputs" / "negative_label_sensitivity").exists()

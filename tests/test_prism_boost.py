import pickle

import numpy as np
import pytest
from sklearn.base import is_classifier, is_regressor
from sklearn.datasets import (
    load_breast_cancer,
    make_classification,
    make_friedman1,
    make_regression,
)
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils._testing import assert_allclose

from prismboost import PrismBoostClassifier, PrismBoostRegressor
from prismboost.prism_boost import (
    AUTO_PARAM_NAMES,
    _mse_leaf_value,
    _newton_leaf_value,
    _screened_feature_mask,
    _SEFRTree,
    _SEFRTreeNode,
    auto_boosting_config,
)


def test_primary_names_are_prismboost():
    assert PrismBoostClassifier.__name__ == "PrismBoostClassifier"
    assert PrismBoostRegressor.__name__ == "PrismBoostRegressor"
    assert PrismBoostClassifier.__module__ == "prismboost.prism_boost"
    assert "PrismBoostClassifier" in repr(PrismBoostClassifier())


@pytest.mark.parametrize("module", ["prismboost", "prismboost.sefr_boost", "prismboost.sefr_gbdt"])
def test_legacy_names_alias_prismboost(module):
    import importlib

    mod = importlib.import_module(module)
    assert mod.SEFRBoostClassifier is PrismBoostClassifier
    assert mod.SEFRBoostRegressor is PrismBoostRegressor
    assert mod.SEFRGradientBoostingClassifier is PrismBoostClassifier
    assert mod.SEFRGradientBoostingRegressor is PrismBoostRegressor


def test_pickle_written_under_legacy_module_path_loads():
    """Models pickled before the rename name ``prismboost.sefr_gbdt.*`` classes."""
    X, y = make_classification(n_samples=120, n_features=8, random_state=0)
    clf = PrismBoostClassifier(
        n_estimators=5, max_depth=2, random_state=0, use_cpp=False
    ).fit(X, y)
    expected = clf.predict_proba(X)

    renamed = (
        (PrismBoostClassifier, "SEFRGradientBoostingClassifier"),
        (_SEFRTree, "_SEFRTree"),
        (_SEFRTreeNode, "_SEFRTreeNode"),
    )
    originals = [(cls, cls.__module__, cls.__qualname__) for cls, _ in renamed]
    try:
        for cls, legacy_name in renamed:
            cls.__module__ = "prismboost.sefr_gbdt"
            cls.__qualname__ = legacy_name
        blob = pickle.dumps(clf)
        loaded = pickle.loads(blob)
    finally:
        for cls, module, qualname in originals:
            cls.__module__ = module
            cls.__qualname__ = qualname

    assert b"prismboost.sefr_gbdt" in blob
    assert isinstance(loaded, PrismBoostClassifier)
    assert_allclose(loaded.predict_proba(X), expected)


from _utils import check_estimator, get_expected_failed_tests


def test_prism_boost_estimator():
    check_estimator(
        PrismBoostClassifier(
            n_estimators=5, max_depth=2, min_samples_leaf=5, random_state=0
        ),
        expected_failed_checks=get_expected_failed_tests(
            PrismBoostClassifier()
        ),
    )
    assert is_classifier(PrismBoostClassifier())


def test_newton_leaf_value():
    r = np.array([0.5, -0.5, 0.25])
    p = np.array([0.5, 0.5, 0.5])
    w = np.ones(3)
    v = _newton_leaf_value(r, p, w)
    assert np.isfinite(v)


def test_mse_leaf_value():
    r = np.array([1.0, -1.0, 2.0])
    w = np.ones(3)
    v = _mse_leaf_value(r, w)
    assert_allclose(v, np.mean(r))


def test_prism_boost_regressor_estimator():
    check_estimator(
        PrismBoostRegressor(
            n_estimators=5, max_depth=2, min_samples_leaf=5, random_state=0
        ),
        expected_failed_checks=get_expected_failed_tests(
            PrismBoostRegressor()
        ),
    )
    assert is_regressor(PrismBoostRegressor())


def test_regression_fit_predict_smoke():
    X, y = make_regression(n_samples=200, n_features=12, noise=5.0, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0
    )
    reg = PrismBoostRegressor(
        n_estimators=40,
        learning_rate=0.08,
        max_depth=3,
        min_samples_leaf=8,
        random_state=0,
    )
    reg.fit(X_train, y_train)
    pred = reg.predict(X_test)
    assert pred.shape == y_test.shape
    r2 = reg.score(X_test, y_test)
    assert r2 > 0.3


def test_regression_subsample_and_sample_weight():
    X, y = make_regression(n_samples=100, n_features=8, random_state=1)
    w = np.ones(len(y))
    w[:20] = 0.5
    reg = PrismBoostRegressor(
        n_estimators=15,
        subsample=0.8,
        max_depth=2,
        min_samples_leaf=5,
        random_state=2,
    )
    reg.fit(X, y, sample_weight=w)
    assert reg.predict(X).shape == (100,)


def test_regression_multioutput_raises():
    X, y = make_regression(n_samples=40, n_features=4, n_targets=2, random_state=0)
    reg = PrismBoostRegressor(n_estimators=3, random_state=0)
    with pytest.raises(ValueError, match="single-target|1d array"):
        reg.fit(X, y)


def test_fit_predict_smoke():
    X, y = make_classification(
        n_samples=200, n_features=10, random_state=42, flip_y=0.05
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0
    )
    clf = PrismBoostClassifier(
        n_estimators=30,
        learning_rate=0.1,
        max_depth=3,
        min_samples_leaf=10,
        random_state=0,
    )
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    assert pred.shape == y_test.shape
    proba = clf.predict_proba(X_test)
    assert proba.shape == (len(y_test), 2)
    assert_allclose(proba.sum(axis=1), 1.0, rtol=1e-5)
    score = clf.score(X_test, y_test)
    assert 0.5 <= score <= 1.0


def test_breast_cancer_with_scaler():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=1
    )
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                PrismBoostClassifier(
                    n_estimators=50,
                    learning_rate=0.08,
                    max_depth=4,
                    min_samples_leaf=10,
                    random_state=2,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    assert pipe.score(X_test, y_test) > 0.85


def test_n_estimators_one():
    X, y = make_classification(n_samples=80, n_features=5, random_state=3)
    clf = PrismBoostClassifier(
        n_estimators=1, max_depth=2, min_samples_leaf=5, random_state=0, use_cpp=False
    )
    clf.fit(X, y)
    assert len(clf.trees_) == 1


def test_subsample():
    X, y = make_classification(n_samples=150, n_features=8, random_state=4)
    clf = PrismBoostClassifier(
        n_estimators=15,
        subsample=0.7,
        max_depth=2,
        min_samples_leaf=5,
        random_state=5,
    )
    clf.fit(X, y)
    assert clf.predict(X).shape == (150,)


def test_multiclass_fit_predict():
    X, y = make_classification(
        n_samples=300,
        n_features=12,
        n_informative=8,
        n_classes=4,
        n_clusters_per_class=1,
        random_state=0,
    )
    clf = PrismBoostClassifier(
        n_estimators=20, max_depth=2, min_samples_leaf=5, random_state=0, use_cpp=False
    )
    clf.fit(X, y)
    assert clf.n_classes_ == 4
    # decision_function is (n, K) for multiclass; binary stays 1-D.
    df = clf.decision_function(X)
    assert df.shape == (X.shape[0], 4)
    proba = clf.predict_proba(X)
    assert proba.shape == (X.shape[0], 4)
    assert np.allclose(proba.sum(axis=1), 1.0)
    preds = clf.predict(X)
    assert set(np.unique(preds)).issubset(set(np.unique(y)))
    assert clf.trees_ and len(clf.trees_[0]) == 4


def test_binary_decision_function_is_1d():
    X, y = make_classification(
        n_samples=120, n_features=6, n_classes=2, random_state=0
    )
    clf = PrismBoostClassifier(
        n_estimators=10, max_depth=2, min_samples_leaf=5, random_state=0
    )
    clf.fit(X, y)
    assert clf.n_classes_ == 2
    assert clf.decision_function(X).ndim == 1


def test_multiclass_ignores_scale_pos_weight():
    X, y = make_classification(
        n_samples=300,
        n_features=12,
        n_informative=8,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=1,
    )
    a = PrismBoostClassifier(
        n_estimators=15, max_depth=2, min_samples_leaf=5, random_state=2
    ).fit(X, y)
    b = PrismBoostClassifier(
        n_estimators=15,
        max_depth=2,
        min_samples_leaf=5,
        scale_pos_weight=5.0,
        random_state=2,
    ).fit(X, y)
    # scale_pos_weight has no meaning for multiclass; predictions must be identical.
    assert_allclose(a.predict_proba(X), b.predict_proba(X))


def test_not_fitted():
    clf = PrismBoostClassifier()
    X = np.zeros((3, 2))
    with pytest.raises(NotFittedError):
        clf.predict(X)


def test_classes_order_preserved():
    X, y = make_classification(n_samples=100, n_features=4, random_state=6)
    y_flipped = np.where(y == 0, 1, 0)
    clf = PrismBoostClassifier(
        n_estimators=10, max_depth=2, min_samples_leaf=8, random_state=7
    )
    clf.fit(X, y_flipped)
    proba = clf.predict_proba(X[:5])
    assert proba.shape[1] == 2
    assert np.all((proba >= 0) & (proba <= 1))


def test_sample_weight():
    X, y = make_classification(n_samples=120, n_features=6, random_state=8)
    w = np.ones(len(y))
    w[y == 1] = 2.0
    clf = PrismBoostClassifier(
        n_estimators=20, max_depth=2, min_samples_leaf=8, random_state=9
    )
    clf.fit(X, y, sample_weight=w)
    assert clf.score(X, y) >= 0.5


def test_class_weight_balanced():
    X, y = make_classification(
        n_samples=400, n_features=8, weights=[0.92, 0.08], random_state=10
    )
    clf = PrismBoostClassifier(
        n_estimators=25,
        max_depth=3,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=11,
    )
    clf.fit(X, y)
    assert clf.score(X, y) >= 0.5


def _slow_tree_predict_row(tree, x: np.ndarray) -> float:
    node = tree.root_
    while not node.is_leaf:
        s = float(np.dot(x, node.coef) + node.intercept)
        node = node.left if s <= 0 else node.right
    return node.value


def test_vectorized_tree_predict_matches_rowwise():
    X, y = make_classification(n_samples=150, n_features=8, random_state=20)
    # Fit a single tree via booster internals would be heavy; build tree through classifier
    clf = PrismBoostClassifier(
        n_estimators=1, max_depth=4, min_samples_leaf=5, random_state=21, use_cpp=False
    )
    clf.fit(X, y)
    tree = clf.trees_[0]
    vec = tree.predict(X)
    slow = np.array([_slow_tree_predict_row(tree, X[i]) for i in range(len(X))])
    assert_allclose(vec, slow, rtol=1e-15, atol=1e-14)


def test_high_dimensional_onehot_sparse_sefr_coef():
    """Tree splits must densify SEFR coef_ when stored as CSR (common after OHE)."""
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    rng = np.random.default_rng(0)
    n = 180
    data = {"num": rng.normal(size=n)}
    for i in range(18):
        data[f"cat{i}"] = rng.choice([f"a{j}" for j in range(12)], size=n)
    df = pd.DataFrame(data)
    y = rng.integers(0, 2, size=n)

    ct = ColumnTransformer(
        [
            ("num", StandardScaler(), ["num"]),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [c for c in df.columns if c.startswith("cat")],
            ),
        ]
    )
    X = ct.fit_transform(df)
    assert X.shape[1] > 64

    clf = PrismBoostClassifier(
        n_estimators=8,
        max_depth=4,
        min_samples_leaf=5,
        min_samples_split=4,
        random_state=0,
    )
    clf.fit(X, y)
    assert clf.predict(X).shape == (n,)
    assert clf.predict_proba(X).shape == (n, 2)


def test_auto_config_scales_with_sample_size():
    small = auto_boosting_config(200, 10)
    large = auto_boosting_config(20000, 10)
    assert small["max_depth"] < large["max_depth"]
    assert small["learning_rate"] < large["learning_rate"]
    assert small["min_samples_leaf"] < large["min_samples_leaf"]
    assert set(small) == set(AUTO_PARAM_NAMES)


def test_auto_config_samples_axis_candidates_when_wide():
    assert auto_boosting_config(1000, 20)["split_mode"] == "hybrid"
    assert auto_boosting_config(1000, 500)["split_mode"] == "hybrid_sampled"


@pytest.mark.parametrize("use_cpp", [False, True])
def test_defaults_are_resolved_from_data(use_cpp):
    X, y = make_classification(n_samples=600, n_features=8, random_state=0)
    clf = PrismBoostClassifier(random_state=0, use_cpp=use_cpp).fit(X, y)
    expected = auto_boosting_config(600, 8)
    assert clf.auto_config_ == expected
    for name, value in expected.items():
        assert getattr(clf, f"{name}_") == value
        # Constructor params stay untouched so clone/get_params keep "auto".
        assert getattr(clf, name) == "auto"


def test_explicit_params_are_not_overridden():
    X, y = make_classification(n_samples=600, n_features=8, random_state=0)
    clf = PrismBoostClassifier(
        n_estimators=7, max_depth=2, random_state=0, use_cpp=False
    ).fit(X, y)
    assert clf.n_estimators_ == 7
    assert clf.max_depth_ == 2
    assert len(clf.trees_) == 7
    assert "n_estimators" not in clf.auto_config_
    assert "max_depth" not in clf.auto_config_
    assert clf.auto_config_["subsample"] == auto_boosting_config(600, 8)["subsample"]


def test_untuned_model_is_accurate_out_of_the_box():
    X, y = load_breast_cancer(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=0, stratify=y
    )
    clf = PrismBoostClassifier(random_state=0).fit(X_train, y_train)
    assert clf.score(X_test, y_test) > 0.9


def test_second_order_defaults_on_and_changes_the_fit():
    X, y = make_classification(n_samples=400, n_features=8, random_state=3)
    newton = PrismBoostClassifier(n_estimators=10, random_state=0, use_cpp=False).fit(X, y)
    gradient = PrismBoostClassifier(
        n_estimators=10, random_state=0, use_cpp=False, second_order=False
    ).fit(X, y)

    assert newton.second_order is True
    assert not np.allclose(
        newton.predict_proba(X), gradient.predict_proba(X)
    ), "first-order fit should differ from the Newton fit"
    assert gradient.score(X, y) > 0.7


def test_first_order_leaves_are_bounded_mean_residuals():
    """Gradient leaves hold a weighted mean residual, so |value| <= 1 for log loss."""
    X, y = make_classification(n_samples=300, n_features=6, random_state=4)
    clf = PrismBoostClassifier(
        n_estimators=3, max_depth=3, random_state=0, use_cpp=False, second_order=False
    ).fit(X, y)

    def leaf_values(node):
        if node.is_leaf:
            return [node.value]
        return leaf_values(node.left) + leaf_values(node.right)

    values = [v for tree in clf.trees_ for v in leaf_values(tree.root_)]
    assert values
    assert max(abs(v) for v in values) <= 1.0


def test_multiclass_first_order_drops_the_newton_scale():
    X, y = make_classification(
        n_samples=300, n_features=8, n_informative=5, n_classes=3, random_state=5
    )
    newton = PrismBoostClassifier(n_estimators=5, random_state=0, use_cpp=False).fit(X, y)
    gradient = PrismBoostClassifier(
        n_estimators=5, random_state=0, use_cpp=False, second_order=False
    ).fit(X, y)
    assert newton.mc_leaf_scale_ == pytest.approx(2.0 / 3.0)
    assert gradient.mc_leaf_scale_ == 1.0


def test_second_order_false_rejects_the_cpp_backend():
    X, y = make_classification(n_samples=200, n_features=6, random_state=6)
    with pytest.raises(ValueError, match=r"backend implements the Newton"):
        PrismBoostClassifier(second_order=False, use_cpp=True).fit(X, y)


def test_regressor_has_no_second_order_parameter():
    """Squared error has a unit Hessian, so the ablation would be a no-op."""
    assert "second_order" not in PrismBoostRegressor().get_params()


def test_auto_regressor_fits_and_records_config():
    X, y = make_regression(n_samples=400, n_features=6, random_state=0)
    reg = PrismBoostRegressor(random_state=0).fit(X, y)
    assert reg.auto_config_ == auto_boosting_config(400, 6)
    assert reg.score(X, y) > 0.5


def test_pickle_roundtrip_keeps_resolved_params():
    import pickle

    X, y = make_classification(n_samples=300, n_features=6, random_state=0)
    clf = PrismBoostClassifier(random_state=0).fit(X, y)
    loaded = pickle.loads(pickle.dumps(clf))
    assert loaded.auto_config_ == clf.auto_config_
    assert_allclose(loaded.predict_proba(X), clf.predict_proba(X))


def test_scale_pos_weight_and_weighted_init():
    X, y = make_classification(n_samples=200, n_features=6, random_state=12)
    y_idx = y.astype(np.float64)
    sw = np.ones(len(y))
    ew_pos = 3.0
    sw = np.where(y == 1, sw * ew_pos, sw)
    pos_rate = np.dot(sw, y_idx) / sw.sum()
    expected_init = np.log(pos_rate / (1.0 - pos_rate))
    clf = PrismBoostClassifier(
        n_estimators=5, max_depth=2, min_samples_leaf=10, random_state=13
    )
    clf.fit(X, y, sample_weight=np.ones(len(y)))
    assert abs(clf.init_score_ - expected_init) > 1e-3
    clf2 = PrismBoostClassifier(
        n_estimators=5,
        max_depth=2,
        min_samples_leaf=10,
        scale_pos_weight=ew_pos,
        random_state=13,
    )
    clf2.fit(X, y, sample_weight=np.ones(len(y)))
    assert_allclose(clf2.init_score_, expected_init, rtol=1e-5)


# --- L2 leaf regularization (reg_lambda) ---------------------------------------------


def test_newton_leaf_value_shrinks_with_reg_lambda():
    r = np.array([0.5, 0.5, 0.5])
    p = np.full(3, 0.5)
    w = np.ones(3)
    unregularized = _newton_leaf_value(r, p, w, 0.0)
    regularized = _newton_leaf_value(r, p, w, 5.0)
    assert 0.0 < regularized < unregularized
    # sum(w r) / (sum(w p(1-p)) + lambda) = 1.5 / (0.75 + 5)
    assert_allclose(regularized, 1.5 / 5.75)


def test_mse_leaf_value_shrinks_with_reg_lambda():
    r = np.array([1.0, 1.0])
    w = np.ones(2)
    assert_allclose(_mse_leaf_value(r, w, 0.0), 1.0)
    assert_allclose(_mse_leaf_value(r, w, 2.0), 2.0 / 4.0)


def test_reg_lambda_defaults_to_zero_and_reproduces_unregularized_fit():
    """The default must leave existing results untouched: lambda is opt-in."""
    X, y = make_classification(n_samples=300, n_features=10, random_state=0)
    default = PrismBoostClassifier(n_estimators=10, random_state=0).fit(X, y)
    explicit = PrismBoostClassifier(n_estimators=10, random_state=0, reg_lambda=0.0).fit(X, y)
    assert default.reg_lambda == 0.0
    assert_allclose(default.decision_function(X), explicit.decision_function(X))


@pytest.mark.parametrize("use_cpp", [True, False])
def test_reg_lambda_shrinks_the_boosted_scores(use_cpp):
    X, y = make_classification(n_samples=400, n_features=10, random_state=0)
    scale = []
    for reg_lambda in (0.0, 5.0):
        model = PrismBoostClassifier(
            n_estimators=20, random_state=0, reg_lambda=reg_lambda, use_cpp=use_cpp
        ).fit(X, y)
        scale.append(np.abs(model.decision_function(X)).max())
    assert scale[1] < scale[0]


def test_reg_lambda_agrees_between_backends():
    X, y = make_classification(n_samples=300, n_features=8, random_state=0)
    kwargs = dict(n_estimators=15, max_depth=3, subsample=1.0, random_state=0, reg_lambda=3.0)
    cpp = PrismBoostClassifier(use_cpp=True, **kwargs).fit(X, y)
    python = PrismBoostClassifier(use_cpp=False, **kwargs).fit(X, y)
    assert_allclose(cpp.decision_function(X), python.decision_function(X), rtol=1e-6, atol=1e-8)


def test_regressor_accepts_reg_lambda():
    X, y = make_regression(n_samples=300, n_features=8, random_state=0)
    plain = PrismBoostRegressor(n_estimators=10, random_state=0).fit(X, y)
    shrunk = PrismBoostRegressor(n_estimators=10, random_state=0, reg_lambda=50.0).fit(X, y)
    # Shrinking every leaf pulls the ensemble back toward the training mean.
    assert np.abs(shrunk.predict(X) - y.mean()).mean() < np.abs(plain.predict(X) - y.mean()).mean()


def test_unpickling_a_model_without_reg_lambda_defaults_to_zero():
    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    model = PrismBoostClassifier(n_estimators=5, random_state=0).fit(X, y)
    state = model.__getstate__()
    state.pop("reg_lambda")
    revived = PrismBoostClassifier()
    revived.__setstate__(state)
    assert revived.reg_lambda == 0.0


# --- feature screening for the SEFR direction -----------------------------------------


def test_screened_feature_mask_keeps_the_correlated_columns():
    rng = np.random.RandomState(0)
    X = rng.uniform(size=(500, 6))
    r = 2.0 * X[:, 0] - X[:, 3] + 0.1 * rng.normal(size=500)
    keep = _screened_feature_mask(X, r, np.ones(500), 3.0)
    assert keep.tolist() == [True, False, False, True, False, False]


def test_screened_feature_mask_always_keeps_the_strongest_column():
    rng = np.random.RandomState(0)
    X = rng.uniform(size=(40, 5))
    r = rng.normal(size=40) + 0.2 * X[:, 2]
    keep = _screened_feature_mask(X, r, np.ones(40), 1e6)
    assert keep.sum() == 1
    t_free = _screened_feature_mask(X, r, np.ones(40), 0.0)
    assert t_free.all()


def test_screened_feature_mask_ignores_zero_weight_rows_and_constant_columns():
    rng = np.random.RandomState(0)
    X = rng.uniform(size=(400, 3))
    X[:, 2] = 0.5
    r = rng.normal(size=400)
    w = np.ones(400)
    # Column 1 tracks r only on rows that carry no weight.
    X[200:, 1] = r[200:]
    w[200:] = 0.0
    X[:200, 0] = r[:200]
    keep = _screened_feature_mask(X, r, w, 3.0)
    assert keep.tolist() == [True, False, False]


def test_screening_restricts_the_sefr_direction_to_relevant_features():
    rng = np.random.RandomState(0)
    X = rng.uniform(size=(600, 30))
    residuals = np.where(X[:, 0] + X[:, 1] > 1.0, 1.0, -1.0) + 0.1 * rng.normal(size=600)
    p = np.full(600, 0.5)
    w = np.ones(600)
    roots = {}
    for fs in (None, 3.0):
        tree = _SEFRTree.fit(
            X, residuals, p, w, 1, 5, 2, split_mode="sefr_only", feature_screening=fs
        )
        roots[fs] = np.flatnonzero(tree.root_.coef)
    # Each of the 28 noise features passes t >= 3 about 0.3% of the time, so allow a stray one.
    assert {0, 1} <= set(roots[3.0])
    assert len(roots[3.0]) <= 4
    assert len(roots[None]) == 30


def test_feature_screening_defaults_to_three():
    assert PrismBoostClassifier().feature_screening == 3.0
    assert PrismBoostRegressor().feature_screening == 3.0


@pytest.mark.parametrize("use_cpp", [True, False])
@pytest.mark.parametrize("estimator_cls", [PrismBoostClassifier, PrismBoostRegressor])
def test_feature_screening_zero_is_the_same_as_none(estimator_cls, use_cpp):
    """A threshold of 0 keeps every feature; the C++ core relies on this for None."""
    X, y = make_classification(n_samples=300, n_features=12, random_state=0)
    kwargs = {"n_estimators": 10, "random_state": 0, "use_cpp": use_cpp}
    off = estimator_cls(feature_screening=None, **kwargs).fit(X, y)
    zero = estimator_cls(feature_screening=0.0, **kwargs).fit(X, y)
    on = estimator_cls(feature_screening=3.0, **kwargs).fit(X, y)
    assert_allclose(_raw_scores(off, X), _raw_scores(zero, X))
    assert not np.allclose(_raw_scores(on, X), _raw_scores(off, X))


def _raw_scores(model, X):
    return model.decision_function(X) if is_classifier(model) else model.predict(X)


@pytest.mark.parametrize("estimator_cls", [PrismBoostClassifier, PrismBoostRegressor])
def test_feature_screening_agrees_between_backends(estimator_cls):
    X, y = make_classification(n_samples=300, n_features=25, n_informative=4, random_state=0)
    sw = np.random.RandomState(1).uniform(0.2, 3.0, size=300)
    kwargs = {
        "n_estimators": 15,
        "subsample": 1.0,
        "split_mode": "sefr_only",
        "random_state": 0,
        "feature_screening": 3.0,
    }
    cpp = estimator_cls(use_cpp=True, **kwargs).fit(X, y, sample_weight=sw)
    python = estimator_cls(use_cpp=False, **kwargs).fit(X, y, sample_weight=sw)
    assert_allclose(_raw_scores(cpp, X), _raw_scores(python, X), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("use_cpp", [True, False])
def test_feature_screening_helps_with_many_irrelevant_features(use_cpp):
    """Friedman #1 has 5 informative features; 95 more dilute the unscreened SEFR direction."""
    X, y = make_friedman1(n_samples=800, n_features=100, noise=1.0, random_state=0)
    scores = {}
    for fs in (None, 3.0):
        model = PrismBoostRegressor(random_state=0, use_cpp=use_cpp, feature_screening=fs)
        scores[fs] = model.fit(X[:400], y[:400]).score(X[400:], y[400:])
    assert scores[3.0] > scores[None] + 0.1


@pytest.mark.parametrize("estimator_cls", [PrismBoostClassifier, PrismBoostRegressor])
def test_negative_feature_screening_is_rejected(estimator_cls):
    X, y = make_classification(n_samples=100, n_features=5, random_state=0)
    with pytest.raises(ValueError, match="feature_screening"):
        estimator_cls(feature_screening=-1.0).fit(X, y)


@pytest.mark.parametrize("estimator_cls", [PrismBoostClassifier, PrismBoostRegressor])
def test_unpickling_a_model_without_feature_screening_keeps_every_feature(estimator_cls):
    """Models pickled before the parameter existed were fitted without screening: None."""
    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    model = estimator_cls(n_estimators=5, random_state=0).fit(X, y)
    state = model.__getstate__()
    state.pop("feature_screening")
    # Unpickling skips __init__, so start from a bare instance as pickle does.
    revived = estimator_cls.__new__(estimator_cls)
    revived.__setstate__(state)
    assert revived.feature_screening is None
    assert_allclose(revived.predict(X), model.predict(X))


# --- multiclass probability clipping --------------------------------------------------


@pytest.mark.parametrize("use_cpp", [True, False])
def test_multiclass_probabilities_are_never_exactly_zero_or_one(use_cpp):
    """A saturated softmax used to report 0.0 and 1.0, which log loss scores as infinite."""
    X, y = make_classification(
        n_samples=600,
        n_features=20,
        n_informative=12,
        n_classes=3,
        weights=[0.03, 0.12, 0.85],
        random_state=0,
    )
    model = PrismBoostClassifier(n_estimators=200, random_state=0, use_cpp=use_cpp).fit(X, y)
    proba = model.predict_proba(X)
    assert proba.min() > 0.0
    assert proba.max() < 1.0
    assert_allclose(proba.sum(axis=1), 1.0)

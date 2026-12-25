"""The C++ core's threads: the model must not depend on the thread count, and threads must not
break forked children, concurrent callers or pickles."""

import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from prismboost import PrismBoostClassifier, PrismBoostRegressor
from prismboost._cpp_backend import CPP_AVAILABLE, cpp_backend_status

needs_cpp = pytest.mark.skipif(not CPP_AVAILABLE, reason=cpp_backend_status())

# 6,000 x 40 is above the size at which the core starts using threads, so these fits run their
# root nodes, axis searches and predictions in parallel.
N_ROWS, N_FEATURES = 6000, 40


def _table(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N_ROWS, N_FEATURES))
    X[:, 1] = np.round(X[:, 1] * 2) / 2  # few distinct values, so many ties
    X[:, 2] = 0.0
    X[rng.random(N_ROWS) < 0.5, 2] = -0.0  # +0.0 and -0.0 mixed
    X[rng.random(N_ROWS) < 0.2, 2] = 1.0
    X[:, 3] = 7.0  # constant
    z = X[:, 0] - X[:, 1] * X[:, 4] + 0.8 * X[:, 2]
    noise = rng.normal(size=N_ROWS)
    targets = {
        "binary": (z + noise > 0).astype(int),
        "multiclass": np.digitize(z + noise, [-0.8, 0.8]),
        "regression": z + 0.3 * noise,
    }
    return X, targets


def _model(kind, **params):
    common = {
        "n_estimators": 6,
        "max_depth": 4,
        "min_samples_leaf": 20,
        "subsample": 0.8,
        "random_state": 0,
        "use_cpp": True,
    }
    common.update(params)
    if kind == "regression":
        return PrismBoostRegressor(**common)
    return PrismBoostClassifier(**common)


def _predict(est, X):
    if isinstance(est, PrismBoostRegressor):
        return est.predict(X)
    return est.predict_proba(X)


@needs_cpp
@pytest.mark.parametrize("kind", ["binary", "multiclass", "regression"])
@pytest.mark.parametrize("split_mode", ["hybrid", "hybrid_sampled", "sefr_only"])
def test_model_is_the_same_for_any_n_jobs(kind, split_mode):
    X, targets = _table()
    y = targets[kind]
    fits = {
        n_jobs: _model(kind, split_mode=split_mode, n_jobs=n_jobs).fit(X, y)
        for n_jobs in (1, 2, 3, None, -1)
    }
    ref = fits[1]
    for n_jobs, est in fits.items():
        assert est._cpp_core_.to_bytes() == ref._cpp_core_.to_bytes(), n_jobs
        np.testing.assert_array_equal(_predict(est, X), _predict(ref, X))


@needs_cpp
def test_n_jobs_at_predict_time_does_not_change_predictions():
    X, targets = _table()
    clf = _model("binary", n_jobs=1).fit(X, targets["binary"])
    serial = clf.predict_proba(X)
    clf.set_params(n_jobs=3)
    np.testing.assert_array_equal(clf.predict_proba(X), serial)


@needs_cpp
def test_signed_zeros_are_one_value():
    # -0.0 and +0.0 compare equal, so a column holding both must split as if it held only +0.0.
    X, targets = _table()
    X_pos = X + 0.0  # -0.0 + 0.0 is +0.0
    assert np.signbit(X[:, 2]).any() and not np.signbit(X_pos[:, 2]).any()
    for kind in ("binary", "regression"):
        mixed = _model(kind, split_mode="hybrid").fit(X, targets[kind])
        plus = _model(kind, split_mode="hybrid").fit(X_pos, targets[kind])
        assert mixed._cpp_core_.to_bytes() == plus._cpp_core_.to_bytes()


@pytest.mark.parametrize("n_jobs", [0, 1.5, "2"])
def test_invalid_n_jobs_is_rejected(n_jobs):
    X, targets = _table()
    with pytest.raises((ValueError, TypeError)):
        _model("binary", n_jobs=n_jobs, use_cpp=None).fit(X[:200], targets["binary"][:200])


def test_python_backend_accepts_n_jobs():
    X, targets = _table()
    clf = PrismBoostClassifier(n_estimators=3, max_depth=2, use_cpp=False, n_jobs=2)
    clf.fit(X[:300], targets["binary"][:300])
    assert clf.predict_proba(X[:10]).shape == (10, 2)


@needs_cpp
def test_pickle_without_n_jobs_loads_with_default():
    # Estimators pickled by releases before 0.7.0 have no n_jobs attribute.
    X, targets = _table()
    clf = _model("binary").fit(X, targets["binary"])
    state = clf.__getstate__()
    del state["n_jobs"]
    restored = PrismBoostClassifier.__new__(PrismBoostClassifier)
    restored.__setstate__(pickle.loads(pickle.dumps(state)))
    assert restored.n_jobs is None
    np.testing.assert_array_equal(restored.predict_proba(X), clf.predict_proba(X))


@needs_cpp
def test_fits_from_two_python_threads_match_serial_fits():
    X, targets = _table()

    def fit(seed):
        return _model("binary", random_state=seed).fit(X, targets["binary"])._cpp_core_.to_bytes()

    serial = [fit(seed) for seed in (0, 1, 2, 3)]
    with ThreadPoolExecutor(max_workers=2) as ex:
        concurrent = list(ex.map(fit, (0, 1, 2, 3)))
    assert concurrent == serial


@needs_cpp
@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_fit_in_forked_child_after_the_parent_used_threads():
    X, targets = _table()
    parent = _model("binary").fit(X, targets["binary"])  # starts the parent's thread pool
    expected = parent._cpp_core_.to_bytes()
    read_end, write_end = os.pipe()
    pid = os.fork()
    if pid == 0:  # child: the parent's pool threads do not exist here
        try:
            child = _model("binary").fit(X, targets["binary"])
            os.write(write_end, b"1" if child._cpp_core_.to_bytes() == expected else b"0")
        finally:
            os._exit(0)
    os.close(write_end)
    deadline = time.monotonic() + 120.0
    while True:
        done, _ = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        if time.monotonic() > deadline:
            os.kill(pid, 9)
            os.waitpid(pid, 0)
            pytest.fail("the forked child did not finish its fit within 120 s")
        time.sleep(0.05)
    result = os.read(read_end, 1)
    os.close(read_end)
    assert result == b"1"

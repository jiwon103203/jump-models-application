"""
Rolling estimation of the jump model, following the protocol of Shu, Yu and Mulvey (2024).

The optimal model parameters are re-estimated every six months -- on the first trading
day on or after January 1st and July 1st -- over a training window of 3000 trading days
(about twelve years). Between two re-estimations the parameters stay fixed and the
prevailing regime of each day is inferred online, i.e. from the features available at
the end of that day only, using a lookback window of the same length as the training
window (Section 3.4.2 of the article).

By default the continuous variant of the model (CJM) is fitted, so that the regime of each
day comes out as a probability rather than a 0/1 assignment; `cont=False` restores the
discrete model of the article. Either way the reported `regime` is the most likely state,
so everything downstream of the signal is unchanged.

The jump penalty is fixed by default. With a grid of candidates (`penalty_grid`) it is
selected anew at every re-estimation instead: the last six months of the training window are
held out, every candidate is fitted on the rest of the window and infers the held-out months
online, the one whose 0/1 strategy earns the best Sharpe ratio there wins, and the model is
then refitted with it on the whole window, held-out months included
(`select_jump_penalties`). Every step only uses days before the refit date.
"""

import math
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

try:
    from jumpmodels.jump import JumpModel
except ImportError:  # a source checkout that has not been pip-installed
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from jumpmodels.jump import JumpModel
from jumpmodels.preprocess import DataClipperStd, StandardScalerPD
from jumpmodels.sparse_jump import SparseJumpModel
from jumpmodels.utils import weighted_mean_cluster

from backtest import SharpeScorer
from sparse_pin import PinnedSparseJumpModel

TRADING_DAYS = 252
REFIT_MONTHS = (1, 7)          # January and July, i.e. a semiannual refit
MAX_ANCHOR_GAP_DAYS = 45       # tolerance between the 1st of the month and the first trading day
MODELS = ("jm", "sjm")         # the JM of the article, and the sparse JM with feature selection
DEFAULT_GRID_SIZE = 0.05       # simplex mesh of the continuous JM: probabilities are multiples of it
MAX_GRID_POINTS = 5000         # above this the DP over the simplex gets impractically slow
DEFAULT_PENALTY_GRID = (5., 10., 25., 50., 75., 100.)   # jump penalty candidates, see `select_jump_penalties`
DEFAULT_VAL_MONTHS = 6         # the end of the training window held out to select the jump penalty
MIN_VAL_DAYS = 20              # below this, a validation Sharpe ratio is not worth selecting on
PENALTY_STATUSES = ("best", "tie", "short_fit", "short_val", "failed")


def resolve_jobs(jobs) -> int:
    """Turn a ``--*-jobs`` option into a number of worker processes: 0 or negative means every core."""
    jobs = int(jobs)
    if jobs <= 0:
        jobs = os.cpu_count() or 1
    return max(1, jobs)


def resolve_max_feats(max_feats, n_features: int, n_pinned: int = 0) -> float:
    """
    Validate the `max_feats` parameter of the sparse jump model, or pick a default.

    `max_feats` is the square of kappa in Nystrup et al. (2021) and roughly represents the
    effective number of features kept by the Lasso-like constraint on the feature weights.
    Pinned features are kept whatever their weight, so the budget cannot be smaller than
    their number without being violated on every re-estimation; it is raised to `n_pinned`
    when it is, and the default never falls below it either.

    Parameters
    ----------
    max_feats : float or None
        The requested value. When None, half of the features is used.

    n_features : int
        The number of features in the feature matrix.

    n_pinned : int, optional (default=0)
        The number of pinned features, see `sparse_pin.PinnedSparseJumpModel`.

    Returns
    -------
    float
        The value to pass to `SparseJumpModel`.
    """
    if max_feats is None:
        return max(2., n_features / 2., float(n_pinned))
    max_feats = float(max_feats)
    if max_feats < 1.:
        raise ValueError(f"max_feats는 1 이상이어야 합니다. 입력값: {max_feats}")
    if max_feats < n_pinned:
        warnings.warn(
            f"max_feats({max_feats:g})가 고정한 피처 개수({n_pinned})보다 작아 {n_pinned}로 늘립니다. "
            f"고정한 피처는 어차피 모두 남으므로 그보다 적게 줄일 수 없습니다.")
        max_feats = float(n_pinned)
    if max_feats > n_features:
        warnings.warn(
            f"max_feats({max_feats:g})가 피처 개수({n_features})보다 커서 {n_features}로 줄입니다. "
            f"이 경우 모든 피처가 동일 가중을 받아 원래 JM과 같아집니다.")
        return float(n_features)
    return max_feats


def resolve_grid_size(grid_size: float, n_components: int) -> float:
    """
    Validate the simplex mesh of the continuous jump model and report its cost.

    The continuous model solves its dynamic program over the grid points of the probability
    simplex spaced by `grid_size`, so the inferred probabilities are multiples of it: with
    the default 0.05 and two regimes the state space is 0., .05, ..., 1. The number of grid
    points is `C(N + n_components - 1, n_components - 1)` with `N = 1/grid_size`, and the DP
    costs the square of that per day, which is why a fine mesh gets expensive fast.

    Parameters
    ----------
    grid_size : float
        The requested mesh, in (0, 1]. `1/grid_size` should be an integer; when it is not,
        the model effectively rounds it down to `1/int(1/grid_size)`.

    n_components : int
        The number of regimes, i.e. the dimension of the simplex.

    Returns
    -------
    float
        The mesh actually used by the model.
    """
    grid_size = float(grid_size)
    if not 0. < grid_size <= 1.:
        raise ValueError(f"grid_size는 0 초과 1 이하여야 합니다. 입력값: {grid_size}")
    n_steps = int(1. / grid_size)       # at least 1, since `grid_size` is at most 1
    # the model recovers the number of steps as `int(1/grid_size)`, and that round trip is
    # not exact for every mesh (1/93 comes back as 92), so nudge the value until it is
    effective = 1. / n_steps
    while int(1. / effective) < n_steps:
        effective = float(np.nextafter(effective, 0.))
    if abs(effective - grid_size) > 1e-12:
        warnings.warn(
            f"grid_size({grid_size:g})의 역수가 정수가 아니라 모델이 실제로는 "
            f"{effective:g}(=1/{n_steps})를 씁니다. 0.1, 0.05, 0.02 처럼 1을 나누는 값을 쓰세요.")
    n_points = math.comb(n_steps + n_components - 1, n_components - 1)
    if n_points > MAX_GRID_POINTS:
        raise ValueError(
            f"grid_size({grid_size:g})와 레짐 {n_components}개의 조합이 확률 격자점 {n_points}개를 "
            f"만들어 동적계획법이 너무 느려집니다(한도 {MAX_GRID_POINTS}개). "
            f"grid_size를 키우거나 --no-cont 로 이산 모델을 쓰세요.")
    return effective


def init_model(model: str = "jm",
               n_components: int = 2,
               jump_penalty: float = 50.,
               n_init: int = 10,
               random_state: int = 0,
               max_feats: float = None,
               n_features: int = None,
               pin_mask=None,
               cont: bool = True,
               grid_size: float = DEFAULT_GRID_SIZE):
    """
    Build the model instance used at each re-estimation.

    Parameters
    ----------
    model : str, optional (default="jm")
        "jm" for the original discrete jump model of the article, or "sjm" for the sparse
        jump model of Nystrup et al. (2021), which weighs and selects features.

    n_components : int, optional (default=2)
        The number of regimes.

    jump_penalty : float, optional (default=50.)
        The jump penalty. The sparse model rescales it internally by `1/sqrt(n_features)`,
        so values of a similar magnitude work for both models.

    n_init : int, optional (default=10)
        The number of restarts of the coordinate descent algorithm.

    random_state : int, optional (default=0)
        The seed of the centroid initialization.

    max_feats : float, optional
        Sparse model only: the effective number of features to keep, see `resolve_max_feats`.

    n_features : int, optional
        The number of features, needed to resolve `max_feats`.

    pin_mask : array-like of bool, optional
        Sparse model only: True for the features the selection may never drop, aligned with
        the columns of the feature matrix. When it selects at least one feature, the pinned
        variant of the sparse model is returned.

    cont : bool, optional (default=True)
        Whether to fit the continuous jump model (CJM), whose state space is the probability
        simplex instead of the vertices, so that every day gets a genuine regime probability
        rather than a 0/1 assignment. False restores the discrete model of the article.

    grid_size : float, optional (default=0.05)
        Continuous model only: the mesh of the simplex, see `resolve_grid_size`.

    Returns
    -------
    JumpModel, SparseJumpModel or PinnedSparseJumpModel
        The unfitted model instance.
    """
    grid_size = resolve_grid_size(grid_size, n_components) if cont else float(grid_size)
    if model == "jm":
        return JumpModel(n_components=n_components, jump_penalty=jump_penalty, cont=cont,
                         grid_size=grid_size, n_init=n_init, random_state=random_state)
    if model == "sjm":
        n_pinned = 0 if pin_mask is None else int(np.count_nonzero(pin_mask))
        kwargs = dict(n_components=n_components,
                      max_feats=resolve_max_feats(max_feats, n_features, n_pinned=n_pinned),
                      jump_penalty=jump_penalty, cont=cont, grid_size=grid_size,
                      n_init_jm=n_init, random_state=random_state)
        if n_pinned:
            return PinnedSparseJumpModel(pin_mask=np.asarray(pin_mask, dtype=bool), **kwargs)
        return SparseJumpModel(**kwargs)
    raise ValueError(f"지원하지 않는 모델입니다: {model}. 가능한 값: {MODELS}")


def state_losses(model_ins, X_processed) -> np.ndarray:
    """
    Compute the model's own loss of every day against every state centroid.

    The jump model assigns the regimes by minimizing ``Σ_t loss(t, s_t) + λ · (jumps)``, with
    ``loss(t, k) = ½‖x_t ⊙ w − μ_k‖²`` -- the squared distance between the day's features and
    the centroid of state `k`, both in the weighted space the model actually clusters in
    (`jumpmodels.jump.do_E_step`). Reading those two terms back out is what separates the two
    reasons a day ends up in the bear state: either its features genuinely sit closer to the
    bear centroid (the *distance* term), or they do not and the jump penalty is what keeps it
    there rather than pay for a round trip out of the state and back (the *penalty* term).

    `regime_episodes` uses the difference of the two columns to characterize each bear
    episode and to split its length into those two factors.

    Parameters
    ----------
    model_ins : JumpModel, SparseJumpModel or PinnedSparseJumpModel
        A fitted model. The sparse variants keep their fitted jump model in `jm_ins`, which
        carries the feature weights and the weighted centroids.

    X_processed : pd.DataFrame or np.ndarray
        The features of the days to score, clipped and standardized exactly as the ones the
        model was fitted on, and *not* yet multiplied by the feature weights -- the model
        applies those itself.

    Returns
    -------
    np.ndarray of shape (n_days, n_components)
        The loss of every day against every state, in the order of the states of the fitted
        model (0 = bull).
    """
    jm = getattr(model_ins, "jm_ins", model_ins)      # the sparse models fit an inner JM
    X_weighted = jm.check_X_predict_func(X_processed)  # applies `feat_weights`, if any
    return .5 * cdist(X_weighted, np.asarray(jm.centers_, dtype=float), "sqeuclidean")


def state_name(k: int, n_components: int) -> str:
    """The name of state `k`: "bull" for 0, "bear" for the last one, "mid<k>" in between."""
    return "bull" if k == 0 else ("bear" if k == n_components - 1 else f"mid{k}")


def centroid_distances(regimes: pd.DataFrame, n_components: int = 2,
                       train_losses: dict = None) -> pd.DataFrame:
    """
    Turn the state losses of `run_rolling_jm` into the distance of every day to each centroid.

    The loss of a day against state `k` is ``½‖x_t ⊙ w − μ_k‖²`` (`state_losses`), so the
    Euclidean distance between the day's features and the centroid is ``√(2 · loss_k)``. It
    is measured where the model clusters: the features clipped and standardized on the
    training window of the refit in force (and multiplied by the feature weights for the
    sparse model), so one unit is roughly one training-window standard deviation, and the
    distances of two days under different refits are measured against different centroids.

    That last point is what the percentiles are for. Given the losses of the training days
    of every refit (`RollingJMResult.train_losses`), each distance is also ranked against the
    distances of the training window it was measured under -- the same centroid, the same
    standardization -- so that ``dist_bear_pct = 5`` reads "only 5% of the training days were
    this close to the bear centroid" whatever the refit, and two days of different refits can
    be compared on that scale where their raw distances cannot.

    Parameters
    ----------
    regimes : pd.DataFrame
        The `regimes` table of a `RollingJMResult`, holding the `loss_<k>` columns (and the
        `refit_date` column, when `train_losses` is given).

    n_components : int, optional (default=2)
        The number of regimes.

    train_losses : dict, optional
        `RollingJMResult.train_losses`: for every refit date, the losses of the days of its
        training window against each state, as a table with the `loss_<k>` columns. When
        given, a `dist_<name>_pct` column is added per state.

    Returns
    -------
    pd.DataFrame
        Indexed like `regimes`, one `dist_<name>` column per state (`dist_bull`, `dist_bear`,
        and `dist_mid<k>` for any state in between) and, with `train_losses`, one
        `dist_<name>_pct` column per state: the percentile (0-100) of the distance among the
        distances of the training days of the refit in force to the same centroid, i.e. the
        share of those days that were at most as far from it.
    """
    names = [state_name(k, n_components) for k in range(n_components)]
    out = pd.DataFrame({
        f"dist_{name}": np.sqrt(2. * regimes[f"loss_{k}"].clip(lower=0.))
        for k, name in enumerate(names)
    }, index=regimes.index)
    if train_losses is None:
        return out

    # the distance is a monotone function of the loss, so ranking the losses ranks the distances
    pct = np.full((len(regimes), n_components), np.nan)
    refit_of = regimes["refit_date"].to_numpy()
    for refit_date in pd.unique(refit_of):
        if refit_date not in train_losses:
            raise KeyError(
                f"{refit_date} 재추정의 학습창 손실이 없어 거리 백분위를 계산할 수 없습니다. "
                f"같은 run_rolling_jm 결과의 regimes 와 train_losses 를 넘겨 주세요.")
        rows = np.flatnonzero(refit_of == refit_date)
        train = train_losses[refit_date]
        for k in range(n_components):
            reference = np.sort(np.asarray(train[f"loss_{k}"], dtype=float))
            today = regimes[f"loss_{k}"].to_numpy(dtype=float)[rows]
            pct[rows, k] = 100. * np.searchsorted(reference, today, side="right") / len(reference)
    for k, name in enumerate(names):
        out[f"dist_{name}_pct"] = pct[:, k]
    return out


def semiannual_anchors(index) -> list:
    """
    Locate the first trading day on or after January 1st and July 1st of every year covered
    by `index`.

    Parameters
    ----------
    index : pd.Index
        A sorted index of `datetime.date` (or anything `pd.to_datetime` accepts).

    Returns
    -------
    list of (date, int)
        The anchor dates and their integer positions within `index`. Anchors falling on the
        very first row of the data are excluded, since the first trading day of the sample
        is not necessarily the first trading day of a half-year.
    """
    dt = pd.DatetimeIndex(pd.to_datetime(pd.Index(index)))
    anchors, seen = [], set()
    for year in range(dt[0].year, dt[-1].year + 1):
        for month in REFIT_MONTHS:
            target = pd.Timestamp(year=year, month=month, day=1)
            pos = int(dt.searchsorted(target, side="left"))
            if pos == 0 or pos >= len(dt) or pos in seen:
                continue
            if (dt[pos] - target).days > MAX_ANCHOR_GAP_DAYS:
                continue       # a data gap: no trading day close enough to the half-year start
            seen.add(pos)
            anchors.append((index[pos], pos))
    return sorted(anchors, key=lambda pair: pair[1])


def refit_schedule(index, window: int = 3000, min_window: int = 500, start_date=None) -> list:
    """
    Build the list of re-estimation dates, keeping only the anchors backed by enough history.

    Parameters
    ----------
    index : pd.Index
        The index of the feature matrix.

    window : int, optional (default=3000)
        The intended length of the training window, in trading days.

    min_window : int, optional (default=500)
        The shortest training window accepted. Anchors with fewer prior observations are
        skipped, so that the first re-estimation is not fitted on a handful of days.

    start_date : str or datetime.date, optional
        Ignore anchors before this date.

    Returns
    -------
    list of (date, int, int)
        The refit date, its position in `index`, and the training window length actually
        used at that date (`min(window, position)`).
    """
    if min_window > window:
        raise ValueError(f"min_window({min_window})는 window({window})보다 클 수 없습니다.")
    schedule = []
    start = None if start_date is None else pd.Timestamp(start_date).date()
    for date, pos in semiannual_anchors(index):
        if pos < min_window:
            continue
        if start is not None and date < start:
            continue
        schedule.append((date, pos, min(window, pos)))
    return schedule


############################################
## Jump penalty selection
############################################

def parse_penalty_grid(grid) -> tuple:
    """
    Turn the jump penalty candidates -- a comma separated string such as ``"10,25,50"`` or an
    iterable of numbers -- into a sorted tuple of distinct non-negative floats.
    """
    if isinstance(grid, str):
        grid = [part for part in grid.replace(" ", "").split(",") if part]
    try:
        values = sorted({float(value) for value in grid})
    except (TypeError, ValueError) as exc:
        raise ValueError(f"점프 페널티 후보를 숫자로 읽지 못했습니다: {grid} ({exc})") from exc
    if not values:
        raise ValueError("점프 페널티 후보가 비어 있습니다.")
    if values[0] < 0. or not np.isfinite(values).all():
        raise ValueError(f"점프 페널티 후보는 0 이상의 유한한 값이어야 합니다: {values}")
    return tuple(values)


def half_year_start(date) -> pd.Timestamp:
    """
    The calendar start of the half-year a refit date belongs to: January 1st or July 1st.

    The refit date itself is the first *trading* day on or after it, a few days later at
    most, so this is the date "six months before the refit" is counted from -- which makes
    the six months held out before a refit exactly the previous half-year.
    """
    ts = pd.Timestamp(date)
    starts = [pd.Timestamp(year=ts.year + dy, month=month, day=1)
              for dy in (-1, 0) for month in REFIT_MONTHS]
    return max(start for start in starts if start <= ts)


def validation_split(index, pos: int, win: int, val_months: int = DEFAULT_VAL_MONTHS) -> tuple:
    """
    Split the training window of a refit into the part the candidates are fitted on and the
    last months held out to compare them.

    The training window of the refit at position `pos` is ``[pos - win, pos)``. The held-out
    part starts at the first trading day on or after the start of the refit's half-year
    minus `val_months` -- with the default six months, the first trading day of the previous
    half-year -- and runs up to the day before the refit. The fitting part is the rest of
    the window, so the two never overlap and both end before the refit date.

    Parameters
    ----------
    index : pd.Index
        The index of the feature matrix.

    pos, win : int
        The position of the refit date in `index` and the length of its training window.

    val_months : int, optional (default=6)
        The number of months held out.

    Returns
    -------
    (int, int)
        The positions of the first fitting day (``pos - win``) and of the first held-out
        day. The held-out days are ``[val_start, pos)`` and the fitting days
        ``[fit_start, val_start)``, the latter empty when the window is shorter than the
        held-out months.
    """
    val_months = int(val_months)
    if val_months < 1:
        raise ValueError(f"검증 구간은 1개월 이상이어야 합니다. 입력값: {val_months}")
    fit_start = pos - win
    target = half_year_start(index[pos]) - pd.DateOffset(months=val_months)
    dt = pd.DatetimeIndex(pd.to_datetime(pd.Index(index)))
    val_start = int(dt.searchsorted(target, side="left"))
    return fit_start, min(max(val_start, fit_start), pos)


def choose_penalty(scores: dict, base: float) -> tuple:
    """
    Pick the jump penalty with the best validation score.

    Scores that are not finite (a failed fit, a strategy without volatility) take no part.
    Ties are common -- every penalty large enough to hold the regime through the held-out
    months produces the same strategy -- and are broken in favor of the candidate closest to
    `base`, the penalty one would have used without the selection, then of the larger one.

    Parameters
    ----------
    scores : dict
        The validation score of every candidate, keyed by its penalty.

    base : float
        The fallback penalty, and the anchor of the tie-break.

    Returns
    -------
    (float, str)
        The chosen penalty, and "best", "tie" or -- when no score is finite, in which case
        `base` is returned -- "failed".
    """
    valid = {float(lam): float(score) for lam, score in scores.items()
             if score is not None and np.isfinite(score)}
    if not valid:
        return float(base), "failed"
    best = max(valid.values())
    tied = [lam for lam, score in valid.items() if np.isclose(score, best, rtol=1e-9, atol=1e-12)]
    chosen = min(tied, key=lambda lam: (abs(lam - base), -lam))
    return chosen, ("best" if len(tied) == 1 else "tie")


def _fit_window(X_train: pd.DataFrame, ret_train: pd.Series, jump_penalty: float,
                clip_mul: float, model_kwargs: dict) -> tuple:
    """
    Fit the clipper, the scaler and the model on one training window, the way every refit
    does: clipping and standardization are fitted on the window itself, and the states are
    sorted so that the one with the higher cumulative return is the bull regime (label 0).

    Returns
    -------
    (model, DataClipperStd, StandardScalerPD, pd.DataFrame)
        The fitted model, clipper and scaler, and the processed training features.
    """
    clipper, scaler = DataClipperStd(mul=clip_mul), StandardScalerPD()
    X_train_processed = scaler.fit_transform(clipper.fit_transform(X_train))
    model_ins = init_model(jump_penalty=jump_penalty, **model_kwargs)
    model_ins.fit(X_train_processed, ret_train, sort_by="cumret")
    return model_ins, clipper, scaler, X_train_processed


def _validation_regime(X_context: pd.DataFrame, ret_fit: pd.Series, jump_penalty: float,
                       clip_mul: float, model_kwargs: dict) -> tuple:
    """
    Fit one candidate penalty on the fitting part of a training window and infer the
    held-out part online -- the unit of work of the selection, kept at module level so that
    it can be sent to a worker process.

    `X_context` is the fitting part followed by the held-out part, and `ret_fit` covers the
    fitting part only, so its length says where the split is. The held-out days are inferred
    exactly as the days after a refit are: with the fitting part as the lookback, and each
    day seeing only the days before it.

    Warnings are collected rather than printed: the same warning raised by every candidate
    of every refit is noise.

    Returns
    -------
    (pd.Series or None, str or None, list of str)
        The regimes of the held-out days, the error that stopped the fit if any, and the
        distinct warning messages raised.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            n_fit = len(ret_fit)
            model_ins, clipper, scaler, _ = _fit_window(X_context.iloc[:n_fit], ret_fit,
                                                        jump_penalty, clip_mul, model_kwargs)
            proba = model_ins.predict_proba_online(scaler.transform(clipper.transform(X_context)))
            regime = pd.Series(np.asarray(proba)[n_fit:].argmax(axis=1),
                               index=X_context.index[n_fit:], name="regime")
            error = None
        except Exception as exc:          # one failing candidate must not end the run
            regime, error = None, f"{type(exc).__name__}: {exc}"
    return regime, error, list(dict.fromkeys(str(w.message) for w in caught))


def select_jump_penalties(X: pd.DataFrame,
                          ret_ser: pd.Series,
                          schedule: list,
                          penalty_grid=DEFAULT_PENALTY_GRID,
                          base_penalty: float = 50.,
                          scorer=None,
                          val_months: int = DEFAULT_VAL_MONTHS,
                          min_window: int = 500,
                          clip_mul: float = 3.,
                          model_kwargs: dict = None,
                          jobs: int = 1,
                          verbose: bool = True) -> pd.DataFrame:
    """
    Select the jump penalty of every refit on the last months of its own training window.

    At each refit date the training window is split by `validation_split`: the last
    `val_months` months are held out, and every candidate of `penalty_grid` is fitted on the
    rest of the window -- clipping and standardization included -- and then infers the
    held-out months online. `scorer` turns the regimes of the held-out months into a score,
    by default the Sharpe ratio of the 0/1 strategy they drive, and the candidate with the
    best score is selected (`choose_penalty`). The caller then refits the model with it on
    the whole window, held-out months included.

    Everything happens before the refit date: the held-out months end the day before it,
    and neither the fit nor the score of a candidate sees anything later. A refit whose
    selection would rest on too little data keeps `base_penalty`: when the fitting part is
    shorter than `min_window` (status "short_fit"), when the held-out part has fewer than
    `MIN_VAL_DAYS` days ("short_val"), and when no candidate could be scored ("failed").

    Parameters
    ----------
    X : pd.DataFrame
        The feature matrix, indexed by date.

    ret_ser : pd.Series
        The return series used to sort the states, aligned with `X`.

    schedule : list
        The `(date, position, window)` triples of the refits to select for, see
        `refit_schedule`.

    penalty_grid : iterable of float or str, optional
        The candidates, see `parse_penalty_grid`.

    base_penalty : float, optional (default=50.)
        The penalty used where no selection is possible, and the anchor of the tie-break.

    scorer : callable, optional
        Maps the regimes of the held-out days (a `pd.Series` indexed by date) to a score,
        higher being better. Defaults to the Sharpe ratio of the 0/1 strategy on `ret_ser`,
        with no risk-free rate and the default delay and cost (`backtest.SharpeScorer`);
        the pipeline passes one built on the series and settings of its own backtest.

    val_months : int, optional (default=6)
        The number of months held out at the end of every training window.

    min_window : int, optional (default=500)
        The shortest fitting part accepted.

    clip_mul : float, optional (default=3.)
        Winsorization threshold, in standard deviations of the fitting part.

    model_kwargs : dict, optional
        The options of `init_model` other than the jump penalty.

    jobs : int, optional (default=1)
        The number of worker processes the candidate fits are spread over; 0 or negative
        means every core. The candidates of every refit are independent of each other, so
        they are all run in one pool.

    verbose : bool, optional (default=True)
        Whether to print the selection of every refit.

    Returns
    -------
    pd.DataFrame
        One row per refit date: the fitting and held-out stretches (`fit_start`, `fit_end`,
        `n_fit`, `val_start`, `val_end`, `n_val`), the selected `jump_penalty`, its `score`,
        the `status` of the selection (`PENALTY_STATUSES`), and for every candidate its
        score (`score_<λ>`), the share of held-out days in the last state (`bear_<λ>`) and
        the number of regime shifts it made there (`shifts_<λ>`).
    """
    grid = parse_penalty_grid(penalty_grid)
    base_penalty = float(base_penalty)
    model_kwargs = dict(model_kwargs or {})
    if scorer is None:
        scorer = SharpeScorer(ret_ser, pd.Series(0., index=ret_ser.index))
    bear_state = int(model_kwargs.get("n_components", 2)) - 1

    # one task per (refit, candidate); refits too short to select on are settled right away
    plans, tasks = [], []
    for refit_date, pos, win in schedule:
        fit_start, val_start = validation_split(X.index, pos, win, val_months)
        n_fit, n_val = val_start - fit_start, pos - val_start
        plan = {"refit_date": refit_date,
                "fit_start": X.index[fit_start] if n_fit > 0 else None,
                "fit_end": X.index[val_start - 1] if n_fit > 0 else None,
                "n_fit": n_fit,
                "val_start": X.index[val_start] if n_val > 0 else None,
                "val_end": X.index[pos - 1] if n_val > 0 else None,
                "n_val": n_val, "status": None, "tasks": []}
        if n_fit < max(min_window, 1):
            plan["status"] = "short_fit"
        elif n_val < MIN_VAL_DAYS:
            plan["status"] = "short_val"
        else:
            X_context = X.iloc[fit_start:pos]
            ret_fit = ret_ser.iloc[fit_start:val_start]
            for lam in grid:
                plan["tasks"].append(len(tasks))
                tasks.append((X_context, ret_fit, lam, clip_mul, model_kwargs))
        plans.append(plan)

    jobs = resolve_jobs(jobs)
    if verbose and tasks:
        print(f"점프 페널티 선택: 후보 {', '.join(f'{lam:g}' for lam in grid)} × 재추정 "
              f"{sum(bool(plan['tasks']) for plan in plans)}회 = 적합 {len(tasks)}회"
              f" (학습창 마지막 {val_months}개월 검증, 프로세스 {min(jobs, len(tasks))}개)")
    executor = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 and len(tasks) > 1 else None
    try:
        results = (executor.map(_validation_regime, *zip(*tasks)) if executor is not None
                   else (_validation_regime(*task) for task in tasks))
        results = iter(results)
        rows, messages, n_done = [], {}, 0
        for plan in plans:
            row = {key: plan[key] for key in ("refit_date", "fit_start", "fit_end", "n_fit",
                                              "val_start", "val_end", "n_val")}
            scores, errors = {}, []
            for lam, _ in zip(grid, plan["tasks"]):
                regime, error, caught = next(results)     # `map` yields in submission order
                for message in caught:
                    messages[message] = messages.get(message, 0) + 1
                if regime is None:
                    scores[lam] = np.nan
                    errors.append(f"λ={lam:g}: {error}")
                    row.update({f"bear_{lam:g}": np.nan, f"shifts_{lam:g}": np.nan})
                    continue
                scores[lam] = float(scorer(regime))
                row[f"bear_{lam:g}"] = float((regime == bear_state).mean())
                row[f"shifts_{lam:g}"] = int((regime.diff().fillna(0.) != 0.).sum())
            if plan["status"] is None:
                chosen, status = choose_penalty(scores, base_penalty)
            else:
                chosen, status = base_penalty, plan["status"]
            row.update({"jump_penalty": chosen, "score": scores.get(chosen, np.nan),
                        "status": status, "errors": "; ".join(errors)})
            row.update({f"score_{lam:g}": scores.get(lam, np.nan) for lam in grid})
            rows.append(row)
            n_done += 1
            if verbose:
                head = f"  [{n_done}/{len(plans)}] {plan['refit_date']}: "
                if plan["tasks"]:
                    listed = " ".join(f"{lam:g}:{scores[lam]:.2f}{'*' if lam == chosen else ''}"
                                      for lam in grid)
                    print(head + f"검증 {row['val_start']} ~ {row['val_end']} ({row['n_val']}일), "
                                 f"적합 {row['n_fit']}일 → λ={chosen:g} "
                                 f"{'(동점) ' if status == 'tie' else ''}| 검증 점수 {listed}")
                else:
                    print(head + f"λ 선택 불가({status}: 적합 {row['n_fit']}일, 검증 {row['n_val']}일) "
                                 f"→ λ={chosen:g}")
    finally:
        if executor is not None:
            executor.shutdown()

    for message, count in messages.items():
        warnings.warn(f"λ 검증 적합 {count}회에서 경고: {message}")
    table = pd.DataFrame(rows).set_index("refit_date")
    fallback = table["status"].isin(["short_fit", "short_val", "failed"])
    if fallback.any():
        counts = table.loc[fallback, "status"].value_counts()
        reasons = {"short_fit": f"적합 구간이 --min-window({min_window}) 미만",
                   "short_val": f"검증 구간이 {MIN_VAL_DAYS}거래일 미만",
                   "failed": "모든 후보 적합 실패"}
        warnings.warn(
            f"{len(table)}개 재추정 중 {int(fallback.sum())}개는 λ를 고르지 못해 기준값 "
            f"{base_penalty:g}(--jump-penalty)를 썼습니다: "
            + ", ".join(f"{reasons[status]} {n}회" for status, n in counts.items()))
    order = (["fit_start", "fit_end", "n_fit", "val_start", "val_end", "n_val",
              "jump_penalty", "score", "status"]
             + [f"{kind}_{lam:g}" for kind in ("score", "bear", "shifts") for lam in grid]
             + ["errors"])
    table = table.reindex(columns=order)
    # counts stay integers whether or not some refit has none to report
    shifts = [f"shifts_{lam:g}" for lam in grid]
    table[shifts] = table[shifts].astype("Int64")
    return table


@dataclass
class RollingJMResult:
    """
    Container for the output of `run_rolling_jm`.

    Attributes
    ----------
    regimes : pd.DataFrame
        Online inferred regimes, indexed by date, with the assigned regime (0 = bull,
        1 = bear), the regime probabilities and the refit date whose parameters were used.
        With the continuous model (`cont=True`) the `proba_*` columns hold genuine
        probabilities, multiples of `grid_size` summing to one; with the discrete model
        they are one-hot and merely restate the `regime` column. The `loss_*` columns carry
        the model's own loss of the day against each state centroid (`state_losses`), the
        distance term of the objective the jump penalty is traded off against.

    params : pd.DataFrame
        One row per (refit date, state): the training window, the cluster centroid in the
        original feature units, the in-sample frequency, mean return and volatility of the
        state, and its self-transition probability.

    insample_last : pd.Series
        In-sample regimes of the most recent training window, useful to compare in-sample
        fitting against online inference (Figure 4 of the article).

    schedule : list
        The `(date, position, window)` triples of the re-estimation schedule.

    feature_names : list of str
        The columns of the feature matrix.

    window : int
        The intended training window length.

    model : str
        The model used, "jm" or "sjm".

    cont : bool
        Whether the continuous variant was fitted, i.e. whether `regimes` carries genuine
        probabilities rather than one-hot rows.

    grid_size : float
        Continuous model only: the mesh of the probability simplex actually used.

    feat_weights : pd.DataFrame or None
        Sparse model only: the feature weights of every re-estimation, indexed by refit
        date with one column per feature. A zero weight means the feature was dropped.

    pinned_features : list of str
        Sparse model only: the features pinned into the model, i.e. those whose weight is
        positive at every re-estimation by construction. Empty when nothing was pinned.

    train_losses : dict
        For every refit date, the loss of every day of its training window against each
        state centroid of that refit (the `loss_<k>` columns, indexed by the training days).
        It is the in-sample counterpart of the `loss_*` columns of `regimes`, against which
        `centroid_distances` ranks the online distances.

    penalty_selection : pd.DataFrame or None
        With a penalty grid only: the selection of every refit, see `select_jump_penalties`.
        The penalty each refit was fitted with is in the `jump_penalty` column of `params`
        either way.

    penalty_grid : tuple
        With a penalty grid only: the candidates the penalty was selected from.

    val_months : int or None
        With a penalty grid only: the months held out at the end of every training window.
    """
    regimes: pd.DataFrame
    params: pd.DataFrame
    insample_last: pd.Series
    schedule: list = field(default_factory=list)
    feature_names: list = field(default_factory=list)
    window: int = 3000
    model: str = "jm"
    cont: bool = True
    grid_size: float = DEFAULT_GRID_SIZE
    feat_weights: pd.DataFrame = None
    pinned_features: list = field(default_factory=list)
    train_losses: dict = field(default_factory=dict)
    penalty_selection: pd.DataFrame = None
    penalty_grid: tuple = ()
    val_months: int = None


def run_rolling_jm(X: pd.DataFrame,
                   ret_ser: pd.Series,
                   jump_penalty: float = 50.,
                   window: int = 3000,
                   min_window: int = 500,
                   last_refit_only: bool = False,
                   n_components: int = 2,
                   clip_mul: float = 3.,
                   n_init: int = 10,
                   random_state: int = 0,
                   start_date=None,
                   model: str = "jm",
                   max_feats: float = None,
                   pin_feats=None,
                   cont: bool = True,
                   grid_size: float = DEFAULT_GRID_SIZE,
                   penalty_grid=None,
                   val_months: int = DEFAULT_VAL_MONTHS,
                   penalty_scorer=None,
                   penalty_jobs: int = 1,
                   verbose: bool = True) -> RollingJMResult:
    """
    Re-estimate a jump model every six months and infer the regimes online in between.

    At each refit date the model is fitted on the `window` trading days that *precede* the
    date, so that no future information enters the parameters. The fitted parameters then
    generate the online regime inference from the refit date up to (but excluding) the next
    one. Clipping and standardization are refitted on each training window as well.

    With `penalty_grid`, the jump penalty is selected at every refit rather than fixed: the
    last `val_months` months of the training window are held out, every candidate is fitted
    on the rest and scored on the held-out months by `penalty_scorer`, and the model is then
    fitted on the whole window with the winner (`select_jump_penalties`). `jump_penalty`
    becomes the fallback of the refits too short to select on, and the anchor of ties.

    Parameters
    ----------
    X : pd.DataFrame
        The feature matrix, indexed by date.

    ret_ser : pd.Series
        The return series used to sort the states, typically the excess return. The state
        with the higher cumulative return over the training window becomes the bull regime
        (label 0).

    jump_penalty : float, optional (default=50.)
        The jump penalty of the model.

    window : int, optional (default=3000)
        The training window length, in trading days.

    min_window : int, optional (default=500)
        The shortest training window accepted; see `refit_schedule`.

    last_refit_only : bool, optional (default=False)
        Keep only the most recent re-estimation of the schedule, so that the model is fitted
        once -- on the `window` trading days preceding the current half-year -- and the
        online inference covers that half-year alone, from its first trading day to the end
        of the data. This is the inference mode: it answers "what regime are we in now"
        without walking the whole history, and produces no signal for the earlier years.

    n_components : int, optional (default=2)
        The number of regimes.

    clip_mul : float, optional (default=3.)
        Winsorization threshold, in training-window standard deviations.

    n_init : int, optional (default=10)
        Number of restarts of the coordinate descent algorithm.

    random_state : int, optional (default=0)
        Seed of the centroid initialization.

    start_date : str or datetime.date, optional
        Ignore refit dates before this date.

    model : str, optional (default="jm")
        "jm" for the original discrete jump model, or "sjm" for the sparse jump model,
        which weighs the features and drops the noisy ones. The sparse model is worth
        using once the feature set grows beyond the three features of the article.

    max_feats : float, optional
        Sparse model only: the effective number of features to keep. Defaults to half of
        the features, see `resolve_max_feats`.

    pin_feats : iterable of str, optional
        Sparse model only: the columns of `X` the feature selection may never drop. Use
        `features.resolve_pinned_features` to turn feature-set names such as "paper" into
        the column names expected here.

    cont : bool, optional (default=True)
        Whether to fit the continuous jump model (CJM) of Nystrup, Lindström and Madsen
        (2020). Its dynamic program runs over the grid points of the probability simplex
        instead of its vertices, so `RollingJMResult.regimes` reports a regime probability
        per day -- e.g. `proba_0 = 0.65` -- instead of a one-hot row. The `regime` column is
        still the argmax of those probabilities, so the 0/1 strategy is unaffected in kind.
        Set to False for the discrete model of the article, whose `proba_*` columns are 0/1.

    grid_size : float, optional (default=0.05)
        Continuous model only: the mesh of the probability simplex, i.e. the resolution of
        the reported probabilities. A finer mesh costs the square of the number of grid
        points in the online inference, see `resolve_grid_size`.

    penalty_grid : iterable of float or str, optional
        The jump penalty candidates to select from at every refit, e.g. ``(10, 25, 50)`` or
        ``"10,25,50"``. None (the default) keeps `jump_penalty` fixed.

    val_months : int, optional (default=6)
        With `penalty_grid`: the months held out at the end of every training window, see
        `validation_split`.

    penalty_scorer : callable, optional
        With `penalty_grid`: maps the regimes of the held-out days to a score, higher being
        better. Defaults to the Sharpe ratio of the 0/1 strategy on `ret_ser`, see
        `select_jump_penalties`.

    penalty_jobs : int, optional (default=1)
        With `penalty_grid`: the worker processes the candidate fits are spread over.

    verbose : bool, optional (default=True)
        Whether to print the progress of the re-estimations.

    Returns
    -------
    RollingJMResult
        The online inferred regimes, the estimated parameters of every refit, the in-sample
        regimes of the last training window, and -- for the sparse model -- the feature
        weights of every re-estimation. With `penalty_grid`, the `regimes` carry the penalty
        in force each day (`jump_penalty`) and `penalty_selection` the selection table.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X는 pandas DataFrame이어야 합니다.")
    if model not in MODELS:
        raise ValueError(f"지원하지 않는 모델입니다: {model}. 가능한 값: {MODELS}")
    grid_size = resolve_grid_size(grid_size, n_components) if cont else float(grid_size)
    if model == "sjm" and X.shape[1] <= 3:
        warnings.warn(
            f"피처가 {X.shape[1]}개뿐이라 sparse JM의 피처 선택 효과가 거의 없습니다. "
            f"커스텀 변수를 추가하거나 --model jm 을 쓰는 편이 낫습니다.")

    requested = [str(name) for name in (pin_feats or [])]
    unknown = [name for name in requested if name not in X.columns]
    if unknown:
        raise KeyError(
            f"고정할 피처 {unknown}을 피처 행렬에서 찾을 수 없습니다. "
            f"사용 가능한 피처: {list(X.columns)}")
    pinned = [col for col in X.columns if col in set(requested)]
    if pinned and model != "sjm":
        warnings.warn(
            f"피처 고정은 피처를 선택하는 sparse JM 전용이라 --model {model} 에서는 무시합니다. "
            f"고정이 필요하면 --model sjm 을 쓰세요.")
        pinned = []
    if pinned and len(pinned) == X.shape[1]:
        warnings.warn(
            f"피처 {X.shape[1]}개를 모두 고정해 sparse JM의 피처 선택이 사실상 꺼집니다. "
            f"가중은 여전히 BCSS에 따라 달라지지만 탈락하는 피처는 없습니다.")
    pin_mask = X.columns.isin(pinned) if pinned else None

    ret_ser = ret_ser.reindex(X.index)
    if ret_ser.isna().any():
        raise ValueError("수익률 시리즈가 피처 행렬의 모든 날짜를 포함하지 않습니다.")

    schedule = refit_schedule(X.index, window=window, min_window=min_window, start_date=start_date)
    if not schedule:
        raise ValueError(
            f"재추정 시점을 만들 수 없습니다. 피처 {len(X)}행 (기간: {X.index[0]} ~ {X.index[-1]})으로는 "
            f"최소 학습창 {min_window}거래일을 확보한 1월/7월 첫 영업일이 없습니다. "
            f"--min-window(및 --window)나 --warmup 을 줄이거나 더 긴 데이터를 사용해 주세요.")

    if last_refit_only:
        schedule = schedule[-1:]

    short = [(d, w) for d, _, w in schedule if w < window]
    if short:
        warnings.warn(
            f"{len(schedule)}개 재추정 시점 중 {len(short)}개가 데이터 부족으로 학습창이 축소되었습니다 "
            f"(가장 짧은 창: {min(w for _, w in short)}거래일, 목표: {window}거래일).")

    model_kwargs = dict(model=model, n_components=n_components, n_init=n_init,
                        random_state=random_state, max_feats=max_feats, n_features=X.shape[1],
                        pin_mask=pin_mask, cont=cont, grid_size=grid_size)
    selection, grid = None, ()
    if penalty_grid is not None:
        grid = parse_penalty_grid(penalty_grid)
        # every candidate of every refit, on the training window short of its last months
        selection = select_jump_penalties(X, ret_ser, schedule, penalty_grid=grid,
                                          base_penalty=jump_penalty, scorer=penalty_scorer,
                                          val_months=val_months, min_window=min_window,
                                          clip_mul=clip_mul, model_kwargs=model_kwargs,
                                          jobs=penalty_jobs, verbose=verbose)

    proba_cols = [f"proba_{i}" for i in range(n_components)]
    loss_cols = [f"loss_{k}" for k in range(n_components)]
    regime_parts, param_rows, weight_rows, train_losses = [], [], {}, {}
    insample_last = None
    n_obs = len(X)

    for i, (refit_date, pos, win) in enumerate(schedule):
        train_slice = slice(pos - win, pos)
        X_train = X.iloc[train_slice]
        ret_train = ret_ser.iloc[train_slice]
        # the selected penalty is refitted on the whole window, the held-out months included
        lam = (float(selection.at[refit_date, "jump_penalty"]) if selection is not None
               else float(jump_penalty))

        # clipping and standardization are refitted on the current training window only
        model_ins, clipper, scaler, X_train_processed = _fit_window(X_train, ret_train, lam,
                                                                    clip_mul, model_kwargs)

        # online inference from this refit date until the next one
        seg_end = schedule[i + 1][1] if i + 1 < len(schedule) else n_obs
        X_context = X.iloc[pos - win:seg_end]      # lookback window + the segment itself
        X_context_processed = scaler.transform(clipper.transform(X_context))
        proba_online = model_ins.predict_proba_online(X_context_processed)
        proba_seg = proba_online.iloc[win:]        # drop the lookback rows

        seg = pd.DataFrame(np.asarray(proba_seg), index=proba_seg.index, columns=proba_cols)
        seg.insert(0, "regime", np.asarray(proba_seg).argmax(axis=1))
        # the distance half of the model's objective, kept so that a regime episode can be
        # split into what the features imply and what the jump penalty holds in place. The
        # lookback rows are the training window itself, so their losses are kept as well: the
        # in-sample distribution the online distances of this refit are ranked against
        losses = state_losses(model_ins, X_context_processed)
        for k in range(n_components):
            seg[f"loss_{k}"] = losses[win:, k]
        seg["refit_date"] = refit_date
        if selection is not None:       # the penalty in force varies by refit only then
            seg["jump_penalty"] = lam
        train_losses[refit_date] = pd.DataFrame(losses[:win], index=X_train.index,
                                                columns=loss_cols)
        regime_parts.append(seg)

        # parameters of this refit, with the centroids mapped back to the feature units.
        # The sparse model stores its centroids in the weighted space, so they are recomputed
        # on the unweighted features before being un-standardized.
        if model == "sjm":
            centers = weighted_mean_cluster(np.asarray(X_train_processed),
                                            np.asarray(model_ins.proba_))
            weight_rows[refit_date] = pd.Series(np.asarray(model_ins.feat_weights),
                                                index=X.columns)
        else:
            centers = model_ins.centers_
        centers_orig = scaler.scaler.inverse_transform(centers)
        transmat = getattr(model_ins, "transmat_", None)
        if transmat is None:        # the sparse model keeps it on its inner jump model
            transmat = model_ins.jm_ins.transmat_
        labels_train = np.asarray(model_ins.labels_)
        missing = [k for k in range(n_components) if not (labels_train == k).any()]
        if missing:
            warnings.warn(
                f"{refit_date} 재추정의 학습창에 상태 {missing}가 나타나지 않아 해당 파라미터가 "
                f"NaN으로 기록됩니다. 학습창이 한 레짐만 덮고 있을 수 있습니다(--window 확인).")
        for k in range(n_components):
            row = {
                "refit_date": refit_date,
                "train_start": X_train.index[0],
                "train_end": X_train.index[-1],
                "n_train": win,
                "jump_penalty": lam,
                "state": k,
                "regime": state_name(k, n_components),
                "freq": float((labels_train == k).mean()),
                "ret_ann": float(model_ins.ret_[k] * TRADING_DAYS),
                "vol_ann": float(model_ins.vol_[k] * np.sqrt(TRADING_DAYS)),
                "stay_prob": float(transmat[k, k]),
            }
            row.update({f"center_{col}": float(val) for col, val in zip(X.columns, centers_orig[k])})
            param_rows.append(row)

        if i == len(schedule) - 1:
            insample_last = pd.Series(labels_train, index=X_train.index, name="insample_regime")

        if verbose:
            selected = ""
            if model == "sjm":
                weights = weight_rows[refit_date]
                kept = weights[weights > 0]
                selected = f", 선택된 피처 {len(kept)}/{len(weights)}"
                if pinned:
                    selected += f" (고정 {len(pinned)})"
            if selection is not None:
                selected += f", λ={lam:g}"
            print(f"[{i + 1}/{len(schedule)}] refit {refit_date}: "
                  f"학습창 {X_train.index[0]} ~ {X_train.index[-1]} ({win}일), "
                  f"온라인 추론 {seg.index[0]} ~ {seg.index[-1]} ({len(seg)}일), "
                  f"bear 비중 {float((seg.regime == n_components - 1).mean()):.1%}{selected}")

    regimes = pd.concat(regime_parts)
    regimes.index.name = "date"
    feat_weights = None
    if weight_rows:
        feat_weights = pd.DataFrame(weight_rows).T
        feat_weights.index.name = "refit_date"
    return RollingJMResult(regimes=regimes,
                           params=pd.DataFrame(param_rows),
                           insample_last=insample_last,
                           schedule=schedule,
                           feature_names=list(X.columns),
                           window=window,
                           model=model,
                           cont=cont,
                           grid_size=grid_size,
                           feat_weights=feat_weights,
                           pinned_features=pinned,
                           train_losses=train_losses,
                           penalty_selection=selection,
                           penalty_grid=grid,
                           val_months=int(val_months) if selection is not None else None)

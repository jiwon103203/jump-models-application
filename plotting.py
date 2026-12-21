"""
Plotting helpers for the rolling jump model pipeline.

These figures are drawn with plain `matplotlib` rather than `jumpmodels.plot`, whose
publication settings require a local LaTeX installation.
"""

import os

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

BULL_COLOR, BEAR_COLOR = "#2b8a3e", "#c92a2a"
EXTRA_COLORS = ("#37b24d", "#7048e8", "#0ca678", "#e8590c")

# Custom variables often carry Korean names, which the default font cannot render.
KOREAN_FONT_CANDIDATES = ("Malgun Gothic", "AppleGothic", "NanumGothic", "NanumBarunGothic",
                          "Noto Sans CJK KR", "Noto Sans KR", "Source Han Sans KR",
                          "WenQuanYi Zen Hei", "Unifont")


def setup_font(preferred: str = None) -> str:
    """
    Pick a font able to render Korean labels, and make it the default of the figures.

    Parameters
    ----------
    preferred : str, optional
        A font name to try before the built-in candidates.

    Returns
    -------
    str or None
        The name of the font in use, or None when no Korean-capable font was found.
    """
    global KOREAN_FONT
    available = {font.name for font in fm.fontManager.ttflist}
    for name in ([preferred] if preferred else []) + list(KOREAN_FONT_CANDIDATES):
        if name in available:
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [name] + list(plt.rcParams["font.sans-serif"])
            plt.rcParams["axes.unicode_minus"] = False
            KOREAN_FONT = name
            return name
    if preferred:
        warnings.warn(f"요청한 폰트 '{preferred}'를 찾지 못했습니다. 설치된 폰트로 대체합니다.")
    KOREAN_FONT = None
    return None


KOREAN_FONT = None
setup_font()


def _warn_missing_font(labels) -> None:
    """Warn once when non-ASCII labels are plotted without a font that can render them."""
    if KOREAN_FONT is not None:
        return
    if any(not str(label).isascii() for label in labels):
        warnings.warn(
            "한글을 표시할 수 있는 폰트를 찾지 못했습니다. 그림의 한글 라벨이 깨질 수 있습니다. "
            "NanumGothic 등 한글 폰트를 설치하거나 --plot-font 로 폰트를 지정해 주세요.")


def _percent_axis(ax: plt.Axes) -> None:
    """Format the y-axis of `ax` as percentages."""
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x * 100:.0f}%"))


def _save(fig: plt.Figure, filepath: str) -> str:
    """Save `fig` to `filepath`, creating the folder if needed, and close it."""
    folder = os.path.dirname(os.path.abspath(filepath))
    if folder:
        os.makedirs(folder, exist_ok=True)
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filepath


def plot_regimes_and_cumret(strategy_df: pd.DataFrame,
                            filepath: str,
                            title: str = "JM-guided 0/1 strategy",
                            label: str = "JM 0/1 strategy",
                            extra_returns: dict = None,
                            figsize=(16, 7)) -> str:
    """
    Plot the cumulative excess returns of the buy-and-hold and 0/1 strategies, with the
    periods spent in the risk-free asset shaded in red.

    Parameters
    ----------
    strategy_df : pd.DataFrame
        The output of `backtest.run_0_1_strategy` for the main strategy, whose weights
        drive the shading.

    filepath : str
        Where to save the figure.

    title : str, optional
        The figure title.

    label : str, optional
        The legend entry of the main strategy.

    extra_returns : dict of {str: pd.Series}, optional
        Further total return series to draw, e.g. the HMM benchmark strategy. They are
        aligned on the index of `strategy_df`.

    figsize : tuple, optional
        The figure size, in inches.

    Returns
    -------
    str
        The path of the saved figure.
    """
    dates = pd.to_datetime(pd.Index(strategy_df.index))
    rf = strategy_df["rf"]
    fig, ax = plt.subplots(figsize=figsize)
    for col, curve_label, color in (("bh", "Buy & hold", "#1c7ed6"), ("jm", label, "#f08c00")):
        ax.plot(dates, (strategy_df[col] - rf).cumsum(), label=curve_label, color=color, lw=1.4)
    for (curve_label, ret), color in zip((extra_returns or {}).items(), EXTRA_COLORS):
        ax.plot(dates, (ret.reindex(strategy_df.index) - rf).cumsum(), label=curve_label,
                color=color, lw=1.2, alpha=.9)

    # shade the days actually held at the defensive weight (signal + trading delay applied);
    # that weight is zero for the pure 0/1 strategy and `1 - max_cash` under a cash limit
    weight = strategy_df["weight"]
    bear_weight = float(weight.min())
    in_cash = (weight <= bear_weight + 1e-9).to_numpy() if bear_weight < weight.max() \
        else np.zeros(len(weight), dtype=bool)
    cash_label = "Bear (in cash)" if bear_weight <= 0. else f"Bear ({bear_weight:.0%} risky)"
    ax.fill_between(dates, 0, 1, where=in_cash, transform=ax.get_xaxis_transform(),
                    color=BEAR_COLOR, alpha=.18, step="pre", label=cash_label)

    ax.set(title=title, ylabel="Cumulative excess return")
    _percent_axis(ax)
    ax.grid(alpha=.25)
    ax.legend(loc="upper left")
    return _save(fig, filepath)


def annualize_center(feature: str, values, trading_days: int = 252):
    """
    Scale a centroid to annualized units, following the convention of Figure 3 of the article:
    the downside deviation is multiplied by sqrt(2) and the Sortino ratio divided by sqrt(2),
    so that both are comparable with a volatility and a Sharpe ratio, before annualizing.

    Parameters
    ----------
    feature : str
        The feature name, used to pick the scaling rule.

    values : array-like
        The centroid values of that feature.

    trading_days : int, optional (default=252)
        Trading days per year.

    Returns
    -------
    (array-like, bool)
        The scaled values, and whether any scaling was applied.
    """
    if feature.startswith("DD-log"):
        return values, False        # already on a log scale: leave it alone
    if feature.startswith("DD"):
        return values * np.sqrt(2. * trading_days), True
    if feature.startswith("sortino"):
        return values * np.sqrt(trading_days / 2.), True
    if feature.startswith("ret"):
        return values * trading_days, True
    return values, False


def plot_refit_params(params: pd.DataFrame,
                      feature_names: list,
                      filepath: str,
                      title: str = "Estimated centroids by regime from the rolling JM fit",
                      annualize: bool = True,
                      figsize=(16, 3.2)) -> str:
    """
    Plot how the estimated centroid of each feature evolves across re-estimations, one panel
    per feature and one line per regime (the counterpart of Figure 3 of the article).

    Parameters
    ----------
    params : pd.DataFrame
        The `params` table of `rolling.RollingJMResult`.

    feature_names : list of str
        The feature columns to plot.

    filepath : str
        Where to save the figure.

    title : str, optional
        The figure title.

    annualize : bool, optional (default=True)
        Whether to plot the centroids in annualized units, see `annualize_center`.

    figsize : tuple, optional
        The size of a single panel, in inches; the height is multiplied by the panel count.

    Returns
    -------
    str
        The path of the saved figure.
    """
    _warn_missing_font(feature_names)
    n_feat = len(feature_names)
    fig, axes = plt.subplots(n_feat, 1, figsize=(figsize[0], figsize[1] * n_feat), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, feat in zip(axes, feature_names):
        scaled = False
        for regime, color in (("bull", BULL_COLOR), ("bear", BEAR_COLOR)):
            sub = params[params.regime == regime]
            if sub.empty:
                continue
            values = sub[f"center_{feat}"].to_numpy()
            if annualize:
                values, scaled = annualize_center(feat, values)
            ax.plot(pd.to_datetime(sub.refit_date), values,
                    marker="o", ms=3, lw=1.3, color=color, label=regime)
        ax.set(ylabel=f"{feat} (ann.)" if scaled else feat)
        ax.grid(alpha=.25)
    axes[0].set_title(title)
    axes[0].legend(loc="upper left")
    return _save(fig, filepath)


def plot_weights(strategy_df: pd.DataFrame, filepath: str, figsize=(16, 3.)) -> str:
    """
    Plot the weight on the risky asset over time.

    Parameters
    ----------
    strategy_df : pd.DataFrame
        The output of `backtest.run_0_1_strategy`.

    filepath : str
        Where to save the figure.

    figsize : tuple, optional
        The figure size, in inches.

    Returns
    -------
    str
        The path of the saved figure.
    """
    dates = pd.to_datetime(pd.Index(strategy_df.index))
    fig, ax = plt.subplots(figsize=figsize)
    ax.step(dates, strategy_df["weight"], where="post", color="#f08c00", lw=1.2)
    ax.set(title="Weight on the risky asset", ylabel="Weight", ylim=(-.05, 1.05))
    _percent_axis(ax)
    ax.grid(alpha=.25)
    return _save(fig, filepath)


def plot_feat_weights(feat_weights: pd.DataFrame,
                      filepath: str,
                      title: str = "Feature weights of the sparse JM across re-estimations",
                      pinned=None,
                      figsize=(16, 6)) -> str:
    """
    Plot how the feature weights of the sparse jump model evolve across re-estimations.

    A weight of zero means the Lasso-like constraint dropped that feature at that
    re-estimation, so the figure shows which variables actually drive the regimes over time.
    Pinned features, which the constraint may never drop, are drawn as solid lines and the
    ones left to the selection as dashed lines.

    Parameters
    ----------
    feat_weights : pd.DataFrame
        The `feat_weights` table of `rolling.RollingJMResult`, indexed by refit date with
        one column per feature.

    filepath : str
        Where to save the figure.

    title : str, optional
        The figure title.

    pinned : iterable of str, optional
        The pinned features, i.e. `pinned_features` of `rolling.RollingJMResult`.

    figsize : tuple, optional
        The figure size, in inches.

    Returns
    -------
    str
        The path of the saved figure.
    """
    _warn_missing_font(feat_weights.columns)
    dates = pd.to_datetime(pd.Index(feat_weights.index))
    pinned = set(pinned or ())
    fig, ax = plt.subplots(figsize=figsize)
    for column in feat_weights.columns:
        is_pinned = column in pinned
        ax.plot(dates, feat_weights[column], marker="o", ms=3,
                lw=2.2 if is_pinned else 1.3, ls="-" if is_pinned else "--",
                label=f"{column} (pinned)" if is_pinned else column)
    ax.set(title=title, ylabel="Feature weight", ylim=(-.02, None))
    ax.grid(alpha=.25)
    ax.legend(loc="upper left", ncol=2, fontsize="small")
    return _save(fig, filepath)


def plot_weight_groups(shares: pd.DataFrame,
                       filepath: str,
                       title: str = "Share of the feature weight by variable type",
                       figsize=(14, 5.)) -> str:
    """
    Plot how the feature weight splits across variable groups at every re-estimation.

    The bands are stacked to 100%, so the figure answers "what kind of variable is separating
    the regimes right now" and makes the answer comparable from one re-estimation to the
    next, which the per-feature figure of `plot_feat_weights` cannot do once the feature set
    runs to a few dozen columns.

    Parameters
    ----------
    shares : pd.DataFrame
        The output of `weights.group_feature_weights`: one row per refit date, one column
        per group plus the `total` column, which is left out of the figure.

    filepath : str
        Where to save the figure.

    title : str, optional
        The figure title.

    figsize : tuple, optional
        The figure size, in inches.

    Returns
    -------
    str
        The path of the saved figure.
    """
    groups = [col for col in shares.columns if col != "total"]
    _warn_missing_font(groups)
    dates = pd.to_datetime(pd.Index(shares.index))
    fig, ax = plt.subplots(figsize=figsize)
    ax.stackplot(dates, *[shares[col].fillna(0.) for col in groups], labels=groups, alpha=.85)
    # the re-estimations are what the shares are defined at; the bands between them only
    # interpolate, so the dates themselves are marked
    for date in dates:
        ax.axvline(date, color="white", lw=.6, alpha=.6)
    ax.set(title=title, ylabel="Share of the total weight", ylim=(0., 1.))
    _percent_axis(ax)
    ax.margins(x=0)
    ax.legend(loc="upper left", ncol=min(len(groups), 5), fontsize="small", framealpha=.85)
    return _save(fig, filepath)


def plot_episode_lengths(episodes: pd.DataFrame,
                         filepath: str,
                         title: str = "Length of every bear episode, by what held it there",
                         figsize=(14, 5.)) -> str:
    """
    Plot the length of every episode, split into its distance and penalty days.

    A day sits in the bear state either because its features are closer to the bear centroid
    -- the distance days -- or because they are not and only the jump penalty keeps the model
    from stepping out and back -- the penalty days. Stacking the two shows which episodes the
    features carried on their own and which ones the penalty was extending.

    Parameters
    ----------
    episodes : pd.DataFrame
        The output of `regime_episodes.episode_metrics`, with `distance_days` and
        `penalty_days`. Without those columns -- a run whose regimes carry no `loss_*` --
        the plain length is drawn instead.

    filepath : str
        Where to save the figure.

    title : str, optional
        The figure title.

    figsize : tuple, optional
        The figure size, in inches.

    Returns
    -------
    str
        The path of the saved figure.
    """
    labels = [str(start) for start in episodes.index]
    positions = np.arange(len(episodes))
    fig, ax = plt.subplots(figsize=figsize)
    split = {"distance_days", "penalty_days"} <= set(episodes.columns)
    if split and episodes["distance_days"].notna().any():
        distance = episodes["distance_days"].fillna(0.)
        penalty = episodes["penalty_days"].fillna(0.)
        ax.bar(positions, distance, color="#63c5c5", label="distance")
        ax.bar(positions, penalty, bottom=distance, color="#3d5a80", label="penalty")
        ax.legend(loc="upper left", fontsize="small")
    else:
        ax.bar(positions, episodes["length"], color="#63c5c5")
    if "false_signal" in episodes.columns:
        for pos, flagged in zip(positions, episodes["false_signal"]):
            if flagged:
                ax.annotate("false", (pos, episodes["length"].iloc[pos]), ha="center",
                            va="bottom", fontsize="x-small", color="#c92a2a")
    ax.set(title=title, ylabel="Trading days")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize="small")
    ax.grid(axis="y", alpha=.25)
    return _save(fig, filepath)


def plot_similar_episode_paths(comparison: dict,
                               filepath: str,
                               title: str = "Current episode against its closest past match",
                               figsize=(14, 5.)) -> str:
    """
    Plot the normalized path of the target episode next to its match, raw and lag-aligned.

    The left panel puts the two paths on the same day axis; the right one shifts the match by
    the lag `regime_episodes.align_paths` found, which is how far ahead of it the target is
    running.

    Parameters
    ----------
    comparison : dict
        The output of `regime_episodes.compare_episode_paths`.

    filepath : str
        Where to save the figure.

    title : str, optional
        The figure title.

    figsize : tuple, optional
        The figure size, in inches.

    Returns
    -------
    str
        The path of the saved figure.
    """
    paths, aligned = comparison["paths"], comparison["aligned"]
    target_label = f"target ({comparison['target_start']})"
    match_label = f"match ({comparison['match_start']})"
    lag = comparison["lag"]

    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    axes[0].plot(paths.index, paths["target"], color="#3d5a80", lw=1.6, label=target_label)
    axes[0].plot(paths.index, paths["match"], color="#adb5bd", lw=1.6, label=match_label)
    axes[0].set(title="Raw", xlabel="Trading day from entry", ylabel="Price, entry = 1")

    axes[1].plot(aligned.index, aligned["target"], color="#3d5a80", lw=1.6, label=target_label)
    axes[1].plot(aligned.index, aligned["match"], color="#adb5bd", lw=1.6,
                 label=f"{match_label}, shifted {lag:+d}d")
    axes[1].set(title=f"Aligned (lag {lag:+d}d, rmse {comparison['rmse']:.3f}, "
                      f"corr {comparison['corr']:.2f})",
                xlabel="Trading day from entry")
    for ax in axes:
        ax.axhline(1., color="#868e96", lw=.8, ls=":")
        ax.grid(alpha=.25)
        ax.legend(loc="lower left", fontsize="small")
    fig.suptitle(title)
    return _save(fig, filepath)


def plot_penalty_selection(selection: pd.DataFrame,
                           filepath: str,
                           title: str = "Jump penalty selected at every refit",
                           figsize=(16, 6.5)) -> str:
    """
    Plot the jump penalty selected at every refit, over the validation score of every
    candidate that decided it.

    The upper panel is the penalty each refit was fitted with, held until the next refit;
    refits that could not select (too little data) and kept the fallback penalty are marked
    with hollow grey dots. The lower panel is the score of every candidate over the held-out
    months of each refit -- the Sharpe ratio of the 0/1 strategy by default -- with the
    selected one circled, so that a choice made on a near tie reads differently from one
    made on a clear margin.

    Parameters
    ----------
    selection : pd.DataFrame
        The table of `rolling.select_jump_penalties`, indexed by refit date.

    filepath : str
        Where to save the figure.

    title : str, optional
        The figure title.

    figsize : tuple, optional
        The figure size, in inches.

    Returns
    -------
    str
        The path of the saved figure.
    """
    score_cols = [col for col in selection.columns if col.startswith("score_")]
    grid = [float(col[len("score_"):]) for col in score_cols]
    n = len(selection)
    x = np.arange(n)
    chosen = selection["jump_penalty"].to_numpy(dtype=float)
    selected = selection["status"].isin(["best", "tie"]).to_numpy()

    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.4]})
    # the candidates are evenly spaced rows whatever their values, so 5 and 100 both read
    row_of = {lam: i for i, lam in enumerate(grid)}
    rows = np.array([row_of.get(lam, np.nan) for lam in chosen])
    if np.isnan(rows).any():           # a fallback penalty outside the grid gets a row of its own
        extra = sorted(set(chosen[np.isnan(rows)]))
        grid = sorted(set(grid) | set(extra))
        row_of = {lam: i for i, lam in enumerate(grid)}
        rows = np.array([row_of[lam] for lam in chosen])
    axes[0].step(x, rows, where="post", color="#1c7ed6", lw=1.4)
    axes[0].scatter(x[selected], rows[selected], color="#1c7ed6", s=22, zorder=3, label="Selected")
    if (~selected).any():
        axes[0].scatter(x[~selected], rows[~selected], facecolors="none", edgecolors="#868e96",
                        s=40, zorder=3, label="Fallback (too little data)")
    axes[0].set_yticks(range(len(grid)), [f"{lam:g}" for lam in grid])
    axes[0].set(title=title, ylabel="Jump penalty")
    axes[0].legend(loc="best", framealpha=.9)
    axes[0].grid(alpha=.25)

    scores = selection[score_cols].to_numpy(dtype=float).T        # candidates x refits
    finite = scores[np.isfinite(scores)]
    bound = float(np.quantile(np.abs(finite), .98)) if finite.size else 1.
    image = axes[1].imshow(np.ma.masked_invalid(scores), aspect="auto", cmap="RdYlGn",
                           vmin=-bound, vmax=bound, origin="lower", interpolation="nearest",
                           extent=(-.5, n - .5, -.5, len(score_cols) - .5))
    score_rows = {float(col[len("score_"):]): i for i, col in enumerate(score_cols)}
    marks = [(i, score_rows[lam]) for i, lam in enumerate(chosen) if selected[i] and lam in score_rows]
    if marks:
        axes[1].scatter([m[0] for m in marks], [m[1] for m in marks], facecolors="none",
                        edgecolors="black", s=46, lw=1.2)
    axes[1].set_yticks(range(len(score_cols)), [col[len("score_"):] for col in score_cols])
    axes[1].set(ylabel="Candidate penalty", xlabel="Refit date")
    # attached to both panels so that they keep the same width and their refits line up
    fig.colorbar(image, ax=list(axes), pad=.01, label="Validation score (Sharpe)")

    step = max(1, int(np.ceil(n / 16)))
    axes[1].set_xticks(x[::step], [str(date) for date in selection.index[::step]],
                       rotation=45, ha="right")
    axes[1].set_xlim(-.5, n - .5)
    return _save(fig, filepath)


def plot_inference(regimes: pd.DataFrame,
                   filepath: str,
                   bear_state: int = 1,
                   title: str = "Regimes of the current half-year",
                   figsize=(14, 7)) -> str:
    """
    Plot the price of the inferred half-year with its bear stretches shaded, over the
    probability the model puts on the bear state.

    This is the picture of an inference run: a single half-year, not a track record. There
    is no strategy curve on it, because none was backtested -- the lower panel shows how
    confident the model is in the call, which is what one wants when reading a live signal
    rather than a historical one.

    Parameters
    ----------
    regimes : pd.DataFrame
        The `regimes` frame of `run_pipeline.run_inference`: the regime, the `proba_*`
        columns, the close price and the recommended weight, indexed by date.

    filepath : str
        Where to save the figure.

    bear_state : int, optional (default=1)
        The state treated as the defensive one, i.e. the one shaded and plotted below.

    title : str, optional
        The figure title.

    figsize : tuple, optional
        The figure size, in inches.

    Returns
    -------
    str
        The path of the saved figure.
    """
    dates = pd.to_datetime(pd.Index(regimes.index))
    in_bear = (regimes["regime"] == bear_state).to_numpy()
    proba = regimes.get(f"proba_{bear_state}")

    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    axes[0].plot(dates, regimes["close"], color="#1c7ed6", lw=1.5, label="Close")
    axes[0].fill_between(dates, 0, 1, where=in_bear, transform=axes[0].get_xaxis_transform(),
                         color=BEAR_COLOR, alpha=.18, step="pre", label="Bear")
    # the last day is the call one would act on, so it is marked rather than left to the eye
    axes[0].scatter(dates[-1:], regimes["close"].iloc[-1:], color="#c92a2a", zorder=5, s=36,
                    label=f"As of {regimes.index[-1]}")
    axes[0].set(title=title, ylabel="Close")
    axes[0].legend(loc="upper left")

    if proba is not None:
        # drawn as a step, like the shading above: with the discrete model the probability is
        # one-hot, and a smooth line would suggest a gradual move the model never made
        axes[1].fill_between(dates, 0., proba, color=BEAR_COLOR, alpha=.35, step="pre")
        axes[1].plot(dates, proba, color=BEAR_COLOR, lw=1.2, drawstyle="steps-pre")
    axes[1].axhline(.5, color="#868e96", lw=.8, ls=":")
    axes[1].set(ylabel="P(bear)", ylim=(0., 1.05))
    _percent_axis(axes[1])
    for ax in axes:
        ax.grid(alpha=.25)
        ax.margins(x=0)
    return _save(fig, filepath)


def plot_search_is_oos(results: pd.DataFrame,
                       summary: pd.Series,
                       filepath: str,
                       figsize=(9, 7)) -> str:
    """
    Scatter the IS Sharpe ratio of every configuration a feature search tried against its OOS
    Sharpe ratio.

    This is the overfitting picture of a search. If the configurations that did well in the
    selection period also do well afterwards, the cloud slopes upwards; if it is flat, the IS
    ranking was mostly noise and the winner's edge should not be expected to last. The
    baseline, the IS winner and buy-and-hold are marked for reference.

    Parameters
    ----------
    results : pd.DataFrame
        The `results` table of `feature_search.run_search`.

    summary : pd.Series
        The `summary` of the same search.

    filepath : str
        Where to save the figure.

    figsize : tuple, optional
        The figure size, in inches.

    Returns
    -------
    str
        The path of the saved figure.
    """
    table = results.dropna(subset=["sharpe_is", "sharpe_oos"])
    fig, ax = plt.subplots(figsize=figsize)
    colors = {"paper": "#1c7ed6", "example": "#7048e8", "extra": "#f08c00"}
    for feature_set, part in table.groupby("feature_set", sort=False):
        ax.scatter(part["sharpe_is"], part["sharpe_oos"], s=26, alpha=.7,
                   color=colors.get(feature_set, "#868e96"), label=f"{feature_set} ({len(part)})")
    base = table.loc[table["is_baseline"]]
    if not base.empty:
        ax.scatter(base["sharpe_is"], base["sharpe_oos"], s=140, facecolors="none",
                   edgecolors="#212529", lw=1.6, label=f"Baseline: {summary['baseline']}", zorder=5)
    best = table.iloc[:1]
    ax.scatter(best["sharpe_is"], best["sharpe_oos"], s=180, marker="*", color=BEAR_COLOR,
               label=f"Best IS: {summary['best']}", zorder=6)
    ax.axvline(summary["bh_sharpe_is"], color="#868e96", lw=.9, ls=":")
    ax.axhline(summary["bh_sharpe_oos"], color="#868e96", lw=.9, ls=":", label="Buy & hold (IS / OOS)")
    corr = summary.get("rank_corr_is_oos", np.nan)
    ax.set(xlabel="IS Sharpe (selection period)", ylabel="OOS Sharpe (hold-out period)",
           title=f"Feature search: IS vs OOS Sharpe of {len(table)} configurations "
                 f"(Spearman {corr:.2f})")
    ax.grid(alpha=.25)
    _warn_missing_font(table["label"])
    ax.legend(loc="best", fontsize=8)
    return _save(fig, filepath)


def plot_search_cumret(returns: pd.DataFrame,
                       summary: pd.Series,
                       filepath: str,
                       figsize=(16, 9)) -> str:
    """
    Plot the cumulative excess returns of a feature search: buy-and-hold, the baseline and
    the IS winner over the whole evaluation period (top, the hold-out period shaded), and the
    same curves plus the walk-forward re-selection over the hold-out period alone, all
    starting from zero on its first day (bottom).

    Parameters
    ----------
    returns : pd.DataFrame
        The `returns` table of `feature_search.run_search`: one column of daily returns per
        strategy, plus `rf` and `period`.

    summary : pd.Series
        The `summary` of the same search, for the OOS start date.

    filepath : str
        Where to save the figure.

    figsize : tuple, optional
        The figure size, in inches.

    Returns
    -------
    str
        The path of the saved figure.
    """
    curves = [col for col in returns.columns if col not in ("rf", "period")]
    colors = dict(zip(curves, ("#1c7ed6", "#495057", "#f08c00", "#c92a2a")))
    excess = returns[curves].sub(returns["rf"], axis=0)
    oos = (returns["period"] == "OOS").to_numpy()
    dates = pd.to_datetime(pd.Index(returns.index))

    fig, axes = plt.subplots(2, 1, figsize=figsize, gridspec_kw={"height_ratios": [3, 2]})
    for col in curves:
        if col == "walk-forward":           # it only exists in the hold-out period
            continue
        axes[0].plot(dates, excess[col].cumsum(), label=col, color=colors[col], lw=1.3)
    axes[0].fill_between(dates, 0, 1, where=oos, transform=axes[0].get_xaxis_transform(),
                         color="#adb5bd", alpha=.2, step="pre",
                         label=f"OOS from {summary['oos_start']}")
    axes[0].set(title="Feature search: chosen in sample (white), tested out of sample (grey)",
                ylabel="Cumulative excess return")
    for col in curves:
        # dashed, since the walk-forward rule trades the IS winner whenever it re-selects it
        axes[1].plot(dates[oos], excess.loc[oos, col].cumsum(), label=col, color=colors[col],
                     lw=1.3, ls="--" if col == "walk-forward" else "-")
    axes[1].set(title="Hold-out period only, from zero", ylabel="Cumulative excess return")
    for ax in axes:
        _percent_axis(ax)
        ax.grid(alpha=.25)
        ax.legend(loc="upper left", fontsize=9)
    _warn_missing_font(curves)
    fig.tight_layout()
    return _save(fig, filepath)

"""Charts saved to results/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SHOW = ["Jump model (raw daily)", "Jump model (market+macro)", "HMM (market+macro)", "200-day moving average",
        "Volatility targeting (12%)", "60/40 stocks/bonds", "Buy & hold SPY"]


def shade_bear(ax, bull, color="#d62728"):
    """Shade the days a model labelled 'bear'."""
    bear = bull == 0
    starts = bear & ~bear.shift(1, fill_value=False)
    ends = bear & ~bear.shift(-1, fill_value=False)
    for a, b in zip(bull.index[starts], bull.index[ends]):
        ax.axvspan(a, b, color=color, alpha=0.25, lw=0)


def make_all(df, labels, rets, out):
    # 1. Growth of $1
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for name in SHOW:
        (1 + rets[name]).cumprod().plot(ax=ax, lw=2 if name.startswith("Jump") else 1.2, label=name)
    ax.set_yscale("log")
    ax.set_title("Growth of $1, out of sample (log scale, after trading costs)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "equity_curves.png", dpi=130)
    plt.close(fig)

    # 2. Drawdowns
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for name in ["Jump model (market+macro)", "HMM (market+macro)", "Buy & hold SPY", "60/40 stocks/bonds"]:
        w = (1 + rets[name]).cumprod()
        (w / w.cummax() - 1).plot(ax=ax, lw=1.2, label=name)
    ax.set_title("Drawdown from previous peak")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "drawdowns.png", dpi=130)
    plt.close(fig)

    # 3. Regimes over the S&P 500: HMM vs jump model
    names = ["HMM (raw daily)", "Jump model (raw daily)", "HMM (market+macro)", "Jump model (market+macro)"]
    fig, axes = plt.subplots(len(names), 1, figsize=(11, 12), sharex=True)
    for ax, name in zip(axes, names):
        bull = labels[name]
        df["stock"].loc[bull.index].plot(ax=ax, color="black", lw=0.8)
        shade_bear(ax, bull)
        switches = int(bull.diff().abs().sum())
        ax.set_title(f"{name}: bear regime shaded ({switches} regime switches)")
        ax.set_yscale("log")
        ax.set_ylabel("SPY")
    fig.tight_layout()
    fig.savefig(out / "regimes.png", dpi=130)
    plt.close(fig)

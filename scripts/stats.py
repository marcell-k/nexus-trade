"""Backtesting.py-style performance stats from live NexusTrade trade databases.

Reads ``logs/<env_name>/trades/trades_*.db`` (read-only), builds a business-day equity
curve from realized trade PnL, and prints portfolio stats plus a per-strategy breakdown.

Methodology notes:
    - One row per trade: only ``partial_sequence = 0`` rows with ``exit_time`` set are used.
      Row 0 already holds full-position gross PnL and commission (all exit deals), so
      partial-close rows are skipped to avoid double counting.
    - PnL = net_pnl + swap.
    - ReturnPct = PnL / account equity before the trade (no contract-size lookup needed).
    - Equity-curve metrics use business-day curve, forward-filled, 252 periods per year.
      Weekend exits roll to next business day.
    - Buy & Hold, Alpha, Beta omitted: no market series in trade DB.

Usage:
    uv run python scripts/trade_stats.py --env .env
    uv run python scripts/trade_stats.py --env .env --strategy sma_crossover --risk-free-rate 0.04
"""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from nexus_trade.config.account import load_env_file
from nexus_trade.config.profile import load_profile
from nexus_trade.main import PROJECT_ROOT, resolve_env_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

TRADING_DAYS: int = 252


# ── Loading ───────────────────────────────────────────────────────────────────


def load_trades(trades_dir: Path, strategy: str | None = None) -> pd.DataFrame:
    """Load closed full-trade rows from every strategy DB in *trades_dir*."""
    paths = sorted(p for p in trades_dir.glob("trades_*.db") if p.is_file())
    if strategy:
        paths = [p for p in paths if p.stem.removeprefix("trades_") == strategy]

    frames: list[pd.DataFrame] = []
    for path in paths:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=2.0)
        try:
            frame = pd.read_sql_query(
                "SELECT * FROM trades WHERE partial_sequence = 0 AND exit_time IS NOT NULL",
                con,
            )
        except pd.errors.DatabaseError:
            logger.warning(f"SkipDB path={path.name} | reason=no_trades_table")
            continue
        finally:
            con.close()
        if not frame.empty:
            frames.append(frame)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def prepare_trades(raw: pd.DataFrame, initial_balance: float) -> pd.DataFrame:
    """Add timestamps, PnL, equity-before-trade, ReturnPct, Duration. Sorted by exit time."""
    df = raw.copy()
    df["EntryTime"] = pd.to_datetime(df["entry_date"] + " " + df["entry_time"])
    df["ExitTime"] = pd.to_datetime(df["exit_date"] + " " + df["exit_time"])
    df["PnL"] = df["net_pnl"].fillna(0.0) + df["swap"].fillna(0.0)
    df = df.sort_values("ExitTime", kind="stable").reset_index(drop=True)

    equity_after = initial_balance + df["PnL"].cumsum()
    equity_before = equity_after.shift(fill_value=initial_balance) - 0.0
    df["ReturnPct"] = df["PnL"] / equity_before
    df["Duration"] = df["ExitTime"] - df["EntryTime"]
    return df


# ── Equity curve ──────────────────────────────────────────────────────────────


def daily_equity_curve(trades: pd.DataFrame, initial_balance: float) -> pd.Series:
    """Business-day equity curve, forward-filled between exits."""
    exit_days = pd.DatetimeIndex(trades["ExitTime"].dt.normalize()) + pd.offsets.BDay(0)
    daily_pnl = trades["PnL"].groupby(exit_days).sum().sort_index()
    equity = initial_balance + daily_pnl.cumsum()

    seed = equity.index[0] - pd.offsets.BDay(1)
    rng = pd.bdate_range(start=seed, end=equity.index[-1])
    curve = pd.Series(np.nan, index=rng)
    curve.loc[seed] = initial_balance
    curve.loc[equity.index] = equity.to_numpy()
    return curve.ffill()


def drawdown_durations(dd: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Per-drawdown-period (duration, peak depth). Index = last day of each period."""
    groups = (dd == 0).cumsum()
    durations: dict[pd.Timestamp, pd.Timedelta] = {}
    peaks: dict[pd.Timestamp, float] = {}
    for _, grp in dd.groupby(groups):
        if len(grp) < 2 or grp.max() <= 0:
            continue
        durations[grp.index[-1]] = grp.index[-1] - grp.index[0]
        peaks[grp.index[-1]] = float(grp.max())
    return pd.Series(durations, dtype="timedelta64[ns]"), pd.Series(peaks, dtype=float)


def geometric_mean(returns: pd.Series) -> float:
    r = returns.fillna(0) + 1
    if np.any(r <= 0):
        return 0.0
    return float(np.exp(np.log(r).sum() / (len(r) or np.nan)) - 1)


def exposure_pct(trades: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Share of [start, end] with >= 1 open position (overlaps merged)."""
    total = (end - start).total_seconds()
    if total <= 0:
        return float("nan")
    covered = 0.0
    cur_s: pd.Timestamp | None = None
    cur_e: pd.Timestamp | None = None
    for s, e in trades.sort_values("EntryTime")[["EntryTime", "ExitTime"]].itertuples(index=False):
        if cur_e is None or s > cur_e:
            if cur_s is not None and cur_e is not None:
                covered += (cur_e - cur_s).total_seconds()
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_s is not None and cur_e is not None:
        covered += (cur_e - cur_s).total_seconds()
    return covered / total * 100


# ── Stats ─────────────────────────────────────────────────────────────────────


def compute_stats(trades: pd.DataFrame, curve: pd.Series, initial_balance: float, risk_free_rate: float) -> pd.Series:
    equity = curve.to_numpy()
    dd = 1 - curve / curve.cummax()
    dd_dur, dd_peaks = drawdown_durations(dd)

    pl = trades["PnL"]
    returns = trades["ReturnPct"]
    n_trades = len(trades)

    start = trades["EntryTime"].min()
    end = trades["ExitTime"].max()
    duration = end - start

    day_returns = curve.pct_change().dropna()
    gmean_day = geometric_mean(day_returns)
    ann_return = (1 + gmean_day) ** TRADING_DAYS - 1
    ann_vol = (
        np.sqrt(
            (day_returns.var(ddof=1) + (1 + gmean_day) ** 2) ** TRADING_DAYS - (1 + gmean_day) ** (2 * TRADING_DAYS)
        )
        if len(day_returns) > 1
        else np.nan
    )

    years = duration.total_seconds() / (365.25 * 86400)
    cagr = ((equity[-1] / initial_balance) ** (1 / years) - 1) * 100 if years > 0 else np.nan

    max_dd = -float(np.nan_to_num(dd.max()))
    downside = (
        np.sqrt(np.mean(day_returns.clip(-np.inf, 0) ** 2)) * np.sqrt(TRADING_DAYS) if len(day_returns) else np.nan
    )

    win_rate = (pl > 0).mean()
    avg_win = pl[pl > 0].mean()
    avg_loss = -pl[pl < 0].mean()
    gross_win = pl[pl > 0].sum()
    gross_loss = abs(pl[pl < 0].sum())

    s = pd.Series(dtype=object)
    s.loc["Start"] = start
    s.loc["End"] = end
    s.loc["Duration"] = duration
    s.loc["Exposure Time [%]"] = exposure_pct(trades, start, end)
    s.loc["Equity Initial [$]"] = initial_balance
    s.loc["Equity Final [$]"] = equity[-1]
    s.loc["Equity Peak [$]"] = equity.max()
    s.loc["Commissions [$]"] = trades["commission"].fillna(0.0).sum()
    s.loc["Swap [$]"] = trades["swap"].fillna(0.0).sum()
    s.loc["Return [%]"] = (equity[-1] - initial_balance) / initial_balance * 100
    s.loc["Return (Ann.) [%]"] = ann_return * 100
    s.loc["Volatility (Ann.) [%]"] = ann_vol * 100
    s.loc["CAGR [%]"] = cagr
    s.loc["Sharpe Ratio"] = (ann_return * 100 - risk_free_rate * 100) / (ann_vol * 100 or np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        s.loc["Sortino Ratio"] = (ann_return - risk_free_rate) / (downside or np.nan)
    s.loc["Calmar Ratio"] = ann_return / (-max_dd or np.nan)
    s.loc["Max. Drawdown [%]"] = max_dd * 100
    s.loc["Avg. Drawdown [%]"] = -dd_peaks.mean() * 100 if len(dd_peaks) else 0.0
    s.loc["Max. Drawdown Duration"] = dd_dur.max() if len(dd_dur) else pd.Timedelta(0)
    s.loc["Avg. Drawdown Duration"] = dd_dur.mean() if len(dd_dur) else pd.Timedelta(0)
    s.loc["# Trades"] = n_trades
    s.loc["Win Rate [%]"] = win_rate * 100
    s.loc["Best Trade [%]"] = returns.max() * 100
    s.loc["Worst Trade [%]"] = returns.min() * 100
    s.loc["Avg. Trade [%]"] = geometric_mean(returns) * 100
    s.loc["Max. Trade Duration"] = trades["Duration"].max()
    s.loc["Avg. Trade Duration"] = trades["Duration"].mean()
    s.loc["Profit Factor"] = gross_win / (gross_loss or np.nan)
    s.loc["Expectancy [%]"] = returns.mean() * 100
    s.loc["Expectancy [$]"] = pl.mean()
    s.loc["Avg. Win [$]"] = avg_win
    s.loc["Avg. Loss [$]"] = -avg_loss if pd.notna(avg_loss) else np.nan
    s.loc["Avg. RRR"] = trades["rrr"].mean()
    s.loc["SQN"] = np.sqrt(n_trades) * pl.mean() / (pl.std() or np.nan)
    s.loc["Kelly Criterion"] = win_rate - (1 - win_rate) / (avg_win / avg_loss) if avg_loss and avg_win else np.nan
    return s


def per_strategy_table(trades: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for name, grp in trades.groupby("strategy_name"):
        pl = grp["PnL"]
        gross_loss = abs(pl[pl < 0].sum())
        rows.append(
            {
                "strategy": name,
                "trades": len(grp),
                "win_%": (pl > 0).mean() * 100,
                "net_pnl": pl.sum(),
                "expectancy": pl.mean(),
                "profit_factor": pl[pl > 0].sum() / gross_loss if gross_loss else np.nan,
                "avg_rrr": grp["rrr"].mean(),
            }
        )
    return pd.DataFrame(rows).set_index("strategy")


# ── CLI ───────────────────────────────────────────────────────────────────────


def _clean_env_name(env_path: Path) -> str:
    name = env_path.name
    return name.removeprefix(".env.") if name.startswith(".env.") else env_path.stem


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backtesting.py-style stats from live trade DBs.")
    _ = parser.add_argument("--env", required=True, help="environment file")
    _ = parser.add_argument("--strategy", default=None, help="only this strategy")
    _ = parser.add_argument("--risk-free-rate", type=float, default=0.0, help="annual, e.g. 0.04")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    env_path = resolve_env_path(args.env)
    if env_path is None:
        logger.critical(f"TradeStatsFail err=environment file '{args.env}' not found")
        return 1

    load_env_file(str(env_path), strict=True, override_existing=False)
    profile_env = os.environ.get("RISK_PROFILE")
    if not profile_env:
        logger.critical("TradeStatsFail err=RISK_PROFILE not set in env file")
        return 1
    profile_path = resolve_env_path(profile_env) or Path(profile_env).expanduser()
    profile = load_profile(profile_path)
    initial_balance = float(profile.account.initial_balance)

    trades_dir = PROJECT_ROOT / "logs" / _clean_env_name(env_path) / "trades"
    raw = load_trades(trades_dir, args.strategy)
    if raw.empty:
        logger.critical(f"TradeStatsFail err=no closed trades in {trades_dir}")
        return 1

    trades = prepare_trades(raw, initial_balance)
    curve = daily_equity_curve(trades, initial_balance)
    stats = compute_stats(trades, curve, initial_balance, args.risk_free_rate)

    with pd.option_context("display.max_colwidth", 40, "display.max_rows", len(stats), "display.precision", 4):
        print(f"Account: {profile.account.type} | trades dir: {trades_dir}")
        print(stats.to_string())
        if trades["strategy_name"].nunique() > 1:
            print("\nPer strategy:")
            print(per_strategy_table(trades).to_string(float_format=lambda x: f"{x:,.2f}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

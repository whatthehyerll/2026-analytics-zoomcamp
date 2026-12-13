
import os

import pandas as pd

import config as cfg
from src.data_loader import load_data
from src.features import build_monthly_table
from src.modeling import add_split, fit_final_and_predict
from src.simulation_daily import (
    build_decision_calendar,
    build_execution_schedule,
    build_target_weights,
    run_daily_accounting,
    calculate_daily_metrics,
)


def build_contribution_plan(calendar, prices):
    """Create monthly contributions, including the corrected D strategy trigger."""
    plan = calendar[["ym", "decision_date"]].copy()

    benchmark = prices.loc[
        prices["Ticker"] == cfg.BENCHMARK,
        ["Date", "Close"],
    ].copy()

    benchmark["Date"] = pd.to_datetime(benchmark["Date"]).astype("datetime64[ns]")
    plan["decision_date"] = pd.to_datetime(plan["decision_date"]).astype("datetime64[ns]")
    benchmark = benchmark.sort_values("Date")
    benchmark["drawdown"] = (
        benchmark["Close"] / benchmark["Close"].cummax() - 1
    )

    plan = pd.merge_asof(
        plan.sort_values("decision_date"),
        benchmark[["Date", "drawdown"]].sort_values("Date"),
        left_on="decision_date",
        right_on="Date",
        direction="backward",
    )

    plan["contribution"] = cfg.MONTHLY_CONTRIBUTION
    plan.loc[
        plan["drawdown"] <= cfg.DRAWDOWN_TRIGGER,
        "contribution",
    ] *= cfg.DRAWDOWN_MULTIPLIER

    return plan[["ym", "decision_date", "drawdown", "contribution"]]


def main():
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    print("========== 1. LOAD DATA ==========")
    prices, macro = load_data("file", cfg)

    print("\n========== 2. BUILD FEATURES ==========")
    monthly, fs = build_monthly_table(prices, macro, cfg)
    monthly = add_split(monthly, cfg.TRAIN_END, cfg.VALID_END)

    features = fs["FEATURES"]
    print("Monthly rows:", len(monthly))
    print("Features:", len(features))

    print("\n========== 3. FIT LOCKED MODEL ==========")
    model, monthly = fit_final_and_predict(
        monthly,
        features,
        cfg,
        kind="RandomForest",
        depth=4,
    )

    print("Model: RandomForest")
    print("Max depth: 4")
    print("Threshold:", cfg.PROBA_THRESHOLD)

    print("\n========== 4. BUILD TEST CALENDAR ==========")
    test_monthly = monthly[
        monthly["split"] == "test"
    ].copy()

    calendar = build_decision_calendar(test_monthly)

    test_prices = prices[
    pd.to_datetime(prices["Date"])
    >= calendar["decision_date"].min()
    ].copy()

    execution_schedule = build_execution_schedule(
        test_monthly,
        prices,
        calendar,
    )

    print("Test months:", len(calendar))
    print("Execution rows:", len(execution_schedule))
    print(
        "Missing execution dates:",
        execution_schedule["execution_date"].isna().sum(),
    )

    print("\n========== 5. CONTRIBUTION PLAN ==========")
    contribution_plan = build_contribution_plan(calendar, prices)

    print(
        contribution_plan[
            contribution_plan["contribution"]
            > cfg.MONTHLY_CONTRIBUTION
        ].to_string(index=False)
    )

    print("\n========== 6. RUN DAILY STRATEGIES ==========")
    strategies = ["A", "B", "C0", "C", "C_EXCL", "D"]

    summaries = []
    histories = {}
    trades = {}

    for strategy in strategies:
        print(f"\nRunning strategy {strategy}...")

        weights = build_target_weights(
            test_monthly,
            cfg,
            strategy,
        )

        contributions = contribution_plan[["ym", "contribution"]].copy()

        if strategy != "D":
            contributions["contribution"] = cfg.MONTHLY_CONTRIBUTION

        history, trade_log = run_daily_accounting(
            prices=test_prices,
            decision_calendar=calendar,
            execution_schedule=execution_schedule,
            target_weights=weights,
            contributions=contributions,
            fee_rate=cfg.FEE_RATE,
        )

        metrics = calculate_daily_metrics(history)
        metrics["strategy"] = strategy
        metrics["trades"] = len(trade_log)

        summaries.append(metrics)
        histories[strategy] = history
        trades[strategy] = trade_log

        print(
            f"Final value: €{metrics['final_value']:,.2f}"
            f" | TWR CAGR: {metrics['TWR_CAGR']:.2%}"
            f" | MDD: {metrics['MDD']:.2%}"
            f" | IRR: {metrics['IRR']:.2%}"
        )

    summary = pd.DataFrame(summaries)

    columns = [
        "strategy",
        "total_invested",
        "final_value",
        "profit",
        "profit_multiple",
        "TWR",
        "TWR_CAGR",
        "MDD",
        "IRR",
        "trades",
    ]

    summary = summary[columns]

    print("\n========== FINAL DAILY BACKTEST ==========")
    print(summary.round(4).to_string(index=False))

    print("\n========== 7. SAVE OUTPUTS ==========")

    summary.to_csv(
        f"{cfg.OUTPUT_DIR}/daily_strategy_summary.csv",
        index=False,
    )

    contribution_plan.to_csv(
        f"{cfg.OUTPUT_DIR}/daily_contribution_plan.csv",
        index=False,
    )

    for strategy in strategies:
        histories[strategy].to_csv(
            f"{cfg.OUTPUT_DIR}/daily_history_{strategy}.csv"
        )

        trades[strategy].to_csv(
            f"{cfg.OUTPUT_DIR}/daily_trades_{strategy}.csv",
            index=False,
        )

    print("Daily backtest outputs saved to:", cfg.OUTPUT_DIR)


if __name__ == "__main__":
    main()

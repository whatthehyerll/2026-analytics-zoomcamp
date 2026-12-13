
"""
Daily execution engine for buy-only monthly investing.

Signals are generated from monthly features.
Portfolio decisions are made only after all monthly signals are available.
Orders are executed at each asset's next available trading-day close.
"""

import pandas as pd


def build_decision_calendar(monthly: pd.DataFrame) -> pd.DataFrame:
    """
    Build one common portfolio decision date per month.

    Each asset may have a different first trading day in a month.
    The portfolio decision date is therefore the latest signal date
    among the assets available in that month.

    Returns:
        DataFrame with:
            ym
            decision_date
            signal_rows
    """
    required = {"ym", "Date", "Ticker"}
    missing = required - set(monthly.columns)

    if missing:
        raise ValueError(
            f"Monthly table is missing required columns: {sorted(missing)}"
        )

    data = monthly.copy()
    data["Date"] = pd.to_datetime(data["Date"])

    calendar = (
        data.groupby("ym")
        .agg(
            decision_date=("Date", "max"),
            signal_rows=("Ticker", "count"),
        )
        .reset_index()
        .sort_values("decision_date")
        .reset_index(drop=True)
    )

    if calendar["ym"].duplicated().any():
        raise ValueError("Duplicate months found in decision calendar.")

    return calendar


def build_execution_schedule(
    monthly: pd.DataFrame,
    prices: pd.DataFrame,
    decision_calendar: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Find the first available trading day after the common
    portfolio decision date for each asset.

    Execution is assumed at the next available daily Close.
    """
    required_monthly = {"ym", "Date", "Ticker"}
    required_prices = {"Date", "Ticker", "Close"}

    missing_monthly = required_monthly - set(monthly.columns)
    missing_prices = required_prices - set(prices.columns)

    if missing_monthly:
        raise ValueError(
            f"Monthly table is missing: {sorted(missing_monthly)}"
        )

    if missing_prices:
        raise ValueError(
            f"Prices table is missing: {sorted(missing_prices)}"
        )

    signals = monthly[["ym", "Date", "Ticker"]].copy()
    signals["Date"] = pd.to_datetime(signals["Date"])
    signals = signals.rename(columns={"Date": "signal_date"})

    if decision_calendar is None:
        decision_calendar = build_decision_calendar(monthly)

    signals = signals.merge(
        decision_calendar[["ym", "decision_date"]],
        on="ym",
        how="left",
        validate="many_to_one",
    )

    daily = prices[["Date", "Ticker", "Close"]].copy()
    daily["Date"] = pd.to_datetime(daily["Date"])
    daily = daily.sort_values(["Ticker", "Date"])

    schedules = []

    for ticker, group in signals.groupby("Ticker"):
        ticker_prices = daily[daily["Ticker"] == ticker].sort_values("Date")

        if ticker_prices.empty:
            group = group.copy()
            group["execution_date"] = pd.NaT
            group["execution_price"] = float("nan")
            schedules.append(group)
            continue

        dates = ticker_prices["Date"].to_numpy()
        close = ticker_prices["Close"].to_numpy()

        execution_dates = []
        execution_prices = []

        for decision_date in group["decision_date"]:
            idx = dates.searchsorted(
                decision_date.to_datetime64(),
                side="right",
            )

            if idx >= len(dates):
                execution_dates.append(pd.NaT)
                execution_prices.append(float("nan"))
            else:
                execution_dates.append(dates[idx])
                execution_prices.append(float(close[idx]))

        group = group.copy()
        group["execution_date"] = execution_dates
        group["execution_price"] = execution_prices
        schedules.append(group)

    result = pd.concat(schedules, ignore_index=True)
    result["execution_date"] = pd.to_datetime(result["execution_date"])

    return result.sort_values(
        ["ym", "Ticker"]
    ).reset_index(drop=True)


def build_target_weights(
    monthly: pd.DataFrame,
    cfg,
    strategy: str,
) -> pd.DataFrame:
    """
    Build monthly target portfolio weights.

        Supported strategies:
        A       : Passive benchmark
        B       : Equal-weight core
        C0      : 70% core + 30% equal-weight satellites
        C       : 70% core + 30% ML-selected satellites
        C_EXCL  : ML-selected satellites excluding NVDA and META
        D       : Same allocation as C; higher contribution handled separately

    Returns:
        DataFrame with ym, Ticker, target_weight.
    """
    valid_strategies = {"A", "B", "C0", "C", "C_EXCL", "D"}

    if strategy not in valid_strategies:
        raise ValueError(
            f"Unknown strategy: {strategy}. "
            f"Choose from {sorted(valid_strategies)}"
        )

    required = {"ym", "Ticker"}
    if strategy in {"C", "C_EXCL", "D"}:
        required.add("proba")

    missing = required - set(monthly.columns)
    if missing:
        raise ValueError(
            f"Monthly table is missing: {sorted(missing)}"
        )

    records = []

    for ym, group in monthly.groupby("ym"):
        available = set(group["Ticker"])

        weights = {ticker: 0.0 for ticker in available}

        if strategy == "A":
            if cfg.BENCHMARK in available:
                weights[cfg.BENCHMARK] = 1.0

        elif strategy == "B":
            core = [t for t in cfg.CORE if t in available]
            if core:
                for ticker in core:
                    weights[ticker] = 1.0 / len(core)

        else:
            core = [t for t in cfg.CORE if t in available]
            excluded_tickers = {"NVDA", "META"} if strategy == "C_EXCL" else set()
            satellites = [
                t for t in cfg.SATELLITE
                if t in available and t not in excluded_tickers
            ]

            core_share = cfg.CORE_SHARE
            satellite_share = 1.0 - core_share

            if core:
                for ticker in core:
                    weights[ticker] += core_share / len(core)
            else:
                satellite_share = 1.0

            if strategy == "C0":
                if satellites:
                    for ticker in satellites:
                        weights[ticker] += satellite_share / len(satellites)
                elif core:
                    for ticker in core:
                        weights[ticker] += satellite_share / len(core)

            else:
                candidates = group[
                    group["Ticker"].isin(satellites)
                    & group["proba"].notna()
                    & (group["proba"] >= cfg.PROBA_THRESHOLD)
                ]

                picks = (
                    candidates.nlargest(cfg.TOP_K, "proba")["Ticker"].tolist()
                )

                if picks:
                    allocation = satellite_share / cfg.TOP_K

                    for ticker in picks:
                        weights[ticker] += allocation

                    unused = satellite_share - allocation * len(picks)
                else:
                    unused = satellite_share

                fallback = cfg.BENCHMARK

                if fallback in available:
                    weights[fallback] += unused
                elif core:
                    for ticker in core:
                        weights[ticker] += unused / len(core)

        total = sum(weights.values())

        if total > 0:
            weights = {
                ticker: weight / total
                for ticker, weight in weights.items()
            }

        for ticker, weight in weights.items():
            records.append({
                "ym": ym,
                "Ticker": ticker,
                "target_weight": weight,
            })

    return pd.DataFrame(records).sort_values(
        ["ym", "Ticker"]
    ).reset_index(drop=True)


def run_daily_accounting(
    prices: pd.DataFrame,
    decision_calendar: pd.DataFrame,
    execution_schedule: pd.DataFrame,
    target_weights: pd.DataFrame,
    contributions: pd.DataFrame,
    fee_rate: float = 0.0,
):
    """
    Simulate daily portfolio accounting.

    Rules:
    - Contributions are deposited on each portfolio decision date.
    - Orders are executed at each asset's next available trading-day close.
    - Uninvested cash remains in the account.
    - Transaction fees are included in each order's allocated budget.
    - Portfolio value is marked to market using daily adjusted Close prices.

    Required columns:
        prices:
            Date, Ticker, Close

        decision_calendar:
            ym, decision_date

        execution_schedule:
            ym, Ticker, execution_date

        target_weights:
            ym, Ticker, target_weight

        contributions:
            ym, contribution

    Returns:
        daily_history, trade_log
    """

    # ---------------------------------------------------------
    # 1. Validate inputs
    # ---------------------------------------------------------
    required_prices = {"Date", "Ticker", "Close"}
    required_calendar = {"ym", "decision_date"}
    required_schedule = {"ym", "Ticker", "execution_date"}
    required_weights = {"ym", "Ticker", "target_weight"}
    required_contributions = {"ym", "contribution"}

    checks = [
        (prices, required_prices, "prices"),
        (decision_calendar, required_calendar, "decision_calendar"),
        (execution_schedule, required_schedule, "execution_schedule"),
        (target_weights, required_weights, "target_weights"),
        (contributions, required_contributions, "contributions"),
    ]

    for frame, required, name in checks:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                f"{name} is missing columns: {sorted(missing)}"
            )

    # ---------------------------------------------------------
    # 2. Prepare daily prices
    # ---------------------------------------------------------
    daily = prices[["Date", "Ticker", "Close"]].copy()
    daily["Date"] = pd.to_datetime(daily["Date"])
    daily = daily.sort_values(["Date", "Ticker"])

    if daily.duplicated(["Date", "Ticker"]).any():
        raise ValueError("Duplicate Date-Ticker prices found.")

    if daily["Close"].isna().any() or (daily["Close"] <= 0).any():
        raise ValueError("Prices contain missing or non-positive Close values.")

    price_matrix = (
        daily.pivot(index="Date", columns="Ticker", values="Close")
        .sort_index()
        .ffill()
    )

    dates = price_matrix.index
    tickers = price_matrix.columns.tolist()

    # ---------------------------------------------------------
    # 3. Prepare monthly contribution and decision events
    # ---------------------------------------------------------
    calendar = decision_calendar[["ym", "decision_date"]].copy()
    calendar["decision_date"] = pd.to_datetime(calendar["decision_date"])

    cash_plan = contributions[["ym", "contribution"]].copy()

    if cash_plan["ym"].duplicated().any():
        raise ValueError("Duplicate months in contribution schedule.")

    if (cash_plan["contribution"] < 0).any():
        raise ValueError("Contributions cannot be negative.")

    deposits = calendar.merge(
        cash_plan,
        on="ym",
        how="inner",
        validate="one_to_one",
    )

    deposit_events = {
        date: group["contribution"].sum()
        for date, group in deposits.groupby("decision_date")
    }

    # ---------------------------------------------------------
    # 4. Prepare orders
    # ---------------------------------------------------------
    weights = target_weights[
        ["ym", "Ticker", "target_weight"]
    ].copy()

    schedule = execution_schedule[
        ["ym", "Ticker", "execution_date"]
    ].copy()

    if weights.duplicated(["ym", "Ticker"]).any():
        raise ValueError("Duplicate target weights for a month and ticker.")

    if schedule.duplicated(["ym", "Ticker"]).any():
        raise ValueError("Duplicate execution schedule for a month and ticker.")

    orders = weights.merge(
        schedule,
        on=["ym", "Ticker"],
        how="left",
        validate="one_to_one",
    )

    orders = orders.merge(
        cash_plan,
        on="ym",
        how="left",
        validate="many_to_one",
    )

    if orders["contribution"].isna().any():
        raise ValueError("Missing contribution amount for one or more orders.")

    if (orders["target_weight"] < 0).any():
        raise ValueError("Target weights cannot be negative.")

    monthly_weight_sums = weights.groupby("ym")["target_weight"].sum()

    if (monthly_weight_sums > 1 + 1e-8).any():
        raise ValueError("Monthly target weights exceed 100%.")

    orders["order_budget"] = (
        orders["contribution"] * orders["target_weight"]
    )

    # Ignore zero-weight orders.
    orders = orders[orders["order_budget"] > 0].copy()

    # Group orders by execution date.
    execution_events = {
        date: group
        for date, group in orders.dropna(
            subset=["execution_date"]
        ).groupby("execution_date")
    }

    # ---------------------------------------------------------
    # 5. Daily accounting
    # ---------------------------------------------------------
    cash = 0.0
    holdings = {ticker: 0.0 for ticker in tickers}
    total_contributions = 0.0

    history = []
    trade_records = []

    for date in dates:

        # A. Deposit monthly contribution.
        deposit = float(deposit_events.get(date, 0.0))

        cash += deposit
        total_contributions += deposit

        # B. Execute orders scheduled for this date.
        todays_orders = execution_events.get(date)

        if todays_orders is not None:

            for order in todays_orders.itertuples(index=False):

                ticker = order.Ticker
                budget = float(order.order_budget)

                if ticker not in holdings:
                    raise ValueError(
                        f"Ticker {ticker} is missing from price data."
                    )

                execution_price = price_matrix.at[date, ticker]

                # If no price is available, retain the allocated cash.
                if pd.isna(execution_price):
                    continue

                if budget > cash + 1e-8:
                    raise ValueError(
                        f"Insufficient cash on {date} for {ticker}: "
                        f"required {budget:.2f}, available {cash:.2f}"
                    )

                fee = budget * fee_rate
                invested_amount = budget - fee
                units = invested_amount / float(execution_price)

                cash -= budget
                holdings[ticker] += units

                trade_records.append({
                    "Date": date,
                    "ym": order.ym,
                    "Ticker": ticker,
                    "execution_price": float(execution_price),
                    "budget": budget,
                    "fee": fee,
                    "invested_amount": invested_amount,
                    "units_bought": units,
                    "target_weight": float(order.target_weight),
                })

        # C. Mark holdings to market.
        positions = pd.Series(holdings)

        available_prices = price_matrix.loc[date]

        stock_value = float(
            sum(
                holdings[ticker] * available_prices[ticker]
                for ticker in tickers
                if pd.notna(available_prices[ticker])
            )
        )

        portfolio_value = cash + stock_value

        history.append({
            "Date": date,
            "cash": cash,
            "stock_value": stock_value,
            "portfolio_value": portfolio_value,
            "total_contributions": total_contributions,
            "holdings_count": sum(
                units > 0 for units in holdings.values()
            ),
        })

    daily_history = pd.DataFrame(history).set_index("Date")

    trade_log = pd.DataFrame(trade_records)

    return daily_history, trade_log


def calculate_daily_metrics(history: pd.DataFrame) -> dict:
    """
    Calculate performance metrics from daily portfolio history.

    External cash flows are removed from daily returns for TWR.
    IRR uses actual contribution dates and the final portfolio value.
    """

    required = {
        "cash",
        "stock_value",
        "portfolio_value",
        "total_contributions",
    }

    missing = required - set(history.columns)
    if missing:
        raise ValueError(f"History is missing columns: {sorted(missing)}")

    h = history.copy().sort_index()
    h.index = pd.to_datetime(h.index)

    if h.empty:
        raise ValueError("History is empty.")

    if h.index.has_duplicates:
        raise ValueError("Duplicate dates found in history.")

    values = h["portfolio_value"].astype(float)
    contributions = h["total_contributions"].astype(float)

    if (values < -1e-8).any():
        raise ValueError("Negative portfolio values found.")

    # ---------------------------------------------------------
    # 1. Daily external cash flows
    # ---------------------------------------------------------
    flows = contributions.diff()
    flows.iloc[0] = contributions.iloc[0]

    if (flows < -1e-8).any():
        raise ValueError("Negative contribution changes found.")

    # ---------------------------------------------------------
    # 2. Time-weighted returns
    # ---------------------------------------------------------
    previous_value = values.shift(1)

    daily_returns = pd.Series(0.0, index=h.index)

    valid = previous_value > 0

    daily_returns.loc[valid] = (
        values.loc[valid] - flows.loc[valid]
    ) / previous_value.loc[valid] - 1

    # First observation establishes the initial account value.
    daily_returns.iloc[0] = 0.0

    if (daily_returns < -1 - 1e-8).any():
        raise ValueError("Invalid daily return below -100%.")

    twr_index = (1 + daily_returns).cumprod()

    # ---------------------------------------------------------
    # 3. TWR CAGR and maximum drawdown
    # ---------------------------------------------------------
    elapsed_days = (
        h.index[-1] - h.index[0]
    ).total_seconds() / 86400

    years = elapsed_days / 365.25

    if years <= 0:
        twr_cagr = float("nan")
    else:
        twr_cagr = twr_index.iloc[-1] ** (1 / years) - 1

    drawdown = twr_index / twr_index.cummax() - 1
    max_drawdown = drawdown.min()

    # ---------------------------------------------------------
    # 4. XIRR using actual cash-flow dates
    # ---------------------------------------------------------
    dated_flows = -flows.copy()

    # Terminal liquidation value.
    dated_flows.iloc[-1] += values.iloc[-1]

    day_fractions = (
        (h.index - h.index[0]).total_seconds() / 86400 / 365.25
    )

    cash_flow_values = dated_flows.to_numpy(dtype=float)
    years_from_start = day_fractions.to_numpy(dtype=float)

    def npv(rate):
        return sum(
            cf / (1 + rate) ** t
            for cf, t in zip(cash_flow_values, years_from_start)
        )

    xirr = float("nan")

    if (cash_flow_values < 0).any() and (cash_flow_values > 0).any():

        low = -0.9999
        high = 1.0

        while npv(low) * npv(high) > 0 and high < 1_000_000:
            high = high * 2 + 1

        if npv(low) * npv(high) <= 0:
            for _ in range(250):
                mid = (low + high) / 2

                if npv(low) * npv(mid) <= 0:
                    high = mid
                else:
                    low = mid

            xirr = (low + high) / 2

    # ---------------------------------------------------------
    # 5. Summary
    # ---------------------------------------------------------
    total_invested = float(contributions.iloc[-1])
    final_value = float(values.iloc[-1])

    return {
        "start_date": h.index[0],
        "end_date": h.index[-1],
        "days": len(h),
        "total_invested": total_invested,
        "final_value": final_value,
        "profit": final_value - total_invested,
        "profit_multiple": (
            final_value / total_invested
            if total_invested > 0 else float("nan")
        ),
        "TWR": float(twr_index.iloc[-1] - 1),
        "TWR_CAGR": float(twr_cagr),
        "MDD": float(max_drawdown),
        "IRR": float(xirr),
    }

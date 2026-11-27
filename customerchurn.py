"""
Project 03: Customer Churn / Sales Trend Analysis
-------------------------------------------------
Runs end-to-end analysis on a simulated e-commerce sales dataset (using a
fixed seed for reproducibility):
1. Data generation & quality checks (shape, dtypes, missing values, duplicates)
2. Date feature engineering (month, weekday, quarter, year_month)
3. Monthly revenue & Month-over-Month (MoM) growth + chart marking best/worst months
4. Category comparison (groupby sum/mean/count + month x category pivot table)
5. Customer spend & Pareto / Top 10% revenue share
6. Data-backed business recommendations + one-page business brief export
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_ecommerce_data(n_orders: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic simulated e-commerce orders dataset."""
    rng = np.random.default_rng(seed)

    start_date = pd.Timestamp("2025-01-01")
    day_offsets = rng.integers(0, 365, size=n_orders)
    order_dates = start_date + pd.to_timedelta(day_offsets, unit="D")

    # Skewed customer base so high-value repeat buyers naturally emerge
    customer_ids = rng.integers(1, 351, size=n_orders)

    categories = ["Electronics", "Fashion", "Home", "Books"]
    category_probs = [0.32, 0.33, 0.20, 0.15]
    chosen_categories = rng.choice(categories, size=n_orders, p=category_probs)

    # Base order amounts by category + seasonal uplift in Q4 (Nov-Dec) and mid-year promo
    base_scale = {
        "Electronics": 1400.0,
        "Fashion": 750.0,
        "Home": 900.0,
        "Books": 350.0,
    }
    amounts = np.empty(n_orders, dtype=float)
    for idx, (dt, cat) in enumerate(zip(order_dates, chosen_categories)):
        seasonal_mult = 1.0
        if dt.month in (11, 12):
            seasonal_mult = 1.35
        elif dt.month in (6, 7):
            seasonal_mult = 1.12
        elif dt.month == 2:
            seasonal_mult = 0.85

        raw_val = rng.gamma(shape=2.0, scale=base_scale[cat] * seasonal_mult)
        amounts[idx] = round(float(raw_val), 2)

    df = pd.DataFrame(
        {
            "order_id": np.arange(10001, 10001 + n_orders),
            "order_date": pd.to_datetime(order_dates),
            "customer_id": customer_ids,
            "category": chosen_categories,
            "amount": amounts,
        }
    )

    # Shuffle slightly so dates aren't strictly sorted beforehand
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def inspect_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Check shape, types, missing values, and duplicates."""
    print("=" * 65)
    print("1. DATA QUALITY & STRUCTURE CHECK")
    print("=" * 65)
    print(f"Shape (rows, columns): {df.shape}")
    print("\nData Types:\n", df.dtypes)
    print("\nMissing Values:\n", df.isna().sum())

    dup_count = int(df.duplicated().sum())
    print(f"\nExact duplicate rows found: {dup_count}")
    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)

    return df


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add month, weekday, and quarter columns from order_date."""
    out = df.copy()
    out["order_date"] = pd.to_datetime(out["order_date"])
    out["year_month"] = out["order_date"].dt.to_period("M")
    out["month"] = out["order_date"].dt.month
    out["month_name"] = out["order_date"].dt.strftime("%b")
    out["weekday"] = out["order_date"].dt.day_name()
    out["quarter"] = out["order_date"].dt.quarter
    return out


def analyze_monthly_trends(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Compute monthly revenue, MoM growth, best/worst months, and plot chart."""
    print("\n" + "=" * 65)
    print("2. MONTHLY REVENUE & MONTH-OVER-MONTH (MoM) GROWTH")
    print("=" * 65)

    monthly = (
        df.groupby("year_month", observed=False)["amount"]
        .sum()
        .sort_index()
        .to_frame(name="revenue")
    )
    monthly["mom_growth_pct"] = (monthly["revenue"].pct_change() * 100).round(2)

    print(monthly.to_string())

    best_period = monthly["revenue"].idxmax()
    worst_period = monthly["revenue"].idxmin()
    best_val = float(monthly.loc[best_period, "revenue"])
    worst_val = float(monthly.loc[worst_period, "revenue"])

    print(f"\nBest Month : {best_period} (Revenue: {best_val:,.2f})")
    print(f"Worst Month: {worst_period} (Revenue: {worst_val:,.2f})")

    # Plot monthly revenue trend and mark best & worst months
    labels = [str(p) for p in monthly.index]
    x_pos = np.arange(len(labels))
    y_vals = monthly["revenue"].to_numpy(dtype=float)

    best_idx = int(np.argmax(y_vals))
    worst_idx = int(np.argmin(y_vals))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(x_pos, y_vals, marker="o", linewidth=2.2, color="#1f4e79", label="Monthly Revenue")

    # Highlight best and worst months
    ax.scatter(
        [x_pos[best_idx]],
        [y_vals[best_idx]],
        color="#1b7837",
        s=110,
        zorder=5,
        label=f"Best Month ({labels[best_idx]}: {y_vals[best_idx]:,.0f})",
    )
    ax.scatter(
        [x_pos[worst_idx]],
        [y_vals[worst_idx]],
        color="#b2182b",
        s=110,
        zorder=5,
        label=f"Worst Month ({labels[worst_idx]}: {y_vals[worst_idx]:,.0f})",
    )

    ax.annotate(
        f"Best: {labels[best_idx]}\n{y_vals[best_idx]:,.0f}",
        xy=(x_pos[best_idx], y_vals[best_idx]),
        xytext=(0, 12),
        textcoords="offset points",
        ha="center",
        fontsize=9,
        fontweight="bold",
        color="#1b7837",
    )
    ax.annotate(
        f"Worst: {labels[worst_idx]}\n{y_vals[worst_idx]:,.0f}",
        xy=(x_pos[worst_idx], y_vals[worst_idx]),
        xytext=(0, -24),
        textcoords="offset points",
        ha="center",
        fontsize=9,
        fontweight="bold",
        color="#b2182b",
    )

    ax.set_title("Monthly E-Commerce Revenue Trend (Best & Worst Months Highlighted)", fontsize=13, pad=12)
    ax.set_xlabel("Month")
    ax.set_ylabel("Total Revenue")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()

    chart_path = output_dir / "monthly_revenue_trend.png"
    plt.savefig(chart_path, dpi=150)
    plt.close(fig)
    print(f"Saved trend chart to: {chart_path}")

    return monthly


def analyze_categories(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare categories via groupby and pivot table (month x category)."""
    print("\n" + "=" * 65)
    print("3. CATEGORY PERFORMANCE (GROUPBY & PIVOT TABLE)")
    print("=" * 65)

    cat_summary = (
        df.groupby("category", observed=False)["amount"]
        .agg(total_revenue="sum", avg_order_value="mean", order_count="count")
        .assign(
            revenue_share_pct=lambda d: (d["total_revenue"] / d["total_revenue"].sum() * 100).round(2),
            avg_order_value=lambda d: d["avg_order_value"].round(2),
            total_revenue=lambda d: d["total_revenue"].round(2),
        )
        .sort_values("total_revenue", ascending=False)
    )
    print("\nCategory Summary:\n", cat_summary.to_string())

    pivot_month_cat = pd.pivot_table(
        df,
        values="amount",
        index="year_month",
        columns="category",
        aggfunc="sum",
        fill_value=0.0,
        observed=False,
    ).sort_index()
    print("\nPivot Table (Month x Category Total Revenue):\n", pivot_month_cat.round(0).to_string())

    return cat_summary, pivot_month_cat


def analyze_customers(df: pd.DataFrame) -> dict[str, float | int]:
    """Compute customer spend and Pareto / Top 10% revenue share."""
    print("\n" + "=" * 65)
    print("4. CUSTOMER SEGMENTATION & PARETO (TOP 10%) ANALYSIS")
    print("=" * 65)

    cust_spend = (
        df.groupby("customer_id", observed=False)["amount"]
        .agg(total_spend="sum", orders="count")
        .sort_values("total_spend", ascending=False)
    )

    total_customers = len(cust_spend)
    top_n = max(1, total_customers // 10)  # Top 10% of customers
    total_rev = float(cust_spend["total_spend"].sum())
    top_rev = float(cust_spend.iloc[:top_n]["total_spend"].sum())
    top_share_pct = round((top_rev / total_rev) * 100, 2)

    print(f"Total active customers : {total_customers}")
    print(f"Top 10% customer count : {top_n}")
    print(f"Top 10% revenue share  : {top_share_pct}% ({top_rev:,.2f} of {total_rev:,.2f})")
    print("\nTop 10 Customers by Spend:\n", cust_spend.head(10).round(2).to_string())

    return {
        "total_customers": total_customers,
        "top_n": top_n,
        "total_revenue": round(total_rev, 2),
        "top_10_revenue": round(top_rev, 2),
        "top_10_share_pct": top_share_pct,
    }


def write_recommendations_and_brief(
    output_dir: Path,
    monthly: pd.DataFrame,
    cat_summary: pd.DataFrame,
    cust_stats: dict[str, float | int],
) -> None:
    """Print three data-backed recommendations and save a one-page business brief."""
    best_month = str(monthly["revenue"].idxmax())
    worst_month = str(monthly["revenue"].idxmin())
    best_rev = float(monthly["revenue"].max())
    worst_rev = float(monthly["revenue"].min())

    top_cat = str(cat_summary.index[0])
    top_cat_share = float(cat_summary.loc[top_cat, "revenue_share_pct"])
    top_cat_aov = float(cat_summary.loc[top_cat, "avg_order_value"])

    second_cat = str(cat_summary.index[1]) if len(cat_summary) > 1 else top_cat
    second_cat_share = float(cat_summary.loc[second_cat, "revenue_share_pct"])

    top_10_pct = cust_stats["top_10_share_pct"]

    rec_1 = (
        f"1. VIP Loyalty & Retention Program: Launch an exclusive loyalty tier and early-access "
        f"perks for the top 10% of customers ({cust_stats['top_n']} buyers), who generate "
        f"{top_10_pct}% of total revenue."
    )
    rec_2 = (
        f"2. Peak-Category Bundling & Stock Readiness: Prioritize inventory and cross-sell bundles "
        f"around {top_cat} ({top_cat_share}% of revenue, avg order {top_cat_aov:,.2f}) and "
        f"{second_cat} ({second_cat_share}% of revenue) ahead of peak demand in {best_month} "
        f"(revenue: {best_rev:,.2f})."
    )
    rec_3 = (
        f"3. Off-Peak & Churn-Prevention Campaigns: Run targeted win-back offers and promotional "
        f"campaigns in slower periods such as {worst_month} (revenue: {worst_rev:,.2f}) to "
        f"smooth revenue dips and re-engage lapsed buyers."
    )

    print("\n" + "=" * 65)
    print("5. ACTIONABLE BUSINESS RECOMMENDATIONS")
    print("=" * 65)
    print(rec_1)
    print(rec_2)
    print(rec_3)

    brief_md = f"""# One-Page Business Brief: E-Commerce Sales & Customer Trend Analysis

## Context
This analysis evaluates simulated e-commerce order data (`n = 2,500` orders across `350` customers and `4` categories: Electronics, Fashion, Home, and Books; **data source: simulated/generated dataset**).

## Key Findings
- **Monthly Trend & Seasonality:** Monthly revenue peaked in **{best_month}** (`{best_rev:,.2f}`) and reached its lowest point in **{worst_month}** (`{worst_rev:,.2f}`), with month-over-month growth fluctuating across seasonal cycles.
- **Category Leaders:** **{top_cat}** leads total revenue with **{top_cat_share}%** share and an average order value of `{top_cat_aov:,.2f}`, followed by **{second_cat}** at **{second_cat_share}%**.
- **Customer Concentration (Pareto Check):** The top **10%** of customers account for **{top_10_pct}%** of total revenue (`{cust_stats['top_10_revenue']:,.2f}` out of `{cust_stats['total_revenue']:,.2f}`).

## Recommendations
- {rec_1}
- {rec_2}
- {rec_3}

## Next Steps
- Validate these patterns on live/production transaction logs and segment customers by recency, frequency, and monetary (RFM) scores to identify early churn signals.
- A/B test promotional timing during low-revenue months and track repeat purchase rate among top-decile customers over the next quarter.
"""

    brief_path = output_dir / "business_brief.md"
    brief_path.write_text(brief_md, encoding="utf-8")
    print(f"\nSaved one-page business brief to: {brief_path}")


def main() -> None:
    output_dir = Path("project_03_outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = generate_ecommerce_data(n_orders=2500, seed=42)
    df = inspect_and_clean(df)
    df = add_date_features(df)

    monthly = analyze_monthly_trends(df, output_dir)
    cat_summary, _ = analyze_categories(df)
    cust_stats = analyze_customers(df)
    write_recommendations_and_brief(output_dir, monthly, cat_summary, cust_stats)


if __name__ == "__main__":
    main()
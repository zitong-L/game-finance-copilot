import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
from io import BytesIO

from dotenv import load_dotenv
load_dotenv()

from modules.llm_client import (
    get_api_key,
    build_financial_context,
    chat as llm_chat,
    generate_management_brief,
)

# ---- Page Config ----
st.set_page_config(page_title="Game Finance Copilot", page_icon="🎮", layout="wide")

# ---- Constants ----
REQUIRED_COLUMNS = [
    "date", "game", "region", "revenue", "dau",
    "paying_users", "marketing_cost", "server_cost", "content_cost",
]


# =============================================================================
# Data Loading
# =============================================================================
@st.cache_data
def load_sample_data() -> pd.DataFrame:
    df = pd.read_csv("data/sample_game_finance.csv", parse_dates=["date"],
                     keep_default_na=False, na_values=[""])
    df.sort_values(["game", "region", "date"], inplace=True)
    return df


def load_uploaded_data(uploaded_file) -> pd.DataFrame:
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file, keep_default_na=False, na_values=[""])
    else:
        df = pd.read_excel(uploaded_file, keep_default_na=False, na_values=[""])

    df.columns = [c.strip().lower() for c in df.columns]

    if "date" not in df.columns:
        candidates = [c for c in df.columns if "date" in c.lower()]
        if candidates:
            df.rename(columns={candidates[0]: "date"}, inplace=True)

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        st.error(f"Missing required columns: **{', '.join(missing)}**\n\n"
                 f"Required: {', '.join(REQUIRED_COLUMNS)}")
        st.stop()

    df = df[REQUIRED_COLUMNS].copy()
    for col in ["revenue", "dau", "paying_users", "marketing_cost", "server_cost", "content_cost"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df.sort_values(["game", "region", "date"], inplace=True)
    return df


# ---- Sidebar ----
st.sidebar.title("🎮 Game Finance Copilot")
st.sidebar.markdown(
    "*AI-powered Financial BP Copilot for Game Operations*  \n"
    "自动完成核心经营指标计算、异常识别与管理层经营分析报告生成。"
)
st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader(
    "📤 上传数据文件 (CSV / Excel)",
    type=["csv", "xlsx", "xls"],
    help="需包含字段: date, game, region, revenue, dau, paying_users, marketing_cost, server_cost, content_cost",
)

if uploaded_file is not None:
    df_raw = load_uploaded_data(uploaded_file)
    st.sidebar.success(f"✅ 已加载上传文件 — {len(df_raw)} 行数据")
else:
    df_raw = load_sample_data()
    st.sidebar.info("ℹ️ 使用示例数据。可上传自有文件替换。")

# API key status
st.sidebar.markdown("---")
api_key = get_api_key()
if api_key:
    st.sidebar.success("🟢 LLM Connected — DeepSeek API")
else:
    st.sidebar.warning("🔴 LLM not connected. Set `DEEPSEEK_API_KEY` environment variable to enable AI features.")

st.sidebar.markdown("---")

games = sorted(df_raw["game"].unique().tolist())
regions = sorted(df_raw["region"].unique().tolist())
date_min = df_raw["date"].min().date()
date_max = df_raw["date"].max().date()

selected_games = st.sidebar.multiselect("🎮 选择游戏", games, default=games)
selected_regions = st.sidebar.multiselect("🌍 选择地区", regions, default=regions)
selected_dates = st.sidebar.date_input(
    "📅 日期范围", value=(date_min, date_max),
    min_value=date_min, max_value=date_max,
)

if isinstance(selected_dates, (list, tuple)):
    if len(selected_dates) == 2:
        start_date, end_date = selected_dates
    elif len(selected_dates) == 1:
        start_date = end_date = selected_dates[0]
    else:
        start_date, end_date = date_min, date_max
else:
    start_date = end_date = selected_dates

# ---- Filter Data ----
df = df_raw[
    (df_raw["game"].isin(selected_games))
    & (df_raw["region"].isin(selected_regions))
    & (df_raw["date"] >= pd.Timestamp(start_date))
    & (df_raw["date"] <= pd.Timestamp(end_date))
].copy()

if df.empty:
    st.warning("No data matches the selected filters.")
    st.stop()


# =============================================================================
# KPI Computation
# =============================================================================
def compute_kpis(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    d["total_cost"] = d["marketing_cost"] + d["server_cost"] + d["content_cost"]
    d["arpu"] = d["revenue"] / d["dau"].replace(0, np.nan)
    d["arppu"] = d["revenue"] / d["paying_users"].replace(0, np.nan)
    d["pay_rate"] = d["paying_users"] / d["dau"].replace(0, np.nan)
    d["gross_margin"] = (d["revenue"] - d["total_cost"]) / d["revenue"].replace(0, np.nan)
    d["marketing_roi"] = (d["revenue"] - d["marketing_cost"]) / d["marketing_cost"].replace(0, np.nan)
    d["revenue_mom"] = d.groupby(["game", "region"])["revenue"].pct_change()
    return d


df = compute_kpis(df)


# =============================================================================
# Anomaly Detection
# =============================================================================
def detect_anomalies(data: pd.DataFrame) -> pd.DataFrame:
    anomalies = []
    for _, row in data.iterrows():
        reasons = []
        if pd.notna(row.get("revenue_mom")) and row["revenue_mom"] < -0.15:
            reasons.append(f"Revenue MoM drop {row['revenue_mom']:.1%}")
        if pd.notna(row.get("marketing_roi")) and row["marketing_roi"] < 2.0:
            reasons.append(f"Marketing ROI low: {row['marketing_roi']:.2f}")
        if pd.notna(row.get("pay_rate")) and row["pay_rate"] < 0.04:
            reasons.append(f"Pay rate low: {row['pay_rate']:.2%}")
        if pd.notna(row.get("gross_margin")) and row["gross_margin"] < 0.3:
            reasons.append(f"Gross margin low: {row['gross_margin']:.1%}")
        if reasons:
            anomalies.append({
                "date": row["date"].strftime("%Y-%m-%d"),
                "game": row["game"],
                "region": row["region"],
                "revenue": row["revenue"],
                "reasons": "; ".join(reasons),
            })
    return pd.DataFrame(anomalies)


anomaly_df = detect_anomalies(df)


# =============================================================================
# Trend Helper
# =============================================================================
def compute_trend(data: pd.DataFrame, group_cols: list, metric: str) -> pd.DataFrame:
    base = ["revenue", "dau", "paying_users", "marketing_cost", "server_cost", "content_cost"]
    grp = data.groupby(["date"] + group_cols, as_index=False)[base].sum()
    grp["total_cost"] = grp["marketing_cost"] + grp["server_cost"] + grp["content_cost"]
    if metric == "arpu":
        grp["_val"] = grp["revenue"] / grp["dau"].replace(0, np.nan)
    elif metric == "arppu":
        grp["_val"] = grp["revenue"] / grp["paying_users"].replace(0, np.nan)
    elif metric == "pay_rate":
        grp["_val"] = grp["paying_users"] / grp["dau"].replace(0, np.nan)
    elif metric == "gross_margin":
        grp["_val"] = (grp["revenue"] - grp["total_cost"]) / grp["revenue"].replace(0, np.nan)
    elif metric == "marketing_roi":
        grp["_val"] = (grp["revenue"] - grp["marketing_cost"]) / grp["marketing_cost"].replace(0, np.nan)
    else:
        grp["_val"] = grp[metric]
    return grp.rename(columns={"_val": "value"})


# =============================================================================
# Revenue Driver Tree Decomposition
# =============================================================================
def revenue_driver_decomposition(prev: pd.Series, curr: pd.Series):
    """
    Decompose revenue change ΔR into three driver effects using sequential attribution.
    Revenue = DAU × PayRate × ARPPU
    Returns dict with effects that sum exactly to ΔR.
    """
    dau_prev, pr_prev, arppu_prev = prev["dau"], prev["pay_rate"], prev["arppu"]
    dau_curr, pr_curr, arppu_curr = curr["dau"], curr["pay_rate"], curr["arppu"]

    r_prev = dau_prev * pr_prev * arppu_prev
    r_curr = dau_curr * pr_curr * arppu_curr

    dau_effect = (dau_curr - dau_prev) * pr_prev * arppu_prev
    pr_effect = dau_curr * (pr_curr - pr_prev) * arppu_prev
    arppu_effect = dau_curr * pr_curr * (arppu_curr - arppu_prev)

    return {
        "prev_revenue": r_prev,
        "curr_revenue": r_curr,
        "delta": r_curr - r_prev,
        "dau_effect": dau_effect,
        "pay_rate_effect": pr_effect,
        "arppu_effect": arppu_effect,
    }


# =============================================================================
# Root Cause Analysis
# =============================================================================
def root_cause_analysis(data: pd.DataFrame) -> list:
    """
    For each game×region with a revenue MoM decline, identify the primary driver.
    Returns a list of findings sorted by revenue impact.
    """
    findings = []
    for (game, region), grp in data.groupby(["game", "region"]):
        grp = grp.sort_values("date")
        if len(grp) < 2:
            continue
        prev = grp.iloc[-2]
        curr = grp.iloc[-1]

        if curr["revenue"] >= prev["revenue"]:
            continue  # no decline

        d = revenue_driver_decomposition(
            {"dau": prev["dau"], "pay_rate": prev["pay_rate"], "arppu": prev["arppu"]},
            {"dau": curr["dau"], "pay_rate": curr["pay_rate"], "arppu": curr["arppu"]},
        )

        # Determine primary cause (most negative effect)
        effects = [
            ("DAU 下降", d["dau_effect"]),
            ("付费率下降", d["pay_rate_effect"]),
            ("ARPPU 下降", d["arppu_effect"]),
        ]
        effects.sort(key=lambda x: x[1])

        # Cost analysis
        cost_delta = curr["total_cost"] - prev["total_cost"]
        rev_delta = d["delta"]

        findings.append({
            "game": game,
            "region": region,
            "prev_revenue": prev["revenue"],
            "curr_revenue": curr["revenue"],
            "rev_delta": rev_delta,
            "rev_delta_pct": rev_delta / prev["revenue"] if prev["revenue"] else 0,
            "dau_effect": d["dau_effect"],
            "pay_rate_effect": d["pay_rate_effect"],
            "arppu_effect": d["arppu_effect"],
            "primary_cause": effects[0][0],
            "secondary_cause": effects[1][0],
            "cost_delta": cost_delta,
            "cost_pressure": cost_delta > 0 and rev_delta < 0,
        })

    findings.sort(key=lambda x: x["rev_delta"])
    return findings


# =============================================================================
# AI Response Engine (rule-based)
# =============================================================================
def generate_ai_response(question: str, _df: pd.DataFrame, _monthly, _anomaly_df,
                         _root_causes, _rev_mom, _avg_roi, _avg_margin, _total_revenue) -> str:
    """Rule-based response engine — matches intent and returns data-driven answer."""
    q = question.lower().strip()

    # ---- Intent: Revenue decline ----
    if any(kw in q for kw in ["revenue decline", "收入下降", "收入下滑", "why revenue", "revenue drop"]):
        rev_mom_str = f"{_rev_mom:+.1%}" if _rev_mom is not None else "N/A"
        if _rev_mom is not None and _rev_mom < 0:
            cause_counts = pd.Series([rc["primary_cause"] for rc in _root_causes]).value_counts() if _root_causes else pd.Series()
            top_cause = cause_counts.index[0] if len(cause_counts) > 0 else "数据不足"
            return (
                f"## Executive Summary\n\n"
                f"收入环比下滑 **{abs(_rev_mom)*100:.1f}%**，{top_cause}是主要拖累。"
                f"建议立即启动根因排查，重点关注下滑幅度最大的产品×地区组合。\n\n"
                f"## Core Findings\n\n"
                f"- 总收入环比下降 {abs(_rev_mom)*100:.1f}%，涉及 {len(_root_causes)} 个产品×地区组合\n"
                + (f"- 主因: {top_cause}（影响 {cause_counts.get(top_cause, 0)} 个组合）\n" if len(cause_counts) > 0 else "") +
                f"- 收入集中度需关注，头部产品占比过高可能放大单体风险\n\n"
                f"## Key Risks\n\n"
                f"- 收入下滑趋势延续至下月 — Severity: High\n"
                f"- 若为结构性下滑（非季节性），全年收入指引存在下调压力 — Severity: Medium\n\n"
                f"## Recommended Actions\n\n"
                f"- 本周内：对下滑幅度最大的 3 个组合完成根因排查\n"
                f"- 本月内：制定专项提振方案（限时活动、IP 联动、回流活动）\n"
                f"- 本季度：建立收入预警阈值，将事后分析升级为实时监控"
            )
        else:
            return (
                f"## Executive Summary\n\n"
                f"收入环比 **{rev_mom_str}**，当前未出现明显下滑。"
                f"各产品×地区组合均未触发收入下降预警。建议维持现有运营策略。\n\n"
                f"## Core Findings\n\n"
                f"- 收入趋势稳健，环比 {rev_mom_str}\n"
                f"- 所有游戏×地区组合均呈增长或持平\n"
                f"- 暂无结构性问题需要干预\n\n"
                f"## Key Risks\n\n"
                f"- 需关注行业季节性波动和竞品动态 — Severity: Low\n\n"
                f"## Recommended Actions\n\n"
                f"- 维持现有运营节奏，关注下月数据变化\n"
                f"- 评估高 ROI 渠道是否有增量空间"
            )

    # ---- Intent: Region underperformance ----
    if any(kw in q for kw in ["region", "地区", "underperform", "表现差", "which region"]):
        region_metrics = _df.groupby("region").agg(
            revenue=("revenue", "sum"),
            margin=("gross_margin", "mean"),
            roi=("marketing_roi", "mean"),
            pay_rate=("pay_rate", "mean"),
        ).sort_values("revenue", ascending=False)

        best = region_metrics["revenue"].idxmax()
        worst = region_metrics["revenue"].idxmin()
        best_rev = region_metrics.loc[best, "revenue"]
        worst_rev = region_metrics.loc[worst, "revenue"]
        worst_margin = region_metrics.loc[worst, "margin"]
        total_reg = region_metrics["revenue"].sum()

        margin_warning = ""
        if worst_margin < 0.4:
            margin_warning = f"\n- {worst} 毛利率 {worst_margin:.1%}，低于 40% 警戒线 — Severity: Medium"

        return (
            f"## Executive Summary\n\n"
            f"{best} 贡献了 {best_rev/total_reg:.1%} 的收入，为最优地区。"
            f"{worst} 表现最弱（{worst_rev/total_reg:.1%}），需重点关注。\n\n"
            f"## Core Findings\n\n"
            f"- {best}: ${best_rev:,.0f}（{best_rev/total_reg:.1%}），四项指标全面领先\n"
            f"- {worst}: ${worst_rev:,.0f}（{worst_rev/total_reg:.1%}），付费率与 ARPU 均有提升空间\n"
            f"- 地区间收入差距 {best_rev/worst_rev:.1f}x，需评估是否存在结构性障碍\n\n"
            f"## Key Risks\n\n"
            f"- {worst} 收入偏低，若持续滞后可能拖累整体增长 — Severity: Medium"
            f"{margin_warning}\n\n"
            f"## Recommended Actions\n\n"
            f"- 本周内：拉取 {worst} 的用户行为漏斗数据，定位转化薄弱环节\n"
            f"- 本月内：针对 {worst} 推出本地化运营活动，对比 {best} 的差异化策略\n"
            f"- 本季度：评估是否需要调整 {worst} 的内容策略或定价体系"
        )

    # ---- Intent: Management action ----
    if any(kw in q for kw in ["management", "what should", "管理", "建议", "下一步", "action", "next step", "怎么办"]):
        rev_status = f"环比{_rev_mom:+.1%}" if _rev_mom is not None else "趋势稳定"
        actions = []
        risks = []

        if _rev_mom is not None and _rev_mom < 0:
            actions.append("- 收入保卫：启动根因排查，针对下滑幅度最大的产品×地区组合制定专项提振方案")
            risks.append(f"- 收入下滑 {abs(_rev_mom)*100:.1f}%，若持续可能影响全年指引 — Severity: High")
        else:
            actions.append("- 收入巩固：保持高 ROI 渠道投放力度，评估增量空间")

        if _avg_roi < 2.5:
            actions.append("- 投放提效：按渠道拆解 ROI，对 ROI < 2.0 的渠道暂停或缩减预算")
            risks.append(f"- 整体 ROI {_avg_roi:.2f} 低于 2.5 目标 — Severity: Medium")

        if _avg_margin < 0.4:
            actions.append("- 成本控制：审查营销、服务器、内容三条成本线，设定降本目标")
            risks.append(f"- 毛利率 {_avg_margin:.1%} 低于 40% 警戒线 — Severity: Medium")

        if len(_anomaly_df) > 0:
            actions.append(f"- 异常排查：{len(_anomaly_df)} 条异常待复核，7 日内完成排查并输出整改方案")
            risks.append(f"- {len(_anomaly_df)} 条异常未处理，存在潜在风险敞口 — Severity: Medium")

        actions.append("- 数据基建：建立关键指标实时预警，从事后分析升级为事前预警")

        if not risks:
            risks.append("- 当前无明显风险信号 — Severity: Low")

        return (
            f"## Executive Summary\n\n"
            f"收入{rev_status}，毛利率 {_avg_margin:.1%}，ROI {_avg_roi:.2f}。"
            f"核心优先级：{'收入保卫' if (_rev_mom or 0) < 0 else '增长巩固'}。\n\n"
            f"## Core Findings\n\n"
            + "\n".join(actions[:3]) +
            f"\n\n## Key Risks\n\n"
            + "\n".join(risks[:3]) +
            f"\n\n## Recommended Actions\n\n"
            + "\n".join(actions)
        )

    # ---- Intent: Cost analysis ----
    if any(kw in q for kw in ["cost", "成本", "费用", "spend"]):
        tc = _df["total_cost"].sum()
        mkt = _df["marketing_cost"].sum()
        srv = _df["server_cost"].sum()
        cnt = _df["content_cost"].sum()
        cost_ratio = tc / _total_revenue if _total_revenue else 0
        margin_status = "低于 40% 警戒线" if _avg_margin < 0.4 else "健康"
        return (
            f"## Executive Summary\n\n"
            f"总成本 ${tc:,.0f}，成本收入比 {cost_ratio:.1%}，毛利率 {_avg_margin:.1%}（{margin_status}）。"
            f"营销成本占比最高（{mkt/tc:.1%}），是成本优化的核心抓手。\n\n"
            f"## Core Findings\n\n"
            f"- 营销成本 ${mkt:,.0f}（{mkt/tc:.1%}），为最大成本项\n"
            f"- 服务器成本 ${srv:,.0f}（{srv/tc:.1%}）\n"
            f"- 内容成本 ${cnt:,.0f}（{cnt/tc:.1%}）\n"
            f"- 成本收入比 {cost_ratio:.1%}，毛利率 {_avg_margin:.1%}\n\n"
            f"## Key Risks\n\n"
            + (f"- 营销占比 >50%，投放效率波动对利润影响显著 — Severity: Medium\n" if mkt/tc > 0.5 else "")
            + (f"- 毛利率 {_avg_margin:.1%} 低于 40% — Severity: Medium\n" if _avg_margin < 0.4 else "")
            + f"\n## Recommended Actions\n\n"
            + (f"- 按渠道拆解营销 ROI，削减低效投放\n" if mkt/tc > 0.5 else "")
            + f"- 评估服务器与内容成本的优化空间\n"
            + f"- 建立成本预警机制，月度跟踪三条成本线"
        )

    # ---- Intent: Top performers ----
    if any(kw in q for kw in ["top", "best", "表现最好", "最好", "领先"]):
        top_game = _df.groupby("game")["revenue"].sum().idxmax()
        top_region = _df.groupby("region")["revenue"].sum().idxmax()
        top_rev = _df.groupby("game")["revenue"].sum().max()
        top_share = top_rev / _total_revenue if _total_revenue else 0
        return (
            f"## Executive Summary\n\n"
            f"{top_game} 贡献了 {top_share:.1%} 的收入（${top_rev:,.0f}），是绝对支柱产品。"
            f"最佳地区为 {top_region}。建议将支柱产品的运营经验复用到次头部产品。\n\n"
            f"## Core Findings\n\n"
            f"- 收入冠军：{top_game} — ${top_rev:,.0f}（{top_share:.1%}）\n"
            f"- 最佳地区：{top_region}\n"
            f"- 产品集中度：头部产品占比 {top_share:.1%}"
            + ("，存在单体依赖风险\n" if top_share > 0.6 else "，多元化程度合理\n")
            + f"\n## Key Risks\n\n"
            + (f"- {top_game} 占比 >60%，单体风险敞口偏大 — Severity: Medium\n" if top_share > 0.6 else "")
            + f"\n## Recommended Actions\n\n"
            + f"- 提炼 {top_game} 在 {top_region} 的成功要素，向次头部产品迁移\n"
            + (f"- 加大对次头部产品投入，降低收入集中度\n" if top_share > 0.6 else "")
        )

    # ---- Intent: ARPU / user metrics ----
    if any(kw in q for kw in ["arpu", "arppu", "pay rate", "付费率", "用户", "user"]):
        arpu_by_game = _df.groupby("game").apply(
            lambda g: g["revenue"].sum() / g["dau"].sum() if g["dau"].sum() else 0
        )
        pr_by_game = _df.groupby("game").apply(
            lambda g: g["paying_users"].sum() / g["dau"].sum() if g["dau"].sum() else 0
        )
        avg_pr = _df["paying_users"].sum() / _df["dau"].sum() if _df["dau"].sum() else 0

        top_arpu_game = arpu_by_game.idxmax()
        top_arpu_val = arpu_by_game.max()
        low_pr_game = pr_by_game.idxmin()
        low_pr_val = pr_by_game.min()

        findings = [f"- 整体付费率 {avg_pr:.2%}，ARPU 最高为 {top_arpu_game}（${top_arpu_val:.2f}）"]
        risks = []
        actions = []

        for g in arpu_by_game.index:
            findings.append(f"- {g}: ARPU ${arpu_by_game[g]:.2f} | 付费率 {pr_by_game[g]:.2%}")

        if low_pr_val < 0.04:
            risks.append(f"- {low_pr_game} 付费率 {low_pr_val:.2%} 低于 4% 基准 — Severity: Medium")
            actions.append(f"- {low_pr_game}：优化首充礼包设计与定价策略，降低首次付费门槛")

        if not risks:
            risks.append("- 当前各产品付费率均在健康区间 — Severity: Low")

        actions.append("- 提炼高 ARPU 产品的付费设计，向其他产品迁移")

        return (
            f"## Executive Summary\n\n"
            f"整体付费率 {avg_pr:.2%}，最高 ARPU 来自 {top_arpu_game}（${top_arpu_val:.2f}）。"
            f"用户变现效率处于行业合理水平。\n\n"
            f"## Core Findings\n\n"
            + "\n".join(findings[:5]) +
            f"\n\n## Key Risks\n\n"
            + "\n".join(risks) +
            f"\n\n## Recommended Actions\n\n"
            + "\n".join(actions)
        )

    # ---- Fallback ----
    return (
        "## Executive Summary\n\n"
        "请进一步明确分析维度。以下为可分析方向。\n\n"
        "## Core Findings\n\n"
        "- 💰 Revenue — 收入趋势与驱动因子分解\n"
        "- 🌍 Region — 地区对比与薄弱环节定位\n"
        "- 📋 Management — 基于 KPI 阈值的优先级行动建议\n"
        "- 💸 Cost — 成本结构、毛利率与优化机会\n"
        "- 👤 User — ARPU, ARPPU, 付费率分析\n\n"
        "## Recommended Actions\n\n"
        "- 尝试输入: 收入为什么下降？/ 哪个地区表现差？/ 下一步怎么办？"
    )


# =============================================================================
# Summaries (used across tabs)
# =============================================================================
monthly_rev_series = df.groupby(df["date"].dt.to_period("M"))["revenue"].sum()
rev_mom = (monthly_rev_series.iloc[-1] / monthly_rev_series.iloc[-2] - 1) if len(monthly_rev_series) >= 2 else None

total_revenue = df["revenue"].sum()
total_users = df["dau"].sum()
total_cost = df["total_cost"].sum()
total_marketing = df["marketing_cost"].sum()
avg_arpu = total_revenue / total_users if total_users else 0
avg_roi = (total_revenue - total_marketing) / total_marketing if total_marketing else 0
avg_margin = (total_revenue - total_cost) / total_revenue if total_revenue else 0

# Monthly aggregated data (reused in AI Copilot)
monthly = df.groupby(df["date"].dt.to_period("M")).agg(
    revenue=("revenue", "sum"), dau=("dau", "sum"),
    paying_users=("paying_users", "sum"), total_cost=("total_cost", "sum"),
    marketing_cost=("marketing_cost", "sum"),
)
monthly["arpu"] = monthly["revenue"] / monthly["dau"].replace(0, np.nan)
monthly["pay_rate"] = monthly["paying_users"] / monthly["dau"].replace(0, np.nan)
monthly["arppu"] = monthly["revenue"] / monthly["paying_users"].replace(0, np.nan)
monthly["margin"] = (monthly["revenue"] - monthly["total_cost"]) / monthly["revenue"].replace(0, np.nan)
monthly["roi"] = (monthly["revenue"] - monthly["marketing_cost"]) / monthly["marketing_cost"].replace(0, np.nan)
monthly["rev_mom"] = monthly["revenue"].pct_change()

root_causes = root_cause_analysis(df)
latest_m = monthly.iloc[-1]
first_m = monthly.iloc[0]
n_months = len(monthly)

# Shared game/region summaries (used by Tab 5 + Tab 6)
game_rev = df.groupby("game")["revenue"].sum().sort_values(ascending=False)
game_arpu = df.groupby("game").apply(lambda g: g["revenue"].sum() / g["dau"].sum() if g["dau"].sum() else 0)
game_margin = df.groupby("game").apply(
    lambda g: (g["revenue"].sum() - g["total_cost"].sum()) / g["revenue"].sum() if g["revenue"].sum() else 0
)
game_roi = df.groupby("game").apply(
    lambda g: (g["revenue"].sum() - g["marketing_cost"].sum()) / g["marketing_cost"].sum() if g["marketing_cost"].sum() else 0
)
game_payrate = df.groupby("game").apply(
    lambda g: g["paying_users"].sum() / g["dau"].sum() if g["dau"].sum() else 0
)
region_rev = df.groupby("region")["revenue"].sum().sort_values(ascending=False)

# =============================================================================
# Main UI
# =============================================================================
st.title("🎮 Game Finance Copilot")
st.markdown("*AI-powered Financial BP Copilot for Game Operations — revenue driver decomposition, root cause analysis & intelligent decision support.*")

# ---- KPI Summary Row ----
st.subheader("📊 Key Metrics Overview")
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Total Revenue", f"${total_revenue:,.0f}")
c2.metric("Total DAU", f"{total_users:,.0f}")
c3.metric("Avg ARPU", f"${avg_arpu:.2f}")
c4.metric("Marketing ROI", f"{avg_roi:.2f}")
c5.metric("Gross Margin", f"{avg_margin:.1%}")
c6.metric("Revenue MoM", f"{rev_mom:+.1%}" if rev_mom is not None else "N/A")
st.markdown("---")

# ---- Tabs ----
tab_names = ["📋 原始数据", "📈 趋势图表", "💰 成本结构", "⚠️ 异常检测", "📝 经营分析报告", "🤖 AI Copilot"]
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(tab_names)

# ===================== TAB 1: Raw Data =====================
with tab1:
    st.subheader("Raw Game Finance Data")
    cf1, cf2 = st.columns(2)
    with cf1:
        game_filter = st.selectbox("筛选游戏", ["All"] + sorted(df["game"].unique().tolist()), key="tab1_game")
    with cf2:
        region_filter = st.selectbox("筛选地区", ["All"] + sorted(df["region"].unique().tolist()), key="tab1_region")

    display_df = df.copy()
    if game_filter != "All":
        display_df = display_df[display_df["game"] == game_filter]
    if region_filter != "All":
        display_df = display_df[display_df["region"] == region_filter]

    display_cols = [
        "date", "game", "region", "revenue", "dau", "paying_users",
        "marketing_cost", "server_cost", "content_cost", "total_cost",
        "arpu", "arppu", "pay_rate", "gross_margin", "marketing_roi", "revenue_mom",
    ]
    display_df = display_df[display_cols]

    fmt = {
        "revenue": "${:,.0f}", "marketing_cost": "${:,.0f}",
        "server_cost": "${:,.0f}", "content_cost": "${:,.0f}",
        "total_cost": "${:,.0f}", "arpu": "${:.2f}", "arppu": "${:.2f}",
        "pay_rate": "{:.2%}", "gross_margin": "{:.2%}",
        "marketing_roi": "{:.2f}", "revenue_mom": "{:.2%}",
    }
    st.dataframe(display_df.style.format(fmt, na_rep="-"), use_container_width=True, height=500)
    st.download_button("📥 下载筛选数据 CSV", display_df.to_csv(index=False).encode("utf-8"),
                       "game_finance_data.csv", "text/csv")

# ===================== TAB 2: Trend Charts =====================
with tab2:
    st.subheader("Revenue & KPI Trends")
    tc1, tc2 = st.columns([1, 2])
    with tc1:
        trend_metric = st.selectbox(
            "选择指标",
            ["revenue", "arpu", "arppu", "marketing_roi", "gross_margin", "pay_rate"],
            format_func=lambda x: {
                "revenue": "Revenue", "arpu": "ARPU", "arppu": "ARPPU",
                "marketing_roi": "Marketing ROI", "gross_margin": "Gross Margin",
                "pay_rate": "Pay Rate",
            }[x],
        )
        trend_groupby = st.radio("分组", ["game", "region", "game + region"], horizontal=True)

    group_map = {"game": ["game"], "region": ["region"], "game + region": ["game", "region"]}
    trend_df = compute_trend(df, group_map[trend_groupby], trend_metric)

    if trend_groupby == "game":
        fig = px.line(trend_df, x="date", y="value", color="game", markers=True,
                      title=f"{trend_metric.replace('_', ' ').title()} Trend by Game")
    elif trend_groupby == "region":
        fig = px.line(trend_df, x="date", y="value", color="region", markers=True,
                      title=f"{trend_metric.replace('_', ' ').title()} Trend by Region")
    else:
        fig = px.line(trend_df, x="date", y="value", color="game", line_dash="region", markers=True,
                      title=f"{trend_metric.replace('_', ' ').title()} Trend by Game & Region")

    if trend_metric in ("revenue", "arpu", "arppu"):
        fig.update_layout(yaxis_tickprefix="$")
    elif trend_metric in ("gross_margin", "pay_rate"):
        fig.update_layout(yaxis_tickformat=".1%")
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

# ===================== TAB 3: Cost Structure =====================
with tab3:
    st.subheader("Cost Structure Analysis")
    cc1, cc2 = st.columns([1, 3])
    with cc1:
        cost_groupby = st.selectbox("分组", ["Overall", "game", "region"], key="cost_groupby")

    cost_fields = ["marketing_cost", "server_cost", "content_cost"]
    cost_labels_map = {"marketing_cost": "Marketing", "server_cost": "Server", "content_cost": "Content"}

    with cc2:
        ct1, ct2 = st.tabs(["结构饼图", "月度堆叠柱状图"])

        with ct1:
            if cost_groupby == "Overall":
                totals = {cost_labels_map[k]: df[k].sum() for k in cost_fields}
                fig = px.pie(names=list(totals.keys()), values=list(totals.values()),
                              title="Overall Cost Breakdown", hole=0.4)
                fig.update_traces(textinfo="label+percent")
            else:
                cost_melt = df.groupby(cost_groupby)[cost_fields].sum().reset_index()
                cost_melt = cost_melt.melt(id_vars=cost_groupby, var_name="cost_type", value_name="amount")
                cost_melt["cost_type"] = cost_melt["cost_type"].map(cost_labels_map)
                fig = px.sunburst(cost_melt, path=[cost_groupby, "cost_type"], values="amount",
                                  title=f"Cost Breakdown by {cost_groupby.title()}")
            fig.update_layout(height=500)
            st.plotly_chart(fig, use_container_width=True)

        with ct2:
            monthly_costs = df.copy()
            monthly_costs["month"] = monthly_costs["date"].dt.to_period("M").astype(str)
            if cost_groupby == "Overall":
                mc = monthly_costs.groupby("month")[cost_fields].sum()
            elif cost_groupby == "game":
                mc = monthly_costs.groupby(["month", "game"])[cost_fields].sum().unstack(fill_value=0)
            else:
                mc = monthly_costs.groupby(["month", "region"])[cost_fields].sum().unstack(fill_value=0)

            fig = go.Figure()
            colors = ["#636EFA", "#EF553B", "#00CC96"]
            if cost_groupby == "Overall":
                for i, field in enumerate(cost_fields):
                    fig.add_trace(go.Bar(name=cost_labels_map[field], x=mc.index, y=mc[field],
                                         marker_color=colors[i]))
            else:
                for i, field in enumerate(cost_fields):
                    if field in mc.columns:
                        fig.add_trace(go.Bar(name=cost_labels_map[field], x=mc.index, y=mc[field],
                                             marker_color=colors[i]))
            fig.update_layout(barmode="stack", title="Monthly Cost Structure",
                              yaxis_title="Cost ($)", height=500)
            st.plotly_chart(fig, use_container_width=True)

# ===================== TAB 4: Anomalies =====================
with tab4:
    st.subheader("⚠️ 异常检测与风险提示")
    st.markdown(
        "系统自动扫描以下指标的异常：\n\n"
        "- **收入环比下降 > 15%** — 可能反映运营活动效果衰减或竞品冲击\n"
        "- **营销 ROI < 2.0** — 投放效率不足，每 $1 营销投入产生的收入贡献偏低\n"
        "- **付费率 < 4%** — 用户付费转化存在瓶颈\n"
        "- **毛利率 < 30%** — 成本结构承压，盈利能力不足\n"
    )

    if anomaly_df.empty:
        st.success("✅ 未检测到异常 — 当前所选范围内的所有指标均处于健康水平。")
    else:
        st.error(f"🚨 共检测到 **{len(anomaly_df)} 条**异常记录")

        all_reasons = [r for reasons_str in anomaly_df["reasons"] for r in reasons_str.split("; ")]
        reason_counts = pd.Series(all_reasons).value_counts()

        st.markdown("### 异常分类统计")
        summary_items = []
        for reason, count in reason_counts.items():
            if "Revenue MoM" in reason:
                summary_items.append(f"- 🔻 **收入环比异常**: {count} 条 — 收入月环比下降超过 15%")
            elif "ROI" in reason:
                summary_items.append(f"- 📉 **营销 ROI 偏低**: {count} 条 — ROI 低于 2.0 阈值")
            elif "Pay rate" in reason:
                summary_items.append(f"- 👤 **付费率偏低**: {count} 条 — 付费率低于 4%")
            elif "Gross margin" in reason:
                summary_items.append(f"- 💸 **毛利率偏低**: {count} 条 — 毛利率低于 30%")
        st.markdown("\n".join(summary_items))

        st.markdown("### 影响面分析")
        anomaly_games = anomaly_df["game"].nunique()
        anomaly_regions = anomaly_df["region"].nunique()
        anomaly_rev = anomaly_df["revenue"].sum()
        st.markdown(
            f"- 涉及 **{anomaly_games}** 款游戏、**{anomaly_regions}** 个地区\n"
            f"- 涉及收入合计 **${anomaly_rev:,.0f}**，占总收入 **{anomaly_rev / total_revenue:.1%}**"
        )

        st.markdown("### 异常明细")
        st.dataframe(anomaly_df, use_container_width=True)

# ===================== TAB 5: Financial Analysis Report (CFO-style) =====================
with tab5:
    st.subheader("📝 经营管理分析报告")

    latest_date = df["date"].max().strftime("%Y-%m-%d")
    report_period = f"{df['date'].min().strftime('%Y-%m-%d')} — {latest_date}"

    st.markdown(f"**To:** Management Team | **From:** Financial BP | **Period:** {report_period} | **Date:** {datetime.now().strftime('%Y-%m-%d')}")
    st.markdown("---")

    # ---- Executive Summary ----
    st.markdown("## Executive Summary")
    rev_trend_word = "grew" if (rev_mom or 0) >= 0 else "declined"
    st.markdown(
        f"Total revenue for the period reached **${total_revenue:,.0f}** across **{n_months}** monthly periods. "
        f"The portfolio {rev_trend_word} **{rev_mom:+.1%}** in the most recent month."
        if rev_mom is not None else
        f"Total revenue for the period reached **${total_revenue:,.0f}** across **{n_months}** monthly periods."
    )
    margin_assessment = "healthy" if avg_margin >= 0.4 else "under pressure"
    roi_assessment = "efficient" if avg_roi >= 2.5 else "below target"
    st.markdown(
        f"Gross margin stands at **{avg_margin:.1%}** ({margin_assessment}), "
        f"and marketing ROI at **{avg_roi:.2f}** ({roi_assessment}). "
        f"The portfolio serves **{total_users:,.0f}** cumulative DAU with an ARPU of **${avg_arpu:.2f}**."
    )
    if not anomaly_df.empty:
        st.markdown(f"⚠️ **{len(anomaly_df)}** operational anomalies were detected and require management attention.")
    else:
        st.markdown("No material anomalies were detected during this reporting period.")

    st.markdown("---")

    # ---- I. Revenue Performance ----
    st.markdown("## I. Revenue Performance")
    st.markdown(f"Portfolio revenue totaled **${total_revenue:,.0f}** over the {n_months}-month period.")

    rev_growth = (latest_m["revenue"] / first_m["revenue"] - 1) * 100 if n_months >= 2 else 0
    st.markdown(
        f"Period-over-period revenue grew **{rev_growth:+.1f}%** from "
        f"${first_m['revenue']:,.0f} (M1) to ${latest_m['revenue']:,.0f} (M{n_months})."
    )

    if rev_mom is not None:
        mom_dir = "accelerated" if rev_mom > monthly["rev_mom"].mean() else "decelerated"
        st.markdown(
            f"The most recent month saw **{rev_mom:+.1%}** sequential change, "
            f"which {mom_dir} relative to the period average of **{monthly['rev_mom'].mean():+.1%}**."
        )

    top1_game = game_rev.index[0]
    top1_share = game_rev.iloc[0] / total_revenue
    st.markdown(f"**{top1_game}** is the flagship title, contributing **{top1_share:.1%}** of portfolio revenue. "
                + (f"This concentration warrants diversification planning." if top1_share > 0.6 else "The revenue mix is reasonably diversified."))

    st.markdown("**Revenue by Game:**")
    for g, r in game_rev.items():
        st.markdown(f"- {g}: ${r:,.0f} ({r / total_revenue:.1%})")

    st.markdown("**Revenue by Region:**")
    for reg, r in region_rev.items():
        st.markdown(f"- {reg}: ${r:,.0f} ({r / total_revenue:.1%})")

    # ---- II. User & Monetization ----
    st.markdown("## II. User & Monetization Performance")
    st.markdown(
        f"Cumulative DAU across the portfolio was **{total_users:,.0f}**. "
        f"Portfolio ARPU averaged **${avg_arpu:.2f}**; the latest month closed at **${latest_m['arpu']:.2f}**."
    )

    arpu_trend = (latest_m["arpu"] / first_m["arpu"] - 1) * 100 if n_months >= 2 else 0
    st.markdown(f"ARPU improved **{arpu_trend:+.1f}%** over the period.")

    overall_payrate = df["paying_users"].sum() / df["dau"].sum() if df["dau"].sum() else 0
    st.markdown(
        f"Portfolio pay rate stands at **{overall_payrate:.2%}**, "
        f"with the latest month at **{latest_m['pay_rate']:.2%}**."
    )

    payrate_change_bps = (latest_m["pay_rate"] - first_m["pay_rate"]) * 10000 if n_months >= 2 else 0
    if payrate_change_bps > 0:
        st.markdown(f"Pay rate improved +{payrate_change_bps:.0f} bps over the period, signaling successful conversion initiatives.")
    elif payrate_change_bps < 0:
        st.markdown(f"⚠️ Pay rate contracted {payrate_change_bps:.0f} bps. A conversion optimization workstream is recommended.")

    st.markdown("**ARPU & Pay Rate by Game:**")
    for g in game_arpu.index:
        st.markdown(f"- {g}: ARPU ${game_arpu[g]:.2f} | Pay Rate {game_payrate[g]:.2%}")

    # ---- III. Cost & Margin ----
    st.markdown("## III. Cost Structure & Margin Analysis")
    cost_ratio = total_cost / total_revenue if total_revenue else 0
    st.markdown(
        f"Total cost of **${total_cost:,.0f}** represents **{cost_ratio:.1%}** of revenue, "
        f"yielding a portfolio gross margin of **{avg_margin:.1%}**."
    )

    margin_change_bps = (latest_m["margin"] - first_m["margin"]) * 10000 if n_months >= 2 else 0
    st.markdown(
        f"Gross margin moved from **{first_m['margin']:.1%}** to **{latest_m['margin']:.1%}** "
        f"({margin_change_bps:+.0f} bps)."
    )

    mkt_pct = df["marketing_cost"].sum() / total_cost if total_cost else 0
    srv_pct = df["server_cost"].sum() / total_cost if total_cost else 0
    cnt_pct = df["content_cost"].sum() / total_cost if total_cost else 0
    st.markdown(
        f"Cost composition: Marketing **{mkt_pct:.1%}** | "
        f"Infrastructure **{srv_pct:.1%}** | Content **{cnt_pct:.1%}**."
    )

    st.markdown("**Margin by Game:**")
    for g in game_margin.index:
        flag = "⚠️" if game_margin[g] < 0.3 else "✅"
        st.markdown(f"- {flag} {g}: {game_margin[g]:.1%}")

    if avg_margin < 0.4:
        st.markdown("⚠️ Portfolio margin is below the 40% threshold. We recommend a cost structure review with emphasis on marketing efficiency and infrastructure optimization.")

    # ---- IV. Marketing ROI ----
    st.markdown("## IV. Marketing Efficiency")
    st.markdown(
        f"Marketing spend totaled **${total_marketing:,.0f}**, generating a portfolio ROI of **{avg_roi:.2f}** "
        f"(latest month: **{latest_m['roi']:.2f}**)."
    )

    roi_delta = latest_m["roi"] - first_m["roi"] if n_months >= 2 else 0
    st.markdown(f"ROI trajectory: **{first_m['roi']:.2f}** → **{latest_m['roi']:.2f}** (Δ {roi_delta:+.2f}).")

    st.markdown("**ROI by Game:**")
    for g in game_roi.index:
        flag = "⚠️" if game_roi[g] < 2.5 else "✅"
        st.markdown(f"- {flag} {g}: {game_roi[g]:.2f}")

    if avg_roi < 2.5:
        st.markdown("⚠️ Portfolio ROI is below the 2.5× target. Management should review channel-level efficiency and reallocate budget toward higher-performing channels.")
    else:
        st.markdown("Marketing ROI is at a healthy level. We recommend sustaining current allocation while testing incrementality in high-potential channels.")

    # ---- V. Risk & Anomalies ----
    st.markdown("## V. Risk & Anomaly Assessment")
    if anomaly_df.empty:
        st.markdown("No anomalies were detected during this period. The portfolio is operating within normal risk parameters.")
    else:
        st.markdown(f"**{len(anomaly_df)}** anomaly records were identified across the portfolio:")

        all_r = [r for rs in anomaly_df["reasons"] for r in rs.split("; ")]
        reasons_series = pd.Series(all_r)
        if reasons_series.str.contains("Revenue MoM").any():
            cnt = reasons_series.str.contains("Revenue MoM").sum()
            st.markdown(f"- 🔻 Revenue contraction detected **{cnt}×** — investigate campaign fatigue and competitive dynamics.")
        if reasons_series.str.contains("ROI").any():
            cnt = reasons_series.str.contains("ROI").sum()
            st.markdown(f"- 📉 Sub-threshold ROI observed **{cnt}×** — recommend channel-level forensic analysis.")
        if reasons_series.str.contains("Pay rate").any():
            cnt = reasons_series.str.contains("Pay rate").sum()
            st.markdown(f"- 👤 Pay rate weakness flagged **{cnt}×** — conversion funnel optimization is indicated.")
        if reasons_series.str.contains("Gross margin").any():
            cnt = reasons_series.str.contains("Gross margin").sum()
            st.markdown(f"- 💸 Margin compression detected **{cnt}×** — cost growth outpacing revenue; pricing or cost action required.")
        st.markdown(f"Affected titles: **{', '.join(anomaly_df['game'].unique())}**.")

    # ---- VI. Forward-Looking Recommendations ----
    st.markdown("## VI. Strategic Recommendations")
    recs = []

    if rev_mom is not None and rev_mom < 0:
        recs.append(
            "**Revenue Acceleration**: The recent revenue contraction requires immediate attention. "
            "We recommend (a) a diagnostic deep-dive by title × region, (b) targeted in-game events "
            "to stimulate spending, and (c) revisiting UA channel mix to restore top-of-funnel volume."
        )
    elif rev_mom is not None and rev_mom >= 0:
        recs.append(
            "**Sustain Growth Momentum**: Current revenue trajectory is positive. "
            "We recommend doubling down on high-ROI channels, scaling successful in-game events, "
            "and building a pipeline of content updates to sustain engagement."
        )

    if overall_payrate < 0.06:
        recs.append(
            "**Conversion Optimization**: Pay rate is below the 6% industry benchmark. "
            "Recommended actions: streamline first-purchase UX, introduce time-limited starter packs, "
            "and implement behavioral segmentation for targeted conversion campaigns."
        )

    if mkt_pct > 0.5:
        recs.append(
            "**Marketing Cost Rationalization**: Marketing represents >50% of total cost. "
            "We recommend a zero-based review of all UA channels, sunsetting those with ROI < 2.0, "
            "and reallocating savings to content development and live-ops."
        )

    if avg_margin < 0.4:
        recs.append(
            "**Margin Improvement Program**: With gross margin below 40%, we recommend "
            "(a) renegotiating infrastructure contracts, (b) implementing cost-per-install caps, "
            "and (c) evaluating price adjustments on high-engagement virtual goods."
        )

    if avg_roi < 2.5:
        recs.append(
            "**Marketing Efficiency Initiative**: Portfolio ROI is below the 2.5× hurdle rate. "
            "We recommend building a channel-level ROI dashboard, implementing automated bid management, "
            "and shifting budget toward organic and influencer channels with higher LTV:CAC ratios."
        )

    if len(game_rev) >= 2 and (game_rev.iloc[0] / total_revenue) > 0.6:
        recs.append(
            f"**Diversification Strategy**: {game_rev.index[0]} accounts for over 60% of revenue. "
            "We recommend increasing resource allocation to second-tier titles and accelerating "
            "new title development to reduce single-title dependency risk."
        )

    if not anomaly_df.empty:
        recs.append(
            "**Anomaly Remediation**: Each flagged anomaly should be reviewed within 7 business days. "
            "Assign owners, determine root cause (data artifact vs. operational issue), and document resolution."
        )

    recs.append(
        "**Data Infrastructure**: Invest in real-time dashboards with automated threshold alerts. "
        "Transition from monthly retrospective reporting to daily operational monitoring with AI-assisted anomaly flagging."
    )

    for i, r in enumerate(recs, 1):
        st.markdown(f"{i}. {r}")

    st.markdown("---")
    st.caption("*This report was automatically generated by Game Finance Copilot. "
               "Data reflects selected filter criteria. Business decisions should incorporate qualitative context and forward-looking assumptions.*")

# ===================== TAB 6: AI Copilot =====================
with tab6:
    st.subheader("🤖 AI Copilot — Intelligent Financial Analysis")

    ai_tab1, ai_tab2, ai_tab3, ai_tab4, ai_tab5, ai_tab6 = st.tabs([
        "📊 Revenue Driver Tree", "🩺 What Changed?", "🔍 Root Cause Analysis",
        "💬 AI Chat", "🔮 Scenario Analysis", "📋 LLM Prompt Template"
    ])

    # ---- 6a: Revenue Driver Tree ----
    with ai_tab1:
        st.markdown("### Revenue Driver Tree: Revenue = DAU × Pay Rate × ARPPU")
        st.markdown("Decompose the latest month-over-month revenue change into its three fundamental drivers.")

        # Pre-compute driver tree data for overall and per-game
        if n_months >= 2:
            prev_m_data = monthly.iloc[-2]
            curr_m_data = monthly.iloc[-1]
            dtree = revenue_driver_decomposition(
                {"dau": prev_m_data["dau"], "pay_rate": prev_m_data["pay_rate"], "arppu": prev_m_data["arppu"]},
                {"dau": curr_m_data["dau"], "pay_rate": curr_m_data["pay_rate"], "arppu": curr_m_data["arppu"]},
            )

            # Waterfall chart
            fig = go.Figure(go.Waterfall(
                name="Revenue Driver",
                orientation="v",
                measure=["absolute", "relative", "relative", "relative", "total"],
                x=["上月收入", "DAU 影响", "付费率影响", "ARPPU 影响", "本月收入"],
                y=[
                    dtree["prev_revenue"],
                    dtree["dau_effect"],
                    dtree["pay_rate_effect"],
                    dtree["arppu_effect"],
                    dtree["curr_revenue"],
                ],
                text=[
                    f"${dtree['prev_revenue']:,.0f}",
                    f"${dtree['dau_effect']:+,.0f}",
                    f"${dtree['pay_rate_effect']:+,.0f}",
                    f"${dtree['arppu_effect']:+,.0f}",
                    f"${dtree['curr_revenue']:,.0f}",
                ],
                textposition="outside",
                connector={"line": {"color": "rgb(63, 63, 63)"}},
                decreasing={"marker": {"color": "#EF553B"}},
                increasing={"marker": {"color": "#00CC96"}},
                totals={"marker": {"color": "#636EFA"}},
            ))
            fig.update_layout(
                title=f"Revenue Waterfall: {monthly.index[-2]} → {monthly.index[-1]}",
                yaxis_title="Revenue ($)",
                height=450,
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

            # Driver contribution summary
            total_abs = abs(dtree["dau_effect"]) + abs(dtree["pay_rate_effect"]) + abs(dtree["arppu_effect"])
            col_a, col_b, col_c = st.columns(3)
            col_a.metric(
                "DAU 贡献",
                f"${dtree['dau_effect']:+,.0f}",
                f"{dtree['dau_effect']/dtree['prev_revenue']*100:+.1f}%" if dtree["prev_revenue"] else ""
            )
            col_b.metric(
                "付费率贡献",
                f"${dtree['pay_rate_effect']:+,.0f}",
                f"{dtree['pay_rate_effect']/dtree['prev_revenue']*100:+.1f}%" if dtree["prev_revenue"] else ""
            )
            col_c.metric(
                "ARPPU 贡献",
                f"${dtree['arppu_effect']:+,.0f}",
                f"{dtree['arppu_effect']/dtree['prev_revenue']*100:+.1f}%" if dtree["prev_revenue"] else ""
            )

            # Dominant driver
            effects_abs = {
                "DAU": abs(dtree["dau_effect"]),
                "付费率": abs(dtree["pay_rate_effect"]),
                "ARPPU": abs(dtree["arppu_effect"]),
            }
            dominant = max(effects_abs, key=effects_abs.get)
            st.info(
                f"💡 **主导驱动因素**: {dominant} 是本月收入变化中影响最大的因素，"
                f"占总变动绝对值的 **{effects_abs[dominant]/total_abs*100:.0f}%**。" if total_abs else ""
            )
        else:
            st.info("需要至少两个月的数据以计算收入驱动因子分解。")

    # ---- 6b: What Changed? Latest Month Diagnosis ----
    with ai_tab2:
        st.markdown("### 🩺 What Changed? Latest Month Diagnosis")
        st.markdown(
            "One-click diagnosis of the latest month-over-month performance. "
            "Compare key metrics, identify the primary revenue driver, and receive board-ready commentary."
        )

        if n_months < 2:
            st.warning("At least two months of data are required for month-over-month diagnosis.")
        else:
            if st.button("🔍 Analyze Latest Month", type="primary", use_container_width=True):
                prev_m_data = monthly.iloc[-2]
                curr_m_data = monthly.iloc[-1]
                prev_label = str(monthly.index[-2])
                curr_label = str(monthly.index[-1])

                # ---- MoM Metrics ----
                mom_revenue = (curr_m_data["revenue"] / prev_m_data["revenue"] - 1) if prev_m_data["revenue"] else None
                mom_dau = (curr_m_data["dau"] / prev_m_data["dau"] - 1) if prev_m_data["dau"] else None
                mom_pay_rate = (curr_m_data["pay_rate"] - prev_m_data["pay_rate"])
                mom_arppu = (curr_m_data["arppu"] / prev_m_data["arppu"] - 1) if prev_m_data["arppu"] else None
                mom_roi = (curr_m_data["roi"] / prev_m_data["roi"] - 1) if prev_m_data["roi"] else None
                mom_margin = (curr_m_data["margin"] - prev_m_data["margin"])

                st.markdown("---")
                st.markdown(f"### 📊 Key Metrics: {prev_label} → {curr_label}")

                m1, m2, m3, m4, m5, m6 = st.columns(6)

                rev_delta = f"${mom_revenue:+.1%}" if mom_revenue is not None else "N/A"
                m1.metric("Revenue", f"${curr_m_data['revenue']:,.0f}", rev_delta)

                dau_delta = f"{mom_dau:+.1%}" if mom_dau is not None else "N/A"
                m2.metric("DAU", f"{curr_m_data['dau']:,.0f}", dau_delta)

                pr_curr_str = f"{curr_m_data['pay_rate']:.2%}"
                pr_delta_str = f"{mom_pay_rate:+.2%}" if mom_pay_rate is not None else "N/A"
                m3.metric("Pay Rate", pr_curr_str, pr_delta_str)

                arppu_delta = f"{mom_arppu:+.1%}" if mom_arppu is not None else "N/A"
                m4.metric("ARPPU", f"${curr_m_data['arppu']:,.2f}", arppu_delta)

                roi_delta = f"{mom_roi:+.1%}" if mom_roi is not None else "N/A"
                m5.metric("Marketing ROI", f"{curr_m_data['roi']:.2f}", roi_delta)

                margin_delta = f"{mom_margin:+.1%}" if mom_margin is not None else "N/A"
                m6.metric("Gross Margin", f"{curr_m_data['margin']:.1%}", margin_delta)

                st.markdown("---")

                # ---- Driver Diagnosis ----
                st.markdown("### 🔬 Driver Diagnosis: Why Did Revenue Change?")
                st.markdown("*Revenue decomposition: **DAU** (traffic) × **Pay Rate** (conversion) × **ARPPU** (monetization)*")

                dtree = revenue_driver_decomposition(
                    {"dau": prev_m_data["dau"], "pay_rate": prev_m_data["pay_rate"], "arppu": prev_m_data["arppu"]},
                    {"dau": curr_m_data["dau"], "pay_rate": curr_m_data["pay_rate"], "arppu": curr_m_data["arppu"]},
                )

                col_chart, col_insight = st.columns([1, 1])

                with col_chart:
                    fig = go.Figure(go.Waterfall(
                        name="Driver",
                        orientation="v",
                        measure=["absolute", "relative", "relative", "relative", "total"],
                        x=["Previous Month", "Traffic (DAU)", "Conversion (Pay Rate)", "Monetization (ARPPU)", "Current Month"],
                        y=[
                            dtree["prev_revenue"],
                            dtree["dau_effect"],
                            dtree["pay_rate_effect"],
                            dtree["arppu_effect"],
                            dtree["curr_revenue"],
                        ],
                        text=[
                            f"${dtree['prev_revenue']:,.0f}",
                            f"${dtree['dau_effect']:+,.0f}",
                            f"${dtree['pay_rate_effect']:+,.0f}",
                            f"${dtree['arppu_effect']:+,.0f}",
                            f"${dtree['curr_revenue']:,.0f}",
                        ],
                        textposition="outside",
                        connector={"line": {"color": "rgb(63, 63, 63)"}},
                        decreasing={"marker": {"color": "#EF553B"}},
                        increasing={"marker": {"color": "#00CC96"}},
                        totals={"marker": {"color": "#636EFA"}},
                    ))
                    fig.update_layout(height=400, showlegend=False, margin=dict(l=0, r=0, t=0, b=0))
                    st.plotly_chart(fig, use_container_width=True)

                with col_insight:
                    # Determine dominant driver with management-facing labels
                    driver_map = {
                        "DAU": "Traffic (用户流量)",
                        "Pay Rate": "Conversion (付费转化)",
                        "ARPPU": "Monetization (付费深度)",
                    }
                    effects_list = [
                        ("DAU", dtree["dau_effect"]),
                        ("Pay Rate", dtree["pay_rate_effect"]),
                        ("ARPPU", dtree["arppu_effect"]),
                    ]
                    effects_list.sort(key=lambda x: x[1], reverse=True)
                    primary_label = driver_map[effects_list[0][0]]
                    secondary_label = driver_map[effects_list[1][0]]
                    primary_effect = effects_list[0][1]
                    total_abs = abs(dtree["dau_effect"]) + abs(dtree["pay_rate_effect"]) + abs(dtree["arppu_effect"])
                    primary_share = abs(primary_effect) / total_abs if total_abs else 0

                    revenue_direction = "grew" if (mom_revenue or 0) >= 0 else "declined"

                    st.markdown("**Primary Driver**")
                    st.markdown(f"## {primary_label}")
                    st.markdown(f"Contributed **{primary_share:.0%}** of the total change.")

                    st.markdown("**Secondary Driver**")
                    st.markdown(f"#### {secondary_label}")

                    st.markdown("---")

                    # Traffic / Conversion / Monetization triad
                    dau_pct = abs(dtree["dau_effect"]) / total_abs if total_abs else 0
                    pr_pct = abs(dtree["pay_rate_effect"]) / total_abs if total_abs else 0
                    arppu_pct = abs(dtree["arppu_effect"]) / total_abs if total_abs else 0

                    st.markdown("**Driver Contribution Mix**")
                    st.progress(dau_pct, text=f"Traffic: {dau_pct:.0%}")
                    st.progress(pr_pct, text=f"Conversion: {pr_pct:.0%}")
                    st.progress(arppu_pct, text=f"Monetization: {arppu_pct:.0%}")

                st.markdown("---")

                # ---- CFO Interpretation ----
                st.markdown("### 📋 CFO Commentary")

                # Main finding
                rev_direction_cn = "增长" if (mom_revenue or 0) >= 0 else "下滑"
                rev_mag = f"{abs(mom_revenue)*100:.1f}%" if mom_revenue is not None else ""
                main_finding = (
                    f"本月收入环比{rev_direction_cn} **{rev_mag}**，"
                    f"主要驱动因素为**{primary_label}**"
                    f"（贡献了{rev_direction_cn}变动的 {primary_share:.0%}）。"
                )

                # Secondary insight
                if effects_list[1][1] * (primary_effect / abs(primary_effect) if primary_effect else 1) > 0:
                    secondary_insight = (
                        f"**{secondary_label}** 与 {primary_label} 呈同向变动，"
                        f"起到了叠加效应。"
                    )
                else:
                    secondary_insight = (
                        f"**{secondary_label}** 部分抵消了 {primary_label} 的影响，"
                        f"需关注这一对冲效应是否持续。"
                    )

                # Risk assessment
                risk_items = []
                if mom_revenue is not None and mom_revenue < 0:
                    risk_items.append(
                        "收入出现环比下滑，如果这一趋势延续至下个报告期，"
                        "全年收入指引可能面临下调压力。"
                    )
                if mom_margin is not None and mom_margin < 0:
                    risk_items.append(
                        f"毛利率环比收窄 {abs(mom_margin)*100:.1f}pp，成本增速超过收入增速。"
                        "建议在一周内完成成本线逐项排查。"
                    )
                if mom_pay_rate is not None and mom_pay_rate < 0:
                    risk_items.append(
                        "付费转化率环比下降，用户付费意愿可能受到产品内活动节奏或外部竞品影响。"
                        "建议运营团队在 48 小时内拉取转化漏斗数据，定位流失节点。"
                    )
                if mom_roi is not None and mom_roi < -0.05:
                    risk_items.append(
                        "营销 ROI 环比显著下降，投放效率走弱。"
                        "建议暂停低效渠道，将预算重新分配至 ROI > 3.0 的优质渠道。"
                    )

                risk_text = "\n\n".join(f"- {r}" for r in risk_items) if risk_items else (
                    "当前月未发现显著风险信号。核心指标均在合理区间内运行，"
                    "建议维持现有策略并持续监控下月数据。"
                )

                # Recommended action
                if "Traffic" in primary_label:
                    actions = [
                        f"**用户获取优先**：{primary_label} 是本月收入变化的主因。"
                        "建议：① 按渠道拆解 DAU 变化，识别用户流入/流失的关键渠道；"
                        "② 评估近期 UA 投放效果，调整出价与素材策略；"
                        "③ 如有用户流失加速迹象，启动召回活动与社区运营联动。",
                    ]
                elif "Conversion" in primary_label:
                    actions = [
                        f"**付费转化优先**：{primary_label} 是本月收入变化的主因。"
                        "建议：① 检查付费引导流程（首充弹窗、限时礼包触发时机）；"
                        "② 对比高转化与低转化用户群的特征差异；"
                        "③ 测试定价策略微调（如首充礼包价格点优化）；"
                        "④ 评估竞品近期付费活动是否产生了分流效应。",
                    ]
                else:
                    actions = [
                        f"**付费深度优先**：{primary_label} 是本月收入变化的主因。"
                        "建议：① 分析高 ARPPU 用户的消费行为变化，定位高价值用户是否流失；"
                        "② 检查近期上线的付费商品表现，识别爆款与滞销品；"
                        "③ 考虑推出中高价位的新品以拉升客单价；"
                        "④ 评估大 R 用户的客服与专属运营是否到位。",
                    ]

                if mom_margin is not None and mom_margin < -0.02:
                    actions.append(
                        "**成本管控**：毛利率环比出现收窄。"
                        "建议审查营销投放与服务器成本，优先削减低 ROI 支出。"
                    )

                st.markdown("**Main Finding**")
                st.info(main_finding)

                st.markdown("**Context**")
                st.markdown(secondary_insight)

                st.markdown("**Risk Assessment**")
                if risk_items:
                    st.warning(risk_text)
                else:
                    st.success(risk_text)

                st.markdown("**Recommended Actions**")
                for a in actions:
                    st.markdown(a)

    # ---- 6c: Root Cause Analysis ----
    with ai_tab3:
        st.markdown("### 🔍 Root Cause Analysis")
        st.markdown("When revenue declines, automatically identify whether the primary driver is DAU decline, pay rate decline, ARPPU decline, or cost escalation.")

        if not root_causes:
            st.success("✅ All game × region segments show stable or growing revenue. No root cause analysis needed.")
        else:
            st.error(f"🚨 **{len(root_causes)}** segments experienced a revenue decline in the most recent month.")

            for rc in root_causes:
                with st.expander(
                    f"{'🔻' if rc['rev_delta_pct'] < -0.1 else '📉'} "
                    f"{rc['game']} / {rc['region']} — "
                    f"{rc['rev_delta_pct']:+.1%} (${rc['prev_revenue']:,.0f} → ${rc['curr_revenue']:,.0f})"
                ):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**Revenue Driver Breakdown:**")
                        st.markdown(f"- DAU 影响: ${rc['dau_effect']:+,.0f}")
                        st.markdown(f"- 付费率影响: ${rc['pay_rate_effect']:+,.0f}")
                        st.markdown(f"- ARPPU 影响: ${rc['arppu_effect']:+,.0f}")

                        # Mini waterfall per segment
                        fig = go.Figure(go.Waterfall(
                            measure=["absolute", "relative", "relative", "relative", "total"],
                            x=["上月", "DAU", "付费率", "ARPPU", "本月"],
                            y=[rc["prev_revenue"], rc["dau_effect"], rc["pay_rate_effect"],
                               rc["arppu_effect"], rc["curr_revenue"]],
                            text=[f"${v:,.0f}" for v in [
                                rc["prev_revenue"], rc["dau_effect"], rc["pay_rate_effect"],
                                rc["arppu_effect"], rc["curr_revenue"]
                            ]],
                            textposition="outside",
                            decreasing={"marker": {"color": "#EF553B"}},
                            increasing={"marker": {"color": "#00CC96"}},
                            totals={"marker": {"color": "#636EFA"}},
                        ))
                        fig.update_layout(height=300, showlegend=False, margin=dict(l=0, r=0, t=0, b=0))
                        st.plotly_chart(fig, use_container_width=True)

                    with c2:
                        st.markdown("**诊断结论:**")
                        st.markdown(f"**主因**: {rc['primary_cause']}")
                        st.markdown(f"**次因**: {rc['secondary_cause']}")

                        if rc["cost_pressure"]:
                            st.warning("⚠️ 成本同步上升，存在\"收入降、成本增\"的双重压力。")

                        # Recommended action based on primary cause
                        if "DAU" in rc["primary_cause"]:
                            st.markdown("**建议**: 排查用户获取渠道效率、检查用户流失率、评估竞品动态。加大 UA 投放或推出回流活动。")
                        elif "付费率" in rc["primary_cause"]:
                            st.markdown("**建议**: 检查付费引导流程、优化首充礼包设计。测试限时优惠触发时机和定价策略。")
                        elif "ARPPU" in rc["primary_cause"]:
                            st.markdown("**建议**: 分析付费用户分层数据。高价值用户是否流失？是否有新的高 ARPPU 商品/活动上线？考虑推出高价值礼包。")

    # ---- 6d: AI Chat ----
    with ai_tab4:
        st.markdown("### 💬 AI Financial Analyst Chat")
        st.markdown(
            "Ask questions about revenue performance, region underperformance, "
            "management actions, costs, or user metrics. "
            "When connected to an LLM, responses are generated by DeepSeek. "
            "Otherwise, a built-in rule engine provides data-driven answers."
        )

        # Build financial context once per session (cached in session state keyed by data hash)
        data_hash = hash(str(df["date"].max()) + str(total_revenue) + str(len(df)))
        context_key = f"financial_context_{data_hash}"
        if context_key not in st.session_state or st.session_state.get("_data_hash") != data_hash:
            st.session_state[context_key] = build_financial_context(
                df, monthly, anomaly_df, root_causes,
                games=games, regions=regions,
                total_revenue=total_revenue, total_users=total_users,
                avg_arpu=avg_arpu, avg_roi=avg_roi, avg_margin=avg_margin,
                rev_mom=rev_mom, n_months=n_months,
                game_rev=game_rev, region_rev=region_rev,
            )
            st.session_state["_data_hash"] = data_hash

        financial_ctx = st.session_state[context_key]
        llm_available = api_key is not None

        # Initialize chat history
        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        # ---- Management Brief Generator ----
        st.markdown("---")
        st.markdown("### 📋 Management Brief Generator")

        brief_col1, brief_col2 = st.columns([1, 3])
        with brief_col1:
            if st.button("🪄 Generate Management Brief", type="primary", use_container_width=True):
                if llm_available:
                    with st.spinner("Generating management brief via DeepSeek..."):
                        brief = generate_management_brief(financial_ctx)
                        if brief:
                            st.session_state["management_brief"] = brief
                        else:
                            st.session_state["management_brief"] = "[Error] Failed to generate brief."
                else:
                    st.session_state["management_brief"] = (
                        "⚠️ **LLM not connected.**\n\n"
                        "The Management Brief generator requires a DeepSeek API key. "
                        "Set the `DEEPSEEK_API_KEY` environment variable and restart the app.\n\n"
                        "As a fallback, you can:\n"
                        "- Use the **LLM Prompt Template** tab to copy a prompt for manual use\n"
                        "- Review the **经营分析报告** tab for an auto-generated report\n"
                        "- Use the **🩺 What Changed?** tab for MoM diagnostics"
                    )

        with brief_col2:
            if "management_brief" in st.session_state:
                st.markdown(st.session_state["management_brief"])
                if st.button("🗑️ Clear Brief"):
                    del st.session_state["management_brief"]
                    st.rerun()
            else:
                st.info(
                    "Click **Generate Management Brief** to produce a board-ready report "
                    "with Core Findings, Key Risks, Recommended Actions, and a CFO Summary."
                )

        st.markdown("---")
        st.markdown("### 💬 Ask a Question")

        # Quick prompts
        quick_prompts = st.columns(4)
        if quick_prompts[0].button("📉 收入为什么下降？", use_container_width=True, key="qp1"):
            user_text = "收入为什么下降？"
            st.session_state.chat_history.append(("user", user_text))
            with st.spinner("Analyzing..."):
                if llm_available:
                    resp = llm_chat(user_text, financial_ctx)
                else:
                    resp = generate_ai_response(user_text, df, monthly, anomaly_df, root_causes, rev_mom, avg_roi, avg_margin, total_revenue)
            st.session_state.chat_history.append(("assistant", resp))
        if quick_prompts[1].button("🌍 哪个地区表现差？", use_container_width=True, key="qp2"):
            user_text = "哪个地区表现差？"
            st.session_state.chat_history.append(("user", user_text))
            with st.spinner("Analyzing..."):
                if llm_available:
                    resp = llm_chat(user_text, financial_ctx)
                else:
                    resp = generate_ai_response(user_text, df, monthly, anomaly_df, root_causes, rev_mom, avg_roi, avg_margin, total_revenue)
            st.session_state.chat_history.append(("assistant", resp))
        if quick_prompts[2].button("📋 下一步怎么办？", use_container_width=True, key="qp3"):
            user_text = "下一步怎么办？"
            st.session_state.chat_history.append(("user", user_text))
            with st.spinner("Analyzing..."):
                if llm_available:
                    resp = llm_chat(user_text, financial_ctx)
                else:
                    resp = generate_ai_response(user_text, df, monthly, anomaly_df, root_causes, rev_mom, avg_roi, avg_margin, total_revenue)
            st.session_state.chat_history.append(("assistant", resp))
        if quick_prompts[3].button("💰 成本结构如何？", use_container_width=True, key="qp4"):
            user_text = "成本结构如何？"
            st.session_state.chat_history.append(("user", user_text))
            with st.spinner("Analyzing..."):
                if llm_available:
                    resp = llm_chat(user_text, financial_ctx)
                else:
                    resp = generate_ai_response(user_text, df, monthly, anomaly_df, root_causes, rev_mom, avg_roi, avg_margin, total_revenue)
            st.session_state.chat_history.append(("assistant", resp))

        # Chat input
        user_q = st.chat_input("Ask about revenue, regions, costs, or management actions...")
        if user_q:
            st.session_state.chat_history.append(("user", user_q))
            with st.spinner("Analyzing..."):
                if llm_available:
                    resp = llm_chat(user_q, financial_ctx)
                else:
                    resp = generate_ai_response(user_q, df, monthly, anomaly_df, root_causes, rev_mom, avg_roi, avg_margin, total_revenue)
            st.session_state.chat_history.append(("assistant", resp))

        # Render chat
        for role, msg in st.session_state.chat_history:
            marker = "🧠 LLM" if llm_available and role == "assistant" else None
            with st.chat_message(role):
                if marker:
                    st.caption(marker)
                st.markdown(msg)

        if not st.session_state.chat_history:
            st.info("Click a suggested question above or type your own in the chat box.")

        # Clear chat button
        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat"):
                st.session_state.chat_history = []
                st.rerun()

        # Show status
        if llm_available:
            st.caption("🤖 Responses generated by DeepSeek LLM")
        else:
            st.warning(
                "💡 **Offline mode**: Using built-in rule engine. "
                "Set `DEEPSEEK_API_KEY` to unlock AI-powered responses from DeepSeek."
            )

    # ---- 6e: Scenario Analysis ----
    with ai_tab5:
        st.markdown("### 🔮 Scenario Analysis")
        st.markdown(
            "Adjust key operating levers to model revenue and ROI impact. "
            "Move the sliders to simulate changes in traffic, conversion, monetization, and marketing spend."
        )

        if n_months < 1:
            st.warning("At least one month of data is required for scenario analysis.")
        else:
            # Use latest month as baseline
            baseline = monthly.iloc[-1]
            baseline_label = str(monthly.index[-1])
            baseline_revenue = baseline["revenue"]
            baseline_dau = baseline["dau"]
            baseline_pay_rate = baseline["pay_rate"]
            baseline_arppu = baseline["arppu"]
            baseline_marketing = baseline["marketing_cost"]
            baseline_total_cost = baseline["total_cost"]

            st.markdown(f"**Baseline**: {baseline_label}  |  Revenue: **${baseline_revenue:,.0f}**  |  DAU: **{baseline_dau:,.0f}**  |  Pay Rate: **{baseline_pay_rate:.2%}**  |  ARPPU: **${baseline_arppu:.2f}**")

            st.markdown("---")
            st.markdown("#### Adjust Operating Levers")

            sl1, sl2 = st.columns(2)
            with sl1:
                dau_change_pct = st.slider(
                    "DAU Change (Traffic)", min_value=-50, max_value=50, value=0, step=1,
                    help="Simulate DAU growth or decline. e.g., +10% = traffic increase from UA campaign.",
                )
                pay_rate_change_pp = st.slider(
                    "Pay Rate Change (Conversion)", min_value=-5.0, max_value=5.0, value=0.0, step=0.1,
                    help="Adjust pay rate in percentage points. e.g., +0.5pp = better conversion from new player offer.",
                )
            with sl2:
                arppu_change_pct = st.slider(
                    "ARPPU Change (Monetization)", min_value=-50, max_value=50, value=0, step=1,
                    help="Simulate ARPPU growth or decline. e.g., +15% = new high-value IAP items launched.",
                )
                mkt_change_pct = st.slider(
                    "Marketing Spend Change", min_value=-50, max_value=100, value=0, step=1,
                    help="Adjust marketing budget. e.g., +20% = expanded UA campaign. -10% = cost optimization.",
                )

            # Calculate scenario
            new_dau = baseline_dau * (1 + dau_change_pct / 100)
            new_pay_rate = baseline_pay_rate + pay_rate_change_pp / 100
            new_pay_rate = max(0.001, min(new_pay_rate, 0.99))
            new_arppu = baseline_arppu * (1 + arppu_change_pct / 100)
            new_marketing = baseline_marketing * (1 + mkt_change_pct / 100)

            # Revenue = DAU × Pay Rate × ARPPU
            new_revenue = new_dau * new_pay_rate * new_arppu
            rev_delta = new_revenue - baseline_revenue
            rev_delta_pct = rev_delta / baseline_revenue if baseline_revenue else 0

            # New ROI
            non_mkt_cost = baseline_total_cost - baseline_marketing
            new_total_cost = non_mkt_cost + new_marketing
            baseline_roi = (baseline_revenue - baseline_marketing) / baseline_marketing if baseline_marketing else 0
            new_roi = (new_revenue - new_marketing) / new_marketing if new_marketing else 0
            new_margin = (new_revenue - new_total_cost) / new_revenue if new_revenue else 0

            st.markdown("---")
            st.markdown("#### Scenario Results")

            r1, r2, r3, r4 = st.columns(4)

            rev_delta_str = f"${rev_delta:+,.0f} ({rev_delta_pct:+.1%})"
            r1.metric(
                "Projected Revenue",
                f"${new_revenue:,.0f}",
                rev_delta_str,
            )

            roi_delta_val = new_roi - baseline_roi
            roi_delta_str = f"{roi_delta_val:+.2f}"
            r2.metric(
                "Projected Marketing ROI",
                f"{new_roi:.2f}",
                roi_delta_str,
            )

            margin_delta_val = (new_margin - baseline["margin"]) * 100
            margin_delta_str = f"{margin_delta_val:+.1f}pp"
            r3.metric(
                "Projected Gross Margin",
                f"{new_margin:.1%}",
                margin_delta_str,
            )

            new_paying_users = new_dau * new_pay_rate
            paying_delta = new_paying_users - (baseline_dau * baseline_pay_rate)
            r4.metric(
                "Projected Paying Users",
                f"{new_paying_users:,.0f}",
                f"{paying_delta:+,.0f}",
            )

            # Driver breakdown
            st.markdown("---")
            st.markdown("#### Revenue Driver Breakdown")

            # Decompose the delta
            dau_scenario_effect = (new_dau - baseline_dau) * baseline_pay_rate * baseline_arppu
            pr_scenario_effect = new_dau * (new_pay_rate - baseline_pay_rate) * baseline_arppu
            arppu_scenario_effect = new_dau * new_pay_rate * (new_arppu - baseline_arppu)
            total_abs_scenario = abs(dau_scenario_effect) + abs(pr_scenario_effect) + abs(arppu_scenario_effect)

            driver_col1, driver_col2 = st.columns([1, 1])
            with driver_col1:
                fig = go.Figure(go.Waterfall(
                    measure=["absolute", "relative", "relative", "relative", "total"],
                    x=["Baseline", "DAU Change", "Pay Rate Change", "ARPPU Change", "Scenario"],
                    y=[
                        baseline_revenue,
                        dau_scenario_effect,
                        pr_scenario_effect,
                        arppu_scenario_effect,
                        new_revenue,
                    ],
                    text=[f"${v:,.0f}" for v in [
                        baseline_revenue, dau_scenario_effect, pr_scenario_effect,
                        arppu_scenario_effect, new_revenue,
                    ]],
                    textposition="outside",
                    connector={"line": {"color": "rgb(63, 63, 63)"}},
                    decreasing={"marker": {"color": "#EF553B"}},
                    increasing={"marker": {"color": "#00CC96"}},
                    totals={"marker": {"color": "#636EFA"}},
                ))
                fig.update_layout(height=400, showlegend=False, margin=dict(l=0, r=0, t=0, b=0),
                                  title="Revenue Waterfall: Baseline → Scenario")
                st.plotly_chart(fig, use_container_width=True)

            with driver_col2:
                st.markdown("**Revenue Formula: DAU × Pay Rate × ARPPU**")
                st.latex(f"Revenue = {new_dau:,.0f} \\times {new_pay_rate:.2%} \\times \\${new_arppu:.2f} = \\${new_revenue:,.0f}")

                st.markdown("**Driver Contribution**")
                if total_abs_scenario > 0:
                    st.progress(abs(dau_scenario_effect) / total_abs_scenario,
                                text=f"DAU (Traffic): {abs(dau_scenario_effect)/total_abs_scenario:.0%}")
                    st.progress(abs(pr_scenario_effect) / total_abs_scenario,
                                text=f"Pay Rate (Conversion): {abs(pr_scenario_effect)/total_abs_scenario:.0%}")
                    st.progress(abs(arppu_scenario_effect) / total_abs_scenario,
                                text=f"ARPPU (Monetization): {abs(arppu_scenario_effect)/total_abs_scenario:.0%}")

                st.markdown("---")
                st.markdown("**Scenario Assumptions**")
                st.markdown(
                    f"- DAU: {baseline_dau:,.0f} → {new_dau:,.0f} ({dau_change_pct:+.0f}%)\n"
                    f"- Pay Rate: {baseline_pay_rate:.2%} → {new_pay_rate:.2%} ({pay_rate_change_pp:+.2f}pp)\n"
                    f"- ARPPU: ${baseline_arppu:.2f} → ${new_arppu:.2f} ({arppu_change_pct:+.0f}%)\n"
                    f"- Marketing Spend: ${baseline_marketing:,.0f} → ${new_marketing:,.0f} ({mkt_change_pct:+.0f}%)"
                )

            # Quick insight
            st.markdown("---")
            st.markdown("#### Scenario Insight")
            direction = "increase" if rev_delta >= 0 else "decrease"
            dominant_effect = max(
                ("DAU change", abs(dau_scenario_effect)),
                ("Pay Rate change", abs(pr_scenario_effect)),
                ("ARPPU change", abs(arppu_scenario_effect)),
                key=lambda x: x[1],
            )[0]

            if abs(rev_delta_pct) < 0.001:
                st.info("The scenario produces minimal revenue change. The selected lever adjustments largely offset each other.")
            else:
                st.info(
                    f"Revenue would **{direction} by {abs(rev_delta_pct)*100:.1f}%** under this scenario. "
                    f"The dominant driver is **{dominant_effect}**. "
                    f"Marketing ROI would move from **{baseline_roi:.2f}** to **{new_roi:.2f}**"
                    + (" — a meaningful improvement." if new_roi > baseline_roi else " — watch for efficiency erosion.")
                )

            # Reset button
            if st.button("🔄 Reset All Levers", use_container_width=True):
                st.rerun()

    # ---- 6f: LLM Prompt Template ----
    with ai_tab6:
        st.markdown("### 📋 LLM-Ready Financial Analysis Prompt")
        st.markdown("Copy the prompt below into ChatGPT, Claude, or any LLM for an AI-generated financial narrative based on your current data.")

        # Build structured context
        game_summary_lines = []
        for g in game_rev.index:
            g_rev = df[df["game"] == g]["revenue"].sum()
            g_dau = df[df["game"] == g]["dau"].sum()
            g_pr = df[df["game"] == g]["paying_users"].sum() / g_dau if g_dau else 0
            g_arpu = g_rev / g_dau if g_dau else 0
            game_summary_lines.append(f"  - {g}: Revenue ${g_rev:,.0f}, DAU {g_dau:,}, Pay Rate {g_pr:.2%}, ARPU ${g_arpu:.2f}")

        region_summary_lines = []
        for r in regions:
            r_df = df[df["region"] == r]
            r_rev = r_df["revenue"].sum()
            r_share = r_rev / total_revenue if total_revenue else 0
            region_summary_lines.append(f"  - {r}: ${r_rev:,.0f} ({r_share:.1%})")

        prompt_template = f"""You are a seasoned Game Finance Business Partner (财务BP) at a major gaming company.
Analyze the following operating data and produce a board-ready financial analysis report in Chinese.

## Data Context
- Reporting period: {df['date'].min().strftime('%Y-%m-%d')} to {df['date'].max().strftime('%Y-%m-%d')}
- Number of monthly periods: {n_months}
- Games covered: {', '.join(games)}
- Regions covered: {', '.join(regions)}

## Key Portfolio Metrics
- Total Revenue: ${total_revenue:,.0f}
- Total DAU: {total_users:,.0f}
- Average ARPU: ${avg_arpu:.2f}
- Average Pay Rate: {df['paying_users'].sum()/df['dau'].sum()*100 if df['dau'].sum() else 0:.2f}%
- Gross Margin: {avg_margin:.1%}
- Marketing ROI: {avg_roi:.2f}
- Latest Month Revenue MoM: {f'{rev_mom:+.1%}' if rev_mom is not None else 'N/A'}
- Anomalies Detected: {len(anomaly_df)}

## Revenue by Game
{chr(10).join(game_summary_lines)}

## Revenue by Region
{chr(10).join(region_summary_lines)}

## Monthly Trend Data
{monthly.to_string()}

## Anomaly Details
{anomaly_df.to_string() if not anomaly_df.empty else 'No anomalies detected.'}

## Root Cause Analysis
{chr(10).join([f"- {rc['game']}/{rc['region']}: {rc['rev_delta_pct']:+.1%}, primary cause: {rc['primary_cause']}" for rc in root_causes]) if root_causes else 'No revenue declines detected.'}

## Instructions
Please produce a structured report covering:
1. 执行摘要 (Executive Summary) — 3-5 sentence overview
2. 收入表现分析 (Revenue Performance) — trends, concentration, drivers
3. 用户与付费分析 (User & Monetization) — DAU, ARPU, conversion
4. 成本与毛利分析 (Cost & Margin) — structure, efficiency
5. 营销效率分析 (Marketing ROI) — channel efficiency assessment
6. 风险提示 (Risk Assessment) — anomalies and risk factors
7. 管理层建议 (Management Recommendations) — 3-5 actionable items

Tone: Executive, data-driven, forward-looking. Include specific numbers from the data above.
Format: Markdown with clear section headers and bullet points where appropriate.
"""

        st.code(prompt_template, language="markdown", line_numbers=False)

        # Copy button
        st.download_button(
            "📋 复制 Prompt 到剪贴板",
            prompt_template.encode("utf-8"),
            "game_finance_llm_prompt.md",
            "text/markdown",
        )

# ---- Footer ----
st.markdown("---")
st.caption("Designed for game finance analysis, financial BP, and AI-assisted decision support.")

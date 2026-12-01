"""Financial calculations and evidence used by the local report viewer."""
import pandas as pd

from core.statement_import import STATEMENTS


ACCOUNTS = {
    "revenue": ("income_statement", "营业收入", ("营业收入", "revenue")),
    "cost": ("income_statement", "营业成本", ("营业成本", "cost_of_sales", "cost")),
    "net_income": ("income_statement", "净利润", ("净利润", "net_income", "net profit")),
    "total_assets": ("balance_sheet", "总资产", ("资产总计", "资产合计", "total_assets", "assets")),
    "total_liabilities": ("balance_sheet", "总负债", ("负债合计", "负债总计", "total_liabilities", "liabilities")),
    "equity": ("balance_sheet", "权益", ("所有者权益合计", "股东权益合计", "所有者权益(或股东权益)合计", "股东权益总计", "equity", "shareholders_equity", "所有者权益")),
    "cash": ("balance_sheet", "货币资金", ("货币资金", "cash", "cash_and_cash_equivalents")),
    "operating_cash_flow": ("cash_flow", "经营现金流", ("经营活动现金流量净额", "经营活动产生的现金流量净额", "operating_cash_flow", "net_cash_from_operations")),
    "investing_cash_flow": ("cash_flow", "投资现金流", ("投资活动现金流量净额", "投资活动产生的现金流量净额", "investing_cash_flow", "net_cash_from_investing")),
    "financing_cash_flow": ("cash_flow", "筹资现金流", ("筹资活动现金流量净额", "筹资活动产生的现金流量净额", "financing_cash_flow", "net_cash_from_financing")),
}
LABELS = {key: spec[1] for key, spec in ACCOUNTS.items()} | {
    "gross_profit": "毛利", "gross_margin": "毛利率", "net_margin": "净利率",
    "debt_to_asset": "资产负债率", "ocf_to_net_income": "经营现金流／净利润",
    "revenue_yoy": "营收同比", "entity": "公司", "date": "报告日",
}
PERIODS = ("未确认", "年初至今（年末为全年）", "单季度", "全年")
RATES = {"gross_margin", "net_margin", "debt_to_asset", "revenue_yoy"}


def ratio(numerator, denominator):
    return numerator / denominator if denominator > 0 else float("nan")


def period_label(day, basis):
    if basis == PERIODS[0]:
        return basis
    if basis == PERIODS[3] or (basis == PERIODS[1] and (day.month, day.day) == (12, 31)):
        return "全年"
    return f"年初至 {day.month} 月" if basis == PERIODS[1] else "单季度"


def analyze(data, income_basis, cash_basis, overrides=None):
    overrides = overrides or {}
    rows, sources = [], []
    for (entity, day), subset in data.groupby(["entity", "date"]):
        row = {"date": day, "entity": entity}
        for key, (statement, label, aliases) in ACCOUNTS.items():
            reported = subset[subset["statement"] == statement]
            names = reported["account"].str.casefold()
            matched = reported.iloc[:0]
            for alias in (overrides[key],) if key in overrides else aliases:
                matched = reported[names == alias.casefold()]
                if not matched.empty:
                    break
            values = matched["amount"].unique()
            row[key] = float(values[0]) if len(values) == 1 else float("nan")
            status = {0: "缺少匹配科目", 1: "已匹配"}.get(len(values), "同名科目金额冲突")
            sources.append({"公司": entity, "报告日": day.date(), "指标": label,
                            "报表": next(name for name, code in STATEMENTS.items() if code == statement),
                            "原表科目": "、".join(matched["account"].unique()),
                            "原表行": "、".join(str(line) for line in matched.get("source_row", [])),
                            "金额": row[key], "状态": status})

        row["gross_profit"] = row["revenue"] - row["cost"]
        row["gross_margin"] = ratio(row["gross_profit"], row["revenue"])
        row["net_margin"] = ratio(row["net_income"], row["revenue"])
        row["debt_to_asset"] = ratio(row["total_liabilities"], row["total_assets"])
        row["利润表期间"] = period_label(day, income_basis)
        row["现金流量表期间"] = period_label(day, cash_basis)
        row["ocf_to_net_income"] = float("nan")
        if income_basis != PERIODS[0] and row["利润表期间"] == row["现金流量表期间"]:
            row["ocf_to_net_income"] = ratio(row["operating_cash_flow"], row["net_income"])
        rows.append(row)

    metrics = pd.DataFrame(rows).sort_values(["date", "entity"])
    lookup = metrics.set_index(["entity", "date"])["revenue"]
    for index, row in metrics.iterrows():
        day = row["date"]
        prior = day - pd.DateOffset(years=1)
        if day.is_month_end:
            prior = prior + pd.offsets.MonthEnd(0)
        old_revenue = lookup.get((row["entity"], prior), float("nan"))
        growth = float("nan")
        if income_basis == PERIODS[0]:
            comparison = "请确认利润表期间"
        elif pd.isna(old_revenue) or old_revenue <= 0 or pd.isna(row["revenue"]):
            comparison = f"缺少可用的上年同期基准（{prior:%Y-%m-%d}）或本期收入"
        else:
            comparison = f"与 {prior:%Y-%m-%d} 同期比较"
            growth = ratio(row["revenue"] - old_revenue, old_revenue)
        metrics.loc[index, "营收同比依据"] = comparison
        metrics.loc[index, "revenue_yoy"] = growth
    return metrics, pd.DataFrame(sources)


def display_value(key, value):
    if pd.isna(value):
        return "暂无可用数据"
    if key in RATES:
        return f"{value:.2%}"
    if key == "ocf_to_net_income":
        return f"{value:,.2f} 倍"
    if abs(value) >= 100_000_000:
        return f"{value / 100_000_000:,.2f} 亿元"
    if abs(value) >= 10_000:
        return f"{value / 10_000:,.2f} 万元"
    return f"{value:,.2f} 元"


def find_anomalies(metrics, margin_floor=0.30, debt_ceiling=0.70, cash_floor=0.80):
    issues = []
    for _, row in metrics.iterrows():
        assets, liabilities, equity = (row[k] for k in ("total_assets", "total_liabilities", "equity"))
        gap = assets - liabilities - equity
        tolerance = max(1, abs(assets) * 0.000001)
        comparable_cash = row["利润表期间"] != PERIODS[0] and row["利润表期间"] == row["现金流量表期间"]
        rules = [
            ("报表核对", abs(gap) > tolerance, "资产与负债加权益不平", f"差额 {display_value('cash', gap)}，容差 {display_value('cash', tolerance)}"),
            ("经营预警", row["revenue"] <= 0, "利润表收入小于等于 0", display_value("revenue", row["revenue"])),
            ("经营预警", row["gross_margin"] < margin_floor, f"毛利率低于 {margin_floor:.0%}", display_value("gross_margin", row["gross_margin"])),
            ("经营预警", row["net_income"] < 0, "净利润为负", display_value("net_income", row["net_income"])),
            ("经营预警", row["debt_to_asset"] > debt_ceiling, f"资产负债率高于 {debt_ceiling:.0%}", display_value("debt_to_asset", row["debt_to_asset"])),
            ("经营预警", row["cash"] < 0, "资产负债表现金为负", display_value("cash", row["cash"])),
            ("经营预警", comparable_cash and row["operating_cash_flow"] < 0 and row["net_income"] > 0,
             "净利润为正但经营现金流为负", f"净利润 {display_value('net_income', row['net_income'])}，经营现金流 {display_value('operating_cash_flow', row['operating_cash_flow'])}"),
            ("经营预警", 0 <= row["ocf_to_net_income"] < cash_floor,
             f"经营现金流/净利润低于 {cash_floor:g}", display_value("ocf_to_net_income", row["ocf_to_net_income"])),
        ]
        for category, triggered, rule, evidence in rules:
            if triggered:
                issues.append((row["date"], row["entity"], category, rule, evidence))
    return pd.DataFrame(issues, columns=["date", "entity", "类别", "rule", "数值依据"])


def summary_text(metrics, anomalies):
    blocks = []
    for _, row in metrics.iterrows():
        period = f"{row['date']:%Y-%m-%d} {row['entity']}，利润表：{row['利润表期间']}，现金流量表：{row['现金流量表期间']}"
        facts = [f"{label} {display_value(key, row[key])}" for key, label in LABELS.items()
                 if key not in {"entity", "date"} and pd.notna(row[key])]
        blocks.append(period + "\n" + "，".join(facts) + "\n营收同比依据：" + row["营收同比依据"])
    records = [f"{row['date']:%Y-%m-%d} {row['entity']}：{row['类别']}，{row['rule']}（{row['数值依据']}）"
               for _, row in anomalies.iterrows()]
    return "\n\n".join(blocks) + "\n\n规则结果\n" + ("\n".join(records) or "可计算项目未触发规则")

"""Finance Copilot: upload and merge the three financial statements."""
import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from core.statement_import import STATEMENTS, merge_statements, read_statement

load_dotenv()
def account_total(data: pd.DataFrame, statement: str, names: list[str]) -> float:
    """Use a single reported total and leave ambiguous or missing inputs blank."""
    reported = data.loc[data["statement"] == statement]
    accounts = reported["account"].str.casefold()
    for name in names:
        values = reported.loc[accounts == name.casefold(), "amount"].dropna().unique()
        if len(values):
            return float(values[0]) if len(values) == 1 else float("nan")
    return float("nan")

def calculate_metrics(data: pd.DataFrame) -> pd.DataFrame:
    """Calculate common three-statement metrics from account names."""
    rows = []
    for date, entity in data[["date", "entity"]].drop_duplicates().itertuples(index=False):
        subset = data[(data["date"] == date) & (data["entity"] == entity)]
        revenue = account_total(subset, "income_statement", ["revenue", "营业收入", "营业总收入"])
        cost = account_total(subset, "income_statement", ["cost", "cost_of_sales", "营业成本"])
        net_income = account_total(subset, "income_statement", ["net_income", "net profit", "净利润"])
        assets = account_total(subset, "balance_sheet", ["total_assets", "assets", "资产总计", "资产合计"])
        liabilities = account_total(subset, "balance_sheet", ["total_liabilities", "liabilities", "负债合计", "负债总计"])
        equity = account_total(subset, "balance_sheet", ["所有者权益合计", "股东权益合计", "所有者权益(或股东权益)合计", "股东权益总计", "equity", "shareholders_equity", "所有者权益"])
        cash = account_total(subset, "balance_sheet", ["cash", "cash_and_cash_equivalents", "货币资金"])
        operating_cf = account_total(subset, "cash_flow", ["operating_cash_flow", "net_cash_from_operations", "经营活动现金流量净额", "经营活动产生的现金流量净额"])
        investing_cf = account_total(subset, "cash_flow", ["investing_cash_flow", "net_cash_from_investing", "投资活动现金流量净额", "投资活动产生的现金流量净额"])
        financing_cf = account_total(subset, "cash_flow", ["financing_cash_flow", "net_cash_from_financing", "筹资活动现金流量净额", "筹资活动产生的现金流量净额"])
        gross_profit = revenue - cost
        rows.append({"date": date, "entity": entity, "revenue": revenue, "cost": cost, "gross_profit": gross_profit, "gross_margin": gross_profit / revenue if revenue else pd.NA, "net_income": net_income, "net_margin": net_income / revenue if revenue else pd.NA, "total_assets": assets, "total_liabilities": liabilities, "equity": equity, "debt_to_asset": liabilities / assets if assets else pd.NA, "cash": cash, "operating_cash_flow": operating_cf, "investing_cash_flow": investing_cf, "financing_cash_flow": financing_cf, "ocf_to_net_income": operating_cf / net_income if net_income else pd.NA})
    return pd.DataFrame(rows).sort_values(["date", "entity"])

def find_anomalies(metrics: pd.DataFrame) -> pd.DataFrame:
    """Flag explainable cross-statement inconsistencies and threshold breaches."""
    issues = []
    for _, row in metrics.iterrows():
        rules = [(row["revenue"] <= 0, "利润表收入小于等于 0"), (row["gross_margin"] < 0.30, "毛利率低于 30%"), (row["net_income"] < 0, "净利润为负"), (row["debt_to_asset"] > 0.70, "资产负债率高于 70%"), (row["cash"] < 0, "资产负债表现金为负"), (row["operating_cash_flow"] < 0 and row["net_income"] > 0, "净利润为正但经营现金流为负"), (row["ocf_to_net_income"] < 0.80 and row["net_income"] > 0, "经营现金流/净利润低于 0.8")]
        for condition, reason in rules:
            if pd.notna(condition) and condition: issues.append({"date": row["date"], "entity": row["entity"], "rule": reason})
    return pd.DataFrame(issues, columns=["date", "entity", "rule"]).drop_duplicates()

def ask_ai(summary: str, question: str) -> str:
    key = os.getenv("OPENAI_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not key: return "未配置 API Key。以下是 Python 合并三表并计算出的结果：\n\n" + summary
    try:
        from openai import OpenAI
        client = OpenAI(api_key=key, base_url=os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com"))
        prompt = f"你是财务分析助手。只根据以下三表计算结果回答，不要编造数字。\n{summary}\n问题：{question}"
        result = client.chat.completions.create(model=os.getenv("OPENAI_MODEL", "deepseek-chat"), messages=[{"role": "user", "content": prompt}], temperature=0.2)
        return result.choices[0].message.content
    except Exception as exc: return f"AI 调用失败，基础结果仍可用：{exc}\n\n{summary}"

st.set_page_config(page_title="Finance Copilot", page_icon="📊", layout="wide")
st.title("📊 Finance Copilot")
st.caption("上传三张财务报表 → Python 合并 → 三表指标分析 → 异常检测 → AI 总结")
st.subheader("第一步：上传三张财务报表")
st.caption("可直接上传数据库导出的 Excel 或 CSV。宽表请填写一次公司名称，三表请使用同一币种和报表口径。")
company = st.text_input("公司名称（宽表必填）", key="company")
balance_file = st.file_uploader("资产负债表", type=["xlsx", "csv"], key="balance")
income_file = st.file_uploader("利润表", type=["xlsx", "csv"], key="income")
cashflow_file = st.file_uploader("现金流量表", type=["xlsx", "csv"], key="cashflow")
if balance_file and income_file and cashflow_file:
    try:
        merged = merge_statements(balance_file, income_file, cashflow_file, company)
        coverage = merged.groupby(["entity", "date"])["statement"].nunique()
        metrics = calculate_metrics(merged)
        anomalies = find_anomalies(metrics)
        st.subheader("第二步：Python 合并结果")
        st.dataframe(merged, hide_index=True)
        st.download_button("下载合并后的三表", merged.to_csv(index=False).encode("utf-8-sig"), "merged_financial_statements.csv", "text/csv")
        st.subheader("第三步：三表指标与异常")
        if coverage.lt(len(STATEMENTS)).any():
            st.warning("部分公司和报告期的三表未齐全。指标仅使用同一公司、同一报告期的可用科目。")
        st.caption("空白指标表示所需科目缺失、名称未匹配、金额冲突或分母为零。利润与现金流需使用相同累计期间。")
        st.dataframe(metrics, hide_index=True)
        st.dataframe(anomalies, hide_index=True)
        st.subheader("第四步：AI 总结")
        summary = metrics.to_string(index=False) + "\n异常：\n" + anomalies.to_string(index=False)
        question = st.text_input("让 AI 总结什么？", "请从盈利能力、偿债风险和现金流质量三个方面总结")
        if st.button("生成总结"): st.write(ask_ai(summary, question))
    except Exception as exc:
        st.error(f"三表处理失败：{exc}")
else:
    st.info("请同时上传资产负债表、利润表和现金流量表。")

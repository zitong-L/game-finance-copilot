"""Local Streamlit interface for the three-statement workflow."""
from zipfile import BadZipFile

import streamlit as st

from core.demo_reports import demo_reports
from core.report_analysis import ACCOUNTS, LABELS, PERIODS, analyze, find_anomalies, summary_text
from core.statement_import import STATEMENTS, merge_statements

AI_LIMIT = 3


def ask_ai(summary, question, key):
    from openai import OpenAI

    client = OpenAI(
        api_key=key, base_url="https://api.deepseek.com",
        timeout=30, max_retries=0,
    )
    instructions = (
        "根据已核算事实，用中文写发现、数字依据和待核实事项。"
        "引用报告期和现有数字，保留金额单位。使用提供的同比及其基准。"
        "不同累计期间不可直接比较，期间未确认则说明。"
        "把示例阈值预警与报表勾稽差异区分开，缺失数据不作推断。"
    )
    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": f"分析问题：{question}\n\n核算结果：\n{summary}"},
        ],
        temperature=0.2,
        max_tokens=1200,
        extra_body={"thinking": {"type": "disabled"}},
    )
    return response.choices[0].message.content


st.set_page_config(page_title="Finance Copilot", layout="wide")
st.title("Finance Copilot")
st.caption("三表导入、指标复核、经营预警与 AI 总结")

mode = st.radio("数据来源", ["上传报表", "加载示例报表"], horizontal=True)
demo = mode == "加载示例报表"
if demo:
    st.info("正在分析虚构的示例公司。包含上年同期、年末与本年中期的数据。")
    files, company = demo_reports(), "示例公司"
else:
    st.caption("三份文件请选用同一币种、金额单位口径及合并范围。长表金额请以元提供。")
    company = st.text_input("公司名称（宽表必填）", key="company")
    files = [
        st.file_uploader(name, type=["xlsx", "csv"], key=key)
        for name, key in zip(STATEMENTS, ("balance", "income", "cashflow"))
    ]
if not all(files):
    st.info("请同时上传资产负债表、利润表和现金流量表。")
    st.stop()

try:
    for file in files:
        file.seek(0)
    merged = merge_statements(*files, company)
except (ValueError, OSError, BadZipFile) as exc:
    st.error(f"三表处理失败：{exc}")
    st.stop()

st.subheader("合并结果与报告期间")
st.dataframe(merged, hide_index=True)
st.download_button("下载合并后的三表", merged.to_csv(index=False).encode("utf-8-sig"),
                   "merged_financial_statements.csv", "text/csv")

if demo:
    income_basis = cash_basis = PERIODS[1]
else:
    st.caption("每张表选择一种适用于整份文件的期间口径。混合口径或无法确认时，选「未确认」。")
    income_basis = st.selectbox("利润表期间", PERIODS, key="income_basis")
    cash_basis = st.selectbox("现金流量表期间", PERIODS, key="cash_basis")
if merged.groupby(["entity", "date"])["statement"].nunique().lt(len(STATEMENTS)).any():
    st.warning("部分公司和报告期的三表未齐全。对应指标使用该报告期内可用的科目。")
if PERIODS[0] in (income_basis, cash_basis) or income_basis != cash_basis:
    st.caption("跨表现金质量比较需要同口径利润和现金流。部分比较会留空。")

overrides = {}
with st.expander("查看导入科目和修正映射"):
    recognized = set()
    for key, (statement, label, aliases) in ACCOUNTS.items():
        accounts = sorted(merged.loc[merged["statement"] == statement, "account"].unique())
        chosen = st.selectbox(
            label, [None, *accounts], key=f"mapping_{mode}_{key}",
            format_func=lambda value: value or "自动识别",
        )
        if chosen:
            overrides[key] = chosen
        recognized.update((statement, account.casefold()) for account in (*aliases, *((chosen,) if chosen else ())))
    imported = merged[["statement", "account"]].drop_duplicates()
    other = [f"{statement} · {account}" for statement, account in imported.itertuples(index=False, name=None)
             if (statement, account.casefold()) not in recognized]
    if other:
        st.caption("未纳入当前指标的科目")
        st.text("\n".join(other))

metrics, sources = analyze(merged, income_basis, cash_basis, overrides)
st.subheader("财务指标")
st.dataframe(metrics, hide_index=True, column_config=LABELS)
with st.expander("查看指标公式与原表依据"):
    formulas = {
        "毛利率": ("（营业收入 − 营业成本）÷ 营业收入", ["营业收入", "营业成本"]),
        "净利率": ("净利润 ÷ 营业收入", ["净利润", "营业收入"]),
        "资产负债率": ("总负债 ÷ 总资产", ["总负债", "总资产"]),
        "营收同比": ("（本期营收 − 上年同期营收）÷ 上年同期营收", ["营业收入"]),
        "经营现金流／净利润": ("经营现金流 ÷ 净利润", ["经营现金流", "净利润"]),
    }
    metric = st.selectbox("选择要复核的指标", [*formulas, "全部科目"], key="evidence")
    shown_sources = sources
    if metric in formulas:
        formula, inputs = formulas[metric]
        st.caption(f"{metric} = {formula}")
        shown_sources = sources[sources["指标"].isin(inputs)]
    st.caption("原表行号从 1 开始。空白指标表示口径不适用、所需科目缺失、金额冲突或无法计算。")
    st.dataframe(shown_sources, hide_index=True)

st.subheader("报表核对与经营预警")
with st.expander("调整经营预警阈值"):
    st.caption("这些是演示阈值，可按公司历史水平调整。勾稽检查使用 1 元或总资产百万分之一中的较大值作为容差。")
    margin = st.number_input("毛利率下限（%）", min_value=-100, max_value=100, value=30)
    debt = st.number_input("资产负债率上限（%）", min_value=0, max_value=300, value=70)
    cash = st.number_input("经营现金流／净利润下限（倍）", min_value=0.0, value=0.8, step=0.1)
anomalies = find_anomalies(metrics, margin / 100, debt / 100, cash)
st.dataframe(anomalies, hide_index=True)
if anomalies.empty:
    st.caption("可计算的项目未触发规则。")

st.subheader("AI 总结")
summary = summary_text(metrics, anomalies)
with st.expander("查看用于总结的财务事实"):
    st.text(summary)
st.caption("点击生成时，密钥会经本应用的云端服务器发给 DeepSeek。DeepSeek 也会收到公司名、报告期、指标、异常依据和你的问题。调用计入你自己的 API 账号。")
question = st.text_input("让 AI 总结什么？", "请从盈利能力、偿债风险和现金流质量三个方面总结")
attempts = st.session_state.get("ai_attempts", 0)
limit_reached = attempts >= AI_LIMIT
with st.form("visitor_deepseek", clear_on_submit=True, enter_to_submit=False):
    key = st.text_input("你自己的 DeepSeek API Key", type="password",
                        key=f"visitor_key_{attempts}", disabled=limit_reached)
    submitted = st.form_submit_button("生成总结", disabled=limit_reached)

if submitted and not limit_reached:
    key = key.strip()
    if not key:
        st.warning("请填写你自己的 DeepSeek API Key。")
    else:
        try:
            answer = ask_ai(summary, question, key)
            error = False
        except Exception:
            answer, error = None, True
        st.session_state["ai_result"] = (summary, question, answer, error)
        st.session_state["ai_attempts"] = attempts + 1
        st.rerun()

st.caption(f"本次页面会话剩余调用次数 {AI_LIMIT - attempts}/{AI_LIMIT}。")
saved = st.session_state.get("ai_result")
if saved and saved[:2] == (summary, question):
    if saved[3]:
        st.warning("DeepSeek 暂时无法生成总结。请检查密钥是否有效、API 额度是否充足，或稍后再试。")
    else:
        st.markdown(saved[2] or "模型未返回文字。")

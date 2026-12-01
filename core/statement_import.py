"""Convert database exports to one record per company, date and account."""
from datetime import date, datetime
import math
import re
import unicodedata

import pandas as pd


REQUIRED_COLUMNS = ["date", "entity", "account", "amount"]
STATEMENTS = {"资产负债表": "balance_sheet", "利润表": "income_statement", "现金流量表": "cash_flow"}
MISSING = {"", "-", "--", "—", "–", "不适用", "n/a", "na"}


def clean(value):
    return "" if pd.isna(value) else unicodedata.normalize("NFKC", str(value)).strip()


def account_label(value):
    name = re.sub(r"^[一二三四五六七八九十]+、\s*", "", clean(value))
    return re.sub(r"^(?:加|减):\s*", "", name)


def report_date(value):
    if isinstance(value, (date, datetime)):
        return pd.Timestamp(value).normalize()
    value = clean(value)
    if re.fullmatch(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}", value):
        return pd.to_datetime(value, errors="coerce")
    return pd.NaT


def read_wide(data, company):
    header = next((i for i, value in enumerate(data.iloc[:, 0])
                   if clean(value).startswith(("项目名称", "科目名称", "报表项目"))), None)
    if header is None:
        raise ValueError("找不到项目名称表头，请保留数据库导出的原表头")
    if not company.strip():
        raise ValueError("请在网页填写公司名称")

    label = clean(data.iat[header, 0])
    unit_match = re.search(r"单位\s*:\s*([^)]*)", label)
    unit = unit_match.group(1).strip() if unit_match else ""
    scales = {"": 1, "元": 1, "千元": 1_000, "万元": 10_000, "百万元": 1_000_000, "亿元": 100_000_000}
    if unit not in scales:
        raise ValueError(f"无法识别金额单位 {unit}，请核对数据库导出设置")

    dates = data.iloc[header].map(report_date).ffill()
    next_row = data.iloc[header + 1] if header + 1 < len(data) else None
    amount_headers = {"数值", "金额"}
    has_subheader = next_row is not None and (
        next_row.iloc[1:].map(clean).isin(amount_headers | {"同比", "环比", "同比增长率"}).any()
    )
    columns = []
    for col in range(1, len(dates)):
        if pd.isna(dates.iloc[col]):
            continue
        kind = clean(next_row.iloc[col]) if has_subheader else ""
        own_date = report_date(data.iat[header, col])
        if kind in amount_headers or (not kind and pd.notna(own_date)):
            columns.append((col, dates.iloc[col]))
    if not columns or len({day for _, day in columns}) != len(columns):
        raise ValueError("无法为每个报告期确定唯一的数值列")

    rows = []
    for i in range(header + 1 + int(has_subheader), len(data)):
        account = account_label(data.iat[i, 0])
        if not account:
            continue
        for col, day in columns:
            raw_amount = clean(data.iat[i, col])
            if raw_amount.lower() in MISSING:
                continue
            amount = raw_amount.replace(",", "")
            if amount.startswith("(") and amount.endswith(")"):
                amount = "-" + amount[1:-1]
            try:
                value = float(amount) * scales[unit]
                if not math.isfinite(value):
                    raise ValueError
            except ValueError:
                raise ValueError(f"第 {i + 1} 行「{account}」在 {day:%Y-%m-%d} 的金额无法识别") from None
            rows.append((day, company.strip(), account, value, i + 1))
    return pd.DataFrame(rows, columns=[*REQUIRED_COLUMNS, "source_row"])


def read_statement(uploaded_file, statement_name, company=""):
    try:
        name = str(getattr(uploaded_file, "name", "")).lower()
        if name.endswith(".xlsx"):
            with pd.ExcelFile(uploaded_file, engine="openpyxl") as workbook:
                sheet = "data" if "data" in workbook.sheet_names else workbook.sheet_names[0]
                raw = pd.read_excel(workbook, sheet_name=sheet, header=None, dtype=object)
        else:
            try:
                raw = pd.read_csv(uploaded_file, header=None, dtype=object, encoding="utf-8-sig")
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                raw = pd.read_csv(uploaded_file, header=None, dtype=object, encoding="gb18030")
        if raw.empty:
            raise ValueError("文件没有数据")
        headers = raw.iloc[0].map(clean)
        if set(REQUIRED_COLUMNS).issubset(headers):
            data = raw.iloc[1:].set_axis(headers, axis=1)[REQUIRED_COLUMNS].copy()
            data["source_row"] = data.index + 1
            data["date"] = data["date"].map(report_date)
            data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
            data["entity"] = data["entity"].map(clean)
            data["account"] = data["account"].map(account_label)
            valid = data["amount"].map(math.isfinite) & data["date"].notna()
            valid &= data["entity"].ne("") & data["account"].ne("")
            if not valid.all():
                raise ValueError("长表中包含无效日期、金额或空白公司及科目")
        else:
            data = read_wide(raw, company)
        if data.empty:
            raise ValueError("未找到可用金额")
        return data.assign(statement=STATEMENTS[statement_name])
    except (ValueError, ImportError) as exc:
        raise ValueError(f"{statement_name}：{exc}") from exc


def merge_statements(balance_file, income_file, cashflow_file, company=""):
    files = (balance_file, income_file, cashflow_file)
    frames = [read_statement(file, label, company) for label, file in zip(STATEMENTS, files)]
    return pd.concat(frames, ignore_index=True).sort_values(["date", "entity", "statement", "account"])

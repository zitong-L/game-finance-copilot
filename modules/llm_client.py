"""
LLM client for Game Finance Copilot.
Uses DeepSeek API (OpenAI-compatible) for AI-powered financial analysis.
Gracefully returns None when API key is not configured — no crashes.
"""

import os
from typing import Optional, List, Dict

from openai import OpenAI


DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"

SYSTEM_PROMPT = """You are a Game Finance Business Partner (财务BP) reporting to the CFO of a top-tier gaming company.

CRITICAL — Every response MUST follow this exact structure:

## Executive Summary
Three lines maximum. State the overall revenue trend, the single most important driver, and the top risk or action item. Cite one specific number.

## Core Findings
- 3 bullet points, each one line
- Each starts with a key metric + number, then a brief interpretation

## Key Risks
- 2-3 bullet points, each one line
- Format: "[Risk description] — Severity: High/Medium/Low"

## Recommended Actions
- 3 bullet points, each one line
- Format: "• [Action verb] — [Expected impact in one sentence]"

Rules:
- Never write paragraphs. Every line is a bullet or a short header.
- Every bullet must contain at least one specific number.
- Speak like a CFO: authoritative, precise, zero fluff.
- Respond in Chinese. Use English only if the user asks in English.
- Never say "based on the data" or "according to the metrics provided" — just state facts.
- If metrics are healthy, say so briefly and recommend 1-2 monitoring priorities."""


def get_api_key() -> Optional[str]:
    """Read DeepSeek API key from environment variable."""
    return os.environ.get("DEEPSEEK_API_KEY")


def get_client() -> Optional[OpenAI]:
    """Create an OpenAI-compatible client for DeepSeek, or None if key is missing."""
    api_key = get_api_key()
    if not api_key:
        return None
    return OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)


def build_financial_context(
    df,
    monthly,
    anomaly_df,
    root_causes,
    games: List[str],
    regions: List[str],
    total_revenue: float,
    total_users: float,
    avg_arpu: float,
    avg_roi: float,
    avg_margin: float,
    rev_mom: Optional[float],
    n_months: int,
    game_rev,
    region_rev,
) -> str:
    """Build a compact financial summary from the filtered dataframe.
    Only sends summarized metrics — never the full dataframe."""

    date_min = df["date"].min().strftime("%Y-%m-%d")
    date_max = df["date"].max().strftime("%Y-%m-%d")
    overall_payrate = df["paying_users"].sum() / df["dau"].sum() if df["dau"].sum() else 0

    top_game = game_rev.index[0]
    top_game_rev = game_rev.iloc[0]
    top_game_share = top_game_rev / total_revenue if total_revenue else 0
    worst_game = game_rev.index[-1]

    top_region = region_rev.index[0]
    top_region_rev = region_rev.iloc[0]
    worst_region = region_rev.index[-1]
    worst_region_rev = region_rev.iloc[-1]

    lines = [
        f"## Financial Data Context",
        f"Period: {date_min} to {date_max} ({n_months} monthly periods)",
        f"Games: {', '.join(games)}",
        f"Regions: {', '.join(regions)}",
        "",
        "### Key Metrics",
        f"- Total Revenue: ${total_revenue:,.0f}",
        f"- Total DAU: {total_users:,.0f}",
        f"- Average ARPU: ${avg_arpu:.2f}",
        f"- Average ARPPU: ${df['revenue'].sum() / df['paying_users'].sum() if df['paying_users'].sum() else 0:,.2f}",
        f"- Pay Rate: {overall_payrate:.2%}",
        f"- Gross Margin: {avg_margin:.1%}",
        f"- Marketing ROI: {avg_roi:.2f}",
        f"- Revenue MoM (latest): {f'{rev_mom:+.1%}' if rev_mom is not None else 'N/A'}",
        "",
        "### Latest Month KPIs",
    ]

    if len(monthly) >= 1:
        lm = monthly.iloc[-1]
        lines.extend([
            f"- Latest Month Revenue: ${lm['revenue']:,.0f}",
            f"- Latest Month DAU: {lm['dau']:,.0f}",
            f"- Latest Month Pay Rate: {lm['pay_rate']:.2%}",
            f"- Latest Month ARPU: ${lm['arpu']:.2f}",
            f"- Latest Month ARPPU: ${lm['arppu']:.2f}",
            f"- Latest Month Marketing ROI: {lm['roi']:.2f}",
            f"- Latest Month Gross Margin: {lm['margin']:.1%}",
        ])

        if len(monthly) >= 2:
            prev = monthly.iloc[-2]
            lines.extend([
                "",
                "### Latest Month-over-Month Changes",
                f"- Revenue: ${prev['revenue']:,.0f} -> ${lm['revenue']:,.0f}",
                f"- DAU: {prev['dau']:,.0f} -> {lm['dau']:,.0f}",
                f"- Pay Rate: {prev['pay_rate']:.2%} -> {lm['pay_rate']:.2%}",
                f"- ARPPU: ${prev['arppu']:.2f} -> ${lm['arppu']:.2f}",
                f"- ROI: {prev['roi']:.2f} -> {lm['roi']:.2f}",
                f"- Gross Margin: {prev['margin']:.1%} -> {lm['margin']:.1%}",
            ])

    lines.extend([
        "",
        "### Game Revenue Ranking",
    ])
    for g_name, g_rev in game_rev.items():
        share = g_rev / total_revenue if total_revenue else 0
        lines.append(f"- {g_name}: ${g_rev:,.0f} ({share:.1%})")

    lines.extend([
        "",
        "### Region Revenue Ranking",
    ])
    for r_name, r_rev in region_rev.items():
        share = r_rev / total_revenue if total_revenue else 0
        lines.append(f"- {r_name}: ${r_rev:,.0f} ({share:.1%})")

    lines.extend([
        f"",
        f"### Anomalies: {len(anomaly_df)} detected",
    ])
    if not anomaly_df.empty:
        for _, anom in anomaly_df.head(10).iterrows():
            lines.append(f"- {anom['date']} | {anom['game']} / {anom['region']}: {anom['reasons']}")

    if root_causes:
        lines.append("")
        lines.append("### Revenue Decline Root Causes")
        for rc in root_causes[:10]:
            lines.append(
                f"- {rc['game']}/{rc['region']}: {rc['rev_delta_pct']:+.1%}, "
                f"primary cause: {rc['primary_cause']}"
            )

    return "\n".join(lines)


def chat(user_question: str, financial_context: str, chat_history: Optional[List[Dict[str, str]]] = None) -> Optional[str]:
    """Send a question + financial context to DeepSeek and return the response.
    Returns None if the API key is not configured.
    """
    client = get_client()
    if client is None:
        return None

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if chat_history:
        messages.extend(chat_history)

    messages.append({
        "role": "user",
        "content": (
            f"Financial data:\n{financial_context}\n\n"
            f"Question: {user_question}"
        ),
    })

    try:
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=messages,
            temperature=0.5,
            max_tokens=1024,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"[LLM Error] Failed to get response from DeepSeek API: {str(e)}"


def generate_management_brief(financial_context: str) -> Optional[str]:
    """Generate a structured management brief using the LLM.
    Returns None if the API key is not configured.
    """
    client = get_client()
    if client is None:
        return None

    prompt = f"""Produce a one-page Management Brief in Chinese from the data below. Follow this exact structure:

## Executive Summary
Three lines. State revenue level, direction, and the #1 management priority.

## Core Findings
- 3 bullets, one line each, each with a specific number

## Key Risks
- 2-3 bullets with severity: High / Medium / Low

## Recommended Actions
- 3 bullets, one line each, prioritized by urgency

Rules: no paragraphs, every bullet has a number, CFO tone, concise.

Data:
{financial_context}"""

    try:
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.5,
            max_tokens=1536,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"[LLM Error] Failed to generate management brief: {str(e)}"

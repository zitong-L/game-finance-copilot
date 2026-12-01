"""Fictional three-statement data for trying the import flow."""
from io import StringIO


def demo_reports():
    dates = ("2025-06-30", "2025-12-31", "2026-06-30")
    statements = (
        {"资产合计": (1000, 1100, 1200), "负债合计": (600, 640, 770),
         "所有者权益合计": (400, 460, 420), "货币资金": (100, 120, 90)},
        {"营业收入": (500, 1150, 550), "营业成本": (320, 750, 420),
         "净利润": (80, 150, 45)},
        {"经营活动现金流量净额": (90, 160, -20),
         "投资活动现金流量净额": (-25, -90, -30), "筹资活动现金流量净额": (10, 25, 5)},
    )
    files = []
    for statement in statements:
        lines = ["项目名称(单位:万元)," + ",".join(dates), ",数值,数值,数值"]
        for account, balances in statement.items():
            lines.append(account + "," + ",".join(map(str, balances)))
        files.append(StringIO("\n".join(lines)))
    return files

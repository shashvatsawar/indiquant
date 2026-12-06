"""Interactive Streamlit Research, Data Quality & Paper-Trading Dashboard.

Run locally with:
    .venv/bin/streamlit run src/indiquant/reporting/streamlit_app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from indiquant.config import load_platform_config


def main() -> None:
    st.set_page_config(page_title="IndiQuant Research Platform", layout="wide")
    cfg = load_platform_config()

    st.title("IndiQuant — Indian Equities Quantitative Research Platform")
    st.warning(
        "Research & Paper-Trading Dashboard Only. Live broker execution is permanently disabled. "
        "Historical backtest results are simulations, not guaranteed future returns."
    )

    tabs = st.tabs(["Data Quality", "Experiment Registry", "Paper Trading Monitor", "HTML Reports"])

    with tabs[0]:
        st.header("Data Quality Validation Reports")
        q_files = sorted(cfg.paths.quality_reports_dir.glob("*_quality_report.json"))
        if not q_files:
            st.info("No quality reports generated yet. Run `indiquant validate` or the research pipeline.")
        else:
            sel = st.selectbox("Select Quality Report", q_files, format_func=lambda p: p.name)
            data = json.loads(Path(sel).read_text(encoding="utf-8"))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Gate Status", "APPROVED" if data["approved_for_investment_grade"] else "BLOCKED")
            c2.metric("Coverage", f"{data['coverage_pct']:.2f}%")
            c3.metric("Securities", data["num_securities"])
            c4.metric("Total Rows", f"{data['num_rows']:,}")
            st.dataframe(pd.DataFrame(data["checks"]), use_container_width=True)

    with tabs[1]:
        st.header("Experiment Tracking History")
        exp_files = sorted(cfg.paths.experiments_dir.glob("EXP-*.json"), reverse=True)
        if not exp_files:
            st.info("No logged experiments found yet.")
        else:
            rows = []
            for f in exp_files:
                e = json.loads(f.read_text(encoding="utf-8"))
                rows.append(
                    {
                        "ID": e["experiment_id"],
                        "Strategy": f"{e['strategy_name']} v{e['strategy_version']}",
                        "Dataset": e["dataset_id"],
                        "Mode": e["execution_mode"],
                        "Period": e["test_period"],
                        "Commit": e["code_commit"],
                        "Net CAGR": round(e["metrics"].get("net_cagr", 0.0) * 100, 2),
                        "Sharpe": round(e["metrics"].get("sharpe_ratio", 0.0), 2),
                        "Max DD %": round(e["metrics"].get("max_drawdown", 0.0) * 100, 2),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

    with tabs[2]:
        st.header("Isolated Paper Trading State")
        state_file = cfg.paths.paper_trading_dir / "paper_state.json"
        if not state_file.exists():
            st.info("No paper-trading state file found yet.")
        else:
            st_data = json.loads(state_file.read_text(encoding="utf-8"))
            c1, c2, c3 = st.columns(3)
            c1.metric("Paper NAV (₹)", f"₹{st_data['nav']:,.2f}")
            c2.metric("Cash (₹)", f"₹{st_data['cash']:,.2f}")
            c3.metric("Open Positions", len(st_data["positions"]))
            if st_data["daily_pnl_ledger"]:
                pnl_df = pd.DataFrame(st_data["daily_pnl_ledger"])
                st.line_chart(pnl_df.set_index("date")["nav"])
                st.dataframe(pnl_df.tail(20), use_container_width=True)
            if st_data["alerts"]:
                st.subheader("Paper Trading Alerts")
                st.dataframe(pd.DataFrame(st_data["alerts"]), use_container_width=True)

    with tabs[3]:
        st.header("Generated Interactive HTML Research Reports")
        reports = sorted(cfg.paths.reports_dir.glob("*.html"), reverse=True)
        if not reports:
            st.info("No HTML reports generated yet.")
        else:
            for r in reports:
                st.write(f"- `{r}`")


if __name__ == "__main__":
    main()

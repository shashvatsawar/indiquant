"""Unified CLI for IndiQuant Quantitative Trading Research Platform."""

from __future__ import annotations

from datetime import date

import typer
from rich.console import Console
from rich.table import Table

from indiquant.config import load_platform_config
from indiquant.data.calendar import NSETradingCalendar
from indiquant.data.ingestion.nse_udiff import NSEUDiFFAdapter
from indiquant.data.storage import MarketDataStore
from indiquant.data.validation import DataValidationEngine

app = typer.Typer(help="IndiQuant: Production-Grade Indian Equities Quant Research Platform")
console = Console()


@app.command()
def info() -> None:
    """Display platform configuration and safety locks."""
    cfg = load_platform_config()
    table = Table(title=cfg.name)
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Version", cfg.version)
    table.add_row("Initial Capital", f"₹{cfg.initial_capital_inr:,.0f}")
    table.add_row("Research Hurdle / Target CAGR", f"{cfg.research_hurdle_cagr:.0%} / {cfg.preferred_target_cagr:.0%}")
    table.add_row("Live Trading Enabled", str(cfg.execution_safety.live_trading_enabled))
    table.add_row("Data Root", str(cfg.paths.data_root))
    console.print(table)


@app.command("ingest-nse")
def ingest_nse(
    start: str = typer.Option(..., help="Start date YYYY-MM-DD"),
    end: str = typer.Option(..., help="End date YYYY-MM-DD"),
    incremental: bool = typer.Option(True, help="Skip already cached trading days"),
) -> None:
    """Download official NSE UDiFF daily Bhavcopies into immutable raw storage."""
    cfg = load_platform_config()
    cfg.paths.ensure_directories()
    store = MarketDataStore(cfg.paths.raw_dir, cfg.paths.processed_dir, cfg.paths.duckdb_path)
    adapter = NSEUDiFFAdapter(store=store, calendar=NSETradingCalendar())
    res = adapter.ingest(date.fromisoformat(start), date.fromisoformat(end), incremental=incremental)
    console.print(
        f"[bold green]Ingestion complete:[/bold green] fetched={res.fetched_days}, "
        f"cached={res.skipped_cached_days}, failed={len(res.failed_days)}, rows={res.total_rows:,}"
    )


@app.command("validate")
def validate_dataset(
    dataset_id: str = typer.Argument(..., help="Processed dataset ID to validate"),
    source_provider: str = typer.Option("nse_udiff", help="Source provider name"),
    survivorship_free: bool = typer.Option(True, help="Whether dataset includes delisted stocks"),
) -> None:
    """Run all 12 automated validation checks and update the investment-grade approval gate."""
    cfg = load_platform_config()
    cfg.paths.ensure_directories()
    store = MarketDataStore(cfg.paths.raw_dir, cfg.paths.processed_dir, cfg.paths.duckdb_path)
    df = store.read_processed_bars(dataset_id, require_approved=False)
    engine = DataValidationEngine(calendar=NSETradingCalendar())
    report = engine.validate(
        df=df,
        dataset_id=dataset_id,
        source_provider=source_provider,
        survivorship_bias_free=survivorship_free,
    )
    json_p, md_p = report.save(cfg.paths.quality_reports_dir)
    store.mark_dataset_validation(dataset_id, approved=report.approved_for_investment_grade)
    status = "[bold green]APPROVED[/bold green]" if report.approved_for_investment_grade else "[bold red]BLOCKED[/bold red]"
    console.print(f"Dataset `{dataset_id}` validation gate: {status}")
    console.print(f"JSON report: {json_p}\nMarkdown summary: {md_p}")


if __name__ == "__main__":
    app()

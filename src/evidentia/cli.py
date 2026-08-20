"""Evidentia command line interface."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from evidentia import __version__
from evidentia.config import get_settings
from evidentia.evals.dataset import DatasetError, load_dataset, load_default_dataset
from evidentia.evals.retrieval import RetrievalEvaluator, persist_report
from evidentia.models.evaluation import RetrievalEvalReport
from evidentia.observability import configure_logging
from evidentia.runtime import Runtime

app = typer.Typer(
    name="evidentia",
    help="Autonomous Research & Evidence Intelligence Platform",
    no_args_is_help=True,
    add_completion=False,
)
eval_app = typer.Typer(
    name="eval", help="Evaluation suites (design doc §20-§24)", no_args_is_help=True
)
dataset_app = typer.Typer(
    name="dataset", help="Benchmark corpora and gold sets (§20)", no_args_is_help=True
)
app.add_typer(eval_app)
app.add_typer(dataset_app)

console = Console()

NamespaceOption = Annotated[
    str | None, typer.Option("--namespace", "-n", help="Tenant / corpus namespace.")
]


@app.command()
def version() -> None:
    """Print the installed version."""
    console.print(f"evidentia {__version__}")


@app.command()
def config() -> None:
    """Show the resolved configuration, with secrets masked."""
    settings = get_settings()
    table = Table(title="Evidentia configuration")
    table.add_column("setting", style="cyan", no_wrap=True)
    table.add_column("value", style="white")

    for name in settings.__class__.model_fields:
        value = getattr(settings, name)
        if value is None:
            rendered = "[dim]unset[/dim]"
        elif name.endswith("_api_key"):
            rendered = "[green]set[/green]"
        else:
            rendered = str(value)
        table.add_row(name, rendered)
    console.print(table)


@app.command()
def ingest(
    path: Annotated[Path, typer.Argument(help="File or directory to ingest.")],
    namespace: NamespaceOption = None,
    force: Annotated[
        bool, typer.Option("--force", help="Re-index even if content is unchanged (§34).")
    ] = False,
) -> None:
    """Ingest a document or directory into the knowledge layer."""

    async def _run() -> None:
        async with await Runtime.create() as runtime:
            target_namespace = namespace or runtime.settings.default_namespace
            if path.is_dir():
                results = await runtime.pipeline.ingest_directory(
                    path, namespace=target_namespace, force=force
                )
            else:
                results = [
                    await runtime.pipeline.ingest_path(
                        path, namespace=target_namespace, force=force
                    )
                ]

            table = Table(title=f"Ingested into '{target_namespace}'")
            table.add_column("document", style="cyan")
            table.add_column("status")
            table.add_column("chunks", justify="right")
            table.add_column("vectors", justify="right")
            for result in results:
                status = "[yellow]skipped[/yellow]" if result.skipped else "[green]indexed[/green]"
                table.add_row(
                    result.document_id,
                    status,
                    str(result.chunks_written),
                    str(result.vectors_written),
                )
            console.print(table)
            for result in results:
                for warning in result.warnings:
                    console.print(f"[yellow]warning[/yellow] {result.document_id}: {warning}")

    asyncio.run(_run())


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="The search query.")],
    namespace: NamespaceOption = None,
    top_k: Annotated[int, typer.Option("--top-k", "-k", help="Results to return.")] = 8,
    debug: Annotated[bool, typer.Option("--debug", help="Show the full rank trace (§11).")] = False,
) -> None:
    """Run hybrid retrieval for a query."""

    async def _run() -> None:
        async with await Runtime.create() as runtime:
            result = await runtime.retriever.search(
                query,
                namespace=namespace or runtime.settings.default_namespace,
                top_k=top_k,
                debug=debug,
            )

            if not result.evidence:
                console.print(
                    "[yellow]No results.[/yellow] Is anything ingested in this namespace?"
                )
                return

            table = Table(title=f"Results for: {query}", show_lines=debug)
            table.add_column("#", justify="right", style="dim", width=3)
            table.add_column("section", style="cyan", max_width=22, overflow="ellipsis")
            table.add_column("legs", width=6)
            if debug:
                # The §11 audit trail: which leg found it, at what rank, and what each
                # stage scored it.
                table.add_column("d", justify="right", width=3)
                table.add_column("s", justify="right", width=3)
                table.add_column("rrf", justify="right", width=7)
                table.add_column("rank", justify="right", width=6)
            table.add_column("text", overflow="fold")

            for item in result.evidence:
                row = [str(item.final_rank), item.section or "-", item.retrieved_by]
                if debug:
                    row += [
                        str(item.dense_rank or "-"),
                        str(item.sparse_rank or "-"),
                        f"{item.rrf_score:.5f}",
                        f"{item.rerank_score:.3f}" if item.rerank_score is not None else "-",
                    ]
                # In debug mode the ranks are the point, so keep rows compact.
                row.append(" ".join(item.text.split())[: 100 if debug else 220])
                table.add_row(*row)
            console.print(table)

            if debug and result.debug is not None:
                info = result.debug
                console.print(
                    f"[dim]dense={info.dense_candidates} sparse={info.sparse_candidates} "
                    f"fused={info.fused_candidates} returned={info.reranked_candidates} "
                    f"reranked={info.reranker_used} total={info.total_ms:.0f}ms[/dim]"
                )
                if info.classification is not None:
                    classification = info.classification
                    console.print(
                        f"[dim]intent={classification.intent} "
                        f"lexical_weight={classification.lexical_weight:.2f} "
                        f"filters={info.metadata_filter or '{}'}[/dim]"
                    )
                for note in info.notes:
                    console.print(f"[yellow]note[/yellow] {note}")

    asyncio.run(_run())


@dataset_app.command("list")
def dataset_list() -> None:
    """Show the BEIR benchmarks this importer knows about."""
    from evidentia.datasets.beir import KNOWN_DATASETS

    table = Table(title="Available BEIR datasets")
    table.add_column("name", style="cyan")
    table.add_column("description")
    for name, description in KNOWN_DATASETS.items():
        table.add_row(name, description)
    console.print(table)
    console.print("\n[dim]evidentia dataset import scifact -n scifact[/dim]")


@dataset_app.command("import")
def dataset_import(
    name: Annotated[str, typer.Argument(help="BEIR dataset name, e.g. scifact.")],
    namespace: NamespaceOption = None,
    split: Annotated[str, typer.Option("--split", help="qrels split to convert.")] = "test",
    limit: Annotated[
        int | None, typer.Option("--limit", help="Ingest only the first N documents (smoke test).")
    ] = None,
    cache_dir: Annotated[
        Path, typer.Option("--cache-dir", help="Where to download BEIR archives.")
    ] = Path("datasets/beir"),
    estimate_only: Annotated[
        bool,
        typer.Option("--estimate-only", help="Report embedding token cost and exit."),
    ] = False,
    force: Annotated[bool, typer.Option("--force", help="Re-index existing documents.")] = False,
) -> None:
    """Download a BEIR benchmark, ingest its corpus, and write its gold dataset."""
    from evidentia.datasets import beir
    from evidentia.ingestion.tokens import count_tokens

    async def _run() -> None:
        root = beir.download(name, cache_dir)
        dataset = beir.load(root, split=split)
        documents = beir.to_source_documents(dataset)
        if limit is not None:
            documents = documents[:limit]

        console.print(
            f"[cyan]{dataset.name}[/cyan]: {len(dataset.corpus)} documents, "
            f"{len(dataset.queries)} queries, {len(dataset.qrels)} judged ({split} split)"
        )

        async with await Runtime.create() as runtime:
            target = namespace or runtime.settings.default_namespace

            # Cost is estimated from the raw corpus before anything is sent to a provider.
            total_tokens = sum(count_tokens(item.data.decode()) for item in documents)
            backend = runtime.settings.embedding_backend
            console.print(
                f"[dim]embedding backend={backend} "
                f"model={runtime.settings.active_embedding_model} "
                f"corpus tokens~{total_tokens:,}[/dim]"
            )
            if backend == "openai":
                # text-embedding-3-large list price, USD per million tokens.
                console.print(
                    f"[yellow]estimated embedding cost: "
                    f"${total_tokens / 1_000_000 * 0.13:.2f}[/yellow]"
                )
            if estimate_only:
                return

            written = 0

            def report(done: int, total: int) -> None:
                nonlocal written
                if done % 250 == 0 or done == total:
                    console.print(f"[dim]  prepared {done}/{total} documents[/dim]")
                written = done

            results = await runtime.pipeline.ingest_batch(
                documents,
                namespace=target,
                force=force,
                # A benchmark corpus is never filtered on §7 metadata; one LLM call per
                # document would be pure cost.
                extract_document_metadata=False,
                progress=report,
            )

            gold = beir.to_gold_dataset(dataset, split=split)
            gold_path = Path("datasets/gold") / f"{dataset.name}-{split}.json"
            gold_path.parent.mkdir(parents=True, exist_ok=True)
            gold_path.write_text(gold.model_dump_json(indent=2, exclude_defaults=True))

            indexed = sum(1 for result in results if not result.skipped)
            vectors = sum(result.vectors_written for result in results)
            console.print(
                f"[green]indexed[/green] {indexed} documents "
                f"({sum(1 for r in results if r.skipped)} skipped), {vectors} vectors "
                f"into namespace '{target}'"
            )
            console.print(f"[green]gold set[/green] {gold_path} ({len(gold)} questions)")

    asyncio.run(_run())


@app.command()
def research(
    question: Annotated[str, typer.Argument(help="The research question.")],
    depth: Annotated[str, typer.Option("--depth", help="quick | standard | deep")] = "standard",
) -> None:
    """Run a full agentic research pass."""
    raise typer.BadParameter("Not implemented until M2 (agentic RAG).")


def _render_retrieval_report(report: RetrievalEvalReport, threshold: float) -> None:
    metrics = report.metrics
    table = Table(title=f"Retrieval evaluation — {report.experiment}")
    table.add_column("metric", style="cyan")
    table.add_column("value", justify="right")

    for k in sorted(metrics.recall_at):
        table.add_row(f"Recall@{k}", f"{metrics.recall_at[k]:.4f}")
    for k in sorted(metrics.ndcg_at):
        table.add_row(f"NDCG@{k}", f"{metrics.ndcg_at[k]:.4f}")
    table.add_row("MRR", f"{metrics.mrr:.4f}")
    table.add_row("Hit rate", f"{metrics.hit_rate:.4f}")
    table.add_row("Questions", str(metrics.questions))
    table.add_row("Latency p50", f"{report.latency_ms_p50:.0f} ms")
    table.add_row("Latency p95", f"{report.latency_ms_p95:.0f} ms")
    console.print(table)

    passed = metrics.meets_gate(threshold)
    verdict = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
    console.print(
        f"\nM1 gate (§52 Phase 1): Recall@10 > {threshold:.2f} -> "
        f"{verdict}  (actual {metrics.recall_at_10:.4f})"
    )

    if report.failures:
        console.print(
            f"\n[yellow]{len(report.failures)} question(s) retrieved nothing relevant:[/yellow]"
        )
        for failure in report.failures[:10]:
            console.print(f"  [dim]{failure.question_id}[/dim] {failure.question}")


@eval_app.command("retrieval")
def eval_retrieval(
    dataset: Annotated[
        Path | None, typer.Option("--dataset", "-d", help="Gold dataset file.")
    ] = None,
    namespace: NamespaceOption = None,
    threshold: Annotated[float, typer.Option("--threshold", help="Recall@10 gate.")] = 0.85,
    experiment: Annotated[str, typer.Option("--experiment", help="Experiment label.")] = "default",
    save: Annotated[
        bool, typer.Option("--save/--no-save", help="Persist metrics to evaluation_results.")
    ] = True,
    llm_classifier: Annotated[
        bool,
        typer.Option(
            "--llm-classifier/--no-llm-classifier",
            help="Classify queries with Claude instead of the deterministic heuristic. "
            "Off by default: one model call per query is slow, costly and non-reproducible.",
        ),
    ] = False,
) -> None:
    """Recall@K / MRR / NDCG against a gold dataset (§21)."""

    async def _run() -> None:
        try:
            gold = load_dataset(dataset) if dataset else load_default_dataset()
        except DatasetError as error:
            raise typer.BadParameter(str(error)) from error

        async with await Runtime.create() as runtime:
            evaluator = RetrievalEvaluator(
                retriever=runtime.retriever,
                documents=runtime.documents,
                chunks=runtime.chunks,
                settings=runtime.settings,
            )
            report = await evaluator.evaluate(
                gold,
                namespace=namespace or runtime.settings.default_namespace,
                experiment=experiment,
                use_llm_classifier=llm_classifier,
            )
            if save:
                await persist_report(report, database=runtime.database)

            _render_retrieval_report(report, threshold)
            if not report.metrics.meets_gate(threshold):
                raise typer.Exit(code=1)

    asyncio.run(_run())


@app.callback()
def _root() -> None:
    settings = get_settings()
    configure_logging(level=settings.log_level, json_output=settings.log_json)


if __name__ == "__main__":
    app()

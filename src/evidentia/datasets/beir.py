"""BEIR benchmark import (design doc §20).

BEIR ships real queries with human relevance judgments, which is what a hand-authored
gold set cannot give you: questions written from the corpus are lexically entangled with
it, so they measure string overlap rather than retrieval. BEIR also makes our numbers
comparable to published baselines instead of self-referential.

Layout of a BEIR dataset directory::

    corpus.jsonl   {"_id", "title", "text", "metadata"}
    queries.jsonl  {"_id", "text", "metadata"}
    qrels/test.tsv query-id \\t corpus-id \\t score      (tab-separated, with a header)

Documents are given the stable source URI `beir://<dataset>/<corpus-id>`, which is what
`gold_documents` references — `DocumentRepository.resolve_references` matches on it.
"""

from __future__ import annotations

import csv
import json
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

from evidentia.ingestion.pipeline import SourceDocument
from evidentia.models.document import DocumentType
from evidentia.models.evaluation import GoldDataset, GoldQuestion
from evidentia.observability import get_logger

logger = get_logger(__name__)

BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"

#: Datasets that suit an evidence-intelligence platform. SciFact is the default: its
#: queries are scientific claims and its query metadata carries sentence-level
#: SUPPORT/CONTRADICT labels, which the M3 evidence engine needs (§15, §17).
KNOWN_DATASETS = {
    "scifact": "Scientific claim verification against paper abstracts (5.2k docs, 300 test claims)",
    "nfcorpus": "Medical information retrieval (3.6k docs, 323 test queries)",
    "arguana": "Counter-argument retrieval (8.7k docs, 1.4k queries)",
    "scidocs": "Citation prediction over scientific papers (25k docs, 1k queries)",
}


@dataclass(slots=True)
class BeirDataset:
    name: str
    root: Path
    corpus: dict[str, dict[str, str]]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]
    query_metadata: dict[str, dict[str, object]]

    def source_uri(self, corpus_id: str) -> str:
        return f"beir://{self.name}/{corpus_id}"


def download(name: str, destination: Path, *, force: bool = False) -> Path:
    """Fetch and extract a BEIR dataset. Returns the extracted directory."""
    target = destination / name
    if target.exists() and not force:
        logger.info("beir_dataset_cached", name=name, path=str(target))
        return target

    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / f"{name}.zip"
    url = f"{BEIR_BASE_URL}/{name}.zip"
    logger.info("beir_download_start", name=name, url=url)

    with urlopen(url, timeout=300) as response:
        archive.write_bytes(response.read())

    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(destination)
    archive.unlink()

    if not target.exists():
        raise FileNotFoundError(f"{url} did not contain a '{name}/' directory")
    logger.info("beir_download_complete", name=name, path=str(target))
    return target


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number} is not valid JSON: {error}") from error
    return records


def load(root: Path, *, split: str = "test") -> BeirDataset:
    """Read a BEIR dataset directory into memory."""
    name = root.name
    corpus_path = root / "corpus.jsonl"
    queries_path = root / "queries.jsonl"
    qrels_path = root / "qrels" / f"{split}.tsv"

    for path in (corpus_path, queries_path, qrels_path):
        if not path.exists():
            raise FileNotFoundError(f"missing {path}; is {root} a BEIR dataset directory?")

    corpus = {
        str(record["_id"]): {
            "title": str(record.get("title") or ""),
            "text": str(record.get("text") or ""),
        }
        for record in _read_jsonl(corpus_path)
    }

    queries: dict[str, str] = {}
    query_metadata: dict[str, dict[str, object]] = {}
    for record in _read_jsonl(queries_path):
        query_id = str(record["_id"])
        queries[query_id] = str(record["text"])
        raw_metadata = record.get("metadata")
        if isinstance(raw_metadata, dict) and raw_metadata:
            query_metadata[query_id] = raw_metadata

    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with qrels_path.open(encoding="utf-8") as handle:
        reader = csv.reader(handle, delimiter="\t")
        header = next(reader, None)
        if header is None or header[0].strip() != "query-id":
            raise ValueError(f"{qrels_path} is missing the expected 'query-id' header")
        for row in reader:
            if len(row) < 3:
                continue
            query_id, corpus_id, score = row[0].strip(), row[1].strip(), int(row[2])
            if score > 0:
                qrels[query_id][corpus_id] = score

    return BeirDataset(
        name=name,
        root=root,
        corpus=corpus,
        queries=queries,
        qrels=dict(qrels),
        query_metadata=query_metadata,
    )


def to_source_documents(dataset: BeirDataset) -> list[SourceDocument]:
    """Render each corpus record as markdown so the title becomes a section heading."""
    documents: list[SourceDocument] = []
    for corpus_id, record in dataset.corpus.items():
        title = record["title"].strip() or f"Document {corpus_id}"
        body = record["text"].strip()
        markdown = f"# {title}\n\n{body}\n"
        documents.append(
            SourceDocument(
                data=markdown.encode("utf-8"),
                source_uri=dataset.source_uri(corpus_id),
                suffix=".md",
                document_type=DocumentType.RESEARCH_PAPER,
            )
        )
    return documents


def to_gold_dataset(dataset: BeirDataset, *, split: str = "test") -> GoldDataset:
    """Convert qrels into a `GoldDataset` with document-level relevance labels.

    Relevance is document-level here, so the evaluator scores at document granularity —
    exactly how BEIR itself reports, which keeps our numbers comparable.

    Questions keep the default namespace deliberately: the same benchmark is ingested
    into several namespaces to compare embedding backends, and a gold set that pinned one
    namespace could not be reused across those runs.
    """
    questions: list[GoldQuestion] = []
    missing_queries: list[str] = []

    for query_id, judgments in sorted(dataset.qrels.items(), key=lambda item: int(item[0])):
        text = dataset.queries.get(query_id)
        if text is None:
            missing_queries.append(query_id)
            continue

        tags = [dataset.name, split]
        metadata = dataset.query_metadata.get(query_id, {})
        # SciFact records SUPPORT/CONTRADICT per evidence document; surfacing it as a tag
        # makes the contradiction slice directly selectable for the M3 evidence engine.
        labels = {
            str(entry.get("label"))
            for entries in metadata.values()
            if isinstance(entries, list)
            for entry in entries
            if isinstance(entry, dict) and entry.get("label")
        }
        tags.extend(sorted(label.lower() for label in labels))

        questions.append(
            GoldQuestion(
                id=f"{dataset.name}_{split}_{query_id}",
                question=text,
                gold_documents=[dataset.source_uri(cid) for cid in sorted(judgments)],
                tags=tags,
            )
        )

    if missing_queries:
        logger.warning("beir_qrels_without_query", count=len(missing_queries))

    return GoldDataset(
        name=f"{dataset.name}-{split}",
        description=(
            f"BEIR {dataset.name} ({split} split): {len(questions)} queries with human "
            f"relevance judgments over {len(dataset.corpus)} documents. Relevance is "
            "document-level, matching BEIR's own protocol, so metrics are comparable to "
            "published baselines."
        ),
        questions=questions,
    )

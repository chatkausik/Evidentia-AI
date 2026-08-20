"use client";

import { useMutation } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { EvidenceTable } from "@/components/EvidenceTable";
import { NamespacePicker } from "@/components/NamespacePicker";
import { api, type SearchResponse } from "@/lib/api";

const STAGES = [
  { key: "use_dense", label: "dense", hint: "vector similarity" },
  { key: "use_sparse", label: "bm25", hint: "SQLite FTS5 lexical" },
  { key: "use_fusion", label: "rrf", hint: "reciprocal rank fusion, k=60" },
  { key: "use_reranker", label: "rerank", hint: "cross-encoder reranking" },
] as const;

type StageKey = (typeof STAGES)[number]["key"];

export default function RetrievalPage() {
  const [namespace, setNamespace] = useState("");
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(10);
  const [stages, setStages] = useState<Record<StageKey, boolean>>({
    use_dense: true,
    use_sparse: true,
    use_fusion: true,
    use_reranker: true,
  });

  useEffect(() => {
    if (namespace) return;
    api
      .namespaces()
      .then((list) => list[0] && setNamespace(list[0].namespace))
      .catch(() => undefined);
  }, [namespace]);

  const search = useMutation<SearchResponse, Error>({
    mutationFn: () =>
      api.search({ query, namespace, top_k: topK, ...stages }, true),
  });

  const debug = search.data?.debug;

  return (
    <div className="mx-auto max-w-6xl space-y-5">
      <header>
        <h1 className="text-lg font-semibold tracking-tight">
          Retrieval debugger
        </h1>
        <p className="mt-1 text-sm text-ink-400">
          Hybrid search with the full rank trace. Toggle a stage to see what it
          contributes — the same code path the evaluation ablations use.
        </p>
      </header>

      <form
        onSubmit={(event) => {
          event.preventDefault();
          if (query.trim()) search.mutate();
        }}
        className="space-y-3 rounded-lg border border-ink-800 bg-ink-900 p-4"
      >
        <div className="flex flex-wrap gap-2">
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Does vitamin B12 deficiency raise homocysteine?"
            className="min-w-[280px] flex-1 rounded-md border border-ink-700 bg-ink-850 px-3 py-2 text-sm outline-none placeholder:text-ink-600 focus:border-ink-600"
          />
          <NamespacePicker value={namespace} onChange={setNamespace} />
          <input
            type="number"
            min={1}
            max={50}
            value={topK}
            onChange={(event) => setTopK(Number(event.target.value))}
            className="tabular w-16 rounded-md border border-ink-700 bg-ink-850 px-2 py-2 text-center font-mono text-xs outline-none focus:border-ink-600"
            title="top k"
          />
          <button
            type="submit"
            disabled={search.isPending || !query.trim()}
            className="rounded-md bg-signal px-4 py-2 text-sm font-medium text-ink-950 transition-opacity disabled:opacity-40"
          >
            {search.isPending ? "searching…" : "Search"}
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="font-mono text-[11px] text-ink-600">pipeline:</span>
          {STAGES.map((stage) => (
            <button
              key={stage.key}
              type="button"
              title={stage.hint}
              onClick={() =>
                setStages((previous) => ({
                  ...previous,
                  [stage.key]: !previous[stage.key],
                }))
              }
              className={`rounded px-2.5 py-1 font-mono text-[11px] transition-colors ${
                stages[stage.key]
                  ? "bg-signal-dim text-signal"
                  : "bg-ink-850 text-ink-600 line-through"
              }`}
            >
              {stage.label}
            </button>
          ))}
        </div>
      </form>

      {search.error && (
        <div className="rounded-lg border border-alert/30 bg-alert/10 p-4 text-sm text-alert">
          {search.error.message}
        </div>
      )}

      {debug && (
        <div className="flex flex-wrap gap-x-6 gap-y-2 rounded-lg border border-ink-800 bg-ink-900 px-4 py-3 font-mono text-[11px]">
          <Stat label="dense" value={debug.dense_candidates} />
          <Stat label="bm25" value={debug.sparse_candidates} />
          <Stat label="fused" value={debug.fused_candidates} />
          <Stat label="returned" value={debug.reranked_candidates} />
          <Stat label="total" value={`${debug.total_ms.toFixed(0)}ms`} />
          {debug.classification && (
            <>
              <Stat label="intent" value={debug.classification.intent} />
              <Stat
                label="lexical_w"
                value={(
                  0.5 +
                  (debug.classification.keyword_specificity -
                    debug.classification.semantic_complexity) *
                    0.5
                )
                  .toFixed(2)
                  .toString()}
              />
            </>
          )}
          {debug.notes.map((note) => (
            <span key={note} className="text-lexical">
              ⚠ {note}
            </span>
          ))}
        </div>
      )}

      {search.data &&
        (search.data.evidence.length ? (
          <EvidenceTable evidence={search.data.evidence} showTrace />
        ) : (
          <p className="rounded-lg border border-ink-800 bg-ink-900 p-6 text-center text-sm text-ink-400">
            No results in <span className="font-mono">{namespace}</span>.
          </p>
        ))}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <span>
      <span className="text-ink-600">{label}=</span>
      <span className="tabular text-ink-100">{value}</span>
    </span>
  );
}

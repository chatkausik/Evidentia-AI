"use client";

import { useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { NamespacePicker } from "@/components/NamespacePicker";
import { api } from "@/lib/api";

export default function CorpusPage() {
  const [namespace, setNamespace] = useState("");
  const [page, setPage] = useState(0);
  const limit = 25;

  useEffect(() => {
    if (namespace) return;
    api
      .namespaces()
      .then((list) => list[0] && setNamespace(list[0].namespace))
      .catch(() => undefined);
  }, [namespace]);

  const { data, error, isLoading } = useQuery({
    queryKey: ["documents", namespace, page],
    queryFn: () => api.documents(namespace || undefined, limit, page * limit),
    enabled: Boolean(namespace),
  });

  return (
    <div className="mx-auto max-w-6xl space-y-5">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold tracking-tight">Corpus</h1>
          <p className="mt-1 text-sm text-ink-400">
            Ingested documents and the pipeline versions that produced them —
            re-ingestion is keyed on these (§34, §35).
          </p>
        </div>
        <NamespacePicker value={namespace} onChange={setNamespace} />
      </header>

      {error && (
        <div className="rounded-lg border border-alert/30 bg-alert/10 p-4 text-sm text-alert">
          {(error as Error).message}
        </div>
      )}
      {isLoading && <p className="text-sm text-ink-400">loading…</p>}

      {data && (
        <>
          <div className="overflow-x-auto rounded-lg border border-ink-800">
            <table className="w-full border-collapse text-sm">
              <thead>
                <tr className="border-b border-ink-800 bg-ink-900 text-left font-mono text-[11px] uppercase tracking-wider text-ink-400">
                  <th className="px-3 py-2">title</th>
                  <th className="w-28 px-3 py-2">type</th>
                  <th className="w-20 px-3 py-2">status</th>
                  <th className="w-44 px-3 py-2">embedding</th>
                  <th className="w-28 px-3 py-2">chunking</th>
                </tr>
              </thead>
              <tbody>
                {data.documents.map((document) => (
                  <tr
                    key={document.document_id}
                    className="border-b border-ink-850 last:border-0 hover:bg-ink-900/60"
                  >
                    <td className="max-w-md px-3 py-2.5">
                      <p className="truncate text-[13px] text-ink-100">
                        {document.title}
                      </p>
                      <p className="truncate font-mono text-[10px] text-ink-600">
                        {document.source_uri}
                      </p>
                    </td>
                    <td className="px-3 py-2.5 font-mono text-[11px] text-ink-300">
                      {document.document_type}
                    </td>
                    <td className="px-3 py-2.5">
                      <span
                        className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                          document.status === "indexed"
                            ? "bg-signal-dim text-signal"
                            : "bg-alert/15 text-alert"
                        }`}
                      >
                        {document.status}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 font-mono text-[10px] text-ink-400">
                      {document.embedding_model}
                      <span className="text-ink-600">
                        {" "}
                        @{document.embedding_version}
                      </span>
                    </td>
                    <td className="px-3 py-2.5 font-mono text-[10px] text-ink-400">
                      {document.chunking_version}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="flex items-center justify-between font-mono text-[11px] text-ink-400">
            <span className="tabular">
              {page * limit + 1}–
              {Math.min((page + 1) * limit, data.total)} of{" "}
              {data.total.toLocaleString()}
            </span>
            <span className="flex gap-2">
              <button
                onClick={() => setPage((p) => Math.max(0, p - 1))}
                disabled={page === 0}
                className="rounded border border-ink-700 px-2.5 py-1 disabled:opacity-30"
              >
                prev
              </button>
              <button
                onClick={() => setPage((p) => p + 1)}
                disabled={(page + 1) * limit >= data.total}
                className="rounded border border-ink-700 px-2.5 py-1 disabled:opacity-30"
              >
                next
              </button>
            </span>
          </div>
        </>
      )}
    </div>
  );
}

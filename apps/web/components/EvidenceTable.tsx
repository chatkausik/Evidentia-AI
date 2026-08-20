"use client";

import { useState } from "react";
import type { RankedEvidence } from "@/lib/api";

/**
 * The §11 audit trail made visible: every candidate shows which leg retrieved it, at
 * what rank, and what each stage scored it. This is the point of the retrieval
 * debugger — a result you cannot explain is a result you cannot improve.
 */
export function EvidenceTable({
  evidence,
  showTrace,
}: {
  evidence: RankedEvidence[];
  showTrace: boolean;
}) {
  const [expanded, setExpanded] = useState<string | null>(null);

  return (
    <div className="overflow-hidden rounded-lg border border-ink-800">
      <table className="w-full border-collapse text-sm">
        <thead>
          <tr className="border-b border-ink-800 bg-ink-900 text-left font-mono text-[11px] uppercase tracking-wider text-ink-400">
            <th className="w-10 px-3 py-2 text-right">#</th>
            <th className="w-20 px-3 py-2">legs</th>
            {showTrace && (
              <>
                <th className="w-14 px-2 py-2 text-right" title="dense rank">
                  dense
                </th>
                <th className="w-14 px-2 py-2 text-right" title="lexical rank">
                  bm25
                </th>
                <th className="w-24 px-2 py-2 text-right">rrf</th>
                <th className="w-20 px-2 py-2 text-right">rerank</th>
              </>
            )}
            <th className="px-3 py-2">passage</th>
          </tr>
        </thead>
        <tbody>
          {evidence.map((item) => {
            const open = expanded === item.chunk_id;
            return (
              <tr
                key={item.chunk_id}
                onClick={() => setExpanded(open ? null : item.chunk_id)}
                className="cursor-pointer border-b border-ink-850 align-top transition-colors last:border-0 hover:bg-ink-900/60"
              >
                <td className="tabular px-3 py-2.5 text-right font-mono text-ink-400">
                  {item.final_rank}
                </td>
                <td className="px-3 py-2.5">
                  <Legs item={item} />
                </td>
                {showTrace && (
                  <>
                    <Cell value={item.dense_rank} className="text-dense" />
                    <Cell value={item.sparse_rank} className="text-lexical" />
                    <td className="tabular px-2 py-2.5 text-right font-mono text-[11px] text-ink-300">
                      {item.rrf_score.toFixed(5)}
                    </td>
                    <td className="tabular px-2 py-2.5 text-right font-mono text-[11px] text-ink-300">
                      {item.rerank_score === null
                        ? "—"
                        : item.rerank_score.toFixed(3)}
                    </td>
                  </>
                )}
                <td className="px-3 py-2.5">
                  <p
                    className={`text-[13px] leading-relaxed text-ink-100 ${open ? "" : "line-clamp-2"}`}
                  >
                    {item.text}
                  </p>
                  <p className="mt-1 font-mono text-[10px] text-ink-600">
                    {item.section ?? "—"}
                    {item.page_number !== null && ` · p.${item.page_number}`}
                    {" · "}
                    {item.chunk_id}
                  </p>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Cell({ value, className }: { value: number | null; className: string }) {
  return (
    <td
      className={`tabular px-2 py-2.5 text-right font-mono text-[11px] ${value === null ? "text-ink-700" : className}`}
    >
      {value ?? "—"}
    </td>
  );
}

function Legs({ item }: { item: RankedEvidence }) {
  const dense = item.dense_rank !== null;
  const sparse = item.sparse_rank !== null;
  return (
    <span className="flex gap-1 font-mono text-[10px]">
      <span
        className={`rounded px-1.5 py-0.5 ${dense ? "bg-dense/15 text-dense" : "bg-ink-850 text-ink-700"}`}
      >
        D
      </span>
      <span
        className={`rounded px-1.5 py-0.5 ${sparse ? "bg-lexical/15 text-lexical" : "bg-ink-850 text-ink-700"}`}
      >
        L
      </span>
    </span>
  );
}

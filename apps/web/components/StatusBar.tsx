"use client";

import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";

/**
 * Surfaces which backends are actually wired up. A pipeline running on the offline
 * embedder or with reranking disabled produces numbers that look normal and mean
 * something different — that must never be invisible.
 */
export function StatusBar() {
  const { data, error } = useQuery({
    queryKey: ["ready"],
    queryFn: api.ready,
  });

  if (error) {
    return (
      <div className="border-b border-alert/30 bg-alert/10 px-6 py-2 text-xs text-alert">
        {(error as Error).message}
      </div>
    );
  }
  if (!data) return <div className="h-[33px] border-b border-ink-800" />;

  return (
    <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-ink-800 bg-ink-900 px-6 py-2 font-mono text-[11px] text-ink-400">
      <span className="text-ink-300">
        {data.documents.toLocaleString()} docs · {data.chunks.toLocaleString()} chunks
      </span>
      <Chip label="vectors" value={data.vector_backend} />
      <Chip
        label="embed"
        value={data.embedding_backend}
        warn={data.embedding_backend === "hashing"}
      />
      <Chip
        label="rerank"
        value={data.rerank_backend}
        warn={data.rerank_backend === "none"}
      />
      <Chip
        label="llm"
        value={data.llm_available ? "claude-opus-5" : "unset"}
        warn={!data.llm_available}
      />
      {data.notes.map((note) => (
        <span key={note} className="text-lexical/80">
          ⚠ {note}
        </span>
      ))}
    </div>
  );
}

function Chip({
  label,
  value,
  warn,
}: {
  label: string;
  value: string;
  warn?: boolean;
}) {
  return (
    <span>
      <span className="text-ink-600">{label}=</span>
      <span className={warn ? "text-lexical" : "text-signal"}>{value}</span>
    </span>
  );
}

"use client";

import { useQuery } from "@tanstack/react-query";
import { api, type ExperimentMetrics } from "@/lib/api";

const COLUMNS = [
  "recall@1",
  "recall@5",
  "recall@10",
  "ndcg@10",
  "mrr",
  "hit_rate",
];
const GATE = 0.85;

export default function EvaluationPage() {
  const { data, error, isLoading } = useQuery({
    queryKey: ["experiments"],
    queryFn: api.experiments,
  });

  const experiments = data?.experiments ?? [];

  return (
    <div className="mx-auto max-w-6xl space-y-5">
      <header>
        <h1 className="text-lg font-semibold tracking-tight">Evaluation</h1>
        <p className="mt-1 text-sm text-ink-400">
          Every recorded run, newest first. The M1 gate is Recall@10 &gt; {GATE}{" "}
          — the reranker cannot recover evidence retrieval never surfaced.
        </p>
      </header>

      {error && (
        <div className="rounded-lg border border-alert/30 bg-alert/10 p-4 text-sm text-alert">
          {(error as Error).message}
        </div>
      )}
      {isLoading && <p className="text-sm text-ink-400">loading…</p>}

      {data && experiments.length === 0 && (
        <div className="rounded-lg border border-ink-800 bg-ink-900 p-6 text-sm text-ink-400">
          <p>No evaluation runs recorded yet.</p>
          <pre className="mt-3 overflow-x-auto rounded bg-ink-950 p-3 font-mono text-[11px] text-ink-300">
            uv run evidentia eval retrieval -d datasets/gold/scifact-test.json -n
            scifact
          </pre>
        </div>
      )}

      {experiments.length > 0 && (
        <div className="overflow-x-auto rounded-lg border border-ink-800">
          <table className="w-full border-collapse text-sm">
            <thead>
              <tr className="border-b border-ink-800 bg-ink-900 text-left font-mono text-[11px] uppercase tracking-wider text-ink-400">
                <th className="px-3 py-2">experiment</th>
                {COLUMNS.map((column) => (
                  <th key={column} className="w-24 px-3 py-2 text-right">
                    {column}
                  </th>
                ))}
                <th className="w-16 px-3 py-2 text-right">gate</th>
              </tr>
            </thead>
            <tbody>
              {experiments.map((run) => (
                <Row key={run.eval_run_id} run={run} />
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function Row({ run }: { run: ExperimentMetrics }) {
  const recall10 = run.metrics["recall@10"];
  const passed = recall10 !== undefined && recall10 > GATE;
  return (
    <tr className="border-b border-ink-850 last:border-0 hover:bg-ink-900/60">
      <td className="px-3 py-2.5">
        <p className="text-[13px] text-ink-100">{run.experiment}</p>
        <p className="font-mono text-[10px] text-ink-600">
          {run.suite} · {run.created_at ?? "—"}
        </p>
      </td>
      {COLUMNS.map((column) => (
        <td
          key={column}
          className="tabular px-3 py-2.5 text-right font-mono text-[12px] text-ink-300"
        >
          {run.metrics[column] !== undefined
            ? run.metrics[column].toFixed(4)
            : "—"}
        </td>
      ))}
      <td className="px-3 py-2.5 text-right">
        {recall10 === undefined ? (
          <span className="font-mono text-[10px] text-ink-600">—</span>
        ) : (
          <span
            className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
              passed ? "bg-signal-dim text-signal" : "bg-alert/15 text-alert"
            }`}
          >
            {passed ? "PASS" : "FAIL"}
          </span>
        )}
      </td>
    </tr>
  );
}

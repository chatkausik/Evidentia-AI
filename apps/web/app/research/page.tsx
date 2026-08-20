"use client";

import { useQuery } from "@tanstack/react-query";
import { API_BASE } from "@/lib/api";

/**
 * The research console is deliberately inert until M2/M3 ship.
 *
 * A mocked timeline with invented claims and citations would be indistinguishable from
 * a real report — which is precisely the failure mode this project exists to prevent.
 * So this page shows the pipeline that *will* run and the event vocabulary the backend
 * already publishes, and nothing that could be mistaken for a result.
 */
const PIPELINE = [
  ["Analyze question", "understand intent and constraints", "M2"],
  ["Research plan", "hypotheses and search strategy", "M2"],
  ["Sub-questions", "decompose into independent searches", "M2"],
  ["Parallel retrieval", "hybrid search per sub-question", "done"],
  ["Evidence extraction", "chunks become typed evidence", "M3"],
  ["Claim construction", "supporting and contradicting", "M3"],
  ["Sufficiency check", "loop back if coverage is thin", "M2"],
  ["Synthesis", "claims only from retrieved evidence", "M3"],
  ["Claim verification", "does the chunk entail the claim?", "M3"],
  ["Citation verification", "valid source AND entails claim", "M3"],
] as const;

export default function ResearchPage() {
  const { data } = useQuery({
    queryKey: ["research-events"],
    queryFn: async () => {
      const response = await fetch(`${API_BASE}/v1/research/events/types`);
      return response.json() as Promise<{
        events: string[];
        implemented: boolean;
        detail: string;
      }>;
    },
  });

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <header>
        <h1 className="text-lg font-semibold tracking-tight">Research</h1>
        <p className="mt-1 text-sm text-ink-400">
          The iterative research loop: plan, retrieve per sub-question, find
          supporting <em>and</em> contradicting evidence, verify every citation.
        </p>
      </header>

      <div className="rounded-lg border border-lexical/25 bg-lexical/[0.06] p-4">
        <p className="text-sm text-lexical">Not yet implemented</p>
        <p className="mt-1.5 text-[13px] leading-relaxed text-ink-300">
          {data?.detail ??
            "The research orchestrator arrives in M2 (LangGraph agents) and M3 (evidence intelligence)."}{" "}
          This console stays inert rather than showing a mock: a fabricated report
          with invented citations would look exactly like a real one, which is the
          failure this system is built to prevent.
        </p>
      </div>

      <section>
        <h2 className="mb-3 font-mono text-[11px] uppercase tracking-wider text-ink-400">
          pipeline
        </h2>
        <ol className="overflow-hidden rounded-lg border border-ink-800">
          {PIPELINE.map(([name, detail, milestone], index) => (
            <li
              key={name}
              className="flex items-center gap-3 border-b border-ink-850 px-4 py-2.5 last:border-0"
            >
              <span className="tabular w-5 font-mono text-[11px] text-ink-600">
                {index + 1}
              </span>
              <span className="flex-1">
                <span className="text-[13px] text-ink-100">{name}</span>
                <span className="ml-2 text-[12px] text-ink-600">{detail}</span>
              </span>
              <span
                className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                  milestone === "done"
                    ? "bg-signal-dim text-signal"
                    : "bg-ink-800 text-ink-400"
                }`}
              >
                {milestone}
              </span>
            </li>
          ))}
        </ol>
      </section>

      {data?.events && (
        <section>
          <h2 className="mb-3 font-mono text-[11px] uppercase tracking-wider text-ink-400">
            streaming events the backend will emit
          </h2>
          <div className="flex flex-wrap gap-1.5">
            {data.events.map((event) => (
              <span
                key={event}
                className="rounded bg-ink-850 px-2 py-1 font-mono text-[11px] text-ink-400"
              >
                {event}
              </span>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}

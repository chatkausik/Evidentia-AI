"use client";

import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";

export function NamespacePicker({
  value,
  onChange,
}: {
  value: string;
  onChange: (namespace: string) => void;
}) {
  const { data } = useQuery({ queryKey: ["namespaces"], queryFn: api.namespaces });

  return (
    <select
      value={value}
      onChange={(event) => onChange(event.target.value)}
      className="rounded-md border border-ink-700 bg-ink-850 px-2.5 py-2 font-mono text-xs text-ink-100 outline-none focus:border-ink-600"
    >
      {!data?.length && <option value="">no corpora</option>}
      {data?.map((namespace) => (
        <option key={namespace.namespace} value={namespace.namespace}>
          {namespace.namespace} ({namespace.documents.toLocaleString()})
        </option>
      ))}
    </select>
  );
}

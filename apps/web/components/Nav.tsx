"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/", label: "Retrieval" },
  { href: "/corpus", label: "Corpus" },
  { href: "/evaluation", label: "Evaluation" },
  { href: "/research", label: "Research" },
];

export function Nav() {
  const pathname = usePathname();
  return (
    <nav className="flex items-center gap-1">
      {LINKS.map((link) => {
        const active =
          link.href === "/" ? pathname === "/" : pathname.startsWith(link.href);
        return (
          <Link
            key={link.href}
            href={link.href}
            className={`rounded-md px-3 py-1.5 text-sm transition-colors ${
              active
                ? "bg-ink-800 text-ink-100"
                : "text-ink-400 hover:bg-ink-850 hover:text-ink-300"
            }`}
          >
            {link.label}
          </Link>
        );
      })}
    </nav>
  );
}

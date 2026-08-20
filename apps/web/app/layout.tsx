import type { Metadata } from "next";
import Link from "next/link";
import { Nav } from "@/components/Nav";
import { StatusBar } from "@/components/StatusBar";
import { Providers } from "./providers";
import "./globals.css";

export const metadata: Metadata = {
  title: "Evidentia Studio",
  description: "Autonomous Research & Evidence Intelligence Platform",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">
        <Providers>
          <header className="flex items-center justify-between border-b border-ink-800 bg-ink-900 px-6 py-3">
            <Link href="/" className="flex items-baseline gap-2.5">
              <span className="text-[15px] font-semibold tracking-tight">
                Evidentia
              </span>
              <span className="font-mono text-[11px] text-ink-400">
                research studio
              </span>
            </Link>
            <Nav />
          </header>
          <StatusBar />
          <main className="px-6 py-6">{children}</main>
        </Providers>
      </body>
    </html>
  );
}

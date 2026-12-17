"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const links = [
  { href: "/", label: "Overview" },
  { href: "/impact", label: "Change Impact Analysis" },
  { href: "/metrics", label: "Metrics Explorer" },
  { href: "/graph", label: "Dependency Graph" },
];

export default function AnalysisNav() {
  const pathname = usePathname();

  return (
    <nav className="analysis-nav">
      {links.map((link) => (
        <Link
          key={link.href}
          href={link.href}
          className={`analysis-nav-link ${
            pathname === link.href ? "active" : ""
          }`}
        >
          {link.label}
        </Link>
      ))}
    </nav>
  );
}

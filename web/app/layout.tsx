import type { Metadata } from "next";
import type { ReactNode } from "react";

export const metadata: Metadata = { title: "EdgeProof" };

/** Render the document shell around the page content. */
export default function RootLayout({ children }: { children: ReactNode }) {
  return <html lang="en"><body>{children}</body></html>;
}

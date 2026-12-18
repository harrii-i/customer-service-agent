"use client";

import Link from "next/link";
import { useAuth } from "./AuthProvider";

/**
 * Gate for the support inbox. Goes inside `RequireAuth`, so by the time this
 * renders there is a signed-in user.
 *
 * Like `RequireAuth`, a usability guard and not a security boundary: every
 * staff endpoint checks the account itself and answers a customer with 403.
 * This only spares a customer who types `/staff` a screen of failed requests.
 */
export default function RequireStaff({ children }: { children: React.ReactNode }) {
  const { user } = useAuth();
  if (!user?.is_staff) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center gap-3 p-8 text-center">
        <p className="text-sm text-slate-600">
          The support inbox is for the support team.
        </p>
        <Link
          href="/chat"
          className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
        >
          Back to chat
        </Link>
      </div>
    );
  }
  return <>{children}</>;
}

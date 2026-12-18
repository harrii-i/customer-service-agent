"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  claimHandoff,
  getHandoff,
  listHandoffs,
  replyToHandoff,
  resolveHandoff,
} from "@/lib/api";
import { pollWhileVisible, timeAgo } from "@/lib/time";
import { useAuth } from "@/components/auth/AuthProvider";
import ChatInput from "@/components/chat/ChatInput";
import MessageList from "@/components/chat/MessageList";
import type { Handoff, HandoffDetail, HandoffStatus } from "@/types/api";

/** The queue changes when customers escalate, which is not often; the open
 *  conversation changes whenever its customer types. */
const LIST_POLL_MS = 10_000;
const DETAIL_POLL_MS = 5_000;

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

function handoffIdFrom(pathname: string | null): string | null {
  const match = /^\/staff\/([^/]+)\/?$/.exec(pathname ?? "");
  return match ? decodeURIComponent(match[1]) : null;
}

const STATUS_STYLE: Record<HandoffStatus, string> = {
  waiting: "bg-amber-100 text-amber-800",
  claimed: "bg-emerald-100 text-emerald-800",
  resolved: "bg-slate-200 text-slate-600",
};

function StatusChip({ status }: { status: HandoffStatus }) {
  return (
    <span
      className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${STATUS_STYLE[status]}`}
    >
      {status}
    </span>
  );
}

/**
 * The support team's view: conversations the AI agent handed over, oldest
 * first, and the means to claim, answer and resolve them.
 *
 * A support agent reaches a customer's conversation only through a handoff —
 * the backend offers no other route — so this cannot become a way to browse
 * customers' histories.
 */
export default function StaffInbox() {
  const { user, signOut } = useAuth();
  const router = useRouter();
  const selectedId = handoffIdFrom(usePathname());

  const [tab, setTab] = useState<"open" | "resolved">("open");
  const [queue, setQueue] = useState<Handoff[] | null>(null);
  const [detail, setDetail] = useState<HandoffDetail | null>(null);
  const [missing, setMissing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showMemories, setShowMemories] = useState(true);

  // Reset on navigation, during render, so the previous customer's
  // conversation never paints under the next one's name.
  const [shownId, setShownId] = useState(selectedId);
  if (shownId !== selectedId) {
    setShownId(selectedId);
    setDetail(null);
    setMissing(false);
    setError(null);
  }

  const requested = useRef<string | null>(null);

  // Bumped to make the queue effect fetch again now, after an action changed
  // it, rather than waiting for the next poll.
  const [queueVersion, setQueueVersion] = useState(0);

  // The queue for the current tab. `live` is the tab-switch guard: a slow
  // response for the tab just left must not paint under the tab just opened.
  useEffect(() => {
    let live = true;
    const tick = () =>
      listHandoffs(tab).then(
        (next) => {
          if (live) setQueue(next);
        },
        (e: Error) => {
          if (live) setError(e.message);
        },
      );
    void tick();
    const stop = pollWhileVisible(() => void tick(), LIST_POLL_MS);
    return () => {
      live = false;
      stop();
    };
  }, [tab, queueVersion]);

  const fetchDetail = useCallback((handoffId: string, quiet: boolean) => {
    return getHandoff(handoffId).then(
      (next) => {
        if (requested.current === handoffId) setDetail(next);
      },
      (e: Error) => {
        if (requested.current !== handoffId) return;
        if (e instanceof ApiError && e.status === 404) setMissing(true);
        else if (!quiet) setError(e.message);
      },
    );
  }, []);

  useEffect(() => {
    requested.current = selectedId;
    // A malformed id is not something the backend could ever have issued;
    // it is shown as not found during render, without a request.
    if (!selectedId || !UUID.test(selectedId)) return;
    const id = selectedId;
    void fetchDetail(id, false);
    return pollWhileVisible(() => void fetchDetail(id, true), DETAIL_POLL_MS);
  }, [selectedId, fetchDetail]);

  /** Run a claim / resolve / reply, then refresh both panes. A 409 here is
   *  ordinary — a colleague claimed it first, or the customer was mid-message
   *  — so it is shown as information and the detail is reloaded to match. */
  async function act(run: () => Promise<HandoffDetail>): Promise<boolean> {
    setBusy(true);
    setError(null);
    try {
      const next = await run();
      setDetail(next);
      setQueueVersion((v) => v + 1);
      return true;
    } catch (e) {
      setError((e as Error).message);
      if (selectedId) void fetchDetail(selectedId, true);
      return false;
    } finally {
      setBusy(false);
    }
  }

  const notFound = missing || (selectedId !== null && !UUID.test(selectedId));
  const mine = detail?.agent_id != null && detail.agent_id === user?.id;
  const someoneElses = detail?.agent_id != null && !mine;
  const resolved = detail?.status === "resolved";
  const canReply = detail !== null && !resolved && !someoneElses && !busy;

  return (
    <div className="flex h-screen flex-col bg-slate-100">
      <header className="flex items-center justify-between gap-2 border-b border-slate-200 bg-white px-3 py-3 sm:px-5">
        <h1 className="truncate text-sm font-semibold text-slate-800">
          Support inbox
        </h1>
        <div className="flex shrink-0 items-center gap-1.5 sm:gap-3">
          <Link
            href="/chat"
            className="rounded-lg border border-slate-300 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
          >
            Back to chat
          </Link>
          <span className="hidden text-xs text-slate-500 sm:inline">{user?.name}</span>
          <button
            onClick={signOut}
            className="rounded-lg px-2.5 py-1 text-xs font-medium text-slate-500 hover:bg-slate-100 hover:text-slate-800"
          >
            Sign out
          </button>
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        {/* The queue. On a phone it gives way to the open handoff entirely. */}
        <aside
          className={`${
            selectedId ? "hidden md:flex" : "flex"
          } w-full shrink-0 flex-col border-r border-slate-200 bg-slate-50 md:w-80`}
        >
          <div role="tablist" className="flex gap-1 p-3">
            {(["open", "resolved"] as const).map((name) => (
              <button
                key={name}
                role="tab"
                aria-selected={tab === name}
                onClick={() => {
                  setQueue(null);
                  setTab(name);
                }}
                className={`flex-1 rounded-lg px-3 py-1.5 text-xs font-medium capitalize ${
                  tab === name
                    ? "bg-white text-slate-900 shadow-sm ring-1 ring-slate-200"
                    : "text-slate-500 hover:text-slate-800"
                }`}
              >
                {name}
              </button>
            ))}
          </div>

          <nav className="flex-1 space-y-1 overflow-y-auto px-3 pb-4">
            {queue === null && <p className="px-1 text-xs text-slate-400">Loading...</p>}
            {queue?.length === 0 && (
              <p className="px-1 text-xs text-slate-400">
                {tab === "open"
                  ? "Nobody is waiting. The AI agent is handling everything."
                  : "Nothing resolved yet."}
              </p>
            )}
            {queue?.map((item) => (
              <button
                key={item.id}
                onClick={() => router.push(`/staff/${item.id}`)}
                className={`w-full rounded-lg px-3 py-2 text-left ${
                  item.id === selectedId
                    ? "bg-slate-200"
                    : "hover:bg-slate-100"
                }`}
              >
                <div className="flex items-center gap-2">
                  {item.awaiting_reply && (
                    <span
                      className="h-2 w-2 shrink-0 rounded-full bg-amber-500"
                      title="Waiting for a reply"
                      aria-label="Waiting for a reply"
                    />
                  )}
                  <span className="min-w-0 flex-1 truncate text-sm font-medium text-slate-800">
                    {item.customer.name}
                  </span>
                  <StatusChip status={item.status} />
                </div>
                <p className="mt-0.5 truncate text-xs text-slate-500">
                  {item.conversation_title ?? "Untitled conversation"}
                </p>
                <p className="mt-0.5 text-[11px] text-slate-400">
                  {item.status === "resolved"
                    ? `Resolved ${timeAgo(item.resolved_at)}`
                    : `Escalated ${timeAgo(item.created_at)}`}
                  {item.agent_name && item.status !== "resolved" && ` · ${item.agent_name}`}
                </p>
              </button>
            ))}
          </nav>
        </aside>

        <main className={`${selectedId ? "flex" : "hidden md:flex"} min-w-0 flex-1 flex-col`}>
          {error && (
            <p role="alert" className="border-b border-red-200 bg-red-50 px-5 py-2 text-sm text-red-700">
              {error}
            </p>
          )}

          {!selectedId ? (
            <div className="flex flex-1 items-center justify-center p-8 text-center text-sm text-slate-400">
              Pick a conversation from the queue.
            </div>
          ) : notFound ? (
            <div className="flex flex-1 flex-col items-center justify-center gap-3 p-8 text-center">
              <p className="text-sm text-slate-600">No such handoff.</p>
              <Link href="/staff" className="text-xs font-medium text-slate-900 underline">
                Back to the queue
              </Link>
            </div>
          ) : !detail ? (
            <div className="flex flex-1 items-center justify-center text-sm text-slate-400">
              Loading...
            </div>
          ) : (
            <>
              <section className="border-b border-slate-200 bg-white px-4 py-3 sm:px-5">
                <Link href="/staff" className="mb-2 inline-block text-xs text-slate-500 md:hidden">
                  ← Queue
                </Link>
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <h2 className="truncate text-sm font-semibold text-slate-900">
                        {detail.customer.name}
                      </h2>
                      <StatusChip status={detail.status} />
                    </div>
                    <p className="truncate text-xs text-slate-500">{detail.customer.email}</p>
                    <p className="mt-1 text-xs text-slate-500">
                      <span className="font-medium text-slate-600">Why it was escalated:</span>{" "}
                      {detail.reason} · {timeAgo(detail.created_at)}
                    </p>
                  </div>
                  <div className="flex shrink-0 gap-2">
                    {detail.status === "waiting" && (
                      <button
                        disabled={busy}
                        onClick={() => act(() => claimHandoff(detail.id))}
                        className="rounded-lg bg-slate-900 px-3 py-1.5 text-xs font-medium text-white disabled:opacity-40"
                      >
                        Claim
                      </button>
                    )}
                    {!resolved && (
                      <button
                        disabled={busy}
                        onClick={() => act(() => resolveHandoff(detail.id))}
                        title="Close this handoff and give the conversation back to the AI agent"
                        className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-40"
                      >
                        Resolve
                      </button>
                    )}
                  </div>
                </div>

                <button
                  onClick={() => setShowMemories((v) => !v)}
                  aria-expanded={showMemories}
                  className="mt-2 text-xs font-medium text-violet-700"
                >
                  {showMemories ? "▾" : "▸"} What the AI knows about {detail.customer.name} (
                  {detail.memories.length})
                </button>
                {showMemories && (
                  <ul className="mt-1.5 flex max-h-32 flex-wrap gap-1.5 overflow-y-auto">
                    {detail.memories.length === 0 && (
                      <li className="text-xs text-slate-400">Nothing remembered.</li>
                    )}
                    {detail.memories.map((memory, i) => (
                      <li
                        key={memory.id ?? i}
                        className="rounded-lg border border-violet-100 bg-violet-50/60 px-2 py-1 text-xs text-violet-900"
                      >
                        <span className="mr-1 text-[10px] font-semibold uppercase tracking-wide text-violet-600">
                          {memory.type}
                        </span>
                        {memory.content}
                      </li>
                    ))}
                  </ul>
                )}
              </section>

              <MessageList
                messages={detail.messages}
                pending={false}
                viewer="staff"
                emptyText="No messages."
              />

              {(resolved || someoneElses) && (
                <p role="status" className="border-t border-slate-200 bg-slate-50 px-4 py-2 text-xs text-slate-600">
                  {resolved
                    ? "Resolved — the AI agent is handling this conversation again."
                    : `${detail.agent_name ?? "Another agent"} is handling this conversation.`}
                </p>
              )}
              <ChatInput
                disabled={!canReply}
                placeholder={
                  detail.status === "waiting"
                    ? "Reply to claim this conversation..."
                    : `Reply to ${detail.customer.name}...`
                }
                onSend={(text) => act(() => replyToHandoff(detail.id, text))}
              />
            </>
          )}
        </main>
      </div>
    </div>
  );
}

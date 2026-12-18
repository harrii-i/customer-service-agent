"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  createConversation,
  getConversation,
  listConversations,
  sendChatMessage,
} from "@/lib/api";
import { pollWhileVisible } from "@/lib/time";
import { useAuth } from "@/components/auth/AuthProvider";
import type { ApiMessage, ConversationSummary, HandoffState } from "@/types/api";
import ConversationSidebar from "@/components/conversations/ConversationSidebar";
import MemoryPanel from "@/components/memory/MemoryPanel";
import ChatInput from "./ChatInput";
import MessageList from "./MessageList";

/** How often to check for a support agent's reply while a person has the
 *  conversation. There is no push channel, and a few seconds is quick enough
 *  to feel like a chat without hammering the server. */
const HANDOFF_POLL_MS = 5000;

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/** The open conversation is whatever the URL says — `/chat/<id>` — so that a
 *  refresh, a bookmark and the back button all keep it. */
function conversationIdFrom(pathname: string | null): string | null {
  const match = /^\/chat\/([^/]+)\/?$/.exec(pathname ?? "");
  return match ? decodeURIComponent(match[1]) : null;
}

export default function ChatWindow() {
  const { user, signOut } = useAuth();
  const router = useRouter();
  const activeId = conversationIdFrom(usePathname());

  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [messages, setMessages] = useState<ApiMessage[]>([]);
  const [handoff, setHandoff] = useState<HandoffState | null>(null);
  // The conversation in the URL does not exist, or is not this account's.
  // The backend answers both with the same 404, and so does this.
  const [missing, setMissing] = useState(false);
  // *Which* conversation is waiting on a reply, not merely that one is. A
  // boolean leaks across conversations: send in A, switch to B, and B shows a
  // typing indicator for an answer that is not coming and refuses input while
  // it waits.
  const [pendingFor, setPendingFor] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showMemories, setShowMemories] = useState(false);
  // The sidebar is a permanent column from `md` up and a drawer below it,
  // where 256px of it would leave the transcript unreadable.
  const [sidebarOpen, setSidebarOpen] = useState(false);

  // Navigating to another conversation resets what is on screen *during
  // render*, before anything paints — React's pattern for adjusting state
  // when an input changes. Doing it in an effect would paint one frame of
  // the previous conversation's transcript under the new URL first.
  const [shownId, setShownId] = useState(activeId);
  if (shownId !== activeId) {
    setShownId(activeId);
    setMessages([]);
    setHandoff(null);
    setMissing(false);
    setError(null);
    setSidebarOpen(false);
  }

  const malformed = activeId !== null && !UUID.test(activeId);
  const notFound = malformed || missing;
  // While a person has the conversation, nobody is "thinking": the message
  // is recorded and waits for them.
  const pending = pendingFor !== null && pendingFor === activeId && !handoff;

  // Which conversation the transcript on screen is for. Every load and send is
  // async, so a slower reply for the conversation you just left could land
  // after a faster one for the conversation you just opened and paint the
  // wrong transcript under the right title. State is not enough to check
  // against — it is captured at render — so the target is tracked in a ref
  // that any in-flight callback can read at the moment it resolves.
  const requested = useRef<string | null>(null);
  // Mirrors `pendingFor` for the poller, which must not replace the
  // transcript while a send's optimistic echo is still on screen.
  const sending = useRef<string | null>(null);

  // No identity bootstrap any more: the session already knows who this is.
  useEffect(() => {
    listConversations()
      .then(setConversations)
      .catch((e: Error) => setError(e.message));
  }, []);

  // Written with `.then` rather than `async`/`await` so that every state
  // update is visibly inside a callback that runs when the response arrives —
  // which is what it is, and what React's effect rules check for.
  const load = useCallback((conversationId: string, quiet = false) => {
    return getConversation(conversationId).then(
      (detail) => {
        if (requested.current !== conversationId) return; // superseded
        setMessages(detail.messages);
        setHandoff(detail.handoff);
      },
      (e: Error) => {
        if (requested.current !== conversationId) return;
        if (e instanceof ApiError && e.status === 404) setMissing(true);
        // A background poll that fails once is not worth a red banner; the
        // next one will try again.
        else if (!quiet) setError(e.message);
      },
    );
  }, []);

  useEffect(() => {
    requested.current = activeId;
    if (activeId && UUID.test(activeId)) void load(activeId);
  }, [activeId, load]);

  // A support agent's reply arrives on their schedule, not in answer to a
  // request this page made — so while a person has the conversation, look.
  const withHuman = handoff !== null;
  useEffect(() => {
    if (!activeId || !withHuman) return;
    return pollWhileVisible(() => {
      if (sending.current !== activeId) void load(activeId, true);
    }, HANDOFF_POLL_MS);
  }, [activeId, withHuman, load]);

  function openConversation(conversationId: string) {
    if (conversationId === activeId) {
      setSidebarOpen(false);
      return;
    }
    router.push(`/chat/${conversationId}`);
  }

  async function handleCreate() {
    try {
      const { conversation_id } = await createConversation();
      setConversations(await listConversations());
      router.push(`/chat/${conversation_id}`);
    } catch (e) {
      setError((e as Error).message);
    }
  }

  /** Resolves false when the text should be handed back to the input rather
   *  than lost — a 409 (double-submit) and a 429 (rate limit) are both
   *  ordinary and recoverable, and retyping a paragraph is not. Resolves true
   *  when the customer has since opened another conversation, because putting
   *  one conversation's draft into another's box is worse than dropping it. */
  async function handleSend(text: string): Promise<boolean> {
    if (!activeId || notFound) return true;
    // The conversation this send belongs to, fixed now rather than read back
    // from state later: the customer may well open another one while the
    // reply is being generated.
    const conversationId = activeId;
    setError(null);

    // Optimistic echo so the input feels responsive; replaced by server state
    // once the round-trip completes.
    const optimistic: ApiMessage = {
      id: `pending-${Date.now()}`,
      role: "user",
      content: text,
      created_at: new Date().toISOString(),
      memories: [],
      sources: [],
    };
    setMessages((prev) => [...prev, optimistic]);
    setPendingFor(conversationId);
    sending.current = conversationId;

    try {
      await sendChatMessage(conversationId, text);
      // The reply is still written to the server either way; `load` only
      // paints it if the customer is still looking at this conversation.
      // It also picks up a handoff this very turn may have opened.
      await load(conversationId);
      setConversations(await listConversations());
      return true;
    } catch (e) {
      if (requested.current !== conversationId) return true; // superseded
      setMessages((prev) => prev.filter((m) => m.id !== optimistic.id));
      setError((e as Error).message);
      return false;
    } finally {
      // Only if nothing newer has started; a later send for another
      // conversation owns the flag by then.
      setPendingFor((current) => (current === conversationId ? null : current));
      if (sending.current === conversationId) sending.current = null;
    }
  }

  return (
    <div className="flex h-screen flex-col bg-slate-100">
      <header className="flex items-center justify-between gap-2 border-b border-slate-200 bg-white px-3 py-3 sm:px-5">
        <div className="flex min-w-0 items-center gap-2">
          <button
            onClick={() => setSidebarOpen((v) => !v)}
            aria-label="Conversations"
            aria-expanded={sidebarOpen}
            className="rounded-lg px-2 py-1 text-slate-600 hover:bg-slate-100 md:hidden"
          >
            <svg
              aria-hidden
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              className="h-5 w-5"
            >
              <path d="M4 7h16M4 12h16M4 17h16" />
            </svg>
          </button>
          <h1 className="truncate text-sm font-semibold text-slate-800">
            Customer Support AI
          </h1>
        </div>
        <div className="flex shrink-0 items-center gap-1.5 sm:gap-3">
          {user?.is_staff && (
            <Link
              href="/staff"
              className="rounded-lg border border-emerald-300 bg-emerald-50 px-2.5 py-1 text-xs font-medium text-emerald-800 hover:bg-emerald-100"
            >
              Support inbox
            </Link>
          )}
          <button
            onClick={() => setShowMemories(true)}
            className="rounded-lg border border-slate-300 px-2.5 py-1 text-xs font-medium text-slate-700 hover:bg-slate-100"
          >
            <span aria-hidden>🧠</span>
            <span className="ml-1 hidden sm:inline">What you remember</span>
            <span className="sr-only">What you remember</span>
          </button>
          <span className="hidden text-xs text-slate-500 sm:inline">
            {user?.name}
          </span>
          <button
            onClick={signOut}
            className="rounded-lg px-2.5 py-1 text-xs font-medium text-slate-500 hover:bg-slate-100 hover:text-slate-800"
          >
            Sign out
          </button>
        </div>
      </header>

      <div className="relative flex min-h-0 flex-1">
        {/* Tapping away closes the drawer. Rendered only when it is open, so
            it never covers the transcript on a wide screen. */}
        {sidebarOpen && (
          <div
            onClick={() => setSidebarOpen(false)}
            aria-hidden
            className="absolute inset-0 z-10 bg-slate-900/30 md:hidden"
          />
        )}

        <ConversationSidebar
          conversations={conversations}
          activeId={activeId}
          onSelect={openConversation}
          onCreate={handleCreate}
          open={sidebarOpen}
        />

        <main className="flex min-w-0 flex-1 flex-col">
          {error && (
            <p
              role="alert"
              className="border-b border-red-200 bg-red-50 px-5 py-2 text-sm text-red-700"
            >
              {error}
            </p>
          )}

          {notFound ? (
            <div className="flex flex-1 flex-col items-center justify-center gap-3 p-8 text-center">
              <p className="text-sm text-slate-600">
                This conversation doesn&apos;t exist, or it belongs to another
                account.
              </p>
              <Link
                href="/chat"
                className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
              >
                Back to your conversations
              </Link>
            </div>
          ) : activeId ? (
            <>
              <MessageList messages={messages} pending={pending} />
              {handoff && <HandoffBanner handoff={handoff} />}
              <ChatInput
                disabled={pending}
                onSend={handleSend}
                placeholder={
                  handoff ? "Message the support team..." : "Type your message..."
                }
              />
            </>
          ) : (
            <div className="flex flex-1 items-center justify-center p-8 text-center text-sm text-slate-400">
              Start a new conversation to begin.
            </div>
          )}
        </main>
      </div>

      {showMemories && <MemoryPanel onClose={() => setShowMemories(false)} />}
    </div>
  );
}

/** Says plainly that a person — not the AI — now has this conversation, and
 *  whether they have picked it up yet. Without it, a customer whose messages
 *  stop getting instant answers would reasonably think the app had broken. */
function HandoffBanner({ handoff }: { handoff: HandoffState }) {
  const claimed = handoff.status === "claimed";
  return (
    <div
      role="status"
      className={`flex items-start gap-2 border-t px-4 py-2.5 text-xs ${
        claimed
          ? "border-emerald-200 bg-emerald-50 text-emerald-900"
          : "border-amber-200 bg-amber-50 text-amber-900"
      }`}
    >
      <span aria-hidden className="mt-0.5">
        {claimed ? "🧑‍💼" : "⏳"}
      </span>
      <p>
        {claimed ? (
          <>
            <strong>{handoff.agent_name ?? "A support agent"}</strong> from the
            support team is handling your conversation and will reply here.
          </>
        ) : (
          <>
            You&apos;ve been passed to our support team. A person will reply
            here — you can keep adding details while you wait.
          </>
        )}
      </p>
    </div>
  );
}

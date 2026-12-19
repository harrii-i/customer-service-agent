# CSAM — frontend

The browser UI for the customer support agent. Next.js 16 (App Router), React
19, Tailwind 4, TypeScript.

The [root README](../README.md) covers what the system does and how to run all
of it; [ARCHITECTURE.md](../ARCHITECTURE.md) covers the backend mechanism. This
file is only about this directory.

## Running it

```bash
npm install
npm run dev          # http://localhost:3001
```

The backend must be running at `http://localhost:8001`, or set
`NEXT_PUBLIC_API_URL` to point elsewhere. That is the only environment variable
this app reads, and it is deliberately the only one: **no secret belongs here.**
The Gemini key, the database and every model call stay behind FastAPI.

```bash
npm run build        # production build; also typechecks
npx tsc --noEmit     # typecheck alone
npm run lint
```

> `tsc` fails with `Cannot find name 'LayoutProps'` on a tree that has never
> been built. That type is generated into `.next/types` by Next.js, and
> `tsconfig.json` includes it. Run `npm run build` once first.

## Layout

```text
app/
  layout.tsx          AuthProvider wraps the whole app; one session, restored once
  page.tsx            routes to /chat or /signin and renders nothing else
  signin/ signup/     the two auth pages, both driven by AuthForm
  chat/
    layout.tsx        RequireAuth + ChatWindow — lives here so it persists
    page.tsx          /chat — no conversation open (renders nothing)
    [conversationId]/ /chat/<id> — one conversation (renders nothing)
  staff/
    layout.tsx        RequireAuth + RequireStaff + StaffInbox
    page.tsx          /staff — the queue
    [handoffId]/      /staff/<id> — one handoff
components/
  auth/               AuthProvider (session), RequireAuth, RequireStaff, AuthForm
  chat/               ChatWindow (all state), MessageList, MessageBubble,
                      ChatInput, TypingIndicator
  conversations/      ConversationSidebar (drawer below `md`), ConversationItem
  feedback/           FeedbackButtons (thumbs under an AI reply)
  memory/             MemoryBadge (per reply), MemoryPanel (the whole store)
  sources/            SourceList (citations under an answer)
  staff/              StaffInbox (queue, transcript, claim / reply / resolve)
lib/api.ts            every backend call, and the only place fetch is used
lib/time.ts           timeAgo, and pollWhileVisible (pauses in hidden tabs)
types/api.ts          the response shapes, mirroring backend/app/schemas.py
```

## The rules this UI is built on

**The URL is the state.** The open conversation is `/chat/<id>` and the open
handoff is `/staff/<id>`, so refresh, bookmarks, back/forward and sharing a
link all work. The page files render nothing: `ChatWindow` and `StaffInbox`
live in their segment's *layout*, which Next.js does not remount between
child pages, and read the id from `usePathname()`. Moving between
conversations therefore keeps the sidebar and any in-flight reply intact. A
malformed or foreign id shows "doesn't exist, or belongs to another account"
— the same answer the backend's 404 gives for both.

**Three voices, visibly different.** The customer (dark, right), the AI
assistant (white, labelled "AI assistant"), and a human from the support team
(green, labelled with their name). Once a person can join a conversation,
alignment alone no longer says who is speaking. While a person has it, a
banner says so and the page polls for their reply.

**Nothing shown is invented.** `MemoryBadge` and `SourceList` render exactly
what the backend said the agent received, and render *nothing* when it received
nothing — an empty badge would be a claim that something was recalled. The
`memories` and `sources` arrays come back on the message itself, so provenance
survives a reload rather than living in component state.

**The session token is never readable here.** It is an httpOnly cookie;
`lib/api.ts` sends `credentials: "include"` and asks `/auth/me` who the cookie
belongs to. An injected script cannot steal what this code cannot read.

**`RequireAuth` is usability, not security.** It stops an unauthenticated
person seeing the chat shell. The backend's 401 is what protects the data.

**Every async result is checked against the conversation it was for.**
`ChatWindow` holds `requested` (a ref) and `pendingFor`, because a reply for
the conversation you just left must not paint over the one you just opened, and
must not leave a typing indicator in it either.

**Errors shown to the user are the backend's own `detail`.** It is written for
people and never carries internal error text, so `ApiError.message` is safe to
display as-is.

## State

All of it is in `ChatWindow` and `AuthProvider` — there is no store, and the
app is small enough not to want one. Server state is refetched rather than
patched: after a send, the conversation is loaded again so what is on screen is
what was persisted, including the ids and provenance the optimistic echo could
not know.

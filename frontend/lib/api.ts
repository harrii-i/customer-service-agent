import type {
  ChatResponse,
  ConversationDetail,
  ConversationSummary,
  Handoff,
  HandoffDetail,
  Memory,
  Rating,
  User,
} from "@/types/api";

/** CSAM's own ports are 8001 (API) and 3001 (UI), not the framework defaults:
 *  8000 and 3000 are what every other local Django / FastAPI / Next project
 *  reaches for first, and a request that lands on one of *those* fails in a
 *  confusing way — a 404 from someone else's server. */
export const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8001";

/** Thrown for any non-2xx response, carrying the backend's own message where
 *  it has one. The backend never puts internal errors in `detail`, so this is
 *  safe to show a user. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

/** Every call sends the auth cookie. It is httpOnly, so this code cannot read
 *  the token — which is the point: an injected script cannot steal it either.
 *  The Gemini key and every LLM call stay behind this boundary, in FastAPI. */
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      ...init,
    });
  } catch {
    // A refused connection and a CORS rejection look identical from here:
    // the browser hides which it was. Name both, with the address tried.
    throw new ApiError(
      `Could not reach the server at ${API_BASE}. Is the backend running, and ` +
        "is its FRONTEND_ORIGIN set to this page's address?",
      0,
    );
  }

  if (!res.ok) {
    const detail = await res
      .json()
      .then((body) => {
        const value = body?.detail;
        // FastAPI validation errors are a list of objects, not a string.
        if (typeof value === "string") return value;
        if (Array.isArray(value) && value[0]?.msg) return value[0].msg as string;
        return undefined;
      })
      .catch(() => undefined);
    // Every error this backend sends is JSON. A non-JSON error means the
    // request reached some other server — typically another project bound to
    // the port NEXT_PUBLIC_API_URL names — so say that, not a bare status.
    const fromThisBackend = (res.headers.get("content-type") ?? "").includes(
      "application/json",
    );
    throw new ApiError(
      detail ??
        (fromThisBackend
          ? `Request failed (${res.status})`
          : `The server at ${API_BASE} answered ${res.status} but is not the ` +
            "CSAM backend. Check NEXT_PUBLIC_API_URL and which process holds that port."),
      res.status,
    );
  }

  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

// --- auth ------------------------------------------------------------------

export function signUp(name: string, email: string, password: string) {
  return request<User>("/auth/signup", {
    method: "POST",
    body: JSON.stringify({ name, email, password }),
  });
}

export function signIn(email: string, password: string) {
  return request<User>("/auth/signin", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
}

export function signOut() {
  return request<void>("/auth/logout", { method: "POST" });
}

export function fetchMe() {
  return request<User>("/auth/me");
}

// --- conversations ---------------------------------------------------------
// No user id anywhere: the server takes it from the token.

export function listConversations() {
  return request<ConversationSummary[]>("/conversations");
}

export function createConversation() {
  return request<{ conversation_id: string }>("/conversations", {
    method: "POST",
    body: JSON.stringify({}),
  });
}

export function getConversation(conversationId: string) {
  return request<ConversationDetail>(`/conversations/${conversationId}`);
}

export function sendChatMessage(conversationId: string, message: string) {
  return request<ChatResponse>("/chat", {
    method: "POST",
    body: JSON.stringify({ conversation_id: conversationId, message }),
  });
}

// --- memories --------------------------------------------------------------

export function listMemories() {
  return request<Memory[]>("/memories");
}

export function deleteMemory(memoryId: string) {
  return request<void>(`/memories/${memoryId}`, { method: "DELETE" });
}

export function forgetAllMemories() {
  return request<void>("/memories", { method: "DELETE" });
}

// --- feedback ----------------------------------------------------------------

/** Set, replace or clear (`rating: null`) the rating on an assistant reply. */
export function rateMessage(
  messageId: string,
  rating: Rating | null,
  comment?: string,
) {
  return request<{ message_id: string; rating: Rating | null; comment: string | null }>(
    `/messages/${messageId}/feedback`,
    { method: "PUT", body: JSON.stringify({ rating, comment: comment || null }) },
  );
}

// --- staff -------------------------------------------------------------------
// Every one of these is a 403 for an account that is not staff.

export function listHandoffs(state: "open" | "resolved") {
  return request<Handoff[]>(`/staff/handoffs?state=${state}`);
}

export function getHandoff(handoffId: string) {
  return request<HandoffDetail>(`/staff/handoffs/${handoffId}`);
}

export function claimHandoff(handoffId: string) {
  return request<HandoffDetail>(`/staff/handoffs/${handoffId}/claim`, {
    method: "POST",
  });
}

export function replyToHandoff(handoffId: string, message: string) {
  return request<HandoffDetail>(`/staff/handoffs/${handoffId}/messages`, {
    method: "POST",
    body: JSON.stringify({ message }),
  });
}

export function resolveHandoff(handoffId: string) {
  return request<HandoffDetail>(`/staff/handoffs/${handoffId}/resolve`, {
    method: "POST",
  });
}

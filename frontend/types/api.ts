/** "user" is the customer, "assistant" the AI agent, "agent" a human from the
 *  support team writing through a handoff. */
export type Role = "user" | "assistant" | "agent";

export type Rating = "up" | "down";

/** The signed-in account. Never carries a password or its hash — the backend
 *  has no field to send one. */
export interface User {
  id: string;
  name: string;
  email: string;
  /** Display only — offers the support inbox. The backend checks the account
   *  on every staff request, so flipping this in the browser gets a 403. */
  is_staff: boolean;
}

/** What the agent actually recalled and cited for a message. The UI must
 *  never invent either, and must never show one the agent did not receive. */
export interface Memory {
  id?: string | null;
  content: string;
  type: string;
}

export interface Source {
  title: string;
  source: string;
  snippet?: string | null;
}

export interface ApiMessage {
  id: string;
  role: Role;
  content: string;
  created_at: string;
  /** Persisted alongside the message, so provenance survives a reload.
   *  Always empty for user messages. */
  memories: Memory[];
  sources: Source[];
  /** The human who wrote an "agent" message; null otherwise. */
  author?: string | null;
  /** The customer's rating of an assistant reply. */
  feedback?: Rating | null;
}

/** What the customer is told about a handover: has a person picked it up,
 *  and who. */
export interface HandoffState {
  status: "waiting" | "claimed";
  agent_name: string | null;
}

export interface ConversationSummary {
  id: string;
  title: string | null;
  created_at: string;
  updated_at: string;
}

export interface ConversationDetail extends ConversationSummary {
  messages: ApiMessage[];
  /** Set while a human has this conversation. The AI agent does not answer
   *  while it is. */
  handoff: HandoffState | null;
}

export interface ChatResponse {
  conversation_id: string;
  /** Null when the conversation is with a human: the message was recorded
   *  for them and the AI agent deliberately said nothing. */
  message: string | null;
  handed_off: boolean;
  memory_used: boolean;
  memories: Memory[];
  sources: Source[];
}

// --- staff -------------------------------------------------------------------

export type HandoffStatus = "waiting" | "claimed" | "resolved";

export interface Handoff {
  id: string;
  conversation_id: string;
  conversation_title: string | null;
  customer: { id: string; name: string; email: string };
  status: HandoffStatus;
  reason: string;
  agent_id: string | null;
  agent_name: string | null;
  created_at: string;
  claimed_at: string | null;
  resolved_at: string | null;
  last_message_at: string | null;
  /** Open, and nobody from support has replied since the customer or the AI
   *  last spoke — a person owes this customer an answer. */
  awaiting_reply: boolean;
}

export interface HandoffDetail extends Handoff {
  messages: ApiMessage[];
  /** Everything the AI agent knows about this customer. */
  memories: Memory[];
}

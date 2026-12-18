import type { ApiMessage } from "@/types/api";
import FeedbackButtons from "@/components/feedback/FeedbackButtons";
import MemoryBadge from "@/components/memory/MemoryBadge";
import SourceList from "@/components/sources/SourceList";

/** Who is reading the transcript. A customer rates the AI's replies; a
 *  support agent sees how the customer rated them, but cannot rate on their
 *  behalf. */
export type Viewer = "customer" | "staff";

export default function MessageBubble({
  message,
  viewer = "customer",
}: {
  message: ApiMessage;
  viewer?: Viewer;
}) {
  const isUser = message.role === "user";
  const isHuman = message.role === "agent";
  const isAssistant = message.role === "assistant";
  // Optimistic echoes carry a client-made id the server has never seen.
  const persisted = !message.id.startsWith("pending-");

  return (
    <div className={`flex flex-col ${isUser ? "items-end" : "items-start"}`}>
      {/* Once a person can be in the conversation, who said what is not
          obvious from alignment alone. */}
      {!isUser && (
        <span className="mb-0.5 px-1 text-[11px] font-medium text-slate-400">
          {isHuman ? `${message.author ?? "Support"} · Support team` : "AI assistant"}
        </span>
      )}
      <div
        className={`max-w-[85%] rounded-2xl px-4 py-2.5 text-sm leading-relaxed whitespace-pre-wrap sm:max-w-[75%] ${
          isUser
            ? "rounded-br-sm bg-slate-900 text-white"
            : isHuman
              ? "rounded-bl-sm border border-emerald-200 bg-emerald-50 text-emerald-950"
              : "rounded-bl-sm border border-slate-200 bg-white text-slate-800"
        }`}
      >
        {message.content}
      </div>

      {/* Provenance belongs to the AI's answer, so it sits under that bubble
          only. Both render nothing when there is nothing to show. */}
      {isAssistant && (
        <div className="max-w-[85%] sm:max-w-[75%]">
          <MemoryBadge memories={message.memories ?? []} />
          <SourceList sources={message.sources ?? []} />
          {persisted && viewer === "customer" && (
            <FeedbackButtons messageId={message.id} initial={message.feedback ?? null} />
          )}
          {viewer === "staff" && message.feedback && (
            <span
              className={`mt-1 inline-block rounded-full px-2 py-0.5 text-[11px] font-medium ${
                message.feedback === "up"
                  ? "bg-emerald-50 text-emerald-700"
                  : "bg-rose-50 text-rose-700"
              }`}
            >
              Customer rated this {message.feedback === "up" ? "helpful" : "not helpful"}
            </span>
          )}
        </div>
      )}
    </div>
  );
}

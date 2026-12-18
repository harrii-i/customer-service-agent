"use client";

import { useEffect, useRef } from "react";
import type { ApiMessage } from "@/types/api";
import MessageBubble, { type Viewer } from "./MessageBubble";
import TypingIndicator from "./TypingIndicator";

export default function MessageList({
  messages,
  pending,
  viewer = "customer",
  emptyText = "Send a message to start this conversation.",
}: {
  messages: ApiMessage[];
  pending: boolean;
  viewer?: Viewer;
  emptyText?: string;
}) {
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, pending]);

  if (messages.length === 0 && !pending) {
    return (
      <div className="flex flex-1 items-center justify-center p-8 text-center text-sm text-slate-400">
        {emptyText}
      </div>
    );
  }

  return (
    // A live region, because the reply arrives on its own: without one a
    // screen reader user is told nothing when the agent answers, and the only
    // way to find out is to go looking. `polite` so it waits its turn, and
    // additions only, so a reload does not re-read the whole transcript.
    <div
      role="log"
      aria-live="polite"
      aria-relevant="additions"
      aria-label="Conversation"
      className="flex-1 space-y-3 overflow-y-auto p-4 sm:p-6"
    >
      {messages.map((message) => (
        <MessageBubble key={message.id} message={message} viewer={viewer} />
      ))}
      {pending && <TypingIndicator />}
      <div ref={bottomRef} />
    </div>
  );
}

"use client";

import { useState } from "react";
import { rateMessage } from "@/lib/api";
import type { Rating } from "@/types/api";

function Thumb({ down, filled }: { down?: boolean; filled: boolean }) {
  return (
    <svg
      aria-hidden
      viewBox="0 0 24 24"
      fill={filled ? "currentColor" : "none"}
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      className={`h-3.5 w-3.5 ${down ? "rotate-180" : ""}`}
    >
      <path d="M7 10v11H4a1 1 0 0 1-1-1v-9a1 1 0 0 1 1-1h3Zm0 0 4-7a2 2 0 0 1 3 1.7V9h5.5a2 2 0 0 1 2 2.3l-1.3 8a2 2 0 0 1-2 1.7H7" />
    </svg>
  );
}

/**
 * Thumbs up / down on one of the AI agent's replies.
 *
 * Optimistic: the thumb fills on click and reverts if the request fails, so a
 * slow network never makes the control feel broken. Clicking the active thumb
 * again clears the rating. A thumbs-down offers an optional "what went wrong",
 * because a reason is worth far more than the bare vote — but it is optional,
 * and skipping it still records the vote.
 */
export default function FeedbackButtons({
  messageId,
  initial,
}: {
  messageId: string;
  initial: Rating | null;
}) {
  const [rating, setRating] = useState<Rating | null>(initial);
  const [askWhy, setAskWhy] = useState(false);
  const [comment, setComment] = useState("");
  const [thanked, setThanked] = useState(false);
  const [error, setError] = useState(false);

  async function send(next: Rating | null, why?: string) {
    const previous = rating;
    setRating(next);
    setError(false);
    try {
      await rateMessage(messageId, next, why);
      return true;
    } catch {
      setRating(previous);
      setError(true);
      return false;
    }
  }

  async function click(choice: Rating) {
    const next = rating === choice ? null : choice;
    setThanked(false);
    setAskWhy(next === "down");
    setComment("");
    await send(next);
  }

  async function submitWhy(event: React.FormEvent) {
    event.preventDefault();
    if (await send("down", comment.trim())) {
      setAskWhy(false);
      setThanked(true);
    }
  }

  const base =
    "rounded p-1 transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-slate-400";

  return (
    <div className="mt-1">
      <div className="flex items-center gap-0.5 text-slate-400">
        <button
          onClick={() => click("up")}
          aria-pressed={rating === "up"}
          aria-label="Helpful"
          title="Helpful"
          className={`${base} ${rating === "up" ? "text-emerald-600" : "hover:text-slate-700"}`}
        >
          <Thumb filled={rating === "up"} />
        </button>
        <button
          onClick={() => click("down")}
          aria-pressed={rating === "down"}
          aria-label="Not helpful"
          title="Not helpful"
          className={`${base} ${rating === "down" ? "text-rose-600" : "hover:text-slate-700"}`}
        >
          <Thumb down filled={rating === "down"} />
        </button>
        {thanked && (
          <span className="ml-1 text-[11px] text-slate-400">Thanks for the feedback</span>
        )}
        {error && (
          <span role="alert" className="ml-1 text-[11px] text-red-600">
            Couldn&apos;t save that — try again
          </span>
        )}
      </div>

      {askWhy && (
        <form onSubmit={submitWhy} className="mt-1 flex max-w-sm items-center gap-1.5">
          <input
            value={comment}
            onChange={(event) => setComment(event.target.value)}
            placeholder="What went wrong? (optional)"
            aria-label="What went wrong? (optional)"
            maxLength={1000}
            autoFocus
            className="min-w-0 flex-1 rounded-md border border-slate-300 px-2 py-1 text-xs text-slate-900 outline-none focus:border-slate-500"
          />
          <button
            type="submit"
            className="rounded-md bg-slate-900 px-2 py-1 text-xs font-medium text-white"
          >
            Send
          </button>
          <button
            type="button"
            onClick={() => setAskWhy(false)}
            className="rounded-md px-1.5 py-1 text-xs text-slate-500 hover:text-slate-800"
          >
            Skip
          </button>
        </form>
      )}
    </div>
  );
}

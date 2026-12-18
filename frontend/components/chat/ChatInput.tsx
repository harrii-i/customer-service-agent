"use client";

import { useState } from "react";

/** Mirrors `max_message_chars` in the backend config. Enforcing it here turns
 *  a 400 into a stop at the keyboard; the backend still checks, because this
 *  one is only a courtesy. */
const MAX_CHARS = 4000;

export default function ChatInput({
  disabled,
  onSend,
  placeholder = "Type your message...",
}: {
  disabled: boolean;
  placeholder?: string;
  /** Resolves false when the text should go back in the box. A rate limit or
   *  a double-submit must not cost the customer what they typed. */
  onSend: (text: string) => Promise<boolean>;
}) {
  const [value, setValue] = useState("");

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    const text = value.trim();
    if (!text || disabled) return;
    // Cleared optimistically so the box feels responsive, and restored only if
    // the send actually failed.
    setValue("");
    const handled = await onSend(text);
    if (!handled) setValue((current) => (current === "" ? text : current));
  }

  const remaining = MAX_CHARS - value.length;

  return (
    <form
      onSubmit={submit}
      className="flex items-center gap-2 border-t border-slate-200 bg-white p-4"
    >
      <div className="relative flex-1">
        <input
          value={value}
          onChange={(event) => setValue(event.target.value)}
          placeholder={placeholder}
          aria-label="Message"
          maxLength={MAX_CHARS}
          disabled={disabled}
          className="w-full rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 outline-none focus:border-slate-500 disabled:bg-slate-50"
        />
        {/* Silent until it matters: a counter on every message is noise. */}
        {remaining <= 200 && (
          <span
            aria-live="polite"
            className={`pointer-events-none absolute -top-5 right-0 text-[11px] ${
              remaining === 0 ? "text-red-600" : "text-slate-400"
            }`}
          >
            {remaining} left
          </span>
        )}
      </div>
      <button
        type="submit"
        disabled={disabled || !value.trim()}
        className="rounded-lg bg-slate-900 px-4 py-2 text-sm font-medium text-white disabled:opacity-40"
      >
        Send
      </button>
    </form>
  );
}

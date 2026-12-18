/** "just now", "4 min ago", "3 h ago", "2 d ago". For a queue, where how long
 *  someone has waited matters more than when exactly they started. */
export function timeAgo(iso: string | null, now: number = Date.now()): string {
  if (!iso) return "";
  const seconds = Math.max(0, Math.round((now - new Date(iso).getTime()) / 1000));
  if (seconds < 45) return "just now";
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  return `${Math.round(hours / 24)} d ago`;
}

/** Calls `tick` every `ms` while the tab is visible, and once immediately
 *  when it becomes visible again. A background tab polling every few seconds
 *  is load on the server for a screen nobody is looking at. Returns the
 *  cleanup function for a `useEffect`. */
export function pollWhileVisible(tick: () => void, ms: number): () => void {
  const timer = window.setInterval(() => {
    if (document.visibilityState === "visible") tick();
  }, ms);
  const onVisible = () => {
    if (document.visibilityState === "visible") tick();
  };
  document.addEventListener("visibilitychange", onVisible);
  return () => {
    window.clearInterval(timer);
    document.removeEventListener("visibilitychange", onVisible);
  };
}

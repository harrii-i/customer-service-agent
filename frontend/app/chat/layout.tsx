import ChatWindow from "@/components/chat/ChatWindow";
import RequireAuth from "@/components/auth/RequireAuth";

/**
 * The chat lives in the layout, not the page, so it survives navigation.
 *
 * `/chat` and `/chat/[conversationId]` are different pages, but a layout does
 * not re-render or remount between its children — so moving from one
 * conversation to another keeps the sidebar, the conversation list and any
 * in-flight reply exactly where they were. Had `ChatWindow` been a page, every
 * click in the sidebar would have remounted it and refetched the list.
 *
 * The pages under it render nothing. The URL is the state: `ChatWindow` reads
 * the active conversation from the path (`usePathname`, which a Client
 * Component inside a layout sees updated on every navigation).
 */
export default function ChatLayout({ children }: LayoutProps<"/chat">) {
  return (
    <RequireAuth>
      <ChatWindow />
      {children}
    </RequireAuth>
  );
}

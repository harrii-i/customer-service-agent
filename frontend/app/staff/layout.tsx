import RequireAuth from "@/components/auth/RequireAuth";
import RequireStaff from "@/components/auth/RequireStaff";
import StaffInbox from "@/components/staff/StaffInbox";

/** Same shape as `/chat`: the inbox lives in the layout so it persists while
 *  a support agent moves between handoffs, and the URL names the one open. */
export default function StaffLayout({ children }: LayoutProps<"/staff">) {
  return (
    <RequireAuth>
      <RequireStaff>
        <StaffInbox />
        {children}
      </RequireStaff>
    </RequireAuth>
  );
}

import { Suspense } from "react";
import { ReportsView } from "@/components/features/ReportsView";

export default function ReportsPage() {
  return (
    <Suspense
      fallback={
        <div className="p-6 text-sm text-muted-text">
          Loading reports view...
        </div>
      }
    >
      <ReportsView />
    </Suspense>
  );
}

import { Suspense } from "react";
import { AnalysisView } from "@/components/features/AnalysisView";

export default function AnalysisPage() {
  return (
    <Suspense
      fallback={
        <div className="p-6 text-sm text-muted-text">
          Loading analysis view...
        </div>
      }
    >
      <AnalysisView />
    </Suspense>
  );
}

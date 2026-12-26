import { Suspense } from "react";
import { PatientsView } from "@/components/features/PatientsView";

export default function PatientsPage() {
  return (
    <Suspense
      fallback={
        <div className="p-6 text-sm text-muted-text">
          Loading patients view...
        </div>
      }
    >
      <PatientsView />
    </Suspense>
  );
}

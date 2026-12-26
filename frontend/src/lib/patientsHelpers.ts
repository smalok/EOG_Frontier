export type ExportFormat = "csv" | "npz" | "json";

export interface ExportFormatOption {
  format: ExportFormat;
  label: string;
  description: string;
}

export const EXPORT_FORMAT_OPTIONS: readonly ExportFormatOption[] = [
  { format: "csv", label: "CSV", description: "250 SPS table" },
  { format: "npz", label: "NPZ", description: "Float32 (2, T)" },
  { format: "json", label: "JSON", description: "Structured tensor" },
] as const;

export type PatientDeleteMode = "none" | "sessions" | "patient";

export interface PatientDeleteState {
  mode: PatientDeleteMode;
  label: string;
  disabled: boolean;
  selectedSessionIds: string[];
  selectedCount: number;
  allSessionsSelected: boolean;
  someSessionsSelected: boolean;
  title: string;
}

/**
 * Derive dynamic delete button state and target IDs for a patient card.
 * Checking the patient checkbox always selects full-patient deletion.
 */
export function resolvePatientDeleteState(
  patientChecked: boolean,
  selectedSessionIds: ReadonlySet<string>,
  visibleSessionIds: readonly string[],
): PatientDeleteState {
  const matchingIds = visibleSessionIds.filter((id) =>
    selectedSessionIds.has(id),
  );
  const selectedCount = matchingIds.length;
  const totalVisible = visibleSessionIds.length;
  const allSessionsSelected = totalVisible > 0 && selectedCount === totalVisible;
  const someSessionsSelected = selectedCount > 0 && selectedCount < totalVisible;

  if (patientChecked) {
    return {
      mode: "patient",
      label: "Delete patient",
      disabled: false,
      selectedSessionIds: matchingIds,
      selectedCount,
      allSessionsSelected,
      someSessionsSelected,
      title: "Permanently delete this patient and all associated recordings",
    };
  }

  if (selectedCount > 0) {
    return {
      mode: "sessions",
      label: `Delete (${selectedCount})`,
      disabled: false,
      selectedSessionIds: matchingIds,
      selectedCount,
      allSessionsSelected,
      someSessionsSelected,
      title: `Permanently delete ${selectedCount} selected recording${selectedCount === 1 ? "" : "s"}`,
    };
  }

  return {
    mode: "none",
    label: "Delete",
    disabled: true,
    selectedSessionIds: [],
    selectedCount: 0,
    allSessionsSelected: false,
    someSessionsSelected: false,
    title: "Select one or more sessions or the patient checkbox to delete",
  };
}

export function buildDeleteConfirmMessage(
  patientCode: string,
  state: PatientDeleteState,
): string | null {
  if (state.mode === "patient") {
    return `Permanently delete ${patientCode} and all associated recordings, epochs, alerts, and reports?`;
  }
  if (state.mode === "sessions") {
    const noun = state.selectedCount === 1 ? "recording" : "recordings";
    return `Permanently delete ${state.selectedCount} selected ${noun} for ${patientCode}? The patient profile and remaining sessions will stay intact.`;
  }
  return null;
}

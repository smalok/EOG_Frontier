import { createSlice, type PayloadAction } from "@reduxjs/toolkit";
import type { AlertRecord, SessionRecord, SessionReport } from "@/types/clinical";

export interface ClinicalState {
  alerts: AlertRecord[];
  sessions: SessionRecord[];
  reports: SessionReport[];
  filterOutcome:
    | "all"
    | "provisional"
    | "high_confidence"
    | "downgraded"
    | "suppressed";
  selectedAlertId: string | null;
  selectedReportId: string | null;
}

const initialState: ClinicalState = {
  alerts: [],
  sessions: [],
  reports: [],
  filterOutcome: "all",
  selectedAlertId: null,
  selectedReportId: null,
};

const clinicalSlice = createSlice({
  name: "clinical",
  initialState,
  reducers: {
    setAlerts(state, action: PayloadAction<AlertRecord[]>) {
      state.alerts = action.payload;
      if (
        state.selectedAlertId &&
        !action.payload.some((a) => a.id === state.selectedAlertId)
      ) {
        state.selectedAlertId = action.payload[0]?.id ?? null;
      }
    },
    recordClinicianReview(
      state,
      action: PayloadAction<{ alertId: string; outcome: string }>,
    ) {
      const target = state.alerts.find((a) => a.id === action.payload.alertId);
      if (target) {
        target.clinicianOutcome = action.payload.outcome;
      }
    },
    setFilterOutcome(
      state,
      action: PayloadAction<ClinicalState["filterOutcome"]>,
    ) {
      state.filterOutcome = action.payload;
    },
    selectAlert(state, action: PayloadAction<string | null>) {
      state.selectedAlertId = action.payload;
    },
    setSessions(state, action: PayloadAction<SessionRecord[]>) {
      state.sessions = action.payload;
    },
    setReports(state, action: PayloadAction<SessionReport[]>) {
      state.reports = action.payload;
      if (
        state.selectedReportId &&
        !action.payload.some((r) => r.id === state.selectedReportId)
      ) {
        state.selectedReportId = action.payload[0]?.id ?? null;
      }
    },
    upsertReport(state, action: PayloadAction<SessionReport>) {
      const idx = state.reports.findIndex(
        (r) => r.id === action.payload.id || r.sessionId === action.payload.sessionId,
      );
      if (idx >= 0) {
        state.reports[idx] = action.payload;
      } else {
        state.reports.unshift(action.payload);
      }
      state.selectedReportId = action.payload.id;
    },
    removeReport(state, action: PayloadAction<string>) {
      state.reports = state.reports.filter((r) => r.id !== action.payload);
      if (state.selectedReportId === action.payload) {
        state.selectedReportId = state.reports[0]?.id ?? null;
      }
    },
    selectReport(state, action: PayloadAction<string | null>) {
      state.selectedReportId = action.payload;
    },
    purgePatientRecordsLocal(state, action: PayloadAction<string>) {
      const code = action.payload;
      const purgedSessions = new Set(
        state.sessions
          .filter((s) => s.patientCode === code)
          .map((s) => s.id),
      );
      state.sessions = state.sessions.filter((s) => s.patientCode !== code);
      state.alerts = state.alerts.filter((a) => !purgedSessions.has(a.sessionId));
      state.reports = state.reports.filter((r) => !purgedSessions.has(r.sessionId));
    },
  },
});

export const {
  setAlerts,
  recordClinicianReview,
  setFilterOutcome,
  selectAlert,
  setSessions,
  setReports,
  upsertReport,
  removeReport,
  selectReport,
  purgePatientRecordsLocal,
} = clinicalSlice.actions;

export default clinicalSlice.reducer;

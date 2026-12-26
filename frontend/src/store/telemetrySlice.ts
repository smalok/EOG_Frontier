import { createSlice, type PayloadAction } from "@reduxjs/toolkit";
import type {
  BranchScore,
  LiveAlertBanner,
  OperatingMode,
  WaveformSnapshot,
} from "@/types/clinical";

export interface TelemetryState {
  connectionState: "offline" | "backend_online" | "connecting" | "live";
  operatingMode: OperatingMode;
  activeSessionId: string;
  showRaw: boolean;
  showDenoised: boolean;
  showRectified: boolean;
  showSaliency: boolean;
  paused: boolean;
  waveform: WaveformSnapshot | null;
  branches: BranchScore[];
  liveAlert: LiveAlertBanner | null;
  leadOffWarning: { affectedChannels: string[]; message: string } | null;
  backendDevice: string;
  dbDialect: string;
  sampleRateSps: number;
  branchValidationStatuses: Record<string, string>;
  branchModelVersions: Record<string, string>;
  prefilterLabel: string | null;
  isRecording: boolean;
}

const initialState: TelemetryState = {
  connectionState: "offline",
  operatingMode: "mode_2_battery_wireless",
  activeSessionId: "live-eog-01",
  showRaw: true,
  showDenoised: true,
  showRectified: false,
  showSaliency: true,
  paused: false,
  waveform: null,
  branches: [],
  liveAlert: null,
  leadOffWarning: null,
  backendDevice: "offline",
  dbDialect: "unconnected",
  sampleRateSps: 250,
  branchValidationStatuses: {},
  branchModelVersions: {},
  prefilterLabel: null,
  isRecording: false,
};

const telemetrySlice = createSlice({
  name: "telemetry",
  initialState,
  reducers: {
    setConnectionState(
      state,
      action: PayloadAction<TelemetryState["connectionState"]>,
    ) {
      state.connectionState = action.payload;
    },
    setActiveSessionId(state, action: PayloadAction<string>) {
      const cleaned = action.payload.trim();
      if (cleaned) {
        state.activeSessionId = cleaned;
        state.waveform = null;
        state.branches = [];
        state.liveAlert = null;
        state.leadOffWarning = null;
        if (state.connectionState === "live") {
          state.connectionState = "backend_online";
        }
      }
    },
    setBackendMeta(
      state,
      action: PayloadAction<{
        device: string;
        dbDialect: string;
        sampleRateSps?: number;
        branchValidationStatuses?: Record<string, string>;
        branchModelVersions?: Record<string, string>;
        prefilterLabel?: string | null;
      }>,
    ) {
      state.backendDevice = action.payload.device;
      state.dbDialect = action.payload.dbDialect;
      if (action.payload.sampleRateSps !== undefined) {
        state.sampleRateSps = action.payload.sampleRateSps;
      }
      if (action.payload.branchValidationStatuses) {
        state.branchValidationStatuses = action.payload.branchValidationStatuses;
        state.branches = state.branches.map((branch) => {
          const status = action.payload.branchValidationStatuses?.[branch.disease];
          const version = action.payload.branchModelVersions?.[branch.disease];
          return {
            ...branch,
            validationStatus: status ?? branch.validationStatus,
            modelVersion: version ?? branch.modelVersion,
            isUntrainedScaffold:
              status !== undefined
                ? status === "untrained_scaffold" || status === "synthetic_smoke_only"
                : branch.isUntrainedScaffold,
          };
        });
      }
      if (action.payload.branchModelVersions) {
        state.branchModelVersions = action.payload.branchModelVersions;
      }
      if (action.payload.prefilterLabel !== undefined) {
        state.prefilterLabel = action.payload.prefilterLabel;
      }
    },
    setOperatingMode(state, action: PayloadAction<OperatingMode>) {
      state.operatingMode = action.payload;
    },
    toggleLayer(
      state,
      action: PayloadAction<"raw" | "denoised" | "rectified" | "saliency">,
    ) {
      if (action.payload === "raw") state.showRaw = !state.showRaw;
      if (action.payload === "denoised")
        state.showDenoised = !state.showDenoised;
      if (action.payload === "rectified")
        state.showRectified = !state.showRectified;
      if (action.payload === "saliency")
        state.showSaliency = !state.showSaliency;
    },
    togglePaused(state) {
      state.paused = !state.paused;
    },
    updateWaveform(state, action: PayloadAction<WaveformSnapshot>) {
      state.waveform = action.payload;
      if (action.payload.leadOffOk) {
        state.leadOffWarning = null;
      }
    },
    updateBranches(state, action: PayloadAction<BranchScore[]>) {
      state.branches = action.payload;
    },
    setLiveAlert(state, action: PayloadAction<LiveAlertBanner | null>) {
      state.liveAlert = action.payload;
    },
    setLeadOffWarning(
      state,
      action: PayloadAction<TelemetryState["leadOffWarning"]>,
    ) {
      state.leadOffWarning = action.payload;
    },
    setRecordingActive(state, action: PayloadAction<boolean>) {
      state.isRecording = action.payload;
    },
  },
});

export const {
  setConnectionState,
  setActiveSessionId,
  setBackendMeta,
  setOperatingMode,
  toggleLayer,
  togglePaused,
  updateWaveform,
  updateBranches,
  setLiveAlert,
  setLeadOffWarning,
  setRecordingActive,
} = telemetrySlice.actions;

export default telemetrySlice.reducer;

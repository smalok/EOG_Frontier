export type DiseaseCode = "PD" | "AD" | "MS" | "ALS";

export type OperatingMode = "mode_1_usb_isolated" | "mode_2_battery_wireless";

export type GateOutcome =
  | "routine"
  | "provisional_alert"
  | "confirmed"
  | "suppressed"
  | "downgraded";

export interface BranchScore {
  disease: DiseaseCode;
  label: string;
  modelVersion: string;
  probability: number;
  thresholdInitial: number;
  thresholdHigh: number;
  thresholdConfirm: number;
  saliencyFocusScore: number;
  latencyMs: number;
  gate1Status: "routine" | "provisional_alert";
  gate2Outcome: GateOutcome;
  isUntrainedScaffold: boolean;
  validationStatus?: string;
}

export interface WaveformSnapshot {
  timestampMs: number;
  sampleRateSps: number;
  hEogRaw: number[];
  vEogRaw: number[];
  hEogDenoised: number[];
  vEogDenoised: number[];
  hEogRectified: number[];
  vEogRectified: number[];
  saliencyWeights: number[];
  snrDb: number;
  baselineDriftUv: number;
  leadOffOk: boolean;
  stage2ArtifactFlag: boolean;
  simulated: boolean;
}

export interface LiveAlertBanner {
  disease: DiseaseCode | null;
  stage: string;
  probabilityInitial: number | null;
  snrDb: number;
  baselineDriftUv: number;
  saliencyPeakRange: [number, number];
  reprepRecommended: boolean;
  summary: string;
  receivedAtMs: number;
}

export interface AlertRecord {
  id: string;
  sessionId: string;
  patientCode: string | null;
  disease: DiseaseCode;
  severity: "high_confidence" | "provisional" | "suppressed" | "downgraded";
  outcome: string;
  probabilityInitial: number;
  probabilityConfirmed: number | null;
  snrDb: number;
  baselineDriftUv: number;
  saliencyFocusScore: number;
  saliencyPeakRange: [number, number];
  reprepRecommended: boolean;
  reasons: string[];
  chatbotSummary: string;
  clinicianOutcome: string | null;
  reviewedBy: string | null;
  createdAt: string;
  simulated: boolean;
}

export interface SessionRecord {
  id: string;
  patientId: string;
  patientCode: string;
  patientDisplayName: string | null;
  operatingMode: OperatingMode;
  sampleRateSps: number;
  channelsLocked: string[];
  safetyChecklistPassed: boolean;
  skinPrepCompleted: boolean;
  selfTestPassed: boolean;
  durationSeconds: number;
  validityStatus: "pending" | "valid" | "too_short" | "too_long" | "no_epochs";
  leadOffOk: boolean;
  epochCount: number;
  totalSamples?: number;
  isRawOnly?: boolean;
  meanSnrDb: number | null;
  maxBaselineDriftUv: number | null;
  hasExportableWaveform: boolean;
  startedAt: string;
}

export interface RecordingEpochDetail {
  epochId: string;
  epochIndex: number;
  sampleRateSps: number;
  sampleCount: number;
  snrDb: number;
  baselineDriftUv: number;
  impedanceOk: boolean;
  stage1NoiseRatio: number;
  stage2ArtifactFlag: boolean;
  hEogRaw: number[];
  vEogRaw: number[];
  hEogDenoised: number[];
  vEogDenoised: number[];
  hasWaveform: boolean;
  isRawOnly?: boolean;
}

export interface RecordingAnalysis {
  sessionId: string;
  patientId: string;
  patientExternalCode: string | null;
  sampleRateSps: number;
  durationSeconds: number | null;
  validityStatus: string;
  leadOffOk: boolean;
  meanSnrDb: number;
  maxBaselineDriftUv: number;
  epochs: RecordingEpochDetail[];
  branches: Record<string, {
    disease: DiseaseCode;
    modelVersion: string;
    probability: number;
    thresholdInitial: number;
    thresholdHigh: number;
    thresholdConfirm: number;
    saliencyWeights: number[];
    latencyMs: number;
    device: string;
    gate1Status: string;
    isUntrainedScaffold?: boolean;
    validationStatus?: string | null;
    verification: {
      outcome: string;
      reprep_recommended?: boolean;
      reasons?: string[];
      saliency_peak_range?: number[];
      saliency_focus_score?: number;
    } | null;
  }>;
  saliencyPeakRange: [number, number];
  overallVerificationOutcome: string;
  isUntrainedScaffold: boolean;
  hasNonClinicalBaseline?: boolean;
  safetyNotice: string;
}

export interface PatientRecord {
  id: string;
  externalCode: string;
  displayName: string;
  consentActive: boolean;
  createdAt: string;
}

export interface PrivacyStatus {
  algorithm: string;
  keyBits: number;
  envelopeVersion: string;
  keySource: string;
  kmsBacked: boolean;
  secondaryUseProhibited: boolean;
  auxiliaryUseProhibited: boolean;
  auditLoggingEnabled: boolean;
}

export interface HealthResponse {
  status: string;
  db_dialect: string;
  ml_device: string;
  default_sample_rate_sps: number;
  allow_bench_500sps: boolean;
  encryption_algorithm: string;
  encryption_key_source: string;
  kms_backed: boolean;
  is_untrained_scaffold: boolean;
  has_non_clinical_baseline?: boolean;
  branch_validation_statuses?: Record<string, string>;
  branch_model_versions?: Record<string, string>;
  prefilter_config?: {
    enabled?: boolean;
    bandpass_hz?: number[];
    notch_hz?: number | null;
    causal?: boolean;
  };
  safety_notice: string;
}

export type AcquisitionMode = "mode1_usb" | "mode2_wifi";

export interface UsbPortInfo {
  device: string;
  description: string;
  hwid: string;
  manufacturer: string;
  isLikelyEsp32: boolean;
}

export interface RecordingStatus {
  isRecording: boolean;
  isWarmingUp: boolean;
  warmupSec: number;
  warmupRemainingSec: number;
  sessionId: string | null;
  patientId: string | null;
  patientExternalCode: string | null;
  mode: AcquisitionMode | null;
  targetDurationSec: number | null;
  targetSamples: number | null;
  elapsedSec: number;
  recordedSamples: number;
  recordedEpochs: number;
  startedAt: string | null;
  leadOffOk: boolean;
  lastCompletedSessionId: string | null;
  lastCompletedReason: string | null;
  lastCompletedDurationSec: number | null;
  lastCompletedValidity: string | null;
  lastCompletedEpochs: number;
  lastCompletedSamples: number;
}

export interface WifiDeviceInfo {
  sid: string;
  deviceId: string;
  ip: string | null;
  rssi: number | null;
  fwMode: string;
  sessionId: string;
  lastSeenMs: number;
}

export interface AcquisitionStatus {
  activeMode: AcquisitionMode;
  transportState: "idle" | "usb" | "wifi";
  activeSessionId: string;
  previewEnabled: boolean;
  streamActive: boolean;
  usb: {
    connected: boolean;
    port: string | null;
    baud: number;
    lastError: string | null;
    framesParsed: number;
    samplesEmitted: number;
    chunksEmitted: number;
    epochsEmitted: number;
    lastSampleMs: number | null;
    effectiveSps: number;
    droppedBatches: number;
    droppedPreviewChunks: number;
    leadOffOk: boolean;
    consumerStalled: boolean;
    stallSeconds: number;
  };
  wifi: {
    connected: boolean;
    connectedClients: number;
    lastSeenMs: number | null;
    deviceSessions: string[];
    devices: WifiDeviceInfo[];
    discoveryPort: number;
    lanIp: string | null;
    lanIps: string[];
    wsPort: number;
    wsPath: string;
    wsUrls: string[];
    primaryWsUrl: string;
  };
  recording: RecordingStatus;
  allowedDurationsSec: number[];
}

export interface SessionReportBranchResult {
  disease: DiseaseCode;
  probability: number | null;
  confidenceScore: number;
  epochStd: number;
  epochMin: number | null;
  epochMax: number | null;
  epochAgreementPct?: number;
  foldProbStd?: number;
  abstained?: boolean;
  thresholdInitial: number;
  thresholdConfirm: number;
  thresholdHigh: number;
  decision: string;
  gate2Status: string;
  reprepRecommended: boolean;
  reasons: string[];
  saliencyPeakRange: [number, number];
  saliencyFocusScore: number;
  modelVersion: string;
  validationStatus: string;
  isUntrainedScaffold: boolean;
  device: string;
  latencyMs: number;
}

export interface EogFeatures {
  hEogPpUv: number;
  vEogPpUv: number;
  hEogRmsUv: number;
  vEogRmsUv: number;
  blinkCount: number;
  blinkRatePerMin: number;
  saccadeCount: number;
  saccadeMeanPeakVelocityUvS: number;
  saccadeMeanAmplitudeUv: number;
  meanSnrDb: number;
  meanBaselineDriftUv: number;
  validEpochPct: number;
  sampleRateSps: number;
  filterBandpassHz: number[];
  notchHz: number | null;
  totalSamples: number;
  durationSeconds: number;
}

export interface SessionReport {
  id: string;
  sessionId: string;
  patientId: string;
  patientExternalCode: string | null;
  patientDisplayName: string | null;
  operatingMode: OperatingMode;
  sampleRateSps: number;
  durationSeconds: number;
  validityStatus: string;
  epochCount: number;
  validEpochCount: number;
  validEpochPct: number;
  meanSnrDb: number;
  meanBaselineDriftUv: number;
  maxBaselineDriftUv: number;
  filterConfig: {
    enabled?: boolean;
    bandpass_hz?: number[];
    notch_hz?: number | null;
    causal?: boolean;
  };
  branchResults: Record<string, SessionReportBranchResult>;
  features: EogFeatures;
  overallOutcome: string;
  summaryText: string;
  clinicianNotes: string | null;
  clinicianOutcome: string | null;
  reviewedBy: string | null;
  reviewedAt: string | null;
  safetyNotice: string;
  createdAt: string;
  updatedAt: string;
}

import type {
  AcquisitionMode,
  AcquisitionStatus,
  AlertRecord,
  DiseaseCode,
  HealthResponse,
  OperatingMode,
  PatientRecord,
  PrivacyStatus,
  RecordingAnalysis,
  RecordingStatus,
  SessionRecord,
  SessionReport,
  SessionReportBranchResult,
  UsbPortInfo,
} from "@/types/clinical";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000/api/v1";

export async function apiFetch<T>(
  path: string,
  init?: RequestInit,
): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    cache: "no-store",
  });

  if (!response.ok) {
    const body = await response.text().catch(() => "");
    throw new Error(
      `API ${response.status} on ${path}${body ? `: ${body}` : ""}`,
    );
  }
  return (await response.json()) as T;
}

export async function fetchBackendHealth(): Promise<HealthResponse | null> {
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 1800);
    const data = await apiFetch<HealthResponse>("/health", {
      signal: controller.signal,
    });
    clearTimeout(timer);
    return data;
  } catch {
    return null;
  }
}

interface RawPrivacyStatus {
  algorithm: string;
  key_bits: number;
  envelope_version: string;
  key_source: string;
  kms_backed: boolean;
  secondary_use_prohibited: boolean;
  auxiliary_use_prohibited: boolean;
  audit_logging_enabled: boolean;
}

export async function fetchPrivacyStatus(): Promise<PrivacyStatus> {
  const raw = await apiFetch<RawPrivacyStatus>("/privacy/status");
  return {
    algorithm: raw.algorithm,
    keyBits: raw.key_bits,
    envelopeVersion: raw.envelope_version,
    keySource: raw.key_source,
    kmsBacked: raw.kms_backed,
    secondaryUseProhibited: raw.secondary_use_prohibited,
    auxiliaryUseProhibited: raw.auxiliary_use_prohibited,
    auditLoggingEnabled: raw.audit_logging_enabled,
  };
}

interface RawPatient {
  id: string;
  external_code: string;
  display_name: string;
  consent_active: boolean;
  created_at: string;
}

export async function fetchPatients(): Promise<PatientRecord[]> {
  const rows = await apiFetch<RawPatient[]>("/patients?purpose=primary_screening");
  return rows.map((p) => ({
    id: p.id,
    externalCode: p.external_code,
    displayName: p.display_name,
    consentActive: p.consent_active,
    createdAt: p.created_at,
  }));
}

export async function createPatient(input: {
  externalCode: string;
  displayName: string;
  operatorId?: string;
}): Promise<PatientRecord> {
  const p = await apiFetch<RawPatient>("/patients", {
    method: "POST",
    body: JSON.stringify({
      external_code: input.externalCode,
      display_name: input.displayName,
      operator_id: input.operatorId ?? "operator-web",
      purpose: "primary_screening",
      secondary_use_prohibited: true,
      auxiliary_use_prohibited: true,
    }),
  });
  return {
    id: p.id,
    externalCode: p.external_code,
    displayName: p.display_name,
    consentActive: p.consent_active,
    createdAt: p.created_at,
  };
}

export async function optOutPatient(patientId: string): Promise<PatientRecord> {
  const p = await apiFetch<RawPatient>(
    `/patients/${encodeURIComponent(patientId)}/opt-out?purpose=privacy_admin`,
    { method: "POST" },
  );
  return {
    id: p.id,
    externalCode: p.external_code,
    displayName: p.display_name,
    consentActive: p.consent_active,
    createdAt: p.created_at,
  };
}

export async function grantPatientConsent(
  patientId: string,
): Promise<PatientRecord> {
  await apiFetch<{ id: string }>(
    `/patients/${encodeURIComponent(patientId)}/consent`,
    {
      method: "POST",
      body: JSON.stringify({
        scope: "primary_screening_only",
        secondary_use_prohibited: true,
        auxiliary_use_prohibited: true,
        operator_id: "operator-web",
        purpose: "privacy_admin",
      }),
    },
  );
  const refreshed = await apiFetch<RawPatient>(
    `/patients/${encodeURIComponent(patientId)}?purpose=privacy_admin`,
  );
  return {
    id: refreshed.id,
    externalCode: refreshed.external_code,
    displayName: refreshed.display_name,
    consentActive: refreshed.consent_active,
    createdAt: refreshed.created_at,
  };
}

export async function deletePatient(patientId: string): Promise<{
  deleted: boolean;
  pseudonym_receipt: string;
}> {
  return apiFetch<{ deleted: boolean; pseudonym_receipt: string }>(
    `/patients/${encodeURIComponent(patientId)}?purpose=privacy_admin`,
    { method: "DELETE" },
  );
}

export interface DeleteSessionsResponse {
  deleted: boolean;
  deleted_session_ids: string[];
  not_found_ids: string[];
  deleted_counts: Record<string, number>;
  message: string;
}

export async function deleteSession(
  sessionId: string,
): Promise<DeleteSessionsResponse> {
  return apiFetch<DeleteSessionsResponse>(
    `/sessions/${encodeURIComponent(sessionId)}?purpose=privacy_admin`,
    { method: "DELETE" },
  );
}

export async function bulkDeleteSessions(
  sessionIds: string[],
): Promise<DeleteSessionsResponse> {
  return apiFetch<DeleteSessionsResponse>("/sessions/bulk-delete", {
    method: "POST",
    body: JSON.stringify({
      session_ids: sessionIds,
      purpose: "privacy_admin",
    }),
  });
}

interface RawSession {
  id: string;
  patient_id: string;
  patient_external_code: string | null;
  patient_display_name: string | null;
  operating_mode: OperatingMode;
  sample_rate_sps: number;
  channels_locked: string[];
  safety_checklist_passed: boolean;
  skin_prep_completed: boolean;
  self_test_passed: boolean;
  duration_seconds: number | null;
  validity_status: SessionRecord["validityStatus"];
  lead_off_ok: boolean;
  epoch_count: number;
  total_samples?: number;
  is_raw_only?: boolean;
  mean_snr_db: number | null;
  max_baseline_drift_uv: number | null;
  has_exportable_waveform: boolean;
  started_at: string;
}

function mapSession(s: RawSession): SessionRecord {
  return {
    id: s.id,
    patientId: s.patient_id,
    patientCode: s.patient_external_code ?? s.patient_id.slice(0, 8),
    patientDisplayName: s.patient_display_name,
    operatingMode: s.operating_mode,
    sampleRateSps: s.sample_rate_sps,
    channelsLocked: s.channels_locked,
    safetyChecklistPassed: s.safety_checklist_passed,
    skinPrepCompleted: s.skin_prep_completed,
    selfTestPassed: s.self_test_passed,
    durationSeconds: s.duration_seconds ?? 0,
    validityStatus: s.validity_status,
    leadOffOk: s.lead_off_ok,
    epochCount: s.epoch_count,
    totalSamples: s.total_samples ?? 0,
    isRawOnly: Boolean(s.is_raw_only),
    meanSnrDb: s.mean_snr_db,
    maxBaselineDriftUv: s.max_baseline_drift_uv,
    hasExportableWaveform: s.has_exportable_waveform,
    startedAt: s.started_at,
  };
}

export async function fetchSessions(): Promise<SessionRecord[]> {
  const rows = await apiFetch<RawSession[]>("/sessions?limit=200");
  return rows.map(mapSession);
}

export async function createSession(input: {
  patientId: string;
  operatingMode: OperatingMode;
}): Promise<SessionRecord> {
  const raw = await apiFetch<RawSession>("/sessions", {
    method: "POST",
    body: JSON.stringify({
      patient_id: input.patientId,
      operating_mode: input.operatingMode,
      sample_rate_sps: 250,
      channels_locked: ["H-EOG", "V-EOG"],
      safety_checklist_passed: true,
      skin_prep_completed: true,
      self_test_passed: true,
      lead_off_ok: true,
      purpose: "primary_screening",
    }),
  });
  return mapSession(raw);
}

export async function completeSession(input: {
  sessionId: string;
  durationSeconds?: number;
  leadOffOk?: boolean;
}): Promise<SessionRecord> {
  const raw = await apiFetch<RawSession>(
    `/sessions/${encodeURIComponent(input.sessionId)}/complete`,
    {
      method: "POST",
      body: JSON.stringify({
        duration_seconds: input.durationSeconds,
        lead_off_ok: input.leadOffOk ?? true,
        purpose: "primary_screening",
      }),
    },
  );
  return mapSession(raw);
}

export async function downloadSessionExport(
  sessionId: string,
  format: "csv" | "json" | "npz",
): Promise<void> {
  const response = await fetch(
    `${API_BASE}/sessions/${encodeURIComponent(sessionId)}/export?format=${format}&purpose=clinical_review`,
    { cache: "no-store" },
  );
  if (!response.ok) {
    const body = await response.text().catch(() => "");
    throw new Error(`Export failed (${response.status})${body ? `: ${body}` : ""}`);
  }
  const blob = await response.blob();
  const disposition = response.headers.get("Content-Disposition") ?? "";
  const match = disposition.match(/filename="([^"]+)"/);
  const filename = match?.[1] ?? `eog_${sessionId.slice(0, 8)}.${format}`;
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

interface RawRecordingAnalysis {
  session_id: string;
  patient_id: string;
  patient_external_code: string | null;
  sample_rate_sps: number;
  duration_seconds: number | null;
  validity_status: string;
  lead_off_ok: boolean;
  mean_snr_db: number;
  max_baseline_drift_uv: number;
  epochs: Array<{
    epoch_id: string;
    epoch_index: number;
    sample_rate_sps: number;
    sample_count: number;
    snr_db: number;
    baseline_drift_uv: number;
    impedance_ok: boolean;
    stage1_noise_ratio: number;
    stage2_artifact_flag: boolean;
    h_eog_raw: number[];
    v_eog_raw: number[];
    h_eog_denoised: number[];
    v_eog_denoised: number[];
    has_waveform: boolean;
  }>;
  branches: Record<string, {
    disease: DiseaseCode;
    model_version: string;
    probability: number;
    threshold_initial: number;
    threshold_high: number;
    threshold_confirm: number;
    saliency_weights: number[];
    latency_ms: number;
    device: string;
    gate1_status: string;
    is_untrained_scaffold?: boolean;
    validation_status?: string | null;
    verification: {
      outcome: string;
      reprep_recommended?: boolean;
      reasons?: string[];
      saliency_peak_range?: number[];
      saliency_focus_score?: number;
    } | null;
  }>;
  saliency_peak_range: number[];
  overall_verification_outcome: string;
  is_untrained_scaffold: boolean;
  has_non_clinical_baseline?: boolean;
  safety_notice: string;
}

function mapRecordingAnalysis(raw: RawRecordingAnalysis): RecordingAnalysis {
  const branches: RecordingAnalysis["branches"] = {};
  for (const [key, b] of Object.entries(raw.branches)) {
    branches[key] = {
      disease: b.disease,
      modelVersion: b.model_version,
      probability: b.probability,
      thresholdInitial: b.threshold_initial,
      thresholdHigh: b.threshold_high,
      thresholdConfirm: b.threshold_confirm,
      saliencyWeights: b.saliency_weights,
      latencyMs: b.latency_ms,
      device: b.device,
      gate1Status: b.gate1_status,
      isUntrainedScaffold: b.is_untrained_scaffold,
      validationStatus: b.validation_status,
      verification: b.verification,
    };
  }
  return {
    sessionId: raw.session_id,
    patientId: raw.patient_id,
    patientExternalCode: raw.patient_external_code,
    sampleRateSps: raw.sample_rate_sps,
    durationSeconds: raw.duration_seconds,
    validityStatus: raw.validity_status,
    leadOffOk: raw.lead_off_ok,
    meanSnrDb: raw.mean_snr_db,
    maxBaselineDriftUv: raw.max_baseline_drift_uv,
    epochs: raw.epochs.map((e) => ({
      epochId: e.epoch_id,
      epochIndex: e.epoch_index,
      sampleRateSps: e.sample_rate_sps,
      sampleCount: e.sample_count,
      snrDb: e.snr_db,
      baselineDriftUv: e.baseline_drift_uv,
      impedanceOk: e.impedance_ok,
      stage1NoiseRatio: e.stage1_noise_ratio,
      stage2ArtifactFlag: e.stage2_artifact_flag,
      hEogRaw: e.h_eog_raw,
      vEogRaw: e.v_eog_raw,
      hEogDenoised: e.h_eog_denoised,
      vEogDenoised: e.v_eog_denoised,
      hasWaveform: e.has_waveform,
    })),
    branches,
    saliencyPeakRange: [
      raw.saliency_peak_range[0] ?? 0,
      raw.saliency_peak_range[1] ?? 0,
    ],
    overallVerificationOutcome: raw.overall_verification_outcome,
    isUntrainedScaffold: raw.is_untrained_scaffold,
    hasNonClinicalBaseline: raw.has_non_clinical_baseline,
    safetyNotice: raw.safety_notice,
  };
}

export async function fetchSessionRecording(sessionId: string): Promise<RecordingAnalysis> {
  const raw = await apiFetch<RawRecordingAnalysis>(
    `/sessions/${encodeURIComponent(sessionId)}/recording?purpose=clinical_review`,
  );
  return mapRecordingAnalysis(raw);
}

export async function runSessionAnalysis(sessionId: string): Promise<RecordingAnalysis> {
  const raw = await apiFetch<RawRecordingAnalysis>(
    `/sessions/${encodeURIComponent(sessionId)}/analyze?purpose=clinical_review`,
    { method: "POST" },
  );
  return mapRecordingAnalysis(raw);
}

interface RawAlert {
  id: string;
  session_id: string;
  patient_external_code: string | null;
  disease: DiseaseCode;
  severity: AlertRecord["severity"];
  outcome: string;
  probability_initial: number;
  probability_confirmed: number | null;
  snr_db: number;
  baseline_drift_uv: number;
  saliency_focus_score: number;
  saliency_peak_range: number[];
  reprep_recommended: boolean;
  reasons: string[];
  saliency_summary: string;
  chatbot_message: string;
  clinician_outcome: string | null;
  reviewed_by: string | null;
  created_at: string;
}

function mapAlert(a: RawAlert): AlertRecord {
  return {
    id: a.id,
    sessionId: a.session_id,
    patientCode: a.patient_external_code,
    disease: a.disease,
    severity: a.severity,
    outcome: a.outcome,
    probabilityInitial: a.probability_initial,
    probabilityConfirmed: a.probability_confirmed,
    snrDb: a.snr_db,
    baselineDriftUv: a.baseline_drift_uv,
    saliencyFocusScore: a.saliency_focus_score,
    saliencyPeakRange: [
      a.saliency_peak_range[0] ?? 0,
      a.saliency_peak_range[1] ?? 0,
    ],
    reprepRecommended: a.reprep_recommended,
    reasons: a.reasons.length > 0 ? a.reasons : [a.saliency_summary],
    chatbotSummary: a.chatbot_message,
    clinicianOutcome: a.clinician_outcome,
    reviewedBy: a.reviewed_by,
    createdAt: a.created_at,
    simulated: false,
  };
}

export async function fetchAlerts(): Promise<AlertRecord[]> {
  const rows = await apiFetch<RawAlert[]>("/alerts?limit=100");
  return rows.map(mapAlert);
}

export async function reviewAlert(input: {
  alertId: string;
  clinicianOutcome: string;
  reviewedBy?: string;
}): Promise<AlertRecord> {
  const a = await apiFetch<RawAlert>(
    `/alerts/${encodeURIComponent(input.alertId)}/review`,
    {
      method: "POST",
      body: JSON.stringify({
        clinician_outcome: input.clinicianOutcome,
        reviewed_by: input.reviewedBy ?? "clinician-web",
        purpose: "clinical_review",
      }),
    },
  );
  return mapAlert(a);
}

export async function explainAlert(alertId: string): Promise<{
  headline: string;
  plain_language_explanation: string;
  next_steps: string[];
  saliency_evidence: string;
  reassurance_note: string;
}> {
  return apiFetch("/chatbot/explain", {
    method: "POST",
    body: JSON.stringify({
      alert_id: alertId,
      purpose: "clinical_review",
    }),
  });
}

// ============================================================================
// Direct USB / Mode 2 Wi-Fi Acquisition & Timed Recording APIs
// ============================================================================

export interface RawRecordingStatus {
  is_recording: boolean;
  is_warming_up?: boolean;
  warmup_sec?: number;
  warmup_remaining_sec?: number;
  session_id: string | null;
  patient_id: string | null;
  patient_external_code: string | null;
  mode: AcquisitionMode | null;
  target_duration_sec: number | null;
  target_samples?: number | null;
  elapsed_sec: number;
  recorded_samples?: number;
  recorded_epochs: number;
  started_at: string | null;
  lead_off_ok: boolean;
  last_completed_session_id: string | null;
  last_completed_reason: string | null;
  last_completed_duration_sec: number | null;
  last_completed_validity: string | null;
  last_completed_epochs: number;
  last_completed_samples?: number;
}

export interface RawAcquisitionStatus {
  active_mode: AcquisitionMode;
  transport_state: "idle" | "usb" | "wifi";
  active_session_id: string;
  preview_enabled?: boolean;
  stream_active?: boolean;
  usb: {
    connected: boolean;
    port: string | null;
    baud: number;
    last_error: string | null;
    frames_parsed: number;
    samples_emitted?: number;
    chunks_emitted?: number;
    epochs_emitted: number;
    last_sample_ms: number | null;
    effective_sps?: number;
    dropped_batches?: number;
    dropped_preview_chunks?: number;
    lead_off_ok?: boolean;
    consumer_stalled?: boolean;
    stall_seconds?: number;
  };
  wifi: {
    connected: boolean;
    connected_clients: number;
    last_seen_ms: number | null;
    device_sessions: string[];
    devices?: Array<{
      sid: string;
      device_id: string;
      ip: string | null;
      rssi: number | null;
      fw_mode: string;
      session_id: string;
      last_seen_ms: number;
    }>;
    discovery_port?: number;
    lan_ip: string | null;
    lan_ips: string[];
    ws_port: number;
    ws_path: string;
    ws_urls: string[];
    primary_ws_url: string;
  };
  recording: RawRecordingStatus;
  allowed_durations_sec: number[];
}

export function mapRecordingStatus(raw: RawRecordingStatus): RecordingStatus {
  return {
    isRecording: raw.is_recording,
    isWarmingUp: Boolean(raw.is_warming_up),
    warmupSec: raw.warmup_sec ?? 0,
    warmupRemainingSec: raw.warmup_remaining_sec ?? 0,
    sessionId: raw.session_id,
    patientId: raw.patient_id,
    patientExternalCode: raw.patient_external_code,
    mode: raw.mode,
    targetDurationSec: raw.target_duration_sec,
    targetSamples: raw.target_samples ?? null,
    elapsedSec: raw.elapsed_sec,
    recordedSamples: raw.recorded_samples ?? raw.recorded_epochs * 250,
    recordedEpochs: raw.recorded_epochs,
    startedAt: raw.started_at,
    leadOffOk: raw.lead_off_ok,
    lastCompletedSessionId: raw.last_completed_session_id,
    lastCompletedReason: raw.last_completed_reason,
    lastCompletedDurationSec: raw.last_completed_duration_sec,
    lastCompletedValidity: raw.last_completed_validity,
    lastCompletedEpochs: raw.last_completed_epochs,
    lastCompletedSamples: raw.last_completed_samples ?? raw.last_completed_epochs * 250,
  };
}

export function mapAcquisitionStatus(raw: RawAcquisitionStatus): AcquisitionStatus {
  return {
    activeMode: raw.active_mode,
    transportState: raw.transport_state,
    activeSessionId: raw.active_session_id,
    previewEnabled: Boolean(raw.preview_enabled),
    streamActive: Boolean(raw.stream_active ?? raw.recording.is_recording),
    usb: {
      connected: raw.usb.connected,
      port: raw.usb.port,
      baud: raw.usb.baud,
      lastError: raw.usb.last_error,
      framesParsed: raw.usb.frames_parsed,
      samplesEmitted: raw.usb.samples_emitted ?? raw.usb.epochs_emitted * 250,
      chunksEmitted: raw.usb.chunks_emitted ?? 0,
      epochsEmitted: raw.usb.epochs_emitted,
      lastSampleMs: raw.usb.last_sample_ms,
      effectiveSps: raw.usb.effective_sps ?? 0,
      droppedBatches: raw.usb.dropped_batches ?? 0,
      droppedPreviewChunks: raw.usb.dropped_preview_chunks ?? raw.usb.dropped_batches ?? 0,
      leadOffOk: raw.usb.lead_off_ok ?? true,
      consumerStalled: Boolean(raw.usb.consumer_stalled),
      stallSeconds: raw.usb.stall_seconds ?? 0,
    },
    wifi: {
      connected: raw.wifi.connected,
      connectedClients: raw.wifi.connected_clients,
      lastSeenMs: raw.wifi.last_seen_ms,
      deviceSessions: raw.wifi.device_sessions,
      devices: (raw.wifi.devices ?? []).map((d) => ({
        sid: d.sid,
        deviceId: d.device_id,
        ip: d.ip,
        rssi: d.rssi,
        fwMode: d.fw_mode,
        sessionId: d.session_id,
        lastSeenMs: d.last_seen_ms,
      })),
      discoveryPort: raw.wifi.discovery_port ?? 4210,
      lanIp: raw.wifi.lan_ip,
      lanIps: raw.wifi.lan_ips,
      wsPort: raw.wifi.ws_port,
      wsPath: raw.wifi.ws_path,
      wsUrls: raw.wifi.ws_urls,
      primaryWsUrl: raw.wifi.primary_ws_url,
    },
    recording: mapRecordingStatus(raw.recording),
    allowedDurationsSec: raw.allowed_durations_sec,
  };
}

export async function fetchUsbPorts(): Promise<UsbPortInfo[]> {
  const res = await apiFetch<{
    ports: Array<{
      device: string;
      description: string;
      hwid: string;
      manufacturer: string;
      is_likely_esp32: boolean;
    }>;
  }>("/acquisition/usb/ports");
  return res.ports.map((p) => ({
    device: p.device,
    description: p.description,
    hwid: p.hwid,
    manufacturer: p.manufacturer,
    isLikelyEsp32: p.is_likely_esp32,
  }));
}

export async function fetchAcquisitionStatus(): Promise<AcquisitionStatus> {
  const raw = await apiFetch<RawAcquisitionStatus>("/acquisition/status");
  return mapAcquisitionStatus(raw);
}

export async function switchAcquisitionMode(
  mode: AcquisitionMode,
): Promise<AcquisitionStatus> {
  const raw = await apiFetch<RawAcquisitionStatus>("/acquisition/mode", {
    method: "POST",
    body: JSON.stringify({ mode }),
  });
  return mapAcquisitionStatus(raw);
}

export async function setPreviewEnabled(
  enabled: boolean,
): Promise<AcquisitionStatus> {
  const raw = await apiFetch<RawAcquisitionStatus>("/acquisition/preview", {
    method: "POST",
    body: JSON.stringify({ enabled }),
  });
  return mapAcquisitionStatus(raw);
}

export async function connectUsbSerial(input: {
  port: string;
  baud?: number;
  sessionId?: string;
}): Promise<AcquisitionStatus> {
  const raw = await apiFetch<RawAcquisitionStatus>("/acquisition/usb/connect", {
    method: "POST",
    body: JSON.stringify({
      port: input.port,
      baud: input.baud ?? 115200,
      session_id: input.sessionId ?? "live-eog-01",
    }),
  });
  return mapAcquisitionStatus(raw);
}

export async function disconnectUsbSerial(): Promise<AcquisitionStatus> {
  const raw = await apiFetch<RawAcquisitionStatus>("/acquisition/usb/disconnect", {
    method: "POST",
  });
  return mapAcquisitionStatus(raw);
}

export async function startTimedRecording(input: {
  patientId: string;
  durationSec: number;
  mode: AcquisitionMode;
  sessionId?: string;
  warmupSec?: number;
}): Promise<RecordingStatus> {
  const raw = await apiFetch<RawRecordingStatus>("/acquisition/recording/start", {
    method: "POST",
    body: JSON.stringify({
      patient_id: input.patientId,
      duration_sec: input.durationSec,
      mode: input.mode,
      session_id: input.sessionId,
      warmup_sec: input.warmupSec ?? 0,
    }),
  });
  return mapRecordingStatus(raw);
}

export async function stopTimedRecording(): Promise<RecordingStatus> {
  const raw = await apiFetch<RawRecordingStatus>("/acquisition/recording/stop", {
    method: "POST",
  });
  return mapRecordingStatus(raw);
}

// ============================================================================
// Full-Session Analysis & Saved Reports + PDF Export APIs
// ============================================================================

interface RawSessionReportBranch {
  disease: DiseaseCode;
  probability: number | null;
  confidence_score: number;
  epoch_std: number;
  epoch_min: number | null;
  epoch_max: number | null;
  epoch_agreement_pct?: number;
  fold_prob_std?: number;
  abstained?: boolean;
  threshold_initial: number;
  threshold_confirm: number;
  threshold_high: number;
  decision: string;
  gate2_status: string;
  reprep_recommended: boolean;
  reasons: string[];
  saliency_peak_range: number[];
  saliency_focus_score: number;
  model_version: string;
  validation_status: string;
  is_untrained_scaffold: boolean;
  device: string;
  latency_ms: number;
}

interface RawSessionReport {
  id: string;
  session_id: string;
  patient_id: string;
  patient_external_code: string | null;
  patient_display_name: string | null;
  operating_mode: OperatingMode;
  sample_rate_sps: number;
  duration_seconds: number;
  validity_status: string;
  epoch_count: number;
  valid_epoch_count: number;
  valid_epoch_pct: number;
  mean_snr_db: number;
  mean_baseline_drift_uv: number;
  max_baseline_drift_uv: number;
  filter_config: SessionReport["filterConfig"];
  branch_results: Record<string, RawSessionReportBranch>;
  features: {
    h_eog_pp_uv: number;
    v_eog_pp_uv: number;
    h_eog_rms_uv: number;
    v_eog_rms_uv: number;
    blink_count: number;
    blink_rate_per_min: number;
    saccade_count: number;
    saccade_mean_peak_velocity_uv_s: number;
    saccade_mean_amplitude_uv: number;
    mean_snr_db: number;
    mean_baseline_drift_uv: number;
    valid_epoch_pct: number;
    sample_rate_sps: number;
    filter_bandpass_hz: number[];
    notch_hz: number | null;
    total_samples: number;
    duration_seconds: number;
  };
  overall_outcome: string;
  summary_text: string;
  clinician_notes: string | null;
  clinician_outcome: string | null;
  reviewed_by: string | null;
  reviewed_at: string | null;
  safety_notice: string;
  created_at: string;
  updated_at: string;
}

function mapSessionReport(raw: RawSessionReport): SessionReport {
  const branchResults: Record<string, SessionReportBranchResult> = {};
  for (const [key, b] of Object.entries(raw.branch_results ?? {})) {
    branchResults[key] = {
      disease: b.disease,
      probability: b.probability,
      confidenceScore: b.confidence_score,
      epochStd: b.epoch_std,
      epochMin: b.epoch_min,
      epochMax: b.epoch_max,
      epochAgreementPct: b.epoch_agreement_pct ?? 0,
      foldProbStd: b.fold_prob_std ?? 0,
      abstained: Boolean(b.abstained || b.probability === null),
      thresholdInitial: b.threshold_initial,
      thresholdConfirm: b.threshold_confirm,
      thresholdHigh: b.threshold_high,
      decision: b.decision,
      gate2Status: b.gate2_status,
      reprepRecommended: b.reprep_recommended,
      reasons: b.reasons,
      saliencyPeakRange: [
        b.saliency_peak_range[0] ?? 0,
        b.saliency_peak_range[1] ?? 0,
      ],
      saliencyFocusScore: b.saliency_focus_score,
      modelVersion: b.model_version,
      validationStatus: b.validation_status,
      isUntrainedScaffold: b.is_untrained_scaffold,
      device: b.device,
      latencyMs: b.latency_ms,
    };
  }
  return {
    id: raw.id,
    sessionId: raw.session_id,
    patientId: raw.patient_id,
    patientExternalCode: raw.patient_external_code,
    patientDisplayName: raw.patient_display_name,
    operatingMode: raw.operating_mode,
    sampleRateSps: raw.sample_rate_sps,
    durationSeconds: raw.duration_seconds,
    validityStatus: raw.validity_status,
    epochCount: raw.epoch_count,
    validEpochCount: raw.valid_epoch_count,
    validEpochPct: raw.valid_epoch_pct,
    meanSnrDb: raw.mean_snr_db,
    meanBaselineDriftUv: raw.mean_baseline_drift_uv,
    maxBaselineDriftUv: raw.max_baseline_drift_uv,
    filterConfig: raw.filter_config ?? {},
    branchResults,
    features: {
      hEogPpUv: raw.features.h_eog_pp_uv,
      vEogPpUv: raw.features.v_eog_pp_uv,
      hEogRmsUv: raw.features.h_eog_rms_uv,
      vEogRmsUv: raw.features.v_eog_rms_uv,
      blinkCount: raw.features.blink_count,
      blinkRatePerMin: raw.features.blink_rate_per_min,
      saccadeCount: raw.features.saccade_count,
      saccadeMeanPeakVelocityUvS: raw.features.saccade_mean_peak_velocity_uv_s,
      saccadeMeanAmplitudeUv: raw.features.saccade_mean_amplitude_uv,
      meanSnrDb: raw.features.mean_snr_db,
      meanBaselineDriftUv: raw.features.mean_baseline_drift_uv,
      validEpochPct: raw.features.valid_epoch_pct,
      sampleRateSps: raw.features.sample_rate_sps,
      filterBandpassHz: raw.features.filter_bandpass_hz,
      notchHz: raw.features.notch_hz,
      totalSamples: raw.features.total_samples,
      durationSeconds: raw.features.duration_seconds,
    },
    overallOutcome: raw.overall_outcome,
    summaryText: raw.summary_text,
    clinicianNotes: raw.clinician_notes,
    clinicianOutcome: raw.clinician_outcome,
    reviewedBy: raw.reviewed_by,
    reviewedAt: raw.reviewed_at,
    safetyNotice: raw.safety_notice,
    createdAt: raw.created_at,
    updatedAt: raw.updated_at,
  };
}

export async function analyzeFullSession(sessionId: string): Promise<SessionReport> {
  const raw = await apiFetch<RawSessionReport>(
    `/sessions/${encodeURIComponent(sessionId)}/analyze-full?purpose=clinical_review`,
    { method: "POST" },
  );
  return mapSessionReport(raw);
}

export async function uploadAndAnalyzeEogFile(input: {
  file: File;
  patientId: string;
  sampleRateSps?: number | null;
  unit: "uv" | "mv" | "v";
}): Promise<SessionReport> {
  const form = new FormData();
  form.append("file", input.file);
  form.append("patient_id", input.patientId);
  form.append("unit", input.unit);
  form.append("purpose", "clinical_review");
  if (input.sampleRateSps !== undefined && input.sampleRateSps !== null && Number.isFinite(input.sampleRateSps) && input.sampleRateSps > 0) {
    form.append("sample_rate_sps", String(input.sampleRateSps));
  }
  const response = await fetch(`${API_BASE}/sessions/upload-analyze`, {
    method: "POST",
    body: form,
    cache: "no-store",
  });
  if (!response.ok) {
    let message = `Upload failed (${response.status})`;
    try {
      const errJson = (await response.json()) as { detail?: string };
      if (errJson.detail) message = errJson.detail;
    } catch {
      const text = await response.text().catch(() => "");
      if (text) message = `${message}: ${text}`;
    }
    throw new Error(message);
  }
  const raw = (await response.json()) as RawSessionReport;
  return mapSessionReport(raw);
}

export async function fetchReports(): Promise<SessionReport[]> {
  const rows = await apiFetch<RawSessionReport[]>("/reports?limit=200");
  return rows.map(mapSessionReport);
}

export async function fetchReport(reportId: string): Promise<SessionReport> {
  const raw = await apiFetch<RawSessionReport>(`/reports/${encodeURIComponent(reportId)}`);
  return mapSessionReport(raw);
}

export async function reviewReport(input: {
  reportId: string;
  clinicianOutcome: string;
  reviewedBy?: string;
  clinicianNotes?: string;
}): Promise<SessionReport> {
  const raw = await apiFetch<RawSessionReport>(
    `/reports/${encodeURIComponent(input.reportId)}/review`,
    {
      method: "POST",
      body: JSON.stringify({
        clinician_outcome: input.clinicianOutcome,
        reviewed_by: input.reviewedBy ?? "clinician-web",
        clinician_notes: input.clinicianNotes,
        purpose: "clinical_review",
      }),
    },
  );
  return mapSessionReport(raw);
}

export async function deleteReport(reportId: string): Promise<{ deleted: boolean }> {
  return apiFetch<{ deleted: boolean }>(
    `/reports/${encodeURIComponent(reportId)}?purpose=privacy_admin`,
    { method: "DELETE" },
  );
}

export async function downloadReportPdf(
  reportId: string,
  sessionId: string,
): Promise<void> {
  const response = await fetch(
    `${API_BASE}/reports/${encodeURIComponent(reportId)}/pdf?purpose=clinical_review`,
    { cache: "no-store" },
  );
  if (!response.ok) {
    const body = await response.text().catch(() => "");
    throw new Error(`PDF download failed (${response.status})${body ? `: ${body}` : ""}`);
  }
  const blob = await response.blob();
  const disposition = response.headers.get("Content-Disposition") ?? "";
  const match = disposition.match(/filename="([^"]+)"/);
  const filename = match?.[1] ?? `eog_report_${sessionId}.pdf`;
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

export { API_BASE };

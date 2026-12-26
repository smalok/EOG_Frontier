"use client";

import { useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import {
  ArrowRight,
  FileText,
  LineChart,
  PlayCircle,
  Upload,
} from "lucide-react";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/Card";
import { EogLoader } from "@/components/ui/EogLoader";
import { InfoPopover } from "@/components/ui/InfoPopover";
import { Input } from "@/components/ui/Input";
import { FullSessionWaveformViewer } from "@/components/waveform/FullSessionWaveformViewer";
import {
  analyzeFullSession,
  fetchPatients,
  fetchReports,
  fetchSessionRecording,
  fetchSessions,
  uploadAndAnalyzeEogFile,
} from "@/lib/api";
import {
  formatDurationSeconds,
  formatLocalDateTime,
  formatOutcomeLabel,
  formatProbability,
} from "@/lib/utils";
import { useAppDispatch, useAppSelector } from "@/store";
import { setReports, setSessions, upsertReport } from "@/store/clinicalSlice";
import type {
  GateOutcome,
  PatientRecord,
  RecordingAnalysis,
  SessionReport,
} from "@/types/clinical";

const DISEASE_LABELS: Record<string, string> = {
  PD: "Parkinson's disease",
  AD: "Alzheimer's disease",
  MS: "Multiple sclerosis",
  ALS: "ALS",
};

function provenanceLabel(statusKey: string): string {
  if (statusKey === "clinical_hardware_validated") return "Hardware validated";
  if (statusKey === "public_proxy_cv_trained") return "Public proxy CV";
  if (statusKey === "synthetic_biomarker_baseline") return "Synthetic baseline · non-clinical";
  if (statusKey === "experimental_low_sample") return "Low sample (n=6) · experimental";
  return "Untrained scaffold";
}

export function AnalysisView() {
  const dispatch = useAppDispatch();
  const searchParams = useSearchParams();
  const requestedId = searchParams.get("session");
  const connectionState = useAppSelector((s) => s.telemetry.connectionState);
  const sessions = useAppSelector((s) => s.clinical.sessions);
  const reports = useAppSelector((s) => s.clinical.reports);

  const [selectedId, setSelectedId] = useState<string>(requestedId ?? "");
  const [patients, setPatients] = useState<PatientRecord[]>([]);
  const [uploadPatientId, setUploadPatientId] = useState<string>("");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadRateText, setUploadRateText] = useState<string>("250");
  const [uploadUnit, setUploadUnit] = useState<"uv" | "mv" | "v">("uv");
  const [dragActive, setDragActive] = useState(false);
  const [uploading, setUploading] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [recording, setRecording] = useState<RecordingAnalysis | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const report: SessionReport | null = useMemo(
    () => reports.find((r) => r.sessionId === selectedId) ?? null,
    [reports, selectedId],
  );

  const activePatients = useMemo(
    () => patients.filter((p) => p.consentActive),
    [patients],
  );
  const selectedFileExt = uploadFile
    ? uploadFile.name.slice(uploadFile.name.lastIndexOf(".")).toLowerCase()
    : "";
  const autoMetaFormat = selectedFileExt === ".npz" || selectedFileExt === ".edf";

  useEffect(() => {
    if (connectionState === "offline") return;
    let active = true;
    Promise.all([fetchSessions(), fetchReports(), fetchPatients()])
      .then(([rows, reps, pts]) => {
        if (!active) return;
        dispatch(setSessions(rows));
        dispatch(setReports(reps));
        setPatients(pts);
        setUploadPatientId((prev) => {
          if (prev && pts.some((p) => p.id === prev && p.consentActive)) return prev;
          return pts.find((p) => p.consentActive)?.id ?? "";
        });
        setSelectedId((prev) => {
          if (requestedId && rows.some((r) => r.id === requestedId)) {
            return requestedId;
          }
          if (prev && rows.some((r) => r.id === prev)) return prev;
          return rows[0]?.id ?? "";
        });
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to load recordings");
      });
    return () => {
      active = false;
    };
  }, [connectionState, dispatch, requestedId]);

  useEffect(() => {
    if (!selectedId || connectionState === "offline") return;
    let active = true;
    fetchSessionRecording(selectedId)
      .then((data) => {
        if (!active) return;
        setRecording(data);
        setError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(
          err instanceof Error ? err.message : "Failed to load session waveform",
        );
      });
    return () => {
      active = false;
    };
  }, [selectedId, connectionState]);

  const handleAnalyzeFull = async () => {
    if (!selectedId) return;
    setRunning(true);
    setError(null);
    setNotice(null);
    try {
      const saved = await analyzeFullSession(selectedId);
      dispatch(upsertReport(saved));
      const [updatedRec, updatedSessions] = await Promise.all([
        fetchSessionRecording(selectedId),
        fetchSessions(),
      ]);
      setRecording(updatedRec);
      dispatch(setSessions(updatedSessions));
      setNotice(
        `Saved full-session report (${saved.epochCount} epochs analyzed, ${saved.validEpochCount} valid).`,
      );
    } catch (err: unknown) {
      setError(
        err instanceof Error ? err.message : "Full-session analysis failed",
      );
    } finally {
      setRunning(false);
    }
  };

  const applyPickedFile = (file: File | null) => {
    setUploadFile(file);
    setError(null);
    if (!file) return;
    const ext = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
    if (ext === ".npz" || ext === ".edf") {
      setUploadRateText("");
      if (ext === ".edf") setUploadUnit("uv");
    } else if (!uploadRateText) {
      setUploadRateText("250");
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    const dropped = e.dataTransfer.files?.[0] ?? null;
    applyPickedFile(dropped);
  };

  const handleUploadAnalyze = async () => {
    if (!uploadFile) {
      setError("Select an EOG file (.npz, .csv, .txt, .npy, or .edf) first.");
      return;
    }
    if (!uploadPatientId) {
      setError("Select an active patient before uploading.");
      return;
    }
    const trimmedRate = uploadRateText.trim();
    const parsedRate = trimmedRate ? Number(trimmedRate) : null;
    if (parsedRate !== null && (!Number.isFinite(parsedRate) || parsedRate <= 0)) {
      setError("Sample rate must be a positive number (Hz).");
      return;
    }

    setUploading(true);
    setError(null);
    setNotice(null);
    try {
      const saved = await uploadAndAnalyzeEogFile({
        file: uploadFile,
        patientId: uploadPatientId,
        sampleRateSps: parsedRate,
        unit: uploadUnit,
      });
      dispatch(upsertReport(saved));
      const [updatedSessions, updatedRec] = await Promise.all([
        fetchSessions(),
        fetchSessionRecording(saved.sessionId),
      ]);
      dispatch(setSessions(updatedSessions));
      setSelectedId(saved.sessionId);
      setRecording(updatedRec);
      setUploadFile(null);
      if (fileInputRef.current) fileInputRef.current.value = "";
      setNotice(
        `Uploaded and analyzed file (${saved.epochCount} epochs, ${saved.validEpochCount} valid). Report saved to Reports.`,
      );
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "File upload and analysis failed");
    } finally {
      setUploading(false);
    }
  };

  const fullWaveform = useMemo(() => {
    if (!recording) return null;
    const hRaw: number[] = [];
    const vRaw: number[] = [];
    const hDen: number[] = [];
    const vDen: number[] = [];
    for (const ep of recording.epochs) {
      if (!ep.hasWaveform) continue;
      hRaw.push(...ep.hEogRaw);
      vRaw.push(...ep.vEogRaw);
      hDen.push(...ep.hEogDenoised);
      vDen.push(...ep.vEogDenoised);
    }
    return { hRaw, vRaw, hDen, vDen };
  }, [recording]);

  return (
    <div className="flex flex-col gap-6">
      {running || uploading ? (
        <div
          role="status"
          aria-live="polite"
          className="fixed inset-0 z-50 flex items-center justify-center bg-transparent backdrop-blur-[2px] print:hidden"
        >
          <EogLoader
            size="inline"
            ariaLabel={uploading ? "Uploading and analyzing file" : "Analyzing session"}
          />
        </div>
      ) : null}

      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div className="flex items-center gap-2">
          <h1 className="text-2xl font-medium tracking-tight">
            Full-session diagnostic analysis
          </h1>
          <InfoPopover label="About full-session diagnostic analysis">
            Filters continuously (0.5–40 Hz + notch), applies two-stage
            denoising, segments into 1 s epochs, extracts biomarkers, and runs
            all 4 binary classifiers.
          </InfoPopover>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {report ? (
            <Link
              href={`/reports?report=${encodeURIComponent(report.id)}`}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-hairline bg-raised px-3 text-xs text-primary-text hover:border-hairline-strong"
            >
              <FileText size={14} strokeWidth={1.5} />
              View in Reports
              <ArrowRight size={13} strokeWidth={1.5} />
            </Link>
          ) : null}
          <Button
            size="sm"
            variant="accent"
            disabled={
              !selectedId ||
              connectionState === "offline" ||
              running ||
              !fullWaveform ||
              fullWaveform.hRaw.length < 64
            }
            onClick={() => void handleAnalyzeFull()}
          >
            <PlayCircle size={14} strokeWidth={1.5} />
            {running
              ? "Analyzing full session..."
              : "Analyze full session & save report"}
          </Button>
        </div>
      </div>

      {error ? (
        <div className="rounded-lg border border-warning/30 bg-warning-muted px-4 py-2 text-xs text-warning">
          {error}
        </div>
      ) : null}
      {notice ? (
        <div className="rounded-lg border border-positive/30 bg-positive-muted px-4 py-2 text-xs text-positive">
          {notice}
        </div>
      ) : null}

      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2">
            <Upload size={16} strokeWidth={1.5} className="text-accent" />
            Upload 2-channel EOG file for offline analysis
            <InfoPopover label="Supported EOG upload formats">
              Supports .npz (app export or 2-channel array), .csv, .txt, .npy,
              and .edf (max 25 MB). Values are scaled to µV and resampled to
              250 SPS automatically; EDF files are read from Volts at the file
              header sample rate unless overridden.
            </InfoPopover>
          </CardTitle>
        </CardHeader>
        <CardContent className="flex flex-col gap-3">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === "Enter" || e.key === " ") {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            className={
              dragActive
                ? "flex cursor-pointer flex-col items-center justify-center gap-1 rounded-lg border border-dashed border-accent bg-accent-muted px-4 py-5 text-center text-xs text-primary-text"
                : "flex cursor-pointer flex-col items-center justify-center gap-1 rounded-lg border border-dashed border-hairline bg-page px-4 py-5 text-center text-xs text-secondary-text transition-colors hover:border-hairline-strong"
            }
          >
            <input
              ref={fileInputRef}
              id="eog-file-input"
              type="file"
              accept=".npz,.csv,.txt,.npy,.edf"
              className="hidden"
              onChange={(e) => applyPickedFile(e.target.files?.[0] ?? null)}
            />
            {uploadFile ? (
              <>
                <span className="font-mono text-primary-text">{uploadFile.name}</span>
                <span className="text-muted-text">
                  {(uploadFile.size / 1024).toFixed(1)} KB · click or drop to replace
                </span>
              </>
            ) : (
              <>
                <span className="text-primary-text">
                  Drop a 2-channel EOG file here, or click to browse
                </span>
                <span className="text-muted-text">
                  .npz · .csv · .txt · .npy · .edf (max 25 MB)
                </span>
              </>
            )}
          </div>

          <div className="grid grid-cols-1 gap-3 md:grid-cols-12 md:items-end">
            <div className="flex flex-col gap-1 md:col-span-5">
              <label htmlFor="upload-patient-select" className="text-xs text-muted-text">
                Patient
              </label>
              <select
                id="upload-patient-select"
                value={uploadPatientId}
                onChange={(e) => setUploadPatientId(e.target.value)}
                disabled={uploading || connectionState === "offline"}
                className="h-9 rounded-lg border border-hairline bg-raised px-2.5 text-xs text-primary-text focus-visible:border-accent/60 focus-visible:outline-none disabled:opacity-50"
              >
                {activePatients.length === 0 ? (
                  <option value="">No active patients</option>
                ) : (
                  activePatients.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.displayName} ({p.externalCode})
                    </option>
                  ))
                )}
              </select>
            </div>

            <div className="flex flex-col gap-1 md:col-span-3">
              <label htmlFor="upload-sample-rate" className="text-xs text-muted-text">
                Sample rate (Hz)
              </label>
              <Input
                id="upload-sample-rate"
                type="number"
                min={20}
                max={10000}
                step="any"
                value={uploadRateText}
                onChange={(e) => setUploadRateText(e.target.value)}
                placeholder={autoMetaFormat ? "Auto from file" : "250"}
                disabled={uploading || connectionState === "offline"}
                className="h-9 font-mono text-xs"
              />
            </div>

            <div className="flex flex-col gap-1 md:col-span-2">
              <label htmlFor="upload-unit-select" className="text-xs text-muted-text">
                Input units
              </label>
              <select
                id="upload-unit-select"
                value={uploadUnit}
                onChange={(e) => setUploadUnit(e.target.value as "uv" | "mv" | "v")}
                disabled={
                  uploading ||
                  connectionState === "offline" ||
                  selectedFileExt === ".edf"
                }
                className="h-9 rounded-lg border border-hairline bg-raised px-2.5 font-mono text-xs text-primary-text focus-visible:border-accent/60 focus-visible:outline-none disabled:opacity-50"
              >
                <option value="uv">µV</option>
                <option value="mv">mV</option>
                <option value="v">V</option>
              </select>
            </div>

            <div className="md:col-span-2">
              <Button
                size="sm"
                variant="accent"
                className="h-9 w-full"
                disabled={
                  uploading ||
                  connectionState === "offline" ||
                  !uploadFile ||
                  !uploadPatientId
                }
                onClick={() => void handleUploadAnalyze()}
              >
                <Upload size={14} strokeWidth={1.5} />
                {uploading ? "Analyzing..." : "Upload & analyze"}
              </Button>
            </div>
          </div>
          {selectedFileExt === ".edf" ? (
            <span className="text-[11px] text-muted-text">
              EDF files are automatically scaled from Volts to µV and read at the file header sample rate unless overridden.
            </span>
          ) : null}
        </CardContent>
      </Card>

      <Card>
        <CardContent className="flex flex-col gap-2 p-4 sm:flex-row sm:items-center">
          <label
            htmlFor="recording-select"
            className="whitespace-nowrap text-xs text-muted-text"
          >
            Recorded session
          </label>
          <select
            id="recording-select"
            value={selectedId}
            onChange={(e) => setSelectedId(e.target.value)}
            className="h-9 flex-1 rounded-lg border border-hairline bg-raised px-3 font-mono text-xs text-primary-text focus-visible:border-accent/60 focus-visible:outline-none"
          >
            {sessions.length === 0 ? (
              <option value="">No recordings yet</option>
            ) : (
              sessions.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.patientCode} · {formatLocalDateTime(s.startedAt)} ·{" "}
                  {formatDurationSeconds(s.durationSeconds)} · {s.epochCount} epochs ·{" "}
                  {s.sampleRateSps} SPS
                </option>
              ))
            )}
          </select>
        </CardContent>
      </Card>

      {recording ? (
        <>
          <Card>
            <CardHeader className="pb-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <CardTitle className="flex items-center gap-2">
                  <LineChart size={16} strokeWidth={1.5} className="text-accent" />
                  Recorded 2-channel EOG timeline
                  <InfoPopover label="About recorded timeline">
                    Zoom, pan, and inspect raw vs. two-stage denoised samples
                    across the full recorded duration.
                  </InfoPopover>
                </CardTitle>
                <span className="font-mono text-xs text-muted-text">
                  {fullWaveform
                    ? `${fullWaveform.hRaw.length.toLocaleString()} samples`
                    : `${recording.epochs.length} epochs`}{" "}
                  {fullWaveform && fullWaveform.hDen.length >= 2
                    ? `· Mean SNR ${recording.meanSnrDb.toFixed(1)} dB · Max drift ${recording.maxBaselineDriftUv.toFixed(0)} µV`
                    : "· Unprocessed raw capture"}
                </span>
              </div>
            </CardHeader>
            <CardContent>
              {fullWaveform && fullWaveform.hRaw.length >= 2 ? (
                <FullSessionWaveformViewer
                  hEogRaw={fullWaveform.hRaw}
                  vEogRaw={fullWaveform.vRaw}
                  hEogDenoised={fullWaveform.hDen}
                  vEogDenoised={fullWaveform.vDen}
                  hasDenoised={fullWaveform.hDen.length >= 2}
                  sampleRateSps={recording.sampleRateSps}
                />
              ) : (
                <div className="rounded-lg border border-hairline bg-page p-8 text-center text-sm text-muted-text">
                  No decrypted waveform epochs stored for this session.
                </div>
              )}
            </CardContent>
          </Card>

          {report ? (
            <>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
                {["PD", "AD", "MS", "ALS"].map((code) => {
                  const b = report.branchResults[code];
                  if (!b) return null;
                  const prov = provenanceLabel(b.validationStatus);
                  const isAbstained = Boolean(b.abstained || b.probability === null);
                  const barPct =
                    !isAbstained && b.probability !== null
                      ? Math.min(100, Math.round(b.probability * 100))
                      : 0;
                  return (
                    <Card key={code}>
                      <CardHeader className="pb-2">
                        <div className="flex items-center justify-between gap-2">
                          <CardTitle>{DISEASE_LABELS[code] ?? code}</CardTitle>
                          <Badge variant="neutral">{code}</Badge>
                        </div>
                        <div className="flex flex-wrap items-center justify-between gap-1">
                          <CardDescription>
                            {isAbstained
                              ? "Inconclusive (suppressed)"
                              : formatOutcomeLabel(b.gate2Status as GateOutcome)}
                          </CardDescription>
                          <Badge
                            variant={
                              b.validationStatus === "clinical_hardware_validated"
                                ? "positive"
                                : "warning"
                            }
                          >
                            {prov}
                          </Badge>
                        </div>
                      </CardHeader>
                      <CardContent className="flex flex-col gap-2">
                        <div className="flex items-baseline justify-between">
                          <span className="font-mono text-2xl font-medium tabular-nums">
                            {isAbstained ? "Inconc." : formatProbability(b.probability)}
                          </span>
                          <span className="font-mono text-xs text-muted-text tabular-nums">
                            {isAbstained
                              ? "Re-prep"
                              : `Agree ${Math.round(b.epochAgreementPct ?? 0)}%`}
                          </span>
                        </div>
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-raised">
                          <div
                            className={
                              isAbstained
                                ? "h-full rounded-full bg-hairline-strong"
                                : b.decision === "elevated_review"
                                  ? "h-full rounded-full bg-warning"
                                  : "h-full rounded-full bg-accent"
                            }
                            style={{ width: `${barPct}%` }}
                          />
                        </div>
                        <div className="flex items-center justify-between font-mono text-[11px] text-muted-text tabular-nums">
                          <span>
                            {isAbstained
                              ? "Low signal validity"
                              : `Range ${formatProbability(b.epochMin)}–${formatProbability(b.epochMax)}`}
                          </span>
                          <span>τ {formatProbability(b.thresholdInitial)}</span>
                        </div>
                      </CardContent>
                    </Card>
                  );
                })}
              </div>

              <Card>
                <CardHeader className="pb-2">
                  <CardTitle className="flex items-center gap-2">
                    Extracted full-window EOG features
                    <InfoPopover label="About extracted EOG features">
                      Computed across{" "}
                      {report.features.totalSamples.toLocaleString()} denoised
                      samples · {report.validEpochCount}/{report.epochCount}{" "}
                      valid epochs ({report.validEpochPct.toFixed(1)}%).
                    </InfoPopover>
                  </CardTitle>
                </CardHeader>
                <CardContent>
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
                    {[
                      ["H-EOG peak-to-peak", `${report.features.hEogPpUv.toFixed(1)} µV`],
                      ["V-EOG peak-to-peak", `${report.features.vEogPpUv.toFixed(1)} µV`],
                      ["H-EOG RMS", `${report.features.hEogRmsUv.toFixed(1)} µV`],
                      ["V-EOG RMS", `${report.features.vEogRmsUv.toFixed(1)} µV`],
                      ["Blink count", `${report.features.blinkCount}`],
                      ["Blink rate", `${report.features.blinkRatePerMin.toFixed(1)} /min`],
                      ["Saccade count", `${report.features.saccadeCount}`],
                      [
                        "Mean saccade velocity",
                        `${report.features.saccadeMeanPeakVelocityUvS.toFixed(0)} µV/s`,
                      ],
                      [
                        "Mean saccade amp.",
                        `${report.features.saccadeMeanAmplitudeUv.toFixed(1)} µV`,
                      ],
                      [
                        "Pre-filter",
                        `${report.features.filterBandpassHz[0]}–${report.features.filterBandpassHz[1]} Hz${report.features.notchHz ? ` · ${report.features.notchHz} Hz` : ""}`,
                      ],
                    ].map(([label, value]) => (
                      <div
                        key={label}
                        className="rounded-lg border border-hairline bg-page p-3"
                      >
                        <div className="text-xs text-muted-text">{label}</div>
                        <div className="mt-1 font-mono text-sm font-medium text-primary-text tabular-nums">
                          {value}
                        </div>
                      </div>
                    ))}
                  </div>
                </CardContent>
              </Card>
            </>
          ) : (
            <Card>
              <CardContent className="p-6 text-center text-sm text-muted-text">
                Click <span className="text-primary-text">Analyze full session &amp; save report</span> above to run causal filtering, two-stage denoising, feature extraction, and all 4 classifiers across every epoch in this recording.
              </CardContent>
            </Card>
          )}
        </>
      ) : (
        <Card>
          <CardContent className="p-8 text-center text-sm text-muted-text">
            {connectionState === "offline"
              ? "Backend disconnected. Start uvicorn to inspect recordings and run full-session analysis."
              : sessions.length === 0
                ? "No recordings yet. Record a timed session from the Dashboard first."
                : "Select a recorded session above to inspect its full waveform and run analysis."}
          </CardContent>
        </Card>
      )}
    </div>
  );
}

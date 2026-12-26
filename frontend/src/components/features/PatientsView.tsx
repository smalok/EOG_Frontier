"use client";

import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from "react";
import { createPortal } from "react-dom";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import {
  ArrowRight,
  Check,
  CheckCircle2,
  Download,
  Minus,
  Plus,
  Search,
  Trash2,
  UserPlus,
  Users,
  Waves,
  X,
} from "lucide-react";
import { ExportDropdown } from "@/components/features/ExportDropdown";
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
  bulkDeleteSessions,
  completeSession,
  createPatient,
  deletePatient,
  deleteSession,
  downloadSessionExport,
  fetchPatients,
  fetchReports,
  fetchSessionRecording,
  fetchSessions,
  grantPatientConsent,
  optOutPatient,
} from "@/lib/api";
import {
  buildDeleteConfirmMessage,
  resolvePatientDeleteState,
  type ExportFormat,
  type PatientDeleteState,
} from "@/lib/patientsHelpers";
import {
  cn,
  formatDurationSeconds,
  formatLocalDate,
  formatLocalDateTime,
  formatModeLabel,
} from "@/lib/utils";
import { useAppDispatch, useAppSelector } from "@/store";
import { setReports, setSessions } from "@/store/clinicalSlice";
import type {
  PatientRecord,
  RecordingAnalysis,
  SessionRecord,
} from "@/types/clinical";

const EMPTY_SUBSCRIBE = () => () => {};

function DarkCheckbox({
  checked,
  indeterminate = false,
  ariaLabel,
  onChange,
  className,
}: {
  checked: boolean;
  indeterminate?: boolean;
  ariaLabel: string;
  onChange: () => void;
  className?: string;
}) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  useEffect(() => {
    if (inputRef.current) {
      inputRef.current.indeterminate = indeterminate;
    }
  }, [indeterminate]);
  const active = checked || indeterminate;
  return (
    <label
      className={cn(
        "relative inline-flex h-4 w-4 shrink-0 cursor-pointer items-center justify-center",
        className,
      )}
    >
      <input
        ref={inputRef}
        type="checkbox"
        checked={checked}
        onChange={onChange}
        aria-label={ariaLabel}
        className="peer sr-only"
      />
      <span
        aria-hidden="true"
        className={cn(
          "flex h-4 w-4 items-center justify-center rounded-[4px] border transition-colors peer-focus-visible:ring-2 peer-focus-visible:ring-accent/60 peer-focus-visible:ring-offset-1 peer-focus-visible:ring-offset-card",
          active
            ? "border-accent bg-accent text-accent-ink"
            : "border-hairline-strong bg-page hover:border-accent/60",
        )}
      >
        {indeterminate ? (
          <Minus size={11} strokeWidth={2.5} />
        ) : checked ? (
          <Check size={11} strokeWidth={2.5} />
        ) : null}
      </span>
    </label>
  );
}

export function PatientsView() {
  const dispatch = useAppDispatch();
  const searchParams = useSearchParams();
  const requestedSessionId = searchParams.get("session");
  const connectionState = useAppSelector((s) => s.telemetry.connectionState);
  const storeSessions = useAppSelector((s) => s.clinical.sessions);

  const [restLoaded, setRestLoaded] = useState(false);
  const [patients, setPatients] = useState<PatientRecord[]>([]);
  const [query, setQuery] = useState("");
  const [validityFilter, setValidityFilter] = useState<
    "all" | "valid" | "too_short" | "too_long"
  >("all");
  const [qualityFilter, setQualityFilter] = useState<"all" | "good" | "poor">(
    "all",
  );
  const [newCode, setNewCode] = useState("");
  const [newName, setNewName] = useState("");
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [consentTarget, setConsentTarget] = useState<PatientRecord | null>(
    null,
  );
  const [selectedPatientIds, setSelectedPatientIds] = useState<Set<string>>(
    () => new Set(),
  );
  const [selectedSessionIds, setSelectedSessionIds] = useState<Set<string>>(
    () => new Set(),
  );
  const [previewSessionId, setPreviewSessionId] = useState<string | null>(
    requestedSessionId,
  );
  const [previewResult, setPreviewResult] = useState<{
    sessionId: string;
    data: RecordingAnalysis | null;
  } | null>(null);

  const hydrated = useSyncExternalStore(
    EMPTY_SUBSCRIBE,
    () => true,
    () => false,
  );
  const isOnline = connectionState !== "offline" && restLoaded;

  useEffect(() => {
    if (!previewSessionId || !isOnline) return;
    let active = true;
    const targetId = previewSessionId;
    fetchSessionRecording(targetId)
      .then((data) => {
        if (!active) return;
        setPreviewResult({ sessionId: targetId, data });
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(
          err instanceof Error ? err.message : "Could not load session waveform",
        );
        setPreviewResult({ sessionId: targetId, data: null });
      });
    return () => {
      active = false;
    };
  }, [previewSessionId, isOnline]);

  const previewData =
    previewResult && previewResult.sessionId === previewSessionId
      ? previewResult.data
      : null;
  const previewLoading = Boolean(
    previewSessionId && isOnline && previewResult?.sessionId !== previewSessionId,
  );

  const concatPreview = useMemo(() => {
    if (!previewData) return null;
    const hRaw: number[] = [];
    const vRaw: number[] = [];
    const hDen: number[] = [];
    const vDen: number[] = [];
    for (const ep of previewData.epochs) {
      if (!ep.hasWaveform) continue;
      hRaw.push(...ep.hEogRaw);
      vRaw.push(...ep.vEogRaw);
      hDen.push(...ep.hEogDenoised);
      vDen.push(...ep.vEogDenoised);
    }
    return { hRaw, vRaw, hDen, vDen };
  }, [previewData]);

  useEffect(() => {
    if (connectionState === "offline") return;
    let active = true;
    Promise.all([fetchPatients(), fetchSessions(), fetchReports()])
      .then(([pts, sess, reps]) => {
        if (!active) return;
        setPatients(pts);
        dispatch(setSessions(sess));
        dispatch(setReports(reps));
        setRestLoaded(true);
        setError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(
          err instanceof Error
            ? err.message
            : "Failed to load patient library",
        );
        setRestLoaded(false);
      });
    return () => {
      active = false;
    };
  }, [connectionState, dispatch]);

  const reload = async () => {
    const [pts, sess, reps] = await Promise.all([
      fetchPatients(),
      fetchSessions(),
      fetchReports(),
    ]);
    setPatients(pts);
    dispatch(setSessions(sess));
    dispatch(setReports(reps));
    setRestLoaded(true);

    const validPatients = new Set(pts.map((p) => p.id));
    const validSessions = new Set(sess.map((s) => s.id));
    setSelectedPatientIds((prev) => {
      const next = new Set<string>();
      for (const id of prev) {
        if (validPatients.has(id)) next.add(id);
      }
      return next;
    });
    setSelectedSessionIds((prev) => {
      const next = new Set<string>();
      for (const id of prev) {
        if (validSessions.has(id)) next.add(id);
      }
      return next;
    });
    if (previewSessionId && !validSessions.has(previewSessionId)) {
      setPreviewSessionId(null);
      setPreviewResult(null);
    }
  };

  const togglePatientSelection = (patientId: string) => {
    setSelectedPatientIds((prev) => {
      const next = new Set(prev);
      if (next.has(patientId)) next.delete(patientId);
      else next.add(patientId);
      return next;
    });
  };

  const toggleSessionSelection = (sessionId: string) => {
    setSelectedSessionIds((prev) => {
      const next = new Set(prev);
      if (next.has(sessionId)) next.delete(sessionId);
      else next.add(sessionId);
      return next;
    });
  };

  const toggleAllSessionsForPatient = (visibleSessionIds: string[]) => {
    setSelectedSessionIds((prev) => {
      const next = new Set(prev);
      const allSelected =
        visibleSessionIds.length > 0 &&
        visibleSessionIds.every((id) => next.has(id));
      if (allSelected) {
        for (const id of visibleSessionIds) next.delete(id);
      } else {
        for (const id of visibleSessionIds) next.add(id);
      }
      return next;
    });
  };

  const handleRegister = async () => {
    const code = newCode.trim();
    const name = newName.trim();
    if (!code || !name || !isOnline) return;
    try {
      await createPatient({ externalCode: code, displayName: name });
      setNewCode("");
      setNewName("");
      setNotice(`Registered ${code} with primary-screening-only consent.`);
      setError(null);
      await reload();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Registration failed");
    }
  };

  const handleCompleteSession = async (session: SessionRecord) => {
    setBusyId(`complete-${session.id}`);
    setError(null);
    try {
      const done = await completeSession({
        sessionId: session.id,
        leadOffOk: session.leadOffOk,
      });
      setNotice(`Completed session ${session.id.slice(0, 8)} (${done.validityStatus}).`);
      await reload();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Session completion failed");
    } finally {
      setBusyId(null);
    }
  };

  useEffect(() => {
    if (!consentTarget) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setConsentTarget(null);
      }
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [consentTarget]);

  const handleConfirmConsentChange = async () => {
    if (!consentTarget) return;
    const target = consentTarget;
    setBusyId(`consent-${target.id}`);
    setError(null);
    try {
      if (target.consentActive) {
        await optOutPatient(target.id);
        setNotice(`Screening consent withdrawn for ${target.externalCode}.`);
      } else {
        await grantPatientConsent(target.id);
        setNotice(
          `Primary-screening-only consent restored for ${target.externalCode}.`,
        );
      }
      setConsentTarget(null);
      await reload();
    } catch (err: unknown) {
      setError(
        err instanceof Error ? err.message : "Consent update failed",
      );
    } finally {
      setBusyId(null);
    }
  };

  const handleDeleteSelected = async (
    patient: PatientRecord,
    deleteState: PatientDeleteState,
  ) => {
    const confirmMsg = buildDeleteConfirmMessage(
      patient.externalCode,
      deleteState,
    );
    if (!confirmMsg || !window.confirm(confirmMsg)) {
      return;
    }
    setBusyId(`delete-${patient.id}`);
    setError(null);
    try {
      if (deleteState.mode === "patient") {
        const result = await deletePatient(patient.id);
        setNotice(
          `Deleted ${patient.externalCode} and all recordings (receipt ${result.pseudonym_receipt}).`,
        );
      } else {
        const ids = deleteState.selectedSessionIds;
        const firstId = ids[0];
        const result =
          ids.length === 1 && firstId !== undefined
            ? await deleteSession(firstId)
            : await bulkDeleteSessions(ids);
        const removedReports = result.deleted_counts.session_reports ?? 0;
        setNotice(
          `Deleted ${result.deleted_session_ids.length} recording${result.deleted_session_ids.length === 1 ? "" : "s"} for ${patient.externalCode}${removedReports > 0 ? ` (${removedReports} report${removedReports === 1 ? "" : "s"} removed)` : ""}. Patient profile kept intact.`,
        );
      }
      await reload();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Deletion failed");
    } finally {
      setBusyId(null);
    }
  };

  const handleExport = async (sessionId: string, format: ExportFormat) => {
    setBusyId(`${sessionId}-${format}`);
    setError(null);
    try {
      await downloadSessionExport(sessionId, format);
      setNotice(`Exported recording ${sessionId.slice(0, 8)} as ${format.toUpperCase()}.`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Export failed");
    } finally {
      setBusyId(null);
    }
  };

  const grouped = useMemo(() => {
    const q = query.trim().toLowerCase();
    const sessionsByPatient = new Map<string, SessionRecord[]>();
    for (const s of storeSessions) {
      const matchesValidity =
        validityFilter === "all" || s.validityStatus === validityFilter;
      const matchesQuality =
        qualityFilter === "all" ||
        (s.meanSnrDb !== null &&
          (qualityFilter === "good" ? s.meanSnrDb >= 6.0 : s.meanSnrDb < 6.0));
      if (!matchesValidity || !matchesQuality) continue;
      const list = sessionsByPatient.get(s.patientId) ?? [];
      list.push(s);
      sessionsByPatient.set(s.patientId, list);
    }

    return patients
      .filter((p) => {
        const textMatch =
          !q ||
          p.externalCode.toLowerCase().includes(q) ||
          p.displayName.toLowerCase().includes(q) ||
          p.createdAt.toLowerCase().includes(q);
        const hasMatchingSession =
          (sessionsByPatient.get(p.id)?.length ?? 0) > 0;
        if (validityFilter !== "all" || qualityFilter !== "all") {
          return textMatch && hasMatchingSession;
        }
        return textMatch;
      })
      .map((p) => ({
        patient: p,
        sessions: sessionsByPatient.get(p.id) ?? [],
      }));
  }, [patients, storeSessions, query, validityFilter, qualityFilter]);

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-center gap-2.5">
        <h1 className="text-2xl font-medium tracking-tight">
          Patients &amp; recording library
        </h1>
        <InfoPopover label="About patients & recording library">
          Search patients, create locked 250 SPS sessions, inspect recording
          quality, and export model-ready CSV, NPZ, or JSON tensors.
        </InfoPopover>
        <Badge variant={isOnline ? "positive" : "warning"}>
          {isOnline ? "Database connected" : "Backend disconnected"}
        </Badge>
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

      {/* Search & filter controls */}
      <Card>
        <CardContent className="flex flex-col gap-3 p-4 lg:flex-row lg:items-center">
          <div className="relative flex-1">
            <Search
              size={15}
              strokeWidth={1.5}
              className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-muted-text"
            />
            <Input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search by patient code, name, or date"
              className="pl-9"
              aria-label="Search patients and recordings"
            />
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {(
              [
                ["all", "All durations"],
                ["valid", "Valid (1–4 min)"],
                ["too_short", "Short"],
                ["too_long", "Long"],
              ] as const
            ).map(([val, label]) => (
              <Button
                key={val}
                size="sm"
                variant={validityFilter === val ? "accent" : "secondary"}
                onClick={() => setValidityFilter(val)}
              >
                {label}
              </Button>
            ))}
          </div>

          <div className="flex items-center gap-1.5">
            {(
              [
                ["all", "All SNR"],
                ["good", "SNR ≥ 6 dB"],
                ["poor", "SNR < 6 dB"],
              ] as const
            ).map(([val, label]) => (
              <Button
                key={val}
                size="sm"
                variant={qualityFilter === val ? "default" : "ghost"}
                onClick={() => setQualityFilter(val)}
              >
                {label}
              </Button>
            ))}
          </div>
        </CardContent>
      </Card>

      {/* Register new patient (live DB) */}
      {isOnline ? (
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2">
              <UserPlus size={16} strokeWidth={1.5} className="text-muted-text" />
              Register patient
              <InfoPopover label="About patient registration">
                Primary-screening-only consent stored locally in SQLite (plain
                UTF-8 JSON; secondary and auxiliary use prohibited).
              </InfoPopover>
            </CardTitle>
          </CardHeader>
          <CardContent className="flex flex-col gap-2 sm:flex-row">
            <Input
              value={newCode}
              onChange={(e) => setNewCode(e.target.value)}
              placeholder="Patient code (e.g. PT-RURAL-102)"
              aria-label="New patient code"
            />
            <Input
              value={newName}
              onChange={(e) => setNewName(e.target.value)}
              placeholder="Display name"
              aria-label="New patient display name"
            />
            <Button variant="accent" onClick={() => void handleRegister()}>
              Add patient
            </Button>
          </CardContent>
        </Card>
      ) : null}

      {/* Full-window interactive waveform drawer for selected session */}
      {previewSessionId ? (
        <Card>
          <CardHeader className="pb-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Waves size={16} strokeWidth={1.5} className="text-accent" />
                <CardTitle>
                  Session waveform —{" "}
                  {previewData?.patientExternalCode ?? previewSessionId.slice(0, 8)}
                </CardTitle>
                <span className="font-mono text-xs text-muted-text">
                  {previewSessionId}
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <Button
                  size="sm"
                  variant="secondary"
                  disabled={!concatPreview || concatPreview.hRaw.length === 0}
                  onClick={() => void handleExport(previewSessionId, "csv")}
                >
                  <Download size={13} strokeWidth={1.5} />
                  CSV
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  disabled={!concatPreview || concatPreview.hRaw.length === 0}
                  onClick={() => void handleExport(previewSessionId, "npz")}
                >
                  <Download size={13} strokeWidth={1.5} />
                  NPZ
                </Button>
                <Link
                  href={`/analysis?session=${encodeURIComponent(previewSessionId)}`}
                  className="inline-flex h-8 items-center gap-1 rounded-lg bg-accent px-3 text-xs font-medium text-accent-ink hover:bg-accent/90"
                >
                  Full analysis
                  <ArrowRight size={13} strokeWidth={1.5} />
                </Link>
                <Button
                  size="sm"
                  variant="ghost"
                  aria-label="Close waveform preview"
                  onClick={() => {
                    setPreviewSessionId(null);
                    setPreviewResult(null);
                  }}
                >
                  <X size={14} strokeWidth={1.5} />
                </Button>
              </div>
            </div>
          </CardHeader>
          <CardContent>
            {previewLoading ? (
              <div
                role="status"
                aria-live="polite"
                className="flex items-center justify-center bg-transparent py-8"
              >
                <EogLoader size="inline" ariaLabel="Loading waveform" />
              </div>
            ) : concatPreview && concatPreview.hRaw.length >= 2 ? (
              <FullSessionWaveformViewer
                hEogRaw={concatPreview.hRaw}
                vEogRaw={concatPreview.vRaw}
                hEogDenoised={concatPreview.hDen}
                vEogDenoised={concatPreview.vDen}
                hasDenoised={concatPreview.hDen.length >= 2}
                sampleRateSps={previewData?.sampleRateSps ?? 250}
              />
            ) : (
              <div className="rounded-lg border border-hairline bg-page p-8 text-center text-sm text-muted-text">
                No decrypted waveform epochs stored for this session yet.
              </div>
            )}
          </CardContent>
        </Card>
      ) : null}

      {/* Unified patient + recordings list */}
      <div className="flex flex-col gap-4">
        {hydrated && connectionState !== "offline" && !restLoaded ? (
          <div
            role="status"
            aria-live="polite"
            className="flex items-center justify-center bg-transparent py-10"
          >
            <EogLoader size="inline" ariaLabel="Loading patients" />
          </div>
        ) : !isOnline ? (
          <Card>
            <CardContent className="flex flex-col items-center gap-2 p-10 text-center text-sm text-muted-text">
              <Users size={20} strokeWidth={1.5} />
              <span>Backend disconnected. Start the FastAPI server to manage patients and recordings.</span>
            </CardContent>
          </Card>
        ) : grouped.length === 0 ? (
          <Card>
            <CardContent className="flex flex-col items-center gap-2 p-10 text-center text-sm text-muted-text">
              <Users size={20} strokeWidth={1.5} />
              <span>
                {patients.length === 0
                  ? "No patients registered yet. Register a patient above to begin."
                  : "No patients or recordings match the active filters."}
              </span>
            </CardContent>
          </Card>
        ) : (
          grouped.map(({ patient, sessions }) => {
            const visibleSessionIds = sessions.map((s) => s.id);
            const patientChecked = selectedPatientIds.has(patient.id);
            const deleteState = resolvePatientDeleteState(
              patientChecked,
              selectedSessionIds,
              visibleSessionIds,
            );
            return (
              <Card
                key={patient.id}
                className={cn(patientChecked && "border-warning/40")}
              >
                <CardHeader className="flex-row flex-wrap items-center justify-between gap-3 pb-3">
                  <div className="flex items-start gap-3">
                    <DarkCheckbox
                      checked={patientChecked}
                      onChange={() => togglePatientSelection(patient.id)}
                      ariaLabel={`Select patient ${patient.externalCode} for deletion`}
                      className="mt-1"
                    />
                    <div className="flex flex-col gap-0.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <CardTitle className="text-base">
                          {patient.displayName}
                        </CardTitle>
                        <span className="font-mono text-xs text-muted-text">
                          {patient.externalCode}
                        </span>
                        <button
                          type="button"
                          onClick={() => setConsentTarget(patient)}
                          title={
                            patient.consentActive
                              ? "Click to manage consent"
                              : "Click to restore consent"
                          }
                          aria-label={
                            patient.consentActive
                              ? `Manage consent for ${patient.externalCode}`
                              : `Restore consent for ${patient.externalCode}`
                          }
                          className={cn(
                            "cursor-pointer rounded-full transition-shadow focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60",
                            patient.consentActive
                              ? "hover:ring-1 hover:ring-positive/50"
                              : "hover:ring-1 hover:ring-warning/50",
                          )}
                        >
                          <Badge
                            variant={patient.consentActive ? "positive" : "warning"}
                          >
                            {patient.consentActive ? "Consent active" : "Opted out"}
                          </Badge>
                        </button>
                      </div>
                      <CardDescription>
                        Enrolled {formatLocalDate(patient.createdAt)} ·{" "}
                        {sessions.length} recording
                        {sessions.length === 1 ? "" : "s"}
                        {deleteState.mode === "patient"
                          ? " · Whole patient selected for deletion"
                          : deleteState.mode === "sessions"
                            ? ` · ${deleteState.selectedCount} selected`
                            : ""}
                      </CardDescription>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    {patient.consentActive ? (
                      <Link
                        href={`/?patient=${encodeURIComponent(patient.id)}`}
                        className="inline-flex h-8 shrink-0 items-center gap-1.5 rounded-lg bg-accent px-3 text-xs font-medium text-accent-ink transition-colors hover:bg-accent/90"
                      >
                        <Plus size={14} strokeWidth={1.5} />
                        New 250 SPS session
                      </Link>
                    ) : null}
                    <Button
                      size="sm"
                      variant="destructive"
                      disabled={
                        deleteState.disabled || busyId === `delete-${patient.id}`
                      }
                      title={deleteState.title}
                      onClick={() =>
                        void handleDeleteSelected(patient, deleteState)
                      }
                    >
                      <Trash2 size={14} strokeWidth={1.5} />
                      {busyId === `delete-${patient.id}`
                        ? "Deleting..."
                        : deleteState.label}
                    </Button>
                  </div>
                </CardHeader>

                <CardContent className="pt-0">
                  {sessions.length === 0 ? (
                    <div className="rounded-lg border border-hairline bg-page px-4 py-3 text-xs text-muted-text">
                      No recordings yet for this patient.
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="w-full text-left text-xs">
                        <thead>
                          <tr className="border-b border-hairline text-muted-text">
                            <th className="w-9 py-2 pr-2 font-normal">
                              <DarkCheckbox
                                checked={deleteState.allSessionsSelected}
                                indeterminate={deleteState.someSessionsSelected}
                                ariaLabel={`Select all recordings for ${patient.externalCode}`}
                                onChange={() =>
                                  toggleAllSessionsForPatient(visibleSessionIds)
                                }
                              />
                            </th>
                            <th className="py-2 pr-4 font-normal">Recorded</th>
                            <th className="py-2 pr-4 font-normal">Session ID</th>
                            <th className="py-2 pr-4 font-normal">Mode</th>
                            <th className="py-2 pr-4 font-normal">Duration</th>
                            <th className="py-2 pr-4 font-normal">Epochs</th>
                            <th className="py-2 pr-4 font-normal">SNR</th>
                            <th className="py-2 pr-4 font-normal">Validity</th>
                            <th className="py-2 text-right font-normal whitespace-nowrap">Actions</th>
                          </tr>
                        </thead>
                        <tbody className="text-secondary-text">
                          {sessions.map((s) => {
                            const rowChecked = selectedSessionIds.has(s.id);
                            const busyFmt: ExportFormat | null =
                              busyId === `${s.id}-csv`
                                ? "csv"
                                : busyId === `${s.id}-npz`
                                  ? "npz"
                                  : busyId === `${s.id}-json`
                                    ? "json"
                                    : null;
                            return (
                              <tr
                                key={s.id}
                                className={cn(
                                  "border-b border-hairline last:border-b-0",
                                  (rowChecked || patientChecked) &&
                                    "bg-warning-muted/20",
                                )}
                              >
                                <td className="py-3 pr-2">
                                  <DarkCheckbox
                                    checked={rowChecked}
                                    onChange={() => toggleSessionSelection(s.id)}
                                    ariaLabel={`Select recording ${s.id.slice(0, 8)} for deletion`}
                                  />
                                </td>
                                <td className="py-3 pr-4 font-mono whitespace-nowrap text-primary-text">
                                  {formatLocalDateTime(s.startedAt)}
                                </td>
                                <td className="py-3 pr-4 font-mono text-[11px] text-muted-text">
                                  {s.id}
                                </td>
                                <td className="py-3 pr-4 font-mono whitespace-nowrap">
                                  {formatModeLabel(s.operatingMode)}
                                </td>
                                <td className="py-3 pr-4 font-mono tabular-nums">
                                  {formatDurationSeconds(s.durationSeconds)}
                                </td>
                                <td className="py-3 pr-4 font-mono tabular-nums">
                                  {s.epochCount}
                                </td>
                                <td className="py-3 pr-4 font-mono tabular-nums">
                                  {s.meanSnrDb !== null
                                    ? `${s.meanSnrDb.toFixed(1)} dB`
                                    : "—"}
                                </td>
                                <td className="py-3 pr-4">
                                  <Badge
                                    variant={
                                      s.validityStatus === "valid"
                                        ? "positive"
                                        : "warning"
                                    }
                                  >
                                    {s.validityStatus}
                                  </Badge>
                                </td>
                                <td className="py-3 whitespace-nowrap">
                                  <div className="flex flex-nowrap items-center justify-end gap-1.5 whitespace-nowrap">
                                    <Button
                                      size="sm"
                                      variant={
                                        previewSessionId === s.id
                                          ? "accent"
                                          : "secondary"
                                      }
                                      disabled={!s.hasExportableWaveform}
                                      onClick={() => setPreviewSessionId(s.id)}
                                    >
                                      <Waves size={13} strokeWidth={1.5} />
                                      Waveform
                                    </Button>
                                    {s.validityStatus === "pending" ? (
                                      <Button
                                        size="sm"
                                        variant="secondary"
                                        disabled={busyId === `complete-${s.id}`}
                                        onClick={() =>
                                          void handleCompleteSession(s)
                                        }
                                      >
                                        <CheckCircle2 size={13} strokeWidth={1.5} />
                                        Complete
                                      </Button>
                                    ) : null}
                                    <Link
                                      href={`/analysis?session=${encodeURIComponent(s.id)}`}
                                      className="inline-flex h-8 shrink-0 items-center gap-1 rounded-lg border border-hairline bg-raised px-2.5 text-xs text-primary-text transition-colors hover:border-hairline-strong"
                                    >
                                      Analyze
                                      <ArrowRight size={13} strokeWidth={1.5} />
                                    </Link>
                                    <ExportDropdown
                                      sessionId={s.id}
                                      disabled={!s.hasExportableWaveform}
                                      busyFormat={busyFmt}
                                      onExport={(id, fmt) =>
                                        void handleExport(id, fmt)
                                      }
                                    />
                                  </div>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}
                </CardContent>
              </Card>
            );
          })
        )}
      </div>

      {consentTarget && typeof document !== "undefined"
        ? createPortal(
            <div
              className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4 backdrop-blur-[1px]"
              onMouseDown={(e) => {
                if (e.target === e.currentTarget && busyId !== `consent-${consentTarget.id}`) {
                  setConsentTarget(null);
                }
              }}
            >
              <div
                role="dialog"
                aria-modal="true"
                aria-labelledby="consent-modal-title"
                className="w-full max-w-md rounded-xl border border-hairline-strong bg-card p-5 shadow-[0_16px_48px_rgba(0,0,0,0.65)]"
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="flex flex-col gap-1">
                    <h2
                      id="consent-modal-title"
                      className="text-base font-medium text-primary-text"
                    >
                      {consentTarget.consentActive
                        ? "Withdraw patient consent?"
                        : "Restore patient consent?"}
                    </h2>
                    <span className="font-mono text-xs text-muted-text">
                      {consentTarget.displayName} ({consentTarget.externalCode})
                    </span>
                  </div>
                  <Button
                    size="icon"
                    variant="ghost"
                    aria-label="Close consent dialog"
                    disabled={busyId === `consent-${consentTarget.id}`}
                    onClick={() => setConsentTarget(null)}
                  >
                    <X size={15} strokeWidth={1.5} />
                  </Button>
                </div>

                <p className="mt-3 text-sm leading-relaxed text-secondary-text">
                  {consentTarget.consentActive
                    ? "Do you want to remove active screening consent for this patient? Existing recordings remain saved, but new recordings and analysis will be paused."
                    : "Re-enable primary-screening-only consent (stored locally in SQLite; secondary and auxiliary use prohibited) for this patient? New recordings and analysis will resume."}
                </p>

                <div className="mt-5 flex items-center justify-end gap-2">
                  <Button
                    size="sm"
                    variant="secondary"
                    disabled={busyId === `consent-${consentTarget.id}`}
                    onClick={() => setConsentTarget(null)}
                  >
                    Cancel
                  </Button>
                  <Button
                    size="sm"
                    variant={
                      consentTarget.consentActive ? "destructive" : "accent"
                    }
                    disabled={busyId === `consent-${consentTarget.id}`}
                    onClick={() => void handleConfirmConsentChange()}
                  >
                    {busyId === `consent-${consentTarget.id}`
                      ? "Updating..."
                      : consentTarget.consentActive
                        ? "Remove consent"
                        : "Restore consent"}
                  </Button>
                </div>
              </div>
            </div>,
            document.body,
          )
        : null}
    </div>
  );
}

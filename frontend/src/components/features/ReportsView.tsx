"use client";

import { useEffect, useState, useSyncExternalStore } from "react";
import { useSearchParams } from "next/navigation";
import {
  Download,
  FileText,
  Printer,
  ShieldAlert,
  Trash2,
} from "lucide-react";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "@/components/ui/Card";
import { EogLoader } from "@/components/ui/EogLoader";
import { InfoPopover } from "@/components/ui/InfoPopover";
import {
  deleteReport,
  downloadReportPdf,
  fetchReports,
  reviewReport,
} from "@/lib/api";
import {
  formatDurationSeconds,
  formatLocalDateTime,
  formatModeLabel,
  formatOutcomeLabel,
  formatProbability,
} from "@/lib/utils";
import { useAppDispatch, useAppSelector } from "@/store";
import {
  removeReport,
  selectReport,
  setReports,
  upsertReport,
} from "@/store/clinicalSlice";
import type { GateOutcome } from "@/types/clinical";

const EMPTY_SUBSCRIBE = () => () => {};

const DISEASE_LABELS: Record<string, string> = {
  PD: "Parkinson's disease",
  AD: "Alzheimer's disease",
  MS: "Multiple sclerosis",
  ALS: "ALS",
};

function provenanceShort(statusKey: string): string {
  if (statusKey === "clinical_hardware_validated") return "Hardware validated";
  if (statusKey === "public_proxy_cv_trained") return "Public proxy CV";
  if (statusKey === "synthetic_biomarker_baseline") return "Synthetic baseline";
  if (statusKey === "experimental_low_sample") return "Low sample (n=6)";
  return "Untrained scaffold";
}

export function ReportsView() {
  const dispatch = useAppDispatch();
  const searchParams = useSearchParams();
  const requestedReportId = searchParams.get("report");
  const { reports, selectedReportId } = useAppSelector((s) => s.clinical);
  const connectionState = useAppSelector((s) => s.telemetry.connectionState);

  const [restLoaded, setRestLoaded] = useState(false);
  const [notesById, setNotesById] = useState<Record<string, string>>({});
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const hydrated = useSyncExternalStore(
    EMPTY_SUBSCRIBE,
    () => true,
    () => false,
  );
  const isOnline = connectionState !== "offline" && restLoaded;

  useEffect(() => {
    if (connectionState === "offline") return;
    let active = true;
    fetchReports()
      .then((rows) => {
        if (!active) return;
        dispatch(setReports(rows));
        if (requestedReportId && rows.some((r) => r.id === requestedReportId)) {
          dispatch(selectReport(requestedReportId));
        } else if (rows[0] && !selectedReportId) {
          dispatch(selectReport(rows[0].id));
        }
        setRestLoaded(true);
        setError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setError(
          err instanceof Error ? err.message : "Failed to load saved reports",
        );
        setRestLoaded(false);
      });
    return () => {
      active = false;
    };
  }, [connectionState, dispatch, requestedReportId, selectedReportId]);

  const active =
    reports.find((r) => r.id === selectedReportId) ?? reports[0] ?? null;

  const notesDraft = active
    ? (notesById[active.id] ?? active.clinicianNotes ?? "")
    : "";

  const handleDownloadPdf = async (reportId: string, sessionId: string) => {
    setBusyId(`pdf-${reportId}`);
    setError(null);
    try {
      await downloadReportPdf(reportId, sessionId);
      setNotice(`Downloaded PDF report for session ${sessionId.slice(0, 8)}.`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "PDF download failed");
    } finally {
      setBusyId(null);
    }
  };

  const handleReview = async (reportId: string, outcome: string) => {
    setBusyId(`review-${reportId}`);
    setError(null);
    try {
      const updated = await reviewReport({
        reportId,
        clinicianOutcome: outcome,
        clinicianNotes: notesDraft.trim() || undefined,
      });
      dispatch(upsertReport(updated));
      setNotice(`Saved clinician review (${outcome.replaceAll("_", " ")}).`);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Review save failed");
    } finally {
      setBusyId(null);
    }
  };

  const handleDelete = async (reportId: string, sessionId: string) => {
    if (
      !window.confirm(
        `Delete the saved clinical report for session ${sessionId.slice(0, 8)}? (Raw recording stays on Patients.)`,
      )
    ) {
      return;
    }
    setBusyId(`del-${reportId}`);
    setError(null);
    try {
      await deleteReport(reportId);
      dispatch(removeReport(reportId));
      setNotice("Deleted saved report.");
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Report deletion failed");
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center print:hidden">
        <div className="flex items-center gap-2">
          <h1 className="text-2xl font-medium tracking-tight">
            Clinical summary reports
          </h1>
          <InfoPopover label="About clinical summary reports">
            One consolidated full-session report per analyzed recording —
            download A4 PDF or print directly.
          </InfoPopover>
        </div>

        <Badge variant={isOnline ? "positive" : "warning"}>
          {isOnline ? `${reports.length} saved report${reports.length === 1 ? "" : "s"}` : "Backend disconnected"}
        </Badge>
      </div>

      {error ? (
        <div className="rounded-lg border border-warning/30 bg-warning-muted px-4 py-2 text-xs text-warning print:hidden">
          {error}
        </div>
      ) : null}
      {notice ? (
        <div className="rounded-lg border border-positive/30 bg-positive-muted px-4 py-2 text-xs text-positive print:hidden">
          {notice}
        </div>
      ) : null}

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <Card className="xl:col-span-4 print:hidden">
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2">
              <FileText size={16} strokeWidth={1.5} className="text-muted-text" />
              Saved full-session reports
              <InfoPopover label="About saved reports">
                Select a session report to view details, print, or export PDF.
              </InfoPopover>
            </CardTitle>
          </CardHeader>
          <CardContent className="flex flex-col gap-2">
            {hydrated && connectionState !== "offline" && !restLoaded ? (
              <div
                role="status"
                aria-live="polite"
                className="flex items-center justify-center bg-transparent py-8"
              >
                <EogLoader size="inline" ariaLabel="Loading reports" />
              </div>
            ) : reports.length === 0 ? (
              <div className="rounded-lg border border-hairline bg-page p-5 text-sm text-muted-text">
                {!isOnline
                  ? "Backend disconnected. Start uvicorn to view saved reports."
                  : "No full-session reports yet. Record a session on Dashboard, then run Analyze full session & save report on Analysis."}
              </div>
            ) : (
              reports.map((rep) => {
                const selected = active?.id === rep.id;
                return (
                  <button
                    key={rep.id}
                    type="button"
                    onClick={() => dispatch(selectReport(rep.id))}
                    className={`flex w-full flex-col gap-1.5 rounded-lg border p-3 text-left transition-[background-color,border-color] duration-150 ${
                      selected
                        ? "border-accent/40 bg-raised"
                        : "border-hairline bg-page hover:border-hairline-strong"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-xs text-primary-text">
                        {rep.patientExternalCode ?? rep.patientId.slice(0, 8)}
                      </span>
                      <Badge
                        variant={
                          rep.overallOutcome === "confirmed"
                            ? "negative"
                            : rep.overallOutcome === "routine"
                              ? "positive"
                              : "warning"
                        }
                      >
                        {formatOutcomeLabel(rep.overallOutcome as GateOutcome)}
                      </Badge>
                    </div>
                    <div className="flex items-center justify-between font-mono text-[11px] text-muted-text tabular-nums">
                      <span>{formatLocalDateTime(rep.updatedAt)}</span>
                      <span>
                        {formatDurationSeconds(rep.durationSeconds)} · SNR{" "}
                        {rep.meanSnrDb.toFixed(1)} dB
                      </span>
                    </div>
                  </button>
                );
              })
            )}
          </CardContent>
        </Card>

        <Card className="print-break-avoid xl:col-span-8 print:col-span-12 print:border-slate-300">
          {active ? (
            <>
              <CardHeader>
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="flex flex-col gap-1">
                    <div className="flex items-center gap-2">
                      <CardTitle className="text-lg">
                        {active.patientDisplayName ?? "Subject"} (
                        {active.patientExternalCode ?? active.patientId.slice(0, 8)})
                      </CardTitle>
                      <InfoPopover
                        label="Session metadata"
                        title="Session details"
                      >
                        <div className="flex flex-col gap-1 font-mono text-[11px] text-secondary-text">
                          <span>Session: {active.sessionId}</span>
                          <span>Mode: {formatModeLabel(active.operatingMode)}</span>
                          <span>
                            Rate: {active.sampleRateSps} SPS ·{" "}
                            {formatDurationSeconds(active.durationSeconds)} (
                            {active.validityStatus})
                          </span>
                          <span>Updated: {formatLocalDateTime(active.updatedAt)}</span>
                        </div>
                      </InfoPopover>
                    </div>
                    <p className="hidden font-mono text-xs text-muted-text print:block">
                      Session {active.sessionId} · {formatModeLabel(active.operatingMode)} ·{" "}
                      {active.sampleRateSps} SPS ·{" "}
                      {formatDurationSeconds(active.durationSeconds)} ({active.validityStatus})
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center gap-2 print:hidden">
                    <Button
                      size="sm"
                      variant="accent"
                      disabled={busyId === `pdf-${active.id}`}
                      onClick={() =>
                        void handleDownloadPdf(active.id, active.sessionId)
                      }
                    >
                      <Download size={14} strokeWidth={1.5} />
                      {busyId === `pdf-${active.id}`
                        ? "Generating..."
                        : "Download PDF"}
                    </Button>
                    <Button
                      size="sm"
                      variant="secondary"
                      onClick={() => window.print()}
                    >
                      <Printer size={14} strokeWidth={1.5} />
                      Print report
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      aria-label="Delete report"
                      disabled={busyId === `del-${active.id}`}
                      onClick={() =>
                        void handleDelete(active.id, active.sessionId)
                      }
                    >
                      <Trash2 size={14} strokeWidth={1.5} />
                    </Button>
                  </div>
                </div>
              </CardHeader>

              <CardContent className="flex flex-col gap-5">
                <div className="flex items-start gap-2 rounded-lg border border-warning/35 bg-warning-muted px-3 py-2 text-xs text-warning">
                  <ShieldAlert size={14} strokeWidth={1.5} className="mt-0.5 shrink-0" />
                  <span>
                    Evaluation-kit prototype (TI ADS1299EEGFE-PDK + MMB0) — not IEC 60601-1 certified for direct clinical diagnosis. Review required by a qualified clinician.
                  </span>
                </div>

                {/* 4-disease screening table */}
                <div className="flex flex-col gap-2">
                  <h2 className="text-sm font-medium text-primary-text">
                    4-branch screening results
                  </h2>
                  <div className="overflow-x-auto rounded-lg border border-hairline">
                    <table className="w-full text-left text-xs">
                      <thead>
                        <tr className="border-b border-hairline bg-page text-muted-text">
                          <th className="px-3 py-2 font-normal">Disease</th>
                          <th className="px-3 py-2 font-normal">Probability</th>
                          <th className="px-3 py-2 font-normal">Confidence</th>
                          <th className="px-3 py-2 font-normal">Epoch range</th>
                          <th className="px-3 py-2 font-normal">Gate 2 status</th>
                          <th className="px-3 py-2 font-normal">Provenance</th>
                        </tr>
                      </thead>
                      <tbody className="text-secondary-text">
                        {["PD", "AD", "MS", "ALS"].map((code) => {
                          const b = active.branchResults[code];
                          if (!b) return null;
                          const isAbstained = Boolean(
                            b.abstained || b.probability === null,
                          );
                          return (
                            <tr
                              key={code}
                              className="border-b border-hairline last:border-b-0"
                            >
                              <td className="px-3 py-2.5 text-primary-text">
                                {DISEASE_LABELS[code] ?? code} ({code})
                              </td>
                              <td className="px-3 py-2.5 font-mono font-medium text-primary-text tabular-nums">
                                {isAbstained
                                  ? "Inconclusive"
                                  : formatProbability(b.probability)}
                              </td>
                              <td className="px-3 py-2.5 font-mono tabular-nums">
                                {isAbstained
                                  ? "—"
                                  : `${Math.round(b.confidenceScore * 100)}% (${Math.round(b.epochAgreementPct ?? 0)}%)`}
                              </td>
                              <td className="px-3 py-2.5 font-mono tabular-nums">
                                {isAbstained
                                  ? "abstained"
                                  : `${formatProbability(b.epochMin)}–${formatProbability(b.epochMax)}`}
                              </td>
                              <td className="px-3 py-2.5">
                                <Badge
                                  variant={
                                    b.gate2Status === "confirmed"
                                      ? "negative"
                                      : b.gate2Status === "routine"
                                        ? "positive"
                                        : "warning"
                                  }
                                >
                                  {formatOutcomeLabel(
                                    b.gate2Status as GateOutcome,
                                  )}
                                </Badge>
                              </td>
                              <td className="px-3 py-2.5">
                                <Badge
                                  variant={
                                    b.validationStatus ===
                                    "clinical_hardware_validated"
                                      ? "positive"
                                      : "warning"
                                  }
                                >
                                  {provenanceShort(b.validationStatus)}
                                </Badge>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* Extracted EOG Features table */}
                <div className="flex flex-col gap-2">
                  <h2 className="text-sm font-medium text-primary-text">
                    Extracted full-window EOG features
                  </h2>
                  <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-4">
                    {[
                      ["H-EOG peak-to-peak", `${active.features.hEogPpUv.toFixed(2)} µV`],
                      ["V-EOG peak-to-peak", `${active.features.vEogPpUv.toFixed(2)} µV`],
                      ["H-EOG RMS", `${active.features.hEogRmsUv.toFixed(2)} µV`],
                      ["V-EOG RMS", `${active.features.vEogRmsUv.toFixed(2)} µV`],
                      ["Blink count", `${active.features.blinkCount}`],
                      ["Blink rate", `${active.features.blinkRatePerMin.toFixed(2)} /min`],
                      ["Saccade count", `${active.features.saccadeCount}`],
                      [
                        "Saccade peak velocity",
                        `${active.features.saccadeMeanPeakVelocityUvS.toFixed(1)} µV/s`,
                      ],
                      [
                        "Saccade amplitude",
                        `${active.features.saccadeMeanAmplitudeUv.toFixed(2)} µV`,
                      ],
                      ["Mean SNR", `${active.meanSnrDb.toFixed(2)} dB`],
                      [
                        "Baseline drift (mean)",
                        `${active.meanBaselineDriftUv.toFixed(1)} µV`,
                      ],
                      [
                        "Valid epochs",
                        `${active.validEpochCount}/${active.epochCount} (${active.validEpochPct.toFixed(1)}%)`,
                      ],
                    ].map(([label, val]) => (
                      <div
                        key={label}
                        className="rounded-lg border border-hairline bg-page p-2.5"
                      >
                        <div className="text-[11px] text-muted-text">{label}</div>
                        <div className="mt-0.5 font-mono text-xs font-medium text-primary-text tabular-nums">
                          {val}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Clinical summary & review */}
                <div className="flex flex-col gap-2">
                  <h2 className="text-sm font-medium text-primary-text">
                    Clinical summary &amp; guidance
                  </h2>
                  <p className="rounded-lg border border-hairline bg-page p-3 text-sm leading-relaxed text-secondary-text">
                    {active.summaryText}
                  </p>
                </div>

                <div className="flex flex-col gap-3 border-t border-hairline pt-4">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-text">
                    <span>
                      Clinician outcome:{" "}
                      <span className="font-mono text-primary-text">
                        {active.clinicianOutcome ?? "unreviewed"}
                      </span>
                    </span>
                    <span>
                      Updated {formatLocalDateTime(active.updatedAt)}
                    </span>
                  </div>

                  <textarea
                    value={notesDraft}
                    onChange={(e) =>
                      setNotesById((prev) => ({
                        ...prev,
                        [active.id]: e.target.value,
                      }))
                    }
                    placeholder="Optional clinician review notes..."
                    rows={2}
                    className="w-full rounded-lg border border-hairline bg-page p-2.5 text-xs text-primary-text placeholder:text-muted-text focus-visible:border-accent/60 focus-visible:outline-none print:border-slate-300"
                  />

                  <div className="flex flex-wrap items-center justify-end gap-2 print:hidden">
                    <Button
                      size="sm"
                      variant="secondary"
                      disabled={busyId === `review-${active.id}`}
                      onClick={() =>
                        void handleReview(active.id, "reviewed_routine")
                      }
                    >
                      Mark routine
                    </Button>
                    <Button
                      size="sm"
                      variant="accent"
                      disabled={busyId === `review-${active.id}`}
                      onClick={() =>
                        void handleReview(active.id, "clinician_referred")
                      }
                    >
                      Mark referred
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      disabled={busyId === `review-${active.id}`}
                      onClick={() =>
                        void handleReview(active.id, "dismissed_artifact")
                      }
                    >
                      Dismiss artifact
                    </Button>
                  </div>
                </div>
              </CardContent>
            </>
          ) : (
            <CardContent className="p-8 text-center text-sm text-muted-text">
              Select a saved full-session report to view, download as PDF, or print.
            </CardContent>
          )}
        </Card>
      </div>
    </div>
  );
}

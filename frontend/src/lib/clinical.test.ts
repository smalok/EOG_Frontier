import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ExportDropdown } from "@/components/features/ExportDropdown";
import { EogLoader } from "@/components/ui/EogLoader";
import { InfoPopover } from "@/components/ui/InfoPopover";
import {
  FullSessionWaveformViewer,
  computeVisibleChannelBounds,
  computeVisibleMedian,
  formatAxisUv,
} from "@/components/waveform/FullSessionWaveformViewer";
import { stepLiveChannelScale } from "@/components/waveform/WaveformCanvas";
import {
  ANTI_SACCADE_LABEL,
  HORIZONTAL_AMPLITUDE,
  PRE_RECORDING_COUNTDOWN_SEC,
  VERTICAL_AMPLITUDE,
  buildStimulusTimeline,
  formatStimulusPhaseLabel,
  getCountdownState,
  sampleStimulusFrame,
} from "@/lib/stimulusProtocol";
import {
  EXPORT_FORMAT_OPTIONS,
  buildDeleteConfirmMessage,
  resolvePatientDeleteState,
} from "@/lib/patientsHelpers";
import {
  formatDurationSeconds,
  formatLocalDate,
  formatLocalDateTime,
  getWindowValidity,
  signExtend24Bit,
} from "@/lib/utils";
import { makeStore } from "@/store";
import {
  purgePatientRecordsLocal,
  recordClinicianReview,
  setAlerts,
  setSessions,
} from "@/store/clinicalSlice";
import {
  setActiveSessionId,
  setLeadOffWarning,
  setLiveAlert,
  setOperatingMode,
  toggleLayer,
} from "@/store/telemetrySlice";

describe("ADS1299 24-bit sign extension", () => {
  it("handles zero, positive max, -1, and negative min", () => {
    expect(signExtend24Bit(0x00, 0x00, 0x00)).toBe(0);
    expect(signExtend24Bit(0x7f, 0xff, 0xff)).toBe(8388607);
    expect(signExtend24Bit(0xff, 0xff, 0xff)).toBe(-1);
    expect(signExtend24Bit(0x80, 0x00, 0x00)).toBe(-8388608);
  });
});

describe("Clinical session window validity (1-4 min)", () => {
  it("classifies <60s, 60-240s, and >240s properly", () => {
    expect(getWindowValidity(45)).toBe("too_short");
    expect(getWindowValidity(60)).toBe("valid");
    expect(getWindowValidity(180)).toBe("valid");
    expect(getWindowValidity(240)).toBe("valid");
    expect(getWindowValidity(241)).toBe("too_long");
    expect(formatDurationSeconds(185)).toBe("3:05");
  });
});

describe("Redux telehealth store (zero-demo initial state)", () => {
  it("starts disconnected with empty waveform, branches, sessions, and alerts", () => {
    const store = makeStore();
    const { telemetry, clinical } = store.getState();
    expect(telemetry.connectionState).toBe("offline");
    expect(telemetry.waveform).toBeNull();
    expect(telemetry.branches).toEqual([]);
    expect(telemetry.liveAlert).toBeNull();
    expect(clinical.sessions).toEqual([]);
    expect(clinical.alerts).toEqual([]);
  });

  it("toggles telemetry layers, operating mode, room ID, live alerts, and lead-off banner", () => {
    const store = makeStore();
    store.dispatch(setOperatingMode("mode_1_usb_isolated"));
    store.dispatch(toggleLayer("rectified"));
    store.dispatch(setActiveSessionId("sess-live-02"));
    store.dispatch(
      setLiveAlert({
        disease: "PD",
        stage: "gate1_provisional",
        probabilityInitial: 0.62,
        snrDb: 14.2,
        baselineDriftUv: 18.0,
        saliencyPeakRange: [2, 4],
        reprepRecommended: false,
        summary: "Provisional hold pending Gate 2.",
        receivedAtMs: 12345,
      }),
    );
    store.dispatch(
      setLeadOffWarning({
        affectedChannels: ["CH1"],
        message: "Open electrode contact.",
      }),
    );
    const next = store.getState().telemetry;
    expect(next.operatingMode).toBe("mode_1_usb_isolated");
    expect(next.showRectified).toBe(true);
    expect(next.activeSessionId).toBe("sess-live-02");
    expect(next.liveAlert?.snrDb).toBe(14.2);
    expect(next.leadOffWarning?.affectedChannels).toEqual(["CH1"]);
  });

  it("purges patient sessions and alerts locally and records clinician review", () => {
    const store = makeStore();
    store.dispatch(
      setSessions([
        {
          id: "sess-1",
          patientId: "pt-1",
          patientCode: "PT-001",
          patientDisplayName: "Subject One",
          operatingMode: "mode_1_usb_isolated",
          sampleRateSps: 250,
          channelsLocked: ["H-EOG", "V-EOG"],
          safetyChecklistPassed: true,
          skinPrepCompleted: true,
          selfTestPassed: true,
          durationSeconds: 120,
          validityStatus: "valid",
          leadOffOk: true,
          epochCount: 1,
          meanSnrDb: 14.0,
          maxBaselineDriftUv: 15.0,
          hasExportableWaveform: true,
          startedAt: "2026-12-22T00:00:00Z",
        },
      ]),
    );
    store.dispatch(
      setAlerts([
        {
          id: "alert-1",
          sessionId: "sess-1",
          patientCode: "PT-001",
          disease: "PD",
          severity: "provisional",
          outcome: "provisional_alert",
          probabilityInitial: 0.62,
          probabilityConfirmed: null,
          snrDb: 14.0,
          baselineDriftUv: 15.0,
          saliencyFocusScore: 0.4,
          saliencyPeakRange: [10, 20],
          reprepRecommended: false,
          reasons: ["test"],
          chatbotSummary: "Pending confirmation.",
          clinicianOutcome: null,
          reviewedBy: null,
          createdAt: "2026-12-22T00:01:00Z",
          simulated: false,
        },
      ]),
    );
    store.dispatch(
      recordClinicianReview({
        alertId: "alert-1",
        outcome: "clinician_referred",
      }),
    );
    expect(store.getState().clinical.alerts[0]?.clinicianOutcome).toBe(
      "clinician_referred",
    );
    store.dispatch(purgePatientRecordsLocal("PT-001"));
    expect(store.getState().clinical.sessions).toEqual([]);
    expect(store.getState().clinical.alerts).toEqual([]);
  });
});

describe("UTC-to-local timestamp formatting", () => {
  it("converts Z, +00:00, and naive UTC ISO timestamps into local time (IST check)", () => {
    expect(formatLocalDateTime("2026-12-23T21:54:00Z", "Asia/Kolkata")).toBe(
      "2026-12-24 03:24",
    );
    expect(
      formatLocalDateTime("2026-12-23T21:54:00+00:00", "Asia/Kolkata"),
    ).toBe("2026-12-24 03:24");
    expect(formatLocalDateTime("2026-12-23T21:54:00", "Asia/Kolkata")).toBe(
      "2026-12-24 03:24",
    );
    expect(formatLocalDate("2026-12-23T21:54:00Z", "Asia/Kolkata")).toBe(
      "2026-12-24",
    );
    expect(formatLocalDateTime("2026-12-23T18:30:00Z", "Asia/Kolkata")).toBe(
      "2026-12-24 00:00",
    );
    expect(formatLocalDateTime(null)).toBe("—");
    expect(formatLocalDate("not-a-date")).toBe("—");
  });
});

describe("/patients selective checkbox delete state & ExportDropdown", () => {
  it("derives disabled, single/multi session, and whole-patient delete states", () => {
    const visible = ["s1", "s2", "s3"];

    const none = resolvePatientDeleteState(false, new Set(), visible);
    expect(none.mode).toBe("none");
    expect(none.disabled).toBe(true);
    expect(none.label).toBe("Delete");
    expect(buildDeleteConfirmMessage("PT-01", none)).toBeNull();

    const one = resolvePatientDeleteState(false, new Set(["s1"]), visible);
    expect(one.mode).toBe("sessions");
    expect(one.disabled).toBe(false);
    expect(one.label).toBe("Delete (1)");
    expect(one.someSessionsSelected).toBe(true);
    expect(one.allSessionsSelected).toBe(false);
    expect(buildDeleteConfirmMessage("PT-01", one)).toContain("1 selected recording");

    const multi = resolvePatientDeleteState(false, new Set(["s1", "s2", "s3"]), visible);
    expect(multi.mode).toBe("sessions");
    expect(multi.label).toBe("Delete (3)");
    expect(multi.allSessionsSelected).toBe(true);
    expect(multi.someSessionsSelected).toBe(false);
    expect(buildDeleteConfirmMessage("PT-01", multi)).toContain("patient profile and remaining sessions");

    const whole = resolvePatientDeleteState(true, new Set(["s1"]), visible);
    expect(whole.mode).toBe("patient");
    expect(whole.disabled).toBe(false);
    expect(whole.label).toBe("Delete patient");
    expect(buildDeleteConfirmMessage("PT-01", whole)).toContain("Permanently delete PT-01");
  });

  it("exposes CSV, NPZ, and JSON export options and renders a single Download trigger", () => {
    expect(EXPORT_FORMAT_OPTIONS.map((o) => o.format)).toEqual([
      "csv",
      "npz",
      "json",
    ]);
    const html = renderToStaticMarkup(
      createElement(ExportDropdown, {
        sessionId: "abcdef12-3456-7890",
        onExport: () => {},
      }),
    );
    expect(html).toContain("Download");
    expect(html).toContain('aria-haspopup="menu"');
    expect(html).toContain('aria-expanded="false"');
    // Closed menu items should not leak inline into table row buttons.
    expect(html).not.toContain(">NPZ<");
    expect(html).not.toContain(">JSON<");
  });
});

describe("InfoPopover component", () => {
  it("renders a subtle print-hidden accessible trigger without leaking popover body while closed", () => {
    const html = renderToStaticMarkup(
      createElement(
        InfoPopover,
        { label: "About patients library", title: "Details" },
        "Hidden detail text while closed",
      ),
    );
    expect(html).toContain('aria-label="About patients library"');
    expect(html).toContain('aria-haspopup="dialog"');
    expect(html).toContain('aria-expanded="false"');
    expect(html).toContain("print:hidden");
    expect(html).not.toContain("Hidden detail text while closed");
  });
});

describe("EogLoader transparent animated SVG", () => {
  it("renders pure icon-only transparent SVG with zero brand text or solid background fill", () => {
    const splashHtml = renderToStaticMarkup(
      createElement(EogLoader, { size: "splash" }),
    );
    const inlineHtml = renderToStaticMarkup(
      createElement(EogLoader, { size: "inline" }),
    );

    for (const html of [splashHtml, inlineHtml]) {
      expect(html).toContain("<svg");
      expect(html).toContain('viewBox="0 0 360 140"');
      expect(html).toContain("bg-transparent");
      expect(html).toContain("eog-loader-ring");
      expect(html).toContain("eog-loader-iris");
      expect(html).toContain("eog-loader-eyelids");
      expect(html).toContain("eog-loader-wave-flow");
      expect(html).toContain("eog-loader-blink-spikes");
      expect(html).not.toContain("EOG Frontier");
      expect(html).not.toContain("250 SPS");
      expect(html).not.toContain("<text");
      // Only one <rect> may exist, and strictly inside <mask> for horizontal edge fade.
      const rectMatches = html.match(/<rect\b/g) ?? [];
      expect(rectMatches.length).toBe(1);
    }

    expect(splashHtml).toContain("w-[320px]");
    expect(inlineHtml).toContain("w-[180px]");
  });
});

describe("Oculomotor stimulus protocol engine (Protocol v2)", () => {
  it("uses 1 compact 30s cycle and 1/2/3/4 repeating 60s cycles covering all 6 blocks", () => {
    const expectedCycles: ReadonlyArray<[number, number, number]> = [
      [30, 1, 30],
      [60, 1, 60],
      [120, 2, 60],
      [180, 3, 60],
      [240, 4, 60],
    ];

    for (const [dur, expectedCount, expectedCycleDur] of expectedCycles) {
      const tl = buildStimulusTimeline(dur);
      expect(tl.totalDurationSec).toBe(dur);
      expect(tl.totalCycles).toBe(expectedCount);
      expect(tl.cycleDurationSec).toBeCloseTo(expectedCycleDur, 5);
      expect(tl.cycles.length).toBe(expectedCount);

      for (const cycle of tl.cycles) {
        const scale = cycle.durationSec / 60;
        expect(cycle.phases.map((p) => p.id)).toEqual([
          "fixation",
          "horizontal_saccades",
          "vertical_saccades",
          "smooth_pursuit",
          "anti_saccade",
          "cooldown",
        ]);
        expect(cycle.phases[0]!.durationSec).toBeCloseTo(6 * scale, 5);
        expect(cycle.phases[1]!.durationSec).toBeCloseTo(14 * scale, 5);
        expect(cycle.phases[2]!.durationSec).toBeCloseTo(12 * scale, 5);
        expect(cycle.phases[3]!.durationSec).toBeCloseTo(14 * scale, 5);
        expect(cycle.phases[4]!.durationSec).toBeCloseTo(11 * scale, 5);
        expect(cycle.phases[5]!.durationSec).toBeCloseTo(3 * scale, 5);

        // Zero discontinuity at cycle boundaries (starts and ends at cyan center 0, 0).
        const startFrame = sampleStimulusFrame(tl, cycle.startSec);
        expect(startFrame).toMatchObject({
          phase: "fixation",
          nx: 0,
          ny: 0,
          cycleIndex: cycle.index + 1,
          totalCycles: expectedCount,
          targetStyle: "cyan",
          antiSaccadeCueActive: false,
        });
        const endFrame = sampleStimulusFrame(tl, cycle.endSec - 0.01);
        expect(endFrame).toMatchObject({
          phase: "cooldown",
          nx: 0,
          ny: 0,
          cycleIndex: cycle.index + 1,
          targetStyle: "cyan",
        });

        // Horizontal & vertical pro-saccades always jump to a distinct target.
        for (const s of cycle.horizontalSteps) {
          expect(s.ny).toBe(0);
          expect(
            Math.abs(s.nx) === 0 || Math.abs(s.nx) === HORIZONTAL_AMPLITUDE,
          ).toBe(true);
        }
        for (let i = 1; i < cycle.horizontalSteps.length; i++) {
          expect(cycle.horizontalSteps[i]!.nx).not.toBe(
            cycle.horizontalSteps[i - 1]!.nx,
          );
        }
        for (const s of cycle.verticalSteps) {
          expect(s.nx).toBe(0);
          expect(
            Math.abs(s.ny) === 0 || Math.abs(s.ny) === VERTICAL_AMPLITUDE,
          ).toBe(true);
        }
        for (let i = 1; i < cycle.verticalSteps.length; i++) {
          expect(cycle.verticalSteps[i]!.ny).not.toBe(
            cycle.verticalSteps[i - 1]!.ny,
          );
        }

        // Anti-saccade leads with center amber cue and alternates center/lateral amber flashes.
        expect(cycle.antiSaccadeSteps[0]).toMatchObject({
          nx: 0,
          ny: 0,
          isCue: true,
        });
        expect(
          cycle.antiSaccadeSteps.some((s) => Math.abs(s.nx) === HORIZONTAL_AMPLITUDE),
        ).toBe(true);
      }

      // Deterministic repeatability across rebuilds.
      expect(buildStimulusTimeline(dur).cycles).toEqual(tl.cycles);
    }

    // Cycle 1 vs Cycle 2 on 120s capture use distinct seeds (anti-anticipation).
    const tl120 = buildStimulusTimeline(120);
    expect(tl120.cycles[0]!.horizontalSteps.map((s) => s.nx)).not.toEqual(
      tl120.cycles[1]!.horizontalSteps.map((s) => s.nx),
    );
    expect(tl120.cycles[0]!.verticalSteps.map((s) => s.ny)).not.toEqual(
      tl120.cycles[1]!.verticalSteps.map((s) => s.ny),
    );
    expect(tl120.cycles[0]!.antiSaccadeSteps.map((s) => s.nx)).not.toEqual(
      tl120.cycles[1]!.antiSaccadeSteps.map((s) => s.nx),
    );

    // Phase label formatting & smooth pursuit continuity on 60s cycle.
    const tl60 = buildStimulusTimeline(60);
    expect(formatStimulusPhaseLabel(sampleStimulusFrame(tl60, 10))).toBe(
      "Horizontal Saccades",
    );
    expect(formatStimulusPhaseLabel(sampleStimulusFrame(tl120, 70))).toBe(
      "Cycle 2/2 · Horizontal Saccades",
    );
    expect(sampleStimulusFrame(tl60, 32).nx).toBeCloseTo(0, 6);
    expect(sampleStimulusFrame(tl60, 39).nx).toBeCloseTo(0, 6);
    expect(sampleStimulusFrame(tl60, 39).ny).toBeCloseTo(0, 6);
    expect(sampleStimulusFrame(tl60, 46)).toMatchObject({
      phase: "anti_saccade",
      label: ANTI_SACCADE_LABEL,
      targetStyle: "amber",
      antiSaccadeCueActive: true,
      nx: 0,
      ny: 0,
    });
    expect(sampleStimulusFrame(tl60, 50)).toMatchObject({
      phase: "anti_saccade",
      targetStyle: "amber",
      antiSaccadeCueActive: false,
    });
    expect(sampleStimulusFrame(tl60, 60)).toMatchObject({
      phase: "cooldown",
      nx: 0,
      ny: 0,
      completed: true,
      progress: 1,
    });
  });

  it("maps the 4.0-second countdown strictly to 3 / 2 / 1 / START", () => {
    expect(PRE_RECORDING_COUNTDOWN_SEC).toBe(4.0);
    expect(getCountdownState(0.0).label).toBe("3");
    expect(getCountdownState(1.2).label).toBe("2");
    expect(getCountdownState(2.5).label).toBe("1");
    expect(getCountdownState(3.1).label).toBe("START");
    expect(getCountdownState(3.99).done).toBe(false);
    expect(getCountdownState(4.0).done).toBe(true);
  });
});

describe("Waveform viewer dynamic scaling, median centering, and crosshair defaults", () => {
  it("computes tight per-channel bounds with 15% headroom and +/-5 uV floor", () => {
    const ch1 = computeVisibleChannelBounds([-25, 0, 25], 0, 3);
    expect(ch1.mid).toBeCloseTo(0, 5);
    expect(ch1.halfSpan).toBeCloseTo(28.75, 5);
    expect(formatAxisUv(ch1.vMax)).toBe("+29 µV");
    expect(formatAxisUv(ch1.vMin)).toBe("-29 µV");

    const ch2 = computeVisibleChannelBounds([-10, 0, 10], 0, 3);
    expect(ch2.halfSpan).toBeCloseTo(11.5, 5);
    expect(formatAxisUv(ch2.vMax)).toBe("+11.5 µV");
    expect(formatAxisUv(ch2.vMin)).toBe("-11.5 µV");

    const flat = computeVisibleChannelBounds([14000, 14000, 14000], 0, 3);
    expect(flat.mid).toBeCloseTo(14000, 5);
    expect(flat.halfSpan).toBe(5);
    expect(formatAxisUv(flat.vMax)).toBe("+14005 µV");
    expect(formatAxisUv(flat.vMin)).toBe("+13995 µV");

    const dc = computeVisibleChannelBounds([13900, 14000, 14100], 0, 3);
    expect(dc.mid).toBeCloseTo(14000, 5);
    expect(dc.halfSpan).toBeCloseTo(115, 5);
    expect(computeVisibleMedian([14000, 14002, 13998, 25000], 0, 4)).toBe(14001);
  });

  it("damps live auto-range quickly on rise and smoothly on settle", () => {
    const initial = stepLiveChannelScale(0, 5, new Float32Array([1000, 1020, 980]), 3, false);
    expect(initial.mid).toBeCloseTo(1000, 5);
    expect(initial.half).toBeCloseTo(23, 5);

    const rise = stepLiveChannelScale(0, 20, new Float32Array([-100, 100]), 2, true);
    expect(rise.half).toBeCloseTo(20 + (115 - 20) * 0.45, 5);

    const settle = stepLiveChannelScale(0, 100, new Float32Array([-10, 10]), 2, true);
    expect(settle.half).toBeCloseTo(100 + (11.5 - 100) * 0.08, 5);
  });

  it("defaults to a 10s window, denoised-first, crosshair cursor, Full button, and isolated scroll classes", () => {
    const n = 250 * 30;
    const raw = Array.from({ length: n }, () => 14000);
    const den = Array.from({ length: n }, (_, i) => Math.sin(i / 10) * 25);
    const html = renderToStaticMarkup(
      createElement(FullSessionWaveformViewer, {
        hEogRaw: raw,
        vEogRaw: raw,
        hEogDenoised: den,
        vEogDenoised: den,
        sampleRateSps: 250,
      }),
    );
    expect(html).toContain("00:00.000 – 00:10.000 / 00:30.000");
    expect(html).toContain("cursor-crosshair");
    expect(html).not.toContain("cursor-grab");
    expect(html).toContain("overscroll-contain touch-none select-none");
    expect(html).toContain('aria-label="Show full recording"');
  });
});

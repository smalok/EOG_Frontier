/**
 * Pure, deterministic clinical oculomotor stimulus protocol engine (Protocol v2).
 *
 * Uses modular repeating 60-second clinical cycles (1/2/3/4 cycles for
 * 60/120/180/240 s) and 1 compact half-scale 30-second cycle so every capture
 * covers all 5 surface-EOG biomarkers without fatigue or stretching.
 *
 * Strictly zero randomness, zero external media, zero acuity/blur tasks, and
 * continuous (0, 0) target positions across every cycle boundary.
 */

export const PRE_RECORDING_COUNTDOWN_SEC = 4.0;
export const COMPLETION_HOLD_SEC = 1.2;

export type StimulusPhaseId =
  | "fixation"
  | "horizontal_saccades"
  | "vertical_saccades"
  | "smooth_pursuit"
  | "anti_saccade"
  | "cooldown";

export type StimulusTargetStyle = "cyan" | "amber";

export interface SaccadeStep {
  startSec: number;
  endSec: number;
  /** Offset from viewport center as fraction of viewport width (x) or height (y). */
  nx: number;
  ny: number;
  isCue?: boolean;
}

export interface PhaseWindow {
  id: StimulusPhaseId;
  label: string;
  targetStyle: StimulusTargetStyle;
  startSec: number;
  endSec: number;
  durationSec: number;
}

export interface StimulusCycle {
  /** 0-based index internally; exposed as 1-based `cycleIndex` on StimulusFrame. */
  index: number;
  startSec: number;
  endSec: number;
  durationSec: number;
  phases: PhaseWindow[];
  horizontalSteps: SaccadeStep[];
  verticalSteps: SaccadeStep[];
  antiSaccadeSteps: SaccadeStep[];
  antiSaccadeCueEndSec: number;
  pursuitHorizontalCycles: number;
  pursuitVerticalCycles: number;
}

export interface StimulusTimeline {
  totalDurationSec: number;
  cycleDurationSec: number;
  totalCycles: number;
  cycles: StimulusCycle[];
}

export interface StimulusFrame {
  phase: StimulusPhaseId;
  label: string;
  /** Normalized horizontal offset from viewport center (-0.38 .. +0.38 of width). */
  nx: number;
  /** Normalized vertical offset from viewport center (-0.35 .. +0.35 of height). */
  ny: number;
  /** Overall recording progress in [0, 1]. */
  progress: number;
  /** Whether the cue is complete (elapsed >= totalDurationSec). */
  completed: boolean;
  /** 1-based active cycle index (1 .. totalCycles). */
  cycleIndex: number;
  totalCycles: number;
  targetStyle: StimulusTargetStyle;
  /** True during the center transition cue at the start of each Anti-Saccade block. */
  antiSaccadeCueActive: boolean;
}

export interface CountdownState {
  /** 0..3 integer beat index (`0->"3"`, `1->"2"`, `2->"1"`, `3->"START"`). */
  beatIndex: number;
  label: "3" | "2" | "1" | "START";
  progress: number;
  done: boolean;
}

export const HORIZONTAL_AMPLITUDE = 0.38;
export const VERTICAL_AMPLITUDE = 0.35;

export const BASE_CYCLE_SEC = 60.0;
const PRO_MIN_HOLD_SEC = 1.4;
const PRO_MAX_HOLD_SEC = 2.1;
const ANTI_CUE_BASE_SEC = 1.5;
const ANTI_CENTER_MIN_SEC = 0.65;
const ANTI_CENTER_MAX_SEC = 0.85;
const ANTI_PERIPH_MIN_SEC = 1.0;
const ANTI_PERIPH_MAX_SEC = 1.25;

export const ANTI_SACCADE_LABEL =
  "Anti-Saccade · Look OPPOSITE to the amber dot";

/** Exact 60.0-second clinical cycle breakdown. */
const BASE_PHASE_SPEC: ReadonlyArray<{
  id: StimulusPhaseId;
  label: string;
  targetStyle: StimulusTargetStyle;
  baseSeconds: number;
}> = [
  { id: "fixation", label: "Fixation", targetStyle: "cyan", baseSeconds: 6.0 },
  {
    id: "horizontal_saccades",
    label: "Horizontal Saccades",
    targetStyle: "cyan",
    baseSeconds: 14.0,
  },
  {
    id: "vertical_saccades",
    label: "Vertical Saccades",
    targetStyle: "cyan",
    baseSeconds: 12.0,
  },
  {
    id: "smooth_pursuit",
    label: "Smooth Pursuit",
    targetStyle: "cyan",
    baseSeconds: 14.0,
  },
  {
    id: "anti_saccade",
    label: ANTI_SACCADE_LABEL,
    targetStyle: "amber",
    baseSeconds: 11.0,
  },
  { id: "cooldown", label: "Fixation", targetStyle: "cyan", baseSeconds: 3.0 },
];

/** Deterministic mulberry32 PRNG so every cycle & duration is 100% reproducible. */
function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildProSaccadeSteps(
  phaseStart: number,
  phaseDuration: number,
  amplitude: number,
  axis: "x" | "y",
  seed: number,
): SaccadeStep[] {
  const rng = createSeededRng(seed);
  const steps: SaccadeStep[] = [];
  const positions = [-1, 0, 1] as const;

  let cursor = 0;
  let currentPos: -1 | 0 | 1 = 0;

  while (cursor < phaseDuration - 1e-6) {
    const remaining = phaseDuration - cursor;
    let hold: number;
    if (remaining <= PRO_MAX_HOLD_SEC) {
      hold = remaining;
    } else if (remaining < PRO_MIN_HOLD_SEC * 2) {
      hold = remaining / 2;
    } else {
      hold = PRO_MIN_HOLD_SEC + rng() * (PRO_MAX_HOLD_SEC - PRO_MIN_HOLD_SEC);
    }

    // Always jump to a distinct target so every step elicits a crisp saccade.
    const candidates = positions.filter((p) => p !== currentPos);
    const nextPos = candidates[Math.floor(rng() * candidates.length)] ?? 0;
    currentPos = nextPos;

    const endCursor = Math.min(phaseDuration, cursor + hold);
    const offset = currentPos * amplitude;
    steps.push({
      startSec: phaseStart + cursor,
      endSec: phaseStart + endCursor,
      nx: axis === "x" ? offset : 0,
      ny: axis === "y" ? offset : 0,
    });
    cursor = endCursor;
  }

  return steps;
}

function buildAntiSaccadeSteps(
  phaseStart: number,
  phaseDuration: number,
  cueDuration: number,
  seed: number,
): SaccadeStep[] {
  const rng = createSeededRng(seed);
  const steps: SaccadeStep[] = [];

  // Lead-in center amber cue so the subject shifts into inhibitory-control mode cleanly.
  const clampedCue = Math.min(phaseDuration, cueDuration);
  steps.push({
    startSec: phaseStart,
    endSec: phaseStart + clampedCue,
    nx: 0,
    ny: 0,
    isCue: true,
  });

  let cursor = clampedCue;
  let lastSide: -1 | 1 | null = null;
  let sameSideRun = 0;

  while (cursor < phaseDuration - 1e-6) {
    // 1. Brief center fixation before lateral flash.
    const centerRem = phaseDuration - cursor;
    if (centerRem <= 0.35) {
      steps.push({
        startSec: phaseStart + cursor,
        endSec: phaseStart + phaseDuration,
        nx: 0,
        ny: 0,
      });
      break;
    }
    const centerHold = Math.min(
      centerRem,
      ANTI_CENTER_MIN_SEC +
        rng() * (ANTI_CENTER_MAX_SEC - ANTI_CENTER_MIN_SEC),
    );
    steps.push({
      startSec: phaseStart + cursor,
      endSec: phaseStart + cursor + centerHold,
      nx: 0,
      ny: 0,
    });
    cursor += centerHold;

    if (cursor >= phaseDuration - 1e-6) break;

    // 2. Peripheral amber stimulus (avoid long predictable repeats of the same side).
    const periphRem = phaseDuration - cursor;
    const periphHold =
      periphRem <= ANTI_PERIPH_MAX_SEC
        ? periphRem
        : ANTI_PERIPH_MIN_SEC +
          rng() * (ANTI_PERIPH_MAX_SEC - ANTI_PERIPH_MIN_SEC);

    let side: -1 | 1 = rng() < 0.5 ? -1 : 1;
    if (lastSide === side && sameSideRun >= 2) {
      side = side === -1 ? 1 : -1;
    }
    if (lastSide === side) {
      sameSideRun += 1;
    } else {
      lastSide = side;
      sameSideRun = 1;
    }

    const endCursor = Math.min(phaseDuration, cursor + periphHold);
    steps.push({
      startSec: phaseStart + cursor,
      endSec: phaseStart + endCursor,
      nx: side * HORIZONTAL_AMPLITUDE,
      ny: 0,
    });
    cursor = endCursor;
  }

  return steps;
}

export function buildStimulusTimeline(durationSec: number): StimulusTimeline {
  const safeDuration = Math.max(10, durationSec);
  const totalCycles =
    safeDuration >= BASE_CYCLE_SEC
      ? Math.max(1, Math.round(safeDuration / BASE_CYCLE_SEC))
      : 1;
  const cycleDurationSec = safeDuration / totalCycles;
  const scale = cycleDurationSec / BASE_CYCLE_SEC;
  const durationSeedTag = Math.round(safeDuration);

  const cycles: StimulusCycle[] = [];

  for (let c = 0; c < totalCycles; c++) {
    const cycleStart = c * cycleDurationSec;
    const cycleEnd =
      c === totalCycles - 1 ? safeDuration : (c + 1) * cycleDurationSec;
    const phases: PhaseWindow[] = [];
    let cursor = cycleStart;

    BASE_PHASE_SPEC.forEach((spec, idx) => {
      const isLast = idx === BASE_PHASE_SPEC.length - 1;
      const dur = isLast ? cycleEnd - cursor : spec.baseSeconds * scale;
      phases.push({
        id: spec.id,
        label: spec.label,
        targetStyle: spec.targetStyle,
        startSec: cursor,
        endSec: cursor + dur,
        durationSec: dur,
      });
      cursor += dur;
    });

    const hPhase = phases[1]!;
    const vPhase = phases[2]!;
    const pPhase = phases[3]!;
    const antiPhase = phases[4]!;
    const halfPursuit = pPhase.durationSec / 2;

    // Integer cycles nearest ~0.25 Hz (H) and ~0.22 Hz (V) guarantee smooth (0, 0) start/end.
    const pursuitHorizontalCycles = Math.max(1, Math.round(0.25 * halfPursuit));
    const pursuitVerticalCycles = Math.max(1, Math.round(0.22 * halfPursuit));

    // Anti-saccade transition cue: exact 1.5 s on 60 s+ cycles, proportionally scaled on 30 s.
    const antiCueDuration = ANTI_CUE_BASE_SEC * scale;
    const cycleSeedBase =
      (Math.imul(c + 1, 0x9e3779b1) ^
        Math.imul(durationSeedTag + 17, 0x85ebca6b)) >>>
      0;

    cycles.push({
      index: c,
      startSec: cycleStart,
      endSec: cycleEnd,
      durationSec: cycleEnd - cycleStart,
      phases,
      horizontalSteps: buildProSaccadeSteps(
        hPhase.startSec,
        hPhase.durationSec,
        HORIZONTAL_AMPLITUDE,
        "x",
        (cycleSeedBase ^ 0x454f4701) >>> 0,
      ),
      verticalSteps: buildProSaccadeSteps(
        vPhase.startSec,
        vPhase.durationSec,
        VERTICAL_AMPLITUDE,
        "y",
        (cycleSeedBase ^ 0x454f47a2) >>> 0,
      ),
      antiSaccadeSteps: buildAntiSaccadeSteps(
        antiPhase.startSec,
        antiPhase.durationSec,
        antiCueDuration,
        (cycleSeedBase ^ 0x454f47f3) >>> 0,
      ),
      antiSaccadeCueEndSec: antiPhase.startSec + antiCueDuration,
      pursuitHorizontalCycles,
      pursuitVerticalCycles,
    });
  }

  return {
    totalDurationSec: safeDuration,
    cycleDurationSec,
    totalCycles,
    cycles,
  };
}

function lookupStep(
  steps: SaccadeStep[],
  tSec: number,
): { nx: number; ny: number; isCue: boolean } {
  if (steps.length === 0) return { nx: 0, ny: 0, isCue: false };
  for (let i = 0; i < steps.length; i++) {
    const step = steps[i]!;
    if (tSec < step.endSec) {
      return { nx: step.nx, ny: step.ny, isCue: Boolean(step.isCue) };
    }
  }
  const last = steps[steps.length - 1]!;
  return { nx: last.nx, ny: last.ny, isCue: Boolean(last.isCue) };
}

export function formatStimulusPhaseLabel(frame: StimulusFrame): string {
  if (frame.totalCycles > 1) {
    return `Cycle ${frame.cycleIndex}/${frame.totalCycles} · ${frame.label}`;
  }
  return frame.label;
}

export function sampleStimulusFrame(
  timeline: StimulusTimeline,
  elapsedSec: number,
): StimulusFrame {
  const total = timeline.totalDurationSec;
  const clamped = Math.max(0, Math.min(total, elapsedSec));
  const progress = total > 0 ? clamped / total : 1;
  const completed = elapsedSec >= total;

  let activeCycle = timeline.cycles[timeline.cycles.length - 1]!;
  for (const cycle of timeline.cycles) {
    if (clamped < cycle.endSec) {
      activeCycle = cycle;
      break;
    }
  }

  let activePhase = activeCycle.phases[activeCycle.phases.length - 1]!;
  for (const p of activeCycle.phases) {
    if (clamped < p.endSec) {
      activePhase = p;
      break;
    }
  }

  let nx = 0;
  let ny = 0;
  let antiSaccadeCueActive = false;

  if (activePhase.id === "horizontal_saccades") {
    const pt = lookupStep(activeCycle.horizontalSteps, clamped);
    nx = pt.nx;
    ny = pt.ny;
  } else if (activePhase.id === "vertical_saccades") {
    const pt = lookupStep(activeCycle.verticalSteps, clamped);
    nx = pt.nx;
    ny = pt.ny;
  } else if (activePhase.id === "anti_saccade") {
    const pt = lookupStep(activeCycle.antiSaccadeSteps, clamped);
    nx = pt.nx;
    ny = pt.ny;
    antiSaccadeCueActive = pt.isCue || clamped < activeCycle.antiSaccadeCueEndSec;
  } else if (activePhase.id === "smooth_pursuit") {
    const localT = clamped - activePhase.startSec;
    const half = activePhase.durationSec / 2;
    if (localT < half) {
      const frac = half > 0 ? localT / half : 0;
      nx =
        HORIZONTAL_AMPLITUDE *
        Math.sin(2 * Math.PI * activeCycle.pursuitHorizontalCycles * frac);
      ny = 0;
    } else {
      const frac = half > 0 ? (localT - half) / half : 0;
      nx = 0;
      ny =
        VERTICAL_AMPLITUDE *
        Math.sin(2 * Math.PI * activeCycle.pursuitVerticalCycles * frac);
    }
  }

  return {
    phase: activePhase.id,
    label: activePhase.label,
    nx,
    ny,
    progress,
    completed,
    cycleIndex: activeCycle.index + 1,
    totalCycles: timeline.totalCycles,
    targetStyle: activePhase.targetStyle,
    antiSaccadeCueActive,
  };
}

export function getCountdownState(elapsedSec: number): CountdownState {
  const clamped = Math.max(0, elapsedSec);
  const done = clamped >= PRE_RECORDING_COUNTDOWN_SEC;
  const progress = Math.min(1, clamped / PRE_RECORDING_COUNTDOWN_SEC);
  const rawBeat = Math.min(3, Math.floor(clamped));
  const labels = ["3", "2", "1", "START"] as const;
  return {
    beatIndex: rawBeat,
    label: labels[rawBeat] ?? "START",
    progress,
    done,
  };
}

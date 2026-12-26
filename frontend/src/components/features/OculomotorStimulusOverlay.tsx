"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { CheckCircle2, Minimize2, X } from "lucide-react";
import {
  ANTI_SACCADE_LABEL,
  COMPLETION_HOLD_SEC,
  PRE_RECORDING_COUNTDOWN_SEC,
  buildStimulusTimeline,
  formatStimulusPhaseLabel,
  getCountdownState,
  sampleStimulusFrame,
  type StimulusTargetStyle,
} from "@/lib/stimulusProtocol";

export type StimulusOverlayPhase =
  | "closed"
  | "countdown"
  | "starting"
  | "tracking"
  | "complete";

interface OculomotorStimulusOverlayProps {
  phase: StimulusOverlayPhase;
  durationSec: number;
  initialElapsedSec: number;
  audioCueEnabled: boolean;
  onCountdownComplete: () => void;
  onCancelCountdown: () => void;
  onMinimize: () => void;
  onDurationReached: () => void;
  onCloseComplete: () => void;
}

let sharedAudioCtx: AudioContext | null = null;

function getOrCreateAudioContext(): AudioContext | null {
  if (typeof window === "undefined") return null;
  try {
    const AudioCtor =
      window.AudioContext ??
      (window as unknown as { webkitAudioContext?: typeof AudioContext })
        .webkitAudioContext;
    if (!AudioCtor) return null;
    if (!sharedAudioCtx || sharedAudioCtx.state === "closed") {
      sharedAudioCtx = new AudioCtor();
    }
    return sharedAudioCtx;
  } catch {
    return null;
  }
}

/** Call inside the user-gesture click handler so browsers unlock Web Audio safely. */
export function unlockStimulusAudio(): void {
  const ctx = getOrCreateAudioContext();
  if (!ctx) return;
  try {
    if (ctx.state === "suspended") {
      void ctx.resume().catch(() => undefined);
    }
  } catch {
    // Ignore restricted autoplay contexts silently.
  }
}

function playStimulusChime(
  kind: "tick" | "start" | "complete",
  enabled: boolean,
): void {
  if (!enabled) return;
  const ctx = getOrCreateAudioContext();
  if (!ctx) return;
  try {
    if (ctx.state === "suspended") {
      void ctx.resume().catch(() => undefined);
    }
    const now = ctx.currentTime;
    const playTone = (
      freq: number,
      offset: number,
      duration: number,
      peakGain: number,
    ) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, now + offset);
      gain.gain.setValueAtTime(0.0001, now + offset);
      gain.gain.linearRampToValueAtTime(peakGain, now + offset + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + offset + duration);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(now + offset);
      osc.stop(now + offset + duration + 0.02);
    };

    if (kind === "tick") {
      playTone(440, 0, 0.16, 0.05);
    } else if (kind === "start") {
      playTone(659.25, 0, 0.28, 0.065);
    } else {
      playTone(523.25, 0, 0.22, 0.055);
      playTone(659.25, 0.14, 0.3, 0.065);
    }
  } catch {
    // Audio cue is optional and must never disrupt EOG capture.
  }
}

export async function tryEnterStimulusFullscreen(): Promise<boolean> {
  if (typeof document === "undefined") return false;
  const el = document.documentElement;
  if (!el.requestFullscreen || document.fullscreenElement) {
    return Boolean(document.fullscreenElement);
  }
  try {
    await el.requestFullscreen();
    return true;
  } catch {
    return false;
  }
}

export async function tryExitStimulusFullscreen(): Promise<void> {
  if (typeof document === "undefined") return;
  if (!document.fullscreenElement || !document.exitFullscreen) return;
  try {
    await document.exitFullscreen();
  } catch {
    // Silent fallback when fullscreen already exited or blocked.
  }
}

function drawBullseye(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  style: StimulusTargetStyle,
): void {
  const isAmber = style === "amber";

  // Soft low-glare radial comfort halo (no flashing/neon bloom).
  const halo = ctx.createRadialGradient(x, y, 4, x, y, 26);
  halo.addColorStop(
    0,
    isAmber ? "rgba(245, 158, 11, 0.20)" : "rgba(56, 189, 248, 0.18)",
  );
  halo.addColorStop(
    1,
    isAmber ? "rgba(245, 158, 11, 0)" : "rgba(56, 189, 248, 0)",
  );
  ctx.fillStyle = halo;
  ctx.beginPath();
  ctx.arc(x, y, 26, 0, Math.PI * 2);
  ctx.fill();

  // Subtle concentric outer ring.
  ctx.strokeStyle = isAmber
    ? "rgba(245, 158, 11, 0.56)"
    : "rgba(56, 189, 248, 0.48)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(x, y, 16, 0, Math.PI * 2);
  ctx.stroke();

  // Crisp inner fixation dot (cyan = follow, amber = look opposite).
  ctx.fillStyle = isAmber ? "#F59E0B" : "#38BDF8";
  ctx.beginPath();
  ctx.arc(x, y, 8, 0, Math.PI * 2);
  ctx.fill();

  // Soft high-contrast center fixation point.
  ctx.fillStyle = isAmber ? "#FEF3C7" : "#F8FAFC";
  ctx.beginPath();
  ctx.arc(x, y, 2.6, 0, Math.PI * 2);
  ctx.fill();
}

/**
 * In-page full-screen oculomotor stimulus overlay (`fixed inset-0 z-50`).
 * Never unmounts LiveMonitorView, never opens a pop-up window, and uses a
 * dedicated wall-clock requestAnimationFrame canvas with zero external media.
 */
export function OculomotorStimulusOverlay({
  phase,
  durationSec,
  initialElapsedSec,
  audioCueEnabled,
  onCountdownComplete,
  onCancelCountdown,
  onMinimize,
  onDurationReached,
  onCloseComplete,
}: OculomotorStimulusOverlayProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const progressFillRef = useRef<HTMLDivElement | null>(null);
  const phaseLabelRef = useRef<HTMLSpanElement | null>(null);
  const antiCueHintRef = useRef<HTMLDivElement | null>(null);
  const [countdownLabel, setCountdownLabel] = useState<"3" | "2" | "1" | "START">("3");

  const onCountdownCompleteRef = useRef(onCountdownComplete);
  const onCancelCountdownRef = useRef(onCancelCountdown);
  const onMinimizeRef = useRef(onMinimize);
  const onDurationReachedRef = useRef(onDurationReached);
  const onCloseCompleteRef = useRef(onCloseComplete);
  const audioCueRef = useRef(audioCueEnabled);
  const wasFullscreenRef = useRef(false);

  useEffect(() => {
    onCountdownCompleteRef.current = onCountdownComplete;
    onCancelCountdownRef.current = onCancelCountdown;
    onMinimizeRef.current = onMinimize;
    onDurationReachedRef.current = onDurationReached;
    onCloseCompleteRef.current = onCloseComplete;
    audioCueRef.current = audioCueEnabled;
  }, [
    onCountdownComplete,
    onCancelCountdown,
    onMinimize,
    onDurationReached,
    onCloseComplete,
    audioCueEnabled,
  ]);

  const timeline = useMemo(
    () => buildStimulusTimeline(durationSec),
    [durationSec],
  );
  const initialFrame = useMemo(
    () => sampleStimulusFrame(timeline, initialElapsedSec),
    [timeline, initialElapsedSec],
  );
  const initialPhaseLabel = formatStimulusPhaseLabel(initialFrame);

  // Track Escape key AND browser fullscreen exit (Chrome often consumes Escape on fullscreen).
  useEffect(() => {
    if (phase === "closed") {
      wasFullscreenRef.current = false;
      return;
    }

    if (typeof document !== "undefined" && document.fullscreenElement) {
      wasFullscreenRef.current = true;
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      if (phase === "countdown") {
        onCancelCountdownRef.current();
      } else if (phase === "complete") {
        onCloseCompleteRef.current();
      } else {
        onMinimizeRef.current();
      }
    };

    const onFullscreenChange = () => {
      const isFs = Boolean(document.fullscreenElement);
      if (isFs) {
        wasFullscreenRef.current = true;
        return;
      }
      if (wasFullscreenRef.current) {
        wasFullscreenRef.current = false;
        if (phase === "countdown") {
          onCancelCountdownRef.current();
        } else if (phase === "tracking" || phase === "starting") {
          onMinimizeRef.current();
        }
      }
    };

    window.addEventListener("keydown", onKeyDown);
    document.addEventListener("fullscreenchange", onFullscreenChange);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      document.removeEventListener("fullscreenchange", onFullscreenChange);
    };
  }, [phase]);

  // 4.0-second calm preparation countdown before starting the backend recording.
  useEffect(() => {
    if (phase !== "countdown") return;
    let rafId = 0;
    let completed = false;
    let lastBeat = -1;
    const startMs = performance.now();

    const step = (nowMs: number) => {
      const elapsedSec = (nowMs - startMs) / 1000;
      const state = getCountdownState(elapsedSec);
      if (state.beatIndex !== lastBeat) {
        lastBeat = state.beatIndex;
        setCountdownLabel(state.label);
        playStimulusChime(
          state.label === "START" ? "start" : "tick",
          audioCueRef.current,
        );
      }
      if (progressFillRef.current) {
        progressFillRef.current.style.transform = `scaleX(${state.progress.toFixed(4)})`;
      }
      if (elapsedSec >= PRE_RECORDING_COUNTDOWN_SEC) {
        if (!completed) {
          completed = true;
          onCountdownCompleteRef.current();
        }
        return;
      }
      rafId = window.requestAnimationFrame(step);
    };

    rafId = window.requestAnimationFrame(step);
    return () => window.cancelAnimationFrame(rafId);
  }, [phase]);

  // Completion confirmation hold (1.2 s) + soft chime + auto-close.
  useEffect(() => {
    if (phase !== "complete") return;
    playStimulusChime("complete", audioCueRef.current);
    const timer = window.setTimeout(() => {
      onCloseCompleteRef.current();
    }, COMPLETION_HOLD_SEC * 1000);
    return () => window.clearTimeout(timer);
  }, [phase]);

  // Dedicated 60 FPS requestAnimationFrame canvas loop driven by performance.now().
  useEffect(() => {
    if (phase === "closed") return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let rafId = 0;
    let width = 0;
    let height = 0;
    let dpr = 1;
    let durationSignaled = false;
    let lastPhaseLabel = initialPhaseLabel;
    let lastAntiCueActive = initialFrame.antiSaccadeCueActive;
    const trackStartMs = performance.now() - Math.max(0, initialElapsedSec) * 1000;

    const resize = () => {
      dpr = Math.min(2, window.devicePixelRatio || 1);
      width = window.innerWidth;
      height = window.innerHeight;
      const targetW = Math.max(1, Math.round(width * dpr));
      const targetH = Math.max(1, Math.round(height * dpr));
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    window.addEventListener("resize", resize);

    const renderFrame = (nowMs: number) => {
      ctx.fillStyle = "#121417";
      ctx.fillRect(0, 0, width, height);

      if (phase === "tracking") {
        const elapsedSec = Math.max(0, (nowMs - trackStartMs) / 1000);
        const frame = sampleStimulusFrame(timeline, elapsedSec);
        const cx = width * 0.5 + frame.nx * width;
        const cy = height * 0.5 + frame.ny * height;
        drawBullseye(ctx, cx, cy, frame.targetStyle);

        const nextLabel = formatStimulusPhaseLabel(frame);
        if (phaseLabelRef.current && nextLabel !== lastPhaseLabel) {
          lastPhaseLabel = nextLabel;
          phaseLabelRef.current.textContent = nextLabel;
        }
        if (
          antiCueHintRef.current &&
          frame.antiSaccadeCueActive !== lastAntiCueActive
        ) {
          lastAntiCueActive = frame.antiSaccadeCueActive;
          antiCueHintRef.current.style.opacity = frame.antiSaccadeCueActive
            ? "1"
            : "0";
        }
        if (progressFillRef.current) {
          progressFillRef.current.style.transform = `scaleX(${frame.progress.toFixed(4)})`;
        }
        if (frame.completed && !durationSignaled) {
          durationSignaled = true;
          onDurationReachedRef.current();
          return;
        }
        rafId = window.requestAnimationFrame(renderFrame);
        return;
      }

      if (phase === "countdown" || phase === "starting") {
        drawBullseye(ctx, width * 0.5, height * 0.5, "cyan");
        rafId = window.requestAnimationFrame(renderFrame);
        return;
      }

      // Completion screen keeps dark matte background static (zero wasted frames).
      if (progressFillRef.current) {
        progressFillRef.current.style.transform = "scaleX(1)";
      }
    };

    rafId = window.requestAnimationFrame(renderFrame);
    return () => {
      window.cancelAnimationFrame(rafId);
      window.removeEventListener("resize", resize);
    };
  }, [
    phase,
    timeline,
    initialElapsedSec,
    initialPhaseLabel,
    initialFrame.antiSaccadeCueActive,
  ]);

  if (phase === "closed") return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Guided oculomotor visual stimulus overlay"
      data-stimulus-phase={phase}
      className="fixed inset-0 z-50 overflow-hidden bg-[#121417] select-none print:hidden"
    >
      <canvas
        ref={canvasRef}
        className="block h-full w-full"
        aria-label="Oculomotor fixation and tracking target canvas"
      />

      {/* Faint top-left phase indicator (ultra-low distraction during active tracking) */}
      {phase === "tracking" ? (
        <div className="pointer-events-none absolute top-4 left-5">
          <span
            ref={phaseLabelRef}
            data-testid="stimulus-phase-label"
            className="text-xs font-medium tracking-normal text-[#94A3B8]/45"
          >
            {initialPhaseLabel}
          </span>
        </div>
      ) : null}

      {/* Brief calm transition hint strictly during the 1.5 s Anti-Saccade amber center cue */}
      {phase === "tracking" ? (
        <div
          ref={antiCueHintRef}
          data-testid="stimulus-antisaccade-hint"
          aria-live="polite"
          className="pointer-events-none fixed inset-x-0 top-[34%] flex justify-center px-6 text-center transition-opacity duration-200"
          style={{ opacity: initialFrame.antiSaccadeCueActive ? 1 : 0 }}
        >
          <span className="text-sm font-medium tracking-normal text-[#FCD34D]/85">
            {ANTI_SACCADE_LABEL}
          </span>
        </div>
      ) : null}

      {/* Top-right safe escape hatch (never aborts active recording) */}
      <div className="absolute top-3.5 right-4">
        {phase === "countdown" ? (
          <button
            type="button"
            onClick={onCancelCountdown}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-white/10 bg-white/[0.03] px-3 text-xs text-[#94A3B8]/80 transition-colors hover:border-white/20 hover:bg-white/[0.07] hover:text-[#F8FAFC]"
          >
            <X size={13} strokeWidth={1.5} />
            Cancel
          </button>
        ) : phase === "tracking" || phase === "starting" ? (
          <button
            type="button"
            onClick={onMinimize}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-white/[0.08] bg-white/[0.02] px-3 text-xs text-[#94A3B8]/55 transition-colors hover:border-white/20 hover:bg-white/[0.06] hover:text-[#E2E8F0]"
          >
            <Minimize2 size={13} strokeWidth={1.5} />
            Minimize / Hide Stimulus
          </button>
        ) : null}
      </div>

      {/* Calm 4-second preparation countdown text */}
      {phase === "countdown" ? (
        <div className="pointer-events-none fixed inset-x-0 top-[24%] flex flex-col items-center gap-4 px-6 text-center">
          <p className="text-sm font-medium tracking-normal text-[#CBD5E1]/90 sm:text-base">
            Keep your head still · Move ONLY your eyes · Cyan = Follow · Amber =
            Look Opposite
          </p>
          <div
            data-testid="stimulus-countdown-label"
            className="font-mono text-5xl font-medium tracking-tight text-[#F8FAFC]/95 tabular-nums sm:text-6xl"
          >
            {countdownLabel}
          </div>
        </div>
      ) : null}

      {/* Brief calm hold when handing off right at t = 0.0 s */}
      {phase === "starting" ? (
        <div className="pointer-events-none fixed inset-x-0 top-[28%] flex justify-center px-6 text-center">
          <span className="text-sm font-medium text-[#CBD5E1]/75">
            Starting capture...
          </span>
        </div>
      ) : null}

      {/* Calm 1.2 s auto-completion confirmation */}
      {phase === "complete" ? (
        <div className="pointer-events-none fixed inset-0 flex flex-col items-center justify-center gap-3 px-6 text-center">
          <CheckCircle2
            size={34}
            strokeWidth={1.5}
            className="text-[#38BDF8]/85"
          />
          <h2 className="text-xl font-medium tracking-tight text-[#F8FAFC]">
            Recording Complete
          </h2>
          <p className="text-xs text-[#94A3B8]/80">
            Returning to dashboard — ready for analysis
          </p>
        </div>
      ) : null}

      {/* Ultra-dim 2px hairline progress bar along bottom edge */}
      {phase !== "complete" ? (
        <div
          aria-hidden="true"
          className="pointer-events-none fixed inset-x-0 bottom-0 h-[2px] bg-white/[0.06]"
        >
          <div
            ref={progressFillRef}
            className="h-full w-full origin-left bg-[#38BDF8]/35"
            style={{ transform: "scaleX(0)" }}
          />
        </div>
      ) : null}
    </div>
  );
}

"use client";

import { useEffect, useRef, type MutableRefObject } from "react";

export type YScaleMode = "auto" | "250uv" | "2mv";

/**
 * Allocation-free circular Float32Array buffer for smooth 60 FPS raw EOG plotting.
 * Decouples 20–25 Hz WebSocket raw chunk ingestion from React/Redux re-renders.
 */
export class RawOscilloscopeBuffer {
  readonly capacity: number;
  readonly h: Float32Array;
  readonly v: Float32Array;
  writeIdx = 0;
  count = 0;
  sampleRateSps = 250;
  lastLeadOffOk = true;
  totalSamplesReceived = 0;

  constructor(capacity = 2500) {
    this.capacity = capacity;
    this.h = new Float32Array(capacity);
    this.v = new Float32Array(capacity);
  }

  push(
    hChunk: number[],
    vChunk: number[],
    leadOffOk: boolean,
    sampleRateSps?: number,
  ): void {
    const n = Math.min(hChunk.length, vChunk.length);
    if (n <= 0) return;
    if (sampleRateSps && sampleRateSps > 0) {
      this.sampleRateSps = sampleRateSps;
    }
    this.lastLeadOffOk = leadOffOk;
    for (let i = 0; i < n; i++) {
      this.h[this.writeIdx] = hChunk[i] ?? 0;
      this.v[this.writeIdx] = vChunk[i] ?? 0;
      this.writeIdx = (this.writeIdx + 1) % this.capacity;
    }
    this.count = Math.min(this.capacity, this.count + n);
    this.totalSamplesReceived += n;
  }

  clear(): void {
    this.writeIdx = 0;
    this.count = 0;
    this.totalSamplesReceived = 0;
    this.lastLeadOffOk = true;
    this.h.fill(0);
    this.v.fill(0);
  }

  /** Extract the newest `maxSamples` ordered oldest -> newest into target arrays. */
  copyWindow(
    maxSamples: number,
    outH: Float32Array,
    outV: Float32Array,
  ): number {
    const take = Math.min(this.count, maxSamples, outH.length, outV.length);
    if (take <= 0) return 0;
    const start = (this.writeIdx - take + this.capacity) % this.capacity;
    for (let i = 0; i < take; i++) {
      const idx = (start + i) % this.capacity;
      outH[i] = this.h[idx] ?? 0;
      outV[i] = this.v[idx] ?? 0;
    }
    return take;
  }
}

interface WaveformCanvasProps {
  bufferRef: MutableRefObject<RawOscilloscopeBuffer>;
  windowSec: 5 | 10;
  yScaleMode: YScaleMode;
  paused: boolean;
  occluded?: boolean;
  isLive?: boolean;
  emptyMessage?: string;
}

const MIN_LIVE_HALF_SPAN_UV = 5;
const LIVE_HEADROOM_FACTOR = 1.15;

export interface LiveDampedScale {
  ch1Mid: number;
  ch1Half: number;
  ch2Mid: number;
  ch2Half: number;
  initialized: boolean;
}

export function stepLiveChannelScale(
  curMid: number,
  curHalf: number,
  arr: Float32Array,
  count: number,
  initialized: boolean,
): { mid: number; half: number } {
  let vMin = Infinity;
  let vMax = -Infinity;
  for (let i = 0; i < count; i++) {
    const val = arr[i] ?? 0;
    if (val < vMin) vMin = val;
    if (val > vMax) vMax = val;
  }
  if (!Number.isFinite(vMin) || !Number.isFinite(vMax)) {
    return { mid: 0, half: MIN_LIVE_HALF_SPAN_UV };
  }
  const targetMid = (vMin + vMax) * 0.5;
  const targetHalf = Math.max(
    MIN_LIVE_HALF_SPAN_UV,
    (vMax - vMin) * 0.5 * LIVE_HEADROOM_FACTOR,
  );
  if (!initialized) {
    return { mid: targetMid, half: targetHalf };
  }
  const alphaHalf = targetHalf > curHalf ? 0.45 : 0.08;
  const alphaMid = Math.abs(targetMid - curMid) > curHalf * 0.25 ? 0.35 : 0.12;
  return {
    mid: curMid + (targetMid - curMid) * alphaMid,
    half: curHalf + (targetHalf - curHalf) * alphaHalf,
  };
}

function formatLiveAxisUv(value: number): string {
  const normalized = Math.abs(value) < 0.05 ? 0 : value;
  if (Math.abs(normalized) < 20) {
    const sign = normalized > 0 ? "+" : "";
    return `${sign}${normalized.toFixed(1)} µV`;
  }
  const rounded = Math.round(normalized);
  const sign = rounded > 0 ? "+" : "";
  return `${sign}${rounded} µV`;
}

/**
 * Pure-raw 60 FPS scrolling ring-buffer oscilloscope.
 * Renders exact incoming ADS1299 CH1 (H-EOG) and CH2 (V-EOG) µV samples with
 * zero filtering, zero denoising, and zero synthetic data generation.
 */
export function WaveformCanvas({
  bufferRef,
  windowSec,
  yScaleMode,
  paused,
  occluded = false,
  isLive = true,
  emptyMessage = "Waiting for live ADS1299 stream...",
}: WaveformCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const frozenRef = useRef<{
    h: Float32Array;
    v: Float32Array;
    count: number;
    sps: number;
  } | null>(null);
  const dampedScaleRef = useRef<LiveDampedScale>({
    ch1Mid: 0,
    ch1Half: MIN_LIVE_HALF_SPAN_UV,
    ch2Mid: 0,
    ch2Half: MIN_LIVE_HALF_SPAN_UV,
    initialized: false,
  });

  useEffect(() => {
    if (paused) {
      const buf = bufferRef.current;
      const cap = Math.max(1, windowSec * buf.sampleRateSps);
      const snapH = new Float32Array(cap);
      const snapV = new Float32Array(cap);
      const count = buf.copyWindow(cap, snapH, snapV);
      frozenRef.current = {
        h: snapH,
        v: snapV,
        count,
        sps: buf.sampleRateSps,
      };
    } else {
      frozenRef.current = null;
    }
  }, [paused, windowSec, bufferRef]);

  useEffect(() => {
    if (occluded) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let rafId = 0;
    let scratchCap = Math.max(250, windowSec * 250);
    let scratchH = new Float32Array(scratchCap);
    let scratchV = new Float32Array(scratchCap);

    const draw = () => {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      const width = Math.max(300, Math.floor(rect.width));
      const height = Math.max(260, Math.floor(rect.height));

      if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
        canvas.width = width * dpr;
        canvas.height = height * dpr;
      }

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, width, height);

      ctx.fillStyle = "#121214";
      ctx.fillRect(0, 0, width, height);

      const padLeft = 60;
      const padRight = 16;
      const padTop = 18;
      const padBottom = 26;
      const plotW = width - padLeft - padRight;
      const plotH = height - padTop - padBottom;
      const halfH = plotH / 2;
      const ch1Center = padTop + halfH * 0.5;
      const ch2Center = padTop + halfH * 1.5;

      // Grid lines
      ctx.strokeStyle = "rgba(237, 237, 237, 0.06)";
      ctx.lineWidth = 1;
      for (let i = 0; i <= 10; i++) {
        const x = padLeft + (plotW * i) / 10;
        ctx.beginPath();
        ctx.moveTo(x, padTop);
        ctx.lineTo(x, padTop + plotH);
        ctx.stroke();
      }
      for (let i = 0; i <= 4; i++) {
        const y = padTop + (plotH * i) / 4;
        ctx.beginPath();
        ctx.moveTo(padLeft, y);
        ctx.lineTo(padLeft + plotW, y);
        ctx.stroke();
      }

      // Channel divider
      ctx.strokeStyle = "rgba(237, 237, 237, 0.14)";
      ctx.beginPath();
      ctx.moveTo(padLeft, padTop + halfH);
      ctx.lineTo(padLeft + plotW, padTop + halfH);
      ctx.stroke();

      // Channel labels
      ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = "#85858b";
      ctx.fillText("CH1", 12, ch1Center - 6);
      ctx.fillText("H-EOG", 12, ch1Center + 10);
      ctx.fillText("CH2", 12, ch2Center - 6);
      ctx.fillText("V-EOG", 12, ch2Center + 10);

      let drawH: Float32Array;
      let drawV: Float32Array;
      let count: number;
      let sps: number;
      const frozen = frozenRef.current;

      if (frozen) {
        drawH = frozen.h;
        drawV = frozen.v;
        count = frozen.count;
        sps = frozen.sps;
      } else {
        const buf = bufferRef.current;
        sps = buf.sampleRateSps || 250;
        const needed = Math.max(250, windowSec * sps);
        if (needed > scratchCap) {
          scratchCap = needed;
          scratchH = new Float32Array(scratchCap);
          scratchV = new Float32Array(scratchCap);
        }
        count = buf.copyWindow(needed, scratchH, scratchV);
        drawH = scratchH;
        drawV = scratchV;
      }

      const maxWindowSamples = Math.max(2, windowSec * sps);

      if (count < 2) {
        dampedScaleRef.current.initialized = false;
        ctx.font = "13px system-ui, -apple-system, sans-serif";
        ctx.fillStyle = "#a1a1a6";
        ctx.textAlign = "center";
        ctx.fillText(emptyMessage, padLeft + plotW / 2, padTop + halfH - 8);
        ctx.textAlign = "left";
        rafId = window.requestAnimationFrame(draw);
        return;
      }

      let mid1 = 0;
      let half1 = 250;
      let mid2 = 0;
      let half2 = 250;
      if (yScaleMode === "2mv") {
        half1 = 2000;
        half2 = 2000;
      } else if (yScaleMode === "auto") {
        const damped = dampedScaleRef.current;
        const s1 = stepLiveChannelScale(
          damped.ch1Mid,
          damped.ch1Half,
          drawH,
          count,
          damped.initialized,
        );
        const s2 = stepLiveChannelScale(
          damped.ch2Mid,
          damped.ch2Half,
          drawV,
          count,
          damped.initialized,
        );
        damped.ch1Mid = s1.mid;
        damped.ch1Half = s1.half;
        damped.ch2Mid = s2.mid;
        damped.ch2Half = s2.half;
        damped.initialized = true;
        mid1 = s1.mid;
        half1 = s1.half;
        mid2 = s2.mid;
        half2 = s2.half;
      }

      // Dynamic live Y-axis range labels per channel
      ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = "#6f6f76";
      ctx.fillText(formatLiveAxisUv(mid1 + half1), padLeft + 6, padTop + 12);
      ctx.fillText(formatLiveAxisUv(mid1 - half1), padLeft + 6, padTop + halfH - 6);
      ctx.fillText(formatLiveAxisUv(mid2 + half2), padLeft + 6, padTop + halfH + 13);
      ctx.fillText(formatLiveAxisUv(mid2 - half2), padLeft + 6, padTop + plotH - 6);

      // Right-aligned live scrolling trace (newest sample sits cleanly at right edge).
      const xStart =
        padLeft + ((maxWindowSamples - count) / (maxWindowSamples - 1)) * plotW;
      const band = halfH * 0.42;

      const drawTrace = (
        arr: Float32Array,
        centerY: number,
        midUv: number,
        halfUv: number,
        color: string,
        lineWidth: number,
      ) => {
        ctx.beginPath();
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        for (let i = 0; i < count; i++) {
          const x =
            xStart +
            (i / Math.max(1, maxWindowSamples - 1)) * plotW;
          const clamped = Math.max(-halfUv, Math.min(halfUv, (arr[i] ?? 0) - midUv));
          const y = centerY - (clamped / halfUv) * band;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      };

      drawTrace(drawH, ch1Center, mid1, half1, "#14b8a6", 1.5);
      drawTrace(drawV, ch2Center, mid2, half2, "#ededed", 1.35);

      // Subtle vertical live edge marker (only while actively streaming)
      if (!frozen && isLive) {
        const edgeX = padLeft + plotW;
        ctx.strokeStyle = "rgba(20, 184, 166, 0.35)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(edgeX, padTop);
        ctx.lineTo(edgeX, padTop + plotH);
        ctx.stroke();
      }

      // X-axis relative time ticks (-windowSec .. 0.0s)
      ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillStyle = "#85858b";
      ctx.textAlign = "center";
      for (let i = 0; i <= 5; i++) {
        const x = padLeft + (plotW * i) / 5;
        const sec = -windowSec + (windowSec * i) / 5;
        ctx.fillText(sec === 0 ? "0.0s" : `${sec.toFixed(1)}s`, x, height - 8);
      }
      ctx.textAlign = "left";

      rafId = window.requestAnimationFrame(draw);
    };

    rafId = window.requestAnimationFrame(draw);
    return () => window.cancelAnimationFrame(rafId);
  }, [bufferRef, windowSec, yScaleMode, paused, occluded, isLive, emptyMessage]);

  return (
    <canvas
      ref={canvasRef}
      className="h-[340px] w-full cursor-crosshair rounded-lg border border-hairline"
      aria-label="Live pure-raw 2-channel H-EOG and V-EOG oscilloscope canvas"
    />
  );
}

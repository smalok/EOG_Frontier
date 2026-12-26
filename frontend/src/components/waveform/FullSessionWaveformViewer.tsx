"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import { Button } from "@/components/ui/Button";

export interface FullSessionWaveformViewerProps {
  hEogRaw: number[];
  vEogRaw: number[];
  hEogDenoised: number[];
  vEogDenoised: number[];
  sampleRateSps: number;
  title?: string;
  hasDenoised?: boolean;
}

function formatTimeMs(seconds: number): string {
  const clamped = Math.max(0, seconds);
  const mins = Math.floor(clamped / 60);
  const secs = Math.floor(clamped % 60);
  const ms = Math.floor((clamped - Math.floor(clamped)) * 1000);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${String(ms).padStart(3, "0")}`;
}

export interface ChannelWindowBounds {
  vMin: number;
  vMax: number;
  mid: number;
  halfSpan: number;
}

const MIN_HALF_SPAN_UV = 5;
const HEADROOM_FACTOR = 1.15;
const DEFAULT_WINDOW_SEC = 10;

export function formatAxisUv(value: number): string {
  const normalized = Math.abs(value) < 0.05 ? 0 : value;
  const abs = Math.abs(normalized);
  if (abs < 20) {
    const sign = normalized > 0 ? "+" : "";
    return `${sign}${normalized.toFixed(1)} µV`;
  }
  const rounded = Math.round(normalized);
  const sign = rounded > 0 ? "+" : "";
  return `${sign}${rounded} µV`;
}

export function computeVisibleChannelBounds(
  values: number[],
  startIdx: number,
  endIdx: number,
): ChannelWindowBounds {
  const lo = Math.max(0, startIdx);
  const hi = Math.min(values.length, endIdx);
  if (hi <= lo) {
    return { vMin: -MIN_HALF_SPAN_UV, vMax: MIN_HALF_SPAN_UV, mid: 0, halfSpan: MIN_HALF_SPAN_UV };
  }
  let rawMin = Infinity;
  let rawMax = -Infinity;
  for (let i = lo; i < hi; i++) {
    const v = values[i] ?? 0;
    if (v < rawMin) rawMin = v;
    if (v > rawMax) rawMax = v;
  }
  if (!Number.isFinite(rawMin) || !Number.isFinite(rawMax)) {
    return { vMin: -MIN_HALF_SPAN_UV, vMax: MIN_HALF_SPAN_UV, mid: 0, halfSpan: MIN_HALF_SPAN_UV };
  }
  const mid = (rawMin + rawMax) * 0.5;
  const rawHalf = (rawMax - rawMin) * 0.5;
  const halfSpan = Math.max(MIN_HALF_SPAN_UV, rawHalf * HEADROOM_FACTOR);
  return {
    vMin: mid - halfSpan,
    vMax: mid + halfSpan,
    mid,
    halfSpan,
  };
}

export function computeVisibleMedian(
  values: number[],
  startIdx: number,
  endIdx: number,
): number {
  const lo = Math.max(0, startIdx);
  const hi = Math.min(values.length, endIdx);
  const len = hi - lo;
  if (len <= 0) return 0;
  const step = Math.max(1, Math.floor(len / 1024));
  const sample: number[] = [];
  for (let i = lo; i < hi; i += step) {
    sample.push(values[i] ?? 0);
  }
  sample.sort((a, b) => a - b);
  const mid = sample.length >> 1;
  if (sample.length % 2 === 1) return sample[mid] ?? 0;
  return ((sample[mid - 1] ?? 0) + (sample[mid] ?? 0)) * 0.5;
}

function getDefaultWindowEnd(totalSamples: number, sampleRateSps: number): number {
  return Math.max(
    2,
    Math.min(totalSamples, Math.round(DEFAULT_WINDOW_SEC * Math.max(1, sampleRateSps))),
  );
}

function drawChannelTrace(
  ctx: CanvasRenderingContext2D,
  values: number[],
  startIdx: number,
  endIdx: number,
  padLeft: number,
  plotW: number,
  centerY: number,
  halfBand: number,
  bounds: ChannelWindowBounds,
  color: string,
  lineWidth: number,
  valueOffset = 0,
): void {
  const visible = endIdx - startIdx;
  if (visible < 2 || values.length < 2) return;

  const { mid, halfSpan } = bounds;
  const safeHalf = Math.max(MIN_HALF_SPAN_UV, halfSpan);

  ctx.beginPath();
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;

  const toY = (v: number) => {
    const centered = v + valueOffset - mid;
    const clamped = Math.max(-safeHalf, Math.min(safeHalf, centered));
    return centerY - (clamped / safeHalf) * halfBand;
  };

  if (visible <= plotW * 2) {
    for (let i = 0; i < visible; i++) {
      const idx = startIdx + i;
      const x = padLeft + (i / Math.max(1, visible - 1)) * plotW;
      const y = toY(values[idx] ?? 0);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
  } else {
    // Min-max envelope per pixel column preserves every spike & blink up to 60k+ samples.
    const cols = Math.max(1, Math.floor(plotW));
    for (let c = 0; c < cols; c++) {
      const lo = startIdx + Math.floor((c * visible) / cols);
      const hi = Math.min(
        values.length,
        startIdx + Math.max(lo - startIdx + 1, Math.floor(((c + 1) * visible) / cols)),
      );
      let vMin = Infinity;
      let vMax = -Infinity;
      for (let i = lo; i < hi; i++) {
        const v = values[i] ?? 0;
        if (v < vMin) vMin = v;
        if (v > vMax) vMax = v;
      }
      if (!Number.isFinite(vMin)) continue;
      const x = padLeft + c;
      ctx.moveTo(x, toY(vMin));
      ctx.lineTo(x, toY(vMax));
    }
  }
  ctx.stroke();
}

export function FullSessionWaveformViewer({
  hEogRaw,
  vEogRaw,
  hEogDenoised,
  vEogDenoised,
  sampleRateSps,
  title = "Full-window interactive EOG waveform",
  hasDenoised,
}: FullSessionWaveformViewerProps) {
  const mainCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const miniCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  const totalSamples = Math.min(hEogRaw.length, vEogRaw.length);
  const totalSec = totalSamples / Math.max(1, sampleRateSps);
  const minWindow = Math.min(totalSamples, 50);
  const denoisedAvailable =
    hasDenoised ?? (hEogDenoised.length >= 2 && vEogDenoised.length >= 2);

  const [showRaw, setShowRaw] = useState(() => !denoisedAvailable);
  const [showDenoised, setShowDenoised] = useState(true);
  const effectiveShowDenoised = denoisedAvailable && showDenoised;
  const [view, setView] = useState<{ start: number; end: number }>(() => ({
    start: 0,
    end: getDefaultWindowEnd(totalSamples, sampleRateSps),
  }));
  const [containerW, setContainerW] = useState(900);
  const [hoverPos, setHoverPos] = useState<{ idx: number; y: number } | null>(null);
  const hoverIdx = hoverPos?.idx ?? null;

  const dragRef = useRef<{
    active: boolean;
    startX: number;
    origStart: number;
    origEnd: number;
    mode: "pan" | "scrubber";
  }>({ active: false, startX: 0, origStart: 0, origEnd: 0, mode: "pan" });
  const activePointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchDistRef = useRef<number | null>(null);

  // Sync denoised-first default and reset to 10 s window when loading a different session.
  const prevSessionRef = useRef<{ len: number; sps: number; denoised: boolean }>({
    len: totalSamples,
    sps: sampleRateSps,
    denoised: denoisedAvailable,
  });
  useEffect(() => {
    const prev = prevSessionRef.current;
    const sessionChanged = prev.len !== totalSamples || prev.sps !== sampleRateSps;
    const denoisedBecameReady = !prev.denoised && denoisedAvailable;
    if (sessionChanged || denoisedBecameReady) {
      prevSessionRef.current = {
        len: totalSamples,
        sps: sampleRateSps,
        denoised: denoisedAvailable,
      };
      if (sessionChanged) {
        setView({ start: 0, end: getDefaultWindowEnd(totalSamples, sampleRateSps) });
        setHoverPos(null);
      }
      if (denoisedBecameReady || sessionChanged) {
        setShowRaw(!denoisedAvailable);
        setShowDenoised(true);
      }
    }
  }, [totalSamples, sampleRateSps, denoisedAvailable]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      const w = entries[0]?.contentRect.width;
      if (w && w > 200) setContainerW(Math.floor(w));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const safeStart = Math.max(0, Math.min(view.start, Math.max(0, totalSamples - 2)));
  const safeEnd = Math.max(safeStart + 2, Math.min(view.end, totalSamples));

  const viewRef = useRef({ safeStart, safeEnd, totalSamples, minWindow });
  useEffect(() => {
    viewRef.current = { safeStart, safeEnd, totalSamples, minWindow };
  }, [safeStart, safeEnd, totalSamples, minWindow]);

  // Native non-passive wheel listeners: strictly block outer page scroll & browser zoom.
  useEffect(() => {
    const mainCanvas = mainCanvasRef.current;
    const miniCanvas = miniCanvasRef.current;

    const handleNativeWheel = (e: WheelEvent) => {
      e.preventDefault();
      e.stopPropagation();

      const { safeStart: curStart, safeEnd: curEnd, totalSamples: total, minWindow: minW } =
        viewRef.current;
      if (total < 2 || !mainCanvas) return;

      const scaleUnit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1;
      const dx = e.deltaX * scaleUnit;
      const dy = e.deltaY * scaleUnit;
      const rect = mainCanvas.getBoundingClientRect();
      const plotW = Math.max(1, rect.width - 80);
      const curLen = curEnd - curStart;

      if (e.ctrlKey || Math.abs(dy) >= Math.abs(dx)) {
        const anchorRatio = Math.max(
          0,
          Math.min(1, (e.clientX - rect.left - 64) / plotW),
        );
        const sensitivity = e.ctrlKey ? 0.012 : 0.0022;
        const clampedDy = Math.max(-240, Math.min(240, dy));
        const factor = Math.exp(clampedDy * sensitivity);
        const nextLen = Math.max(minW, Math.min(total, Math.round(curLen * factor)));
        const anchor = curStart + curLen * anchorRatio;
        let nextStart = Math.round(anchor - nextLen * anchorRatio);
        let nextEnd = nextStart + nextLen;
        if (nextStart < 0) {
          nextStart = 0;
          nextEnd = nextLen;
        }
        if (nextEnd > total) {
          nextEnd = total;
          nextStart = Math.max(0, total - nextLen);
        }
        setView({ start: nextStart, end: nextEnd });
      } else {
        const deltaSamples = Math.round((dx / plotW) * curLen * 0.9);
        if (deltaSamples === 0) return;
        let nextStart = curStart + deltaSamples;
        let nextEnd = nextStart + curLen;
        if (nextStart < 0) {
          nextStart = 0;
          nextEnd = curLen;
        }
        if (nextEnd > total) {
          nextEnd = total;
          nextStart = Math.max(0, total - curLen);
        }
        setView({ start: nextStart, end: nextEnd });
      }
    };

    const blockMiniWheel = (e: WheelEvent) => {
      e.preventDefault();
      e.stopPropagation();
    };

    mainCanvas?.addEventListener("wheel", handleNativeWheel, { passive: false });
    miniCanvas?.addEventListener("wheel", blockMiniWheel, { passive: false });
    return () => {
      mainCanvas?.removeEventListener("wheel", handleNativeWheel);
      miniCanvas?.removeEventListener("wheel", blockMiniWheel);
    };
  }, []);

  const hoverReadout = useMemo(() => {
    if (hoverIdx === null || hoverIdx < 0 || hoverIdx >= totalSamples) return null;
    const hVal = effectiveShowDenoised
      ? (hEogDenoised[hoverIdx] ?? hEogRaw[hoverIdx] ?? 0)
      : (hEogRaw[hoverIdx] ?? 0);
    const vVal = effectiveShowDenoised
      ? (vEogDenoised[hoverIdx] ?? vEogRaw[hoverIdx] ?? 0)
      : (vEogRaw[hoverIdx] ?? 0);
    return {
      timeStr: formatTimeMs(hoverIdx / Math.max(1, sampleRateSps)),
      hVal,
      vVal,
    };
  }, [
    hoverIdx,
    totalSamples,
    effectiveShowDenoised,
    hEogDenoised,
    hEogRaw,
    vEogDenoised,
    vEogRaw,
    sampleRateSps,
  ]);

  // Draw main interactive plot
  useEffect(() => {
    const canvas = mainCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(300, Math.floor(rect.width));
    const height = 340;
    if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
      canvas.width = width * dpr;
      canvas.height = height * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    ctx.fillStyle = "#121214";
    ctx.fillRect(0, 0, width, height);

    const padLeft = 64;
    const padRight = 16;
    const padTop = 18;
    const padBottom = 26;
    const plotW = Math.max(100, width - padLeft - padRight);
    const plotH = height - padTop - padBottom;
    const halfH = plotH / 2;
    const ch1Center = padTop + halfH * 0.5;
    const ch2Center = padTop + halfH * 1.5;

    ctx.strokeStyle = "rgba(237, 237, 237, 0.06)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 8; i++) {
      const x = padLeft + (plotW * i) / 8;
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

    ctx.strokeStyle = "rgba(237, 237, 237, 0.14)";
    ctx.beginPath();
    ctx.moveTo(padLeft, padTop + halfH);
    ctx.lineTo(padLeft + plotW, padTop + halfH);
    ctx.stroke();

    if (totalSamples < 2) {
      ctx.font = "13px system-ui, -apple-system, sans-serif";
      ctx.fillStyle = "#a1a1a6";
      ctx.textAlign = "center";
      ctx.fillText("No waveform samples stored for this session.", padLeft + plotW / 2, padTop + halfH);
      ctx.textAlign = "left";
      return;
    }

    // Smart dual-overlay scaling: when BOTH Raw and Denoised are ON, scale tightly to
    // Denoised and DC-center the Raw overlay to its visible-window median.
    const dualOverlay = showRaw && effectiveShowDenoised;
    const bounds1 = effectiveShowDenoised
      ? computeVisibleChannelBounds(hEogDenoised, safeStart, safeEnd)
      : computeVisibleChannelBounds(hEogRaw, safeStart, safeEnd);
    const bounds2 = effectiveShowDenoised
      ? computeVisibleChannelBounds(vEogDenoised, safeStart, safeEnd)
      : computeVisibleChannelBounds(vEogRaw, safeStart, safeEnd);
    const rawOffset1 = dualOverlay
      ? bounds1.mid - computeVisibleMedian(hEogRaw, safeStart, safeEnd)
      : 0;
    const rawOffset2 = dualOverlay
      ? bounds2.mid - computeVisibleMedian(vEogRaw, safeStart, safeEnd)
      : 0;
    const band = halfH * 0.42;

    if (showRaw) {
      drawChannelTrace(
        ctx,
        hEogRaw,
        safeStart,
        safeEnd,
        padLeft,
        plotW,
        ch1Center,
        band,
        bounds1,
        effectiveShowDenoised ? "rgba(161, 161, 166, 0.42)" : "#14b8a6",
        effectiveShowDenoised ? 1.0 : 1.35,
        rawOffset1,
      );
      drawChannelTrace(
        ctx,
        vEogRaw,
        safeStart,
        safeEnd,
        padLeft,
        plotW,
        ch2Center,
        band,
        bounds2,
        effectiveShowDenoised ? "rgba(161, 161, 166, 0.42)" : "#ededed",
        effectiveShowDenoised ? 1.0 : 1.25,
        rawOffset2,
      );
    }
    if (effectiveShowDenoised) {
      drawChannelTrace(ctx, hEogDenoised, safeStart, safeEnd, padLeft, plotW, ch1Center, band, bounds1, "#14b8a6", 1.35);
      drawChannelTrace(ctx, vEogDenoised, safeStart, safeEnd, padLeft, plotW, ch2Center, band, bounds2, "#ededed", 1.25);
    }

    // Channel & dynamic per-window Y scale labels
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "#85858b";
    ctx.fillText("CH1", 10, ch1Center - 6);
    ctx.fillText("H-EOG", 10, ch1Center + 9);
    ctx.fillText("CH2", 10, ch2Center - 6);
    ctx.fillText("V-EOG", 10, ch2Center + 9);

    ctx.fillStyle = "#6f6f76";
    ctx.fillText(formatAxisUv(bounds1.vMax), padLeft + 6, padTop + 12);
    ctx.fillText(formatAxisUv(bounds1.vMin), padLeft + 6, padTop + halfH - 6);
    ctx.fillText(formatAxisUv(bounds2.vMax), padLeft + 6, padTop + halfH + 14);
    ctx.fillText(formatAxisUv(bounds2.vMin), padLeft + 6, padTop + plotH - 6);

    // X-axis time ticks
    ctx.fillStyle = "#85858b";
    ctx.textAlign = "center";
    for (let i = 0; i <= 6; i++) {
      const x = padLeft + (plotW * i) / 6;
      const idx = safeStart + ((safeEnd - safeStart) * i) / 6;
      ctx.fillText(formatTimeMs(idx / Math.max(1, sampleRateSps)), x, height - 8);
    }
    ctx.textAlign = "left";

    // Precision crosshair (vertical + horizontal dashed lines)
    if (hoverPos !== null && hoverPos.idx >= safeStart && hoverPos.idx <= safeEnd) {
      const x =
        padLeft + ((hoverPos.idx - safeStart) / Math.max(1, safeEnd - safeStart)) * plotW;
      const y = Math.max(padTop, Math.min(padTop + plotH, hoverPos.y));
      ctx.strokeStyle = "rgba(20, 184, 166, 0.7)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(x, padTop);
      ctx.lineTo(x, padTop + plotH);
      ctx.stroke();

      ctx.strokeStyle = "rgba(20, 184, 166, 0.4)";
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(padLeft + plotW, y);
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }, [
    containerW,
    hEogRaw,
    vEogRaw,
    hEogDenoised,
    vEogDenoised,
    safeStart,
    safeEnd,
    showRaw,
    effectiveShowDenoised,
    sampleRateSps,
    hoverPos,
    totalSamples,
  ]);

  // Draw minimap / scrubber
  useEffect(() => {
    const canvas = miniCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(300, Math.floor(rect.width));
    const height = 46;
    if (canvas.width !== width * dpr || canvas.height !== height * dpr) {
      canvas.width = width * dpr;
      canvas.height = height * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    ctx.fillStyle = "#101012";
    ctx.fillRect(0, 0, width, height);

    const miniTrace = denoisedAvailable ? hEogDenoised : hEogRaw;
    if (totalSamples >= 2) {
      const miniBounds = computeVisibleChannelBounds(miniTrace, 0, totalSamples);
      drawChannelTrace(
        ctx,
        miniTrace,
        0,
        totalSamples,
        0,
        width,
        height / 2,
        height * 0.4,
        miniBounds,
        "rgba(20, 184, 166, 0.55)",
        1,
      );
      const x1 = (safeStart / totalSamples) * width;
      const x2 = (safeEnd / totalSamples) * width;
      ctx.fillStyle = "rgba(20, 184, 166, 0.16)";
      ctx.fillRect(x1, 0, Math.max(4, x2 - x1), height);
      ctx.strokeStyle = "#14b8a6";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(x1 + 0.5, 0.5, Math.max(3, x2 - x1 - 1), height - 1);
    }
  }, [containerW, denoisedAvailable, hEogDenoised, hEogRaw, safeStart, safeEnd, totalSamples]);

  const applyZoom = (factor: number, anchorRatio = 0.5) => {
    if (totalSamples < 2) return;
    const curLen = safeEnd - safeStart;
    const nextLen = Math.max(minWindow, Math.min(totalSamples, Math.round(curLen * factor)));
    const anchor = safeStart + curLen * anchorRatio;
    let nextStart = Math.round(anchor - nextLen * anchorRatio);
    let nextEnd = nextStart + nextLen;
    if (nextStart < 0) {
      nextStart = 0;
      nextEnd = nextLen;
    }
    if (nextEnd > totalSamples) {
      nextEnd = totalSamples;
      nextStart = Math.max(0, totalSamples - nextLen);
    }
    setView({ start: nextStart, end: nextEnd });
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    activePointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (activePointersRef.current.size === 2) {
      const pts = Array.from(activePointersRef.current.values());
      const dx = pts[1]!.x - pts[0]!.x;
      const dy = pts[1]!.y - pts[0]!.y;
      pinchDistRef.current = Math.hypot(dx, dy);
      dragRef.current.active = false;
      return;
    }
    dragRef.current = {
      active: true,
      startX: e.clientX,
      origStart: safeStart,
      origEnd: safeEnd,
      mode: "pan",
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const plotW = Math.max(1, rect.width - 80);
    if (activePointersRef.current.has(e.pointerId)) {
      activePointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
    }

    // Two-finger touchscreen pinch-to-zoom anchored at midpoint X.
    if (activePointersRef.current.size === 2) {
      const pts = Array.from(activePointersRef.current.values());
      const p0 = pts[0]!;
      const p1 = pts[1]!;
      const dist = Math.hypot(p1.x - p0.x, p1.y - p0.y);
      const prevDist = pinchDistRef.current;
      pinchDistRef.current = dist;
      if (prevDist !== null && prevDist > 4 && dist > 4) {
        const midX = (p0.x + p1.x) * 0.5;
        const anchorRatio = Math.max(0, Math.min(1, (midX - rect.left - 64) / plotW));
        applyZoom(prevDist / dist, anchorRatio);
      }
      return;
    }

    const relX = Math.max(0, Math.min(1, (e.clientX - rect.left - 64) / plotW));
    const idx = Math.round(safeStart + relX * (safeEnd - safeStart));
    const localY = e.clientY - rect.top;
    setHoverPos({ idx, y: localY });

    if (!dragRef.current.active || dragRef.current.mode !== "pan") return;
    const dx = e.clientX - dragRef.current.startX;
    const span = dragRef.current.origEnd - dragRef.current.origStart;
    const deltaSamples = Math.round((-dx / plotW) * span);
    let nextStart = dragRef.current.origStart + deltaSamples;
    let nextEnd = nextStart + span;
    if (nextStart < 0) {
      nextStart = 0;
      nextEnd = span;
    }
    if (nextEnd > totalSamples) {
      nextEnd = totalSamples;
      nextStart = Math.max(0, totalSamples - span);
    }
    setView({ start: nextStart, end: nextEnd });
  };

  const handlePointerUp = (e?: React.PointerEvent<HTMLCanvasElement>) => {
    if (e) {
      activePointersRef.current.delete(e.pointerId);
    } else {
      activePointersRef.current.clear();
    }
    if (activePointersRef.current.size < 2) {
      pinchDistRef.current = null;
    }
    dragRef.current.active = false;
  };

  const handleMiniPointer = (e: React.PointerEvent<HTMLCanvasElement>, startDrag: boolean) => {
    if (totalSamples < 2) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const span = safeEnd - safeStart;
    const center = Math.round(ratio * totalSamples);
    let nextStart = Math.round(center - span / 2);
    if (nextStart < 0) nextStart = 0;
    if (nextStart + span > totalSamples) nextStart = Math.max(0, totalSamples - span);
    setView({ start: nextStart, end: Math.min(totalSamples, nextStart + span) });
    if (startDrag) {
      e.currentTarget.setPointerCapture(e.pointerId);
      dragRef.current = {
        active: true,
        startX: e.clientX,
        origStart: nextStart,
        origEnd: nextStart + span,
        mode: "scrubber",
      };
    }
  };

  return (
    <div ref={containerRef} className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-sm font-medium text-primary-text">{title}</span>
          <span className="font-mono text-xs text-muted-text tabular-nums">
            {formatTimeMs(safeStart / Math.max(1, sampleRateSps))} –{" "}
            {formatTimeMs(safeEnd / Math.max(1, sampleRateSps))} / {formatTimeMs(totalSec)} ·{" "}
            {totalSamples.toLocaleString()} samples @ {sampleRateSps} SPS
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <Button
            size="sm"
            variant={showRaw ? "default" : "ghost"}
            onClick={() => setShowRaw((v) => !v)}
          >
            Raw
          </Button>
          <Button
            size="sm"
            variant={effectiveShowDenoised ? "default" : "ghost"}
            disabled={!denoisedAvailable}
            title={
              denoisedAvailable
                ? "Toggle two-stage denoised trace"
                : "Raw capture — run Analysis for denoised overlay"
            }
            onClick={() => setShowDenoised((v) => !v)}
          >
            Denoised
          </Button>
          <Button
            size="sm"
            variant="secondary"
            aria-label="Zoom in"
            onClick={() => applyZoom(0.5)}
          >
            <ZoomIn size={14} strokeWidth={1.5} />
          </Button>
          <Button
            size="sm"
            variant="secondary"
            aria-label="Zoom out"
            onClick={() => applyZoom(2.0)}
          >
            <ZoomOut size={14} strokeWidth={1.5} />
          </Button>
          <Button
            size="sm"
            variant="ghost"
            aria-label="Reset zoom to 10 seconds"
            onClick={() =>
              setView({
                start: 0,
                end: getDefaultWindowEnd(totalSamples, sampleRateSps),
              })
            }
          >
            <RotateCcw size={14} strokeWidth={1.5} />
            Reset
          </Button>
          <Button
            size="sm"
            variant="ghost"
            aria-label="Show full recording"
            onClick={() => setView({ start: 0, end: Math.max(2, totalSamples) })}
          >
            Full
          </Button>
        </div>
      </div>

      <div className="relative overscroll-contain touch-none select-none">
        <canvas
          ref={mainCanvasRef}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          onPointerLeave={() => {
            handlePointerUp();
            setHoverPos(null);
          }}
          className="h-[340px] w-full cursor-crosshair overscroll-contain touch-none rounded-lg border border-hairline select-none"
          aria-label="Full-window zoomable 2-channel EOG waveform canvas"
        />
        {hoverReadout ? (
          <div className="pointer-events-none absolute top-2 right-3 flex items-center gap-3 rounded-md border border-hairline-strong bg-sidebar/95 px-2.5 py-1 font-mono text-[11px] tabular-nums">
            <span className="text-muted-text">{hoverReadout.timeStr}</span>
            <span className="text-accent">H {hoverReadout.hVal.toFixed(1)} µV</span>
            <span className="text-primary-text">V {hoverReadout.vVal.toFixed(1)} µV</span>
          </div>
        ) : null}
      </div>

      <div className="flex flex-col gap-1">
        <canvas
          ref={miniCanvasRef}
          onPointerDown={(e) => handleMiniPointer(e, true)}
          onPointerMove={(e) => {
            if (dragRef.current.active && dragRef.current.mode === "scrubber") {
              handleMiniPointer(e, false);
            }
          }}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          className="h-[46px] w-full cursor-pointer overscroll-contain touch-none rounded-md border border-hairline select-none"
          aria-label="Timeline range scrubber minimap"
        />
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-muted-text">
          <span>Scroll/pinch to zoom · 2-finger swipe or drag to pan · Drag minimap to scrub</span>
          <span className="flex items-center gap-3">
            {denoisedAvailable ? (
              <>
                <span className="flex items-center gap-1">
                  <span className="h-0.5 w-3 bg-accent" />
                  H-EOG denoised
                </span>
                <span className="flex items-center gap-1">
                  <span className="h-0.5 w-3 bg-primary-text" />
                  V-EOG denoised
                </span>
                <span className="flex items-center gap-1">
                  <span className="h-0.5 w-3 bg-secondary-text/50" />
                  Raw input
                </span>
              </>
            ) : (
              <>
                <span className="flex items-center gap-1">
                  <span className="h-0.5 w-3 bg-accent" />
                  H-EOG raw
                </span>
                <span className="flex items-center gap-1">
                  <span className="h-0.5 w-3 bg-primary-text" />
                  V-EOG raw
                </span>
                <span className="text-muted-text">
                  Unprocessed capture · run Analysis for denoising
                </span>
              </>
            )}
          </span>
        </div>
      </div>
    </div>
  );
}

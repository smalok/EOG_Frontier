import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import type { GateOutcome, OperatingMode } from "@/types/clinical";

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

/**
 * Exact 24-bit signed two's complement extension matching ADS1299 output words.
 */
export function signExtend24Bit(b2: number, b1: number, b0: number): number {
  let raw = ((b2 & 0xff) << 16) | ((b1 & 0xff) << 8) | (b0 & 0xff);
  if (raw & 0x800000) {
    raw |= ~0xffffff;
  }
  return raw;
}

export function formatProbability(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  return `${(value * 100).toFixed(1)}%`;
}

export function formatDurationSeconds(seconds: number): string {
  const clamped = Math.max(0, Math.round(seconds));
  const mins = Math.floor(clamped / 60);
  const secs = clamped % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

const NAIVE_ISO_DATETIME_RE =
  /^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)$/;

/**
 * Parse an ISO-8601 timestamp as UTC (appends "Z" if a naive SQLite datetime arrives).
 */
export function parseUtcTimestamp(iso: string | null | undefined): Date | null {
  if (!iso) return null;
  const trimmed = iso.trim();
  if (!trimmed) return null;
  const naiveMatch = NAIVE_ISO_DATETIME_RE.exec(trimmed);
  const normalized = naiveMatch
    ? `${naiveMatch[1]}T${naiveMatch[2]}Z`
    : trimmed.includes(" ") && !trimmed.includes("T")
      ? trimmed.replace(" ", "T")
      : trimmed;
  const date = new Date(normalized);
  return Number.isNaN(date.getTime()) ? null : date;
}

function getDateTimeParts(
  date: Date,
  timeZone?: string,
): Record<string, string> {
  const fmt = new Intl.DateTimeFormat("en-CA", {
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
    ...(timeZone ? { timeZone } : {}),
  });
  const parts: Record<string, string> = {};
  for (const part of fmt.formatToParts(date)) {
    if (part.type !== "literal") {
      parts[part.type] = part.value;
    }
  }
  if (parts.hour === "24") {
    parts.hour = "00";
  }
  return parts;
}

/**
 * Display a UTC ISO-8601 timestamp in the user's local browser timezone ("YYYY-MM-DD HH:mm").
 */
export function formatLocalDateTime(
  iso: string | null | undefined,
  timeZone?: string,
): string {
  const date = parseUtcTimestamp(iso);
  if (!date) return "—";
  const parts = getDateTimeParts(date, timeZone);
  return `${parts.year}-${parts.month}-${parts.day} ${parts.hour}:${parts.minute}`;
}

/**
 * Display a UTC ISO-8601 timestamp date in the user's local browser timezone ("YYYY-MM-DD").
 */
export function formatLocalDate(
  iso: string | null | undefined,
  timeZone?: string,
): string {
  const date = parseUtcTimestamp(iso);
  if (!date) return "—";
  const parts = getDateTimeParts(date, timeZone);
  return `${parts.year}-${parts.month}-${parts.day}`;
}

export function formatModeLabel(mode: OperatingMode): string {
  return mode === "mode_1_usb_isolated"
    ? "Mode 1 · 2× MOPP USB"
    : "Mode 2 · 5V Battery Wi-Fi";
}

export function formatOutcomeLabel(outcome: GateOutcome): string {
  switch (outcome) {
    case "confirmed":
      return "Confirmed alert";
    case "provisional_alert":
      return "Gate 1 provisional";
    case "suppressed":
      return "Suppressed (re-prep)";
    case "downgraded":
      return "Downgraded";
    case "routine":
    default:
      return "Routine monitoring";
  }
}

export function getWindowValidity(
  durationSeconds: number,
): "valid" | "too_short" | "too_long" {
  if (durationSeconds < 60) return "too_short";
  if (durationSeconds > 240) return "too_long";
  return "valid";
}

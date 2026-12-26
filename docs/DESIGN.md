# Design System: EOG Frontier Clinical Workbench

## Direction (`unslop` Five-Line Brief)
- **Product:** A rural telehealth biopotential workbench helping frontline health workers and neurologists monitor 2-channel H-EOG/V-EOG screening streams, audit two-stage alert verification, and manage biometric privacy.
- **Character:** Calm, clinical, exacting.
- **World:** Oscilloscope glass and hospital telemetry stations at quiet shift hours — matte graphite surfaces with crisp calibrated traces, never neon cyberpunk or SaaS hype.
- **Moments:** The Chords-style 2D HTML5 Canvas biopotential oscilloscope (H-EOG, V-EOG raw vs. denoised vs. rectified traces with subtle Attention saliency shading) carries the screen's visual craft; everything surrounding it stays quiet and tabular.
- **Signature:** A compact calibrated channel pill (`CH1 H-EOG`, `CH2 V-EOG`, `250 SPS`) and a single 6px live telemetry dot reserved solely for active streaming status.

## 1. Color Tokens (Graphite Ramp + One Clinical Teal Accent)

### Dark Workbench (Default)
| Token | Value | Usage |
| :--- | :--- | :--- |
| `--bg-sidebar` | `#0f0f10` | Deepest chrome (navigation rail) |
| `--bg-page` | `#141415` | Main viewport background |
| `--bg-card` | `#19191b` | Cards, panels, oscilloscope housing |
| `--bg-raised` | `#232325` | Active row, inputs, buttons, subtle highlights |
| `--border` | `rgba(237, 237, 237, 0.08)` | Quiet hairlines |
| `--text-primary` | `#ededed` | Primary headings, active values, tabular figures |
| `--text-secondary` | `#a1a1a6` | Body copy, labels |
| `--text-muted` | `#85858b` | Meta, timestamps, units, axis ticks |
| `--accent` | `#14b8a6` | Single accent: active channel trace, active selection, primary marker |
| `--accent-ink` | `#071e1b` | High-contrast text on solid accent buttons (>= 7:1) |
| `--positive` | `#4cc38a` | Valid window, confirmed OK, lead-off clear |
| `--warning` | `#d49b35` | Provisional Gate 1 hold, re-prep prompt, simulated preview notice |
| `--negative` | `#e5484d` | Confirmed high-confidence alert, bradycardia warning, safety fault |

### Light Surface Token Reference (Future Toggle)
- Page `#fafafa`, Card `#ffffff`, Raised `#f4f4f5`, Border `rgba(23,23,23,0.08)`, Text `#171717 / #525252 / #737373`, Accent `#0f766e` (darkened for >= 4.5:1 ink contrast on white).

## 2. Typography
- **Interface font:** `Geist` or `Inter` (loaded via `next/font/google`).
- **Numeric & code partner:** `JetBrains Mono` (for sample rates, µV readouts, probabilities, register hex, timestamps, keycaps).
- **Scale & Weights:** Weights `400`, `500`, and rare `600` only (no 700–900 bold shouty headings).
  - Meta / axis ticks / units: `12px` / `16px`
  - Secondary / table cells: `13–14px` / `20px`
  - Body / nav rows: `14px` / `20px`
  - Card figures: `28px` / `32px`, `font-variant-numeric: tabular-nums`
  - Page title: `24–28px` / `1.2`, weight `500`
- **Rules:** Sentence case everywhere (no `UPPERCASE` tracked labels), no italic emphasis, no negative letter-spacing on small text.

## 3. Spacing, Layout & Density
- **Grid:** Strict 4px scale (`4, 8, 12, 16, 20, 24, 32, 40, 48`). Zero arbitrary `p-[13px]` values.
- **Shell:** Sidebar `240px` fixed on desktop (`hidden` collapsible drawer on mobile), top status/safety header `56px`, content capped at `1480px` with `24–32px` page padding.
- **Nav rows:** `34px` height, `2px` gap, `16px` Lucide icons (`strokeWidth={1.5}`) aligned in one column.
- **Card padding:** `20px` (`p-5`). Stat cards are **numbers only** (label, big tabular figure, comparison/threshold meta) — no filler sparklines or decorative icon tiles.
- **Chart hierarchy:** One large Chords-style Canvas waveform monitor (`320px` tall, spans >= 2/3 width on desktop) paired with a narrower stacked side column (signal quality audit + plain-language guidance or alert list).

## 4. Radii (Nested Rule: inner = outer − padding, min 4px)
- Keycaps / small tags: `6px` (`rounded-md`)
- Buttons / inputs / nav rows: `8px` (`rounded-lg`)
- Cards / panels: `12px` (`rounded-xl`)
- Outer oscilloscope container: `16px` (`rounded-2xl`) with `8px` inner padding holding `8px` controls.

## 5. Icons, Copy & Motion
- **Icons:** `lucide-react` only, `16px` (`18px` standalone), `strokeWidth={1.5}`, colored by text role (`muted` or `secondary`). Zero emoji anywhere in UI.
- **Copy:** Short, exact, sentence case, no exclamation marks, no greeting headlines (`Welcome back!`), no hype (`AI-powered`, `seamless`), no trailing periods on labels/buttons/headings. Prototype notice clearly states: `Evaluation kit prototype — not IEC 60601-1 certified for direct clinical diagnosis`.
- **Motion:** Single easing curve `cubic-bezier(0.22, 1, 0.36, 1)`. Transitions limited to `color`, `background-color`, `border-color`, `opacity`, `transform` (never `transition-all`, never `hover:scale`, never looping `animate-pulse` on static badges). GSAP powers smooth panel/view crossfade+rise transitions on `/modalities` (EOG ↔ Heart/ECG ↔ Muscle/EMG), respecting `prefers-reduced-motion`.

## 6. Anti-Patterns Strictly Banned
- Purple/indigo gradients, neon borders, radial color washes, glowing cards, gradient text.
- Emoji labels, decorative orbs/blobs, uppercase tracked section headers.
- Claiming simulated preview waveforms are live patient recordings.

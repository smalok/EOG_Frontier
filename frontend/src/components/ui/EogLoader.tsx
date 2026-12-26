import { useId } from "react";
import { cn } from "@/lib/utils";

export interface EogLoaderProps {
  size?: "splash" | "inline";
  className?: string;
  ariaLabel?: string;
}

const CX = 180;
const CY = 70;
const RING_R = 54;
const IRIS_R = 20;

const TICK_LINES = Array.from({ length: 72 }, (_, idx) => {
  const angleDeg = idx * 5;
  const rad = (angleDeg * Math.PI) / 180;
  const isCardinal = idx % 18 === 0;
  const isMajor = idx % 9 === 0;
  const innerR = isMajor ? RING_R - 7 : idx % 3 === 0 ? RING_R - 4 : RING_R - 2.5;
  const outerR = isCardinal ? RING_R + 5.5 : isMajor ? RING_R + 3.5 : RING_R;
  return {
    key: angleDeg,
    x1: Number((CX + Math.cos(rad) * innerR).toFixed(2)),
    y1: Number((CY + Math.sin(rad) * innerR).toFixed(2)),
    x2: Number((CX + Math.cos(rad) * outerR).toFixed(2)),
    y2: Number((CY + Math.sin(rad) * outerR).toFixed(2)),
    isMajor,
  };
});

const IRIS_STRIATIONS = Array.from({ length: 24 }, (_, idx) => {
  const rad = (idx * 15 * Math.PI) / 180;
  const innerR = idx % 2 === 0 ? 11.5 : 13;
  const outerR = 17.8;
  return {
    key: idx,
    x1: Number((CX + Math.cos(rad) * innerR).toFixed(2)),
    y1: Number((CY + Math.sin(rad) * innerR).toFixed(2)),
    x2: Number((CX + Math.cos(rad) * outerR).toFixed(2)),
    y2: Number((CY + Math.sin(rad) * outerR).toFixed(2)),
  };
});

const EYE_CONTOUR_D =
  "M134 70 C150 47 210 47 226 70 C210 93 150 93 134 70 Z";

// Continuous undulating H-EOG baseline exiting both outer eye corners.
const H_EOG_LEFT_D =
  "M134 70 L124 70 C118 70 116 61 110 61 C104 61 102 74 96 72 C90 70 86 64 78 65 C70 66 66 76 56 76 C44 76 34 80 20 71 L4 70";
const H_EOG_RIGHT_D =
  "M226 70 L236 70 C242 70 244 79 250 79 C256 79 258 66 264 68 C270 70 274 76 282 75 C290 74 294 64 304 64 C316 64 326 60 340 69 L356 70";

// Left & right directional saccade surges (peak at 22% left, 72% right).
const H_SACCADE_LEFT_D =
  "M134 70 L122 70 C116 70 114 60 108 60 C102 60 99 66 94 58 C88 46 82 28 75 40 C69 50 65 82 54 78 C43 74 34 70 16 70 L4 70";
const H_SACCADE_RIGHT_D =
  "M226 70 L238 70 C244 70 246 80 252 80 C258 80 261 74 266 82 C272 94 278 112 285 100 C291 90 295 26 306 30 C316 34 322 72 340 70 L356 70";

// Tall crisp white V-EOG blink spikes firing symmetrically on both sides at 48%.
const V_BLINK_LEFT_D =
  "M134 70 L120 70 L114 65 L110 73 L105 68 L99 70 L95 16 L90 110 L86 64 L82 72 L76 70 L56 70 L50 38 L46 84 L41 68 L30 70 L4 70";
const V_BLINK_RIGHT_D =
  "M226 70 L240 70 L246 75 L250 67 L255 72 L261 70 L265 16 L270 110 L274 64 L278 72 L284 70 L304 70 L310 38 L314 84 L319 68 L330 70 L356 70";

export function EogLoader({
  size = "inline",
  className,
  ariaLabel = "Loading",
}: EogLoaderProps) {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const glowId = `${uid}-glow`;
  const whiteGlowId = `${uid}-wglow`;
  const fadeGradId = `${uid}-fade-g`;
  const fadeMaskId = `${uid}-fade-m`;
  const eyeClipId = `${uid}-eye-clip`;
  const irisGradId = `${uid}-iris-grad`;

  return (
    <svg
      viewBox="0 0 360 140"
      fill="none"
      role="img"
      aria-label={ariaLabel}
      className={cn(
        "block select-none bg-transparent",
        size === "splash" ? "w-[320px] sm:w-[400px]" : "w-[180px] sm:w-[210px]",
        className,
      )}
    >
      <defs>
        <filter
          id={glowId}
          x="-40%"
          y="-40%"
          width="180%"
          height="180%"
          colorInterpolationFilters="sRGB"
        >
          <feGaussianBlur stdDeviation="2.2" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>

        <filter
          id={whiteGlowId}
          x="-40%"
          y="-40%"
          width="180%"
          height="180%"
          colorInterpolationFilters="sRGB"
        >
          <feGaussianBlur stdDeviation="2.4" result="wblur" />
          <feColorMatrix
            in="wblur"
            type="matrix"
            values="0.25 0 0 0 0.06  0 1 0 0 0.72  0 0 0.85 0 0.5  0 0 0 0.85 0"
            result="emeraldAura"
          />
          <feMerge>
            <feMergeNode in="emeraldAura" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>

        <linearGradient id={fadeGradId} x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stopColor="#000000" />
          <stop offset="16%" stopColor="#ffffff" />
          <stop offset="84%" stopColor="#ffffff" />
          <stop offset="100%" stopColor="#000000" />
        </linearGradient>

        <mask id={fadeMaskId} maskUnits="userSpaceOnUse" x="0" y="0" width="360" height="140">
          <rect x="0" y="0" width="360" height="140" fill={`url(#${fadeGradId})`} />
        </mask>

        <radialGradient id={irisGradId} cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#34d399" stopOpacity="0.45" />
          <stop offset="55%" stopColor="#10b981" stopOpacity="0.26" />
          <stop offset="100%" stopColor="#0d9488" stopOpacity="0.06" />
        </radialGradient>

        <clipPath id={eyeClipId}>
          <path d={EYE_CONTOUR_D} className="eog-loader-eye-clip" />
        </clipPath>
      </defs>

      {/* Rotating outer circular calibration reticle */}
      <g className="eog-loader-ring">
        <circle
          cx={CX}
          cy={CY}
          r={RING_R}
          stroke="#10b981"
          strokeOpacity="0.52"
          strokeWidth="0.75"
        />
        {TICK_LINES.map((t) => (
          <line
            key={t.key}
            x1={t.x1}
            y1={t.y1}
            x2={t.x2}
            y2={t.y2}
            stroke={t.isMajor ? "#34d399" : "#10b981"}
            strokeOpacity={t.isMajor ? 0.72 : 0.42}
            strokeWidth={t.isMajor ? 0.95 : 0.55}
            strokeLinecap="round"
          />
        ))}
      </g>

      {/* Subtle curved upper and lower brow/crease arcs */}
      <g
        stroke="#10b981"
        strokeLinecap="round"
        className="eog-loader-creases"
      >
        <path d="M148 44 C162 31 198 31 212 44" strokeOpacity="0.5" strokeWidth="1.05" />
        <path d="M156 48 C168 38 192 38 204 48" strokeOpacity="0.32" strokeWidth="0.85" />
        <path d="M148 96 C162 109 198 109 212 96" strokeOpacity="0.5" strokeWidth="1.05" />
        <path d="M156 92 C168 102 192 102 204 92" strokeOpacity="0.32" strokeWidth="0.85" />
      </g>

      {/* Dual biopotential traces masked with smooth horizontal fade */}
      <g mask={`url(#${fadeMaskId})`}>
        {/* Subtle resting V-EOG trace */}
        <g opacity="0.22" stroke="#e2e8f0" strokeWidth="0.9" strokeLinecap="round" strokeLinejoin="round">
          <path d={V_BLINK_LEFT_D} />
          <path d={V_BLINK_RIGHT_D} />
        </g>

        {/* Continuous emerald H-EOG baseline flowing in & out */}
        <g filter={`url(#${glowId})`}>
          <path
            d={H_EOG_LEFT_D}
            stroke="#34d399"
            strokeWidth="1.45"
            strokeLinecap="round"
            strokeLinejoin="round"
            className="eog-loader-wave-flow"
          />
          <path
            d={H_EOG_RIGHT_D}
            stroke="#34d399"
            strokeWidth="1.45"
            strokeLinecap="round"
            strokeLinejoin="round"
            className="eog-loader-wave-flow"
          />
        </g>

        {/* Keyframe 2: Left saccade emerald surge */}
        <path
          d={H_SACCADE_LEFT_D}
          stroke="#34d399"
          strokeWidth="2.0"
          strokeLinecap="round"
          strokeLinejoin="round"
          filter={`url(#${glowId})`}
          className="eog-loader-saccade-left"
        />

        {/* Keyframe 4: Right saccade emerald surge */}
        <path
          d={H_SACCADE_RIGHT_D}
          stroke="#34d399"
          strokeWidth="2.0"
          strokeLinecap="round"
          strokeLinejoin="round"
          filter={`url(#${glowId})`}
          className="eog-loader-saccade-right"
        />

        {/* Keyframe 3: White V-EOG blink spikes */}
        <g
          filter={`url(#${whiteGlowId})`}
          stroke="#f8fafc"
          strokeWidth="1.85"
          strokeLinecap="round"
          strokeLinejoin="round"
          className="eog-loader-blink-spikes"
        >
          <path d={V_BLINK_LEFT_D} />
          <path d={V_BLINK_RIGHT_D} />
        </g>
      </g>

      {/* Luminous iris + pupil clipped cleanly inside dynamic blink aperture */}
      <g clipPath={`url(#${eyeClipId})`}>
        <g className="eog-loader-iris">
          <circle
            cx={CX}
            cy={CY}
            r={IRIS_R}
            fill={`url(#${irisGradId})`}
            stroke="#34d399"
            strokeWidth="1.65"
            filter={`url(#${glowId})`}
          />
          {IRIS_STRIATIONS.map((s) => (
            <line
              key={s.key}
              x1={s.x1}
              y1={s.y1}
              x2={s.x2}
              y2={s.y2}
              stroke="#34d399"
              strokeOpacity="0.65"
              strokeWidth="0.7"
              strokeLinecap="round"
            />
          ))}
          <circle
            cx={CX}
            cy={CY}
            r="9.2"
            fill="#04211b"
            stroke="#34d399"
            strokeWidth="1.6"
            className="eog-loader-pupil"
          />
          <circle cx={CX + 4.4} cy={CY - 3.6} r="2.7" fill="#34d399" />
          <circle cx={CX + 4.4} cy={CY - 3.6} r="1.2" fill="#ecfdf5" />
        </g>
      </g>

      {/* Outer glowing geometric eye contour (squashes cleanly during blink) */}
      <g filter={`url(#${glowId})`} className="eog-loader-eyelids">
        <path
          d={EYE_CONTOUR_D}
          stroke="#34d399"
          strokeWidth="1.9"
          strokeLinejoin="round"
          strokeLinecap="round"
          vectorEffect="non-scaling-stroke"
        />
        <path
          d="M139 70 C143 66 146 66 148 70 C146 74 143 74 139 70"
          stroke="#10b981"
          strokeOpacity="0.65"
          strokeWidth="0.85"
          vectorEffect="non-scaling-stroke"
        />
        <path
          d="M221 70 C217 66 214 66 212 70 C214 74 217 74 221 70"
          stroke="#10b981"
          strokeOpacity="0.65"
          strokeWidth="0.85"
          vectorEffect="non-scaling-stroke"
        />
      </g>
    </svg>
  );
}

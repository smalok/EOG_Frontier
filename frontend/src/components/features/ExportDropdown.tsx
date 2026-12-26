"use client";

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { ChevronDown, Download } from "lucide-react";
import { Button } from "@/components/ui/Button";
import {
  EXPORT_FORMAT_OPTIONS,
  type ExportFormat,
} from "@/lib/patientsHelpers";
import { cn } from "@/lib/utils";

interface ExportDropdownProps {
  sessionId: string;
  disabled?: boolean;
  busyFormat?: ExportFormat | null;
  onExport: (sessionId: string, format: ExportFormat) => void;
}

const MENU_WIDTH_PX = 168;
const ESTIMATED_MENU_HEIGHT_PX = 148;
const VIEWPORT_MARGIN_PX = 8;

export function ExportDropdown({
  sessionId,
  disabled = false,
  busyFormat = null,
  onExport,
}: ExportDropdownProps) {
  const [open, setOpen] = useState(false);
  const [coords, setCoords] = useState<{ top: number; left: number } | null>(
    null,
  );
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);

  const updatePosition = useCallback(() => {
    const trigger = triggerRef.current;
    if (!trigger) return;
    const rect = trigger.getBoundingClientRect();
    const spaceBelow = window.innerHeight - rect.bottom;
    const openUpward =
      spaceBelow < ESTIMATED_MENU_HEIGHT_PX + VIEWPORT_MARGIN_PX &&
      rect.top > ESTIMATED_MENU_HEIGHT_PX + VIEWPORT_MARGIN_PX;

    const top = openUpward
      ? rect.top - ESTIMATED_MENU_HEIGHT_PX - 4
      : rect.bottom + 4;
    const rawLeft = rect.right - MENU_WIDTH_PX;
    const maxLeft = window.innerWidth - MENU_WIDTH_PX - VIEWPORT_MARGIN_PX;
    const left = Math.max(VIEWPORT_MARGIN_PX, Math.min(rawLeft, maxLeft));
    setCoords({ top, left });
  }, []);

  useLayoutEffect(() => {
    if (!open) return;
    updatePosition();
  }, [open, updatePosition]);

  useEffect(() => {
    if (!open) return;

    const handlePointerDown = (event: MouseEvent) => {
      const target = event.target as Node | null;
      if (
        (triggerRef.current && triggerRef.current.contains(target)) ||
        (menuRef.current && menuRef.current.contains(target))
      ) {
        return;
      }
      setOpen(false);
    };

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setOpen(false);
        triggerRef.current?.focus();
      }
    };

    const handleScrollOrResize = () => {
      setOpen(false);
    };

    const mainEl = document.querySelector("main");
    document.addEventListener("mousedown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    window.addEventListener("scroll", handleScrollOrResize, true);
    mainEl?.addEventListener("scroll", handleScrollOrResize, { passive: true });
    window.addEventListener("resize", handleScrollOrResize);
    window.addEventListener("eog-sidebar-collapse-change", handleScrollOrResize);
    return () => {
      document.removeEventListener("mousedown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
      window.removeEventListener("scroll", handleScrollOrResize, true);
      mainEl?.removeEventListener("scroll", handleScrollOrResize);
      window.removeEventListener("resize", handleScrollOrResize);
      window.removeEventListener(
        "eog-sidebar-collapse-change",
        handleScrollOrResize,
      );
    };
  }, [open]);

  const isBusy = busyFormat !== null;

  return (
    <>
      <Button
        ref={triggerRef}
        type="button"
        size="sm"
        variant="secondary"
        disabled={disabled || isBusy}
        aria-haspopup="menu"
        aria-expanded={open}
        aria-label={`Download recording ${sessionId.slice(0, 8)}`}
        onClick={() => setOpen((prev) => !prev)}
      >
        <Download size={13} strokeWidth={1.5} />
        <span>{isBusy ? `${busyFormat.toUpperCase()}...` : "Download"}</span>
        <ChevronDown
          size={13}
          strokeWidth={1.5}
          className={cn(
            "text-muted-text transition-transform duration-150",
            open && "rotate-180",
          )}
        />
      </Button>

      {open && coords && typeof document !== "undefined"
        ? createPortal(
            <div
              ref={menuRef}
              role="menu"
              aria-label="Export recording format"
              style={{
                position: "fixed",
                top: coords.top,
                left: coords.left,
                width: MENU_WIDTH_PX,
                zIndex: 60,
              }}
              className="rounded-lg border border-hairline-strong bg-raised p-1 shadow-[0_8px_24px_rgba(0,0,0,0.55)]"
            >
              {EXPORT_FORMAT_OPTIONS.map((opt) => (
                <button
                  key={opt.format}
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setOpen(false);
                    onExport(sessionId, opt.format);
                  }}
                  className="flex w-full items-center justify-between rounded-md px-2.5 py-2 text-left text-xs text-primary-text transition-colors hover:bg-card focus:bg-card focus:outline-none"
                >
                  <span className="font-medium">{opt.label}</span>
                  <span className="text-[11px] text-muted-text">
                    {opt.description}
                  </span>
                </button>
              ))}
            </div>,
            document.body,
          )
        : null}
    </>
  );
}

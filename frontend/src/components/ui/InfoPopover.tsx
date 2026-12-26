"use client";

import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import { Info } from "lucide-react";
import { cn } from "@/lib/utils";

interface InfoPopoverProps {
  label: string;
  title?: string;
  children?: ReactNode;
  className?: string;
  iconSize?: number;
}

const VIEWPORT_MARGIN_PX = 8;
const POPOVER_MAX_WIDTH_PX = 312;

export function InfoPopover({
  label,
  title,
  children,
  className,
  iconSize = 14,
}: InfoPopoverProps) {
  const [open, setOpen] = useState(false);
  const [coords, setCoords] = useState<{
    top: number;
    left: number;
    width: number;
  } | null>(null);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);

  const updatePosition = useCallback(() => {
    const trigger = triggerRef.current;
    if (!trigger) return;
    const rect = trigger.getBoundingClientRect();
    const width = Math.min(
      POPOVER_MAX_WIDTH_PX,
      window.innerWidth - VIEWPORT_MARGIN_PX * 2,
    );
    const measuredHeight =
      popoverRef.current?.getBoundingClientRect().height ?? 96;
    const spaceBelow = window.innerHeight - rect.bottom;
    const openUpward =
      spaceBelow < measuredHeight + VIEWPORT_MARGIN_PX &&
      rect.top > measuredHeight + VIEWPORT_MARGIN_PX;

    const rawTop = openUpward
      ? rect.top - measuredHeight - 6
      : rect.bottom + 6;
    const maxTop = window.innerHeight - measuredHeight - VIEWPORT_MARGIN_PX;
    const top = Math.max(VIEWPORT_MARGIN_PX, Math.min(rawTop, maxTop));

    const maxLeft = window.innerWidth - width - VIEWPORT_MARGIN_PX;
    const left = Math.max(VIEWPORT_MARGIN_PX, Math.min(rect.left, maxLeft));
    setCoords({ top, left, width });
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
        (popoverRef.current && popoverRef.current.contains(target))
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

    const handleDismiss = () => {
      setOpen(false);
    };

    const mainEl = document.querySelector("main");
    document.addEventListener("mousedown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    window.addEventListener("scroll", handleDismiss, true);
    mainEl?.addEventListener("scroll", handleDismiss, { passive: true });
    window.addEventListener("resize", handleDismiss);
    window.addEventListener("eog-sidebar-collapse-change", handleDismiss);
    return () => {
      document.removeEventListener("mousedown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
      window.removeEventListener("scroll", handleDismiss, true);
      mainEl?.removeEventListener("scroll", handleDismiss);
      window.removeEventListener("resize", handleDismiss);
      window.removeEventListener("eog-sidebar-collapse-change", handleDismiss);
    };
  }, [open]);

  return (
    <>
      <button
        ref={triggerRef}
        type="button"
        aria-label={label}
        aria-expanded={open}
        aria-haspopup="dialog"
        title={label}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((prev) => !prev);
        }}
        className={cn(
          "inline-flex h-5 w-5 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-text transition-colors hover:bg-raised hover:text-primary-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60 print:hidden",
          open && "bg-raised text-accent",
          className,
        )}
      >
        <Info size={iconSize} strokeWidth={1.75} aria-hidden="true" />
      </button>

      {open && coords && typeof document !== "undefined"
        ? createPortal(
            <div
              ref={popoverRef}
              role="dialog"
              aria-label={title ?? label}
              style={{
                position: "fixed",
                top: coords.top,
                left: coords.left,
                width: coords.width,
                zIndex: 60,
              }}
              className="rounded-lg border border-hairline-strong bg-raised p-3 text-xs leading-relaxed text-secondary-text shadow-[0_8px_24px_rgba(0,0,0,0.55)] print:hidden"
            >
              {title ? (
                <div className="mb-1 font-medium text-primary-text">
                  {title}
                </div>
              ) : null}
              <div>{children}</div>
            </div>,
            document.body,
          )
        : null}
    </>
  );
}

"use client";

import {
  useEffect,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Activity,
  FileText,
  LineChart,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  ShieldAlert,
  Users,
  X,
} from "lucide-react";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { EogLoader } from "@/components/ui/EogLoader";
import { fetchBackendHealth } from "@/lib/api";
import { cn, formatModeLabel } from "@/lib/utils";
import { useAppDispatch, useAppSelector } from "@/store";
import { setBackendMeta, setConnectionState } from "@/store/telemetrySlice";

const NAV_ITEMS = [
  { href: "/", label: "Dashboard", icon: Activity },
  { href: "/patients", label: "Patients", icon: Users },
  { href: "/analysis", label: "Analysis", icon: LineChart },
  { href: "/reports", label: "Reports", icon: FileText },
] as const;

export const SIDEBAR_STORAGE_KEY = "eog-frontier.sidebar-collapsed";
export const SIDEBAR_TOGGLE_EVENT = "eog-sidebar-collapse-change";

let initialSplashShown = false;

function subscribeSidebarCollapsed(callback: () => void): () => void {
  const onStorage = (event: StorageEvent) => {
    if (event.key === SIDEBAR_STORAGE_KEY) callback();
  };
  window.addEventListener("storage", onStorage);
  window.addEventListener(SIDEBAR_TOGGLE_EVENT, callback);
  return () => {
    window.removeEventListener("storage", onStorage);
    window.removeEventListener(SIDEBAR_TOGGLE_EVENT, callback);
  };
}

function getSidebarCollapsedSnapshot(): boolean {
  try {
    return window.localStorage.getItem(SIDEBAR_STORAGE_KEY) === "1";
  } catch {
    return false;
  }
}

function getSidebarCollapsedServerSnapshot(): boolean {
  return false;
}

function persistSidebarCollapsed(next: boolean): void {
  try {
    window.localStorage.setItem(SIDEBAR_STORAGE_KEY, next ? "1" : "0");
  } catch {
    // Ignore storage quota/privacy-mode errors gracefully.
  }
  window.dispatchEvent(new Event(SIDEBAR_TOGGLE_EVENT));
}

export function AppShell({ children }: { children: ReactNode }) {
  const pathname = usePathname();
  const dispatch = useAppDispatch();
  const [mobileOpen, setMobileOpen] = useState(false);
  const [splashPhase, setSplashPhase] = useState<"visible" | "fading" | "gone">(
    () => (initialSplashShown ? "gone" : "visible"),
  );

  useEffect(() => {
    if (initialSplashShown) return;
    const fadeTimer = window.setTimeout(() => setSplashPhase("fading"), 650);
    const doneTimer = window.setTimeout(() => {
      initialSplashShown = true;
      setSplashPhase("gone");
    }, 950);
    return () => {
      window.clearTimeout(fadeTimer);
      window.clearTimeout(doneTimer);
    };
  }, []);

  const collapsed = useSyncExternalStore(
    subscribeSidebarCollapsed,
    getSidebarCollapsedSnapshot,
    getSidebarCollapsedServerSnapshot,
  );

  const connectionState = useAppSelector(
    (s) => s.telemetry.connectionState,
  );
  const operatingMode = useAppSelector((s) => s.telemetry.operatingMode);
  const backendDevice = useAppSelector((s) => s.telemetry.backendDevice);
  const sampleRateSps = useAppSelector((s) => s.telemetry.sampleRateSps);
  const isRecording = useAppSelector((s) => s.telemetry.isRecording);
  const reportsCount = useAppSelector((s) => s.clinical.reports.length);

  useEffect(() => {
    let active = true;
    const probe = () => {
      fetchBackendHealth().then((health) => {
        if (!active) return;
        if (health && health.status === "ok") {
          const pf = health.prefilter_config;
          const prefilterLabel =
            pf?.enabled && Array.isArray(pf.bandpass_hz)
              ? `${pf.bandpass_hz[0]}–${pf.bandpass_hz[1]} Hz${pf.notch_hz ? ` · ${pf.notch_hz} Hz notch` : ""}`
              : null;
          dispatch(
            setConnectionState(
              connectionState === "live" ? "live" : "backend_online",
            ),
          );
          dispatch(
            setBackendMeta({
              device: health.ml_device,
              dbDialect: health.db_dialect,
              sampleRateSps: health.default_sample_rate_sps,
              branchValidationStatuses: health.branch_validation_statuses,
              branchModelVersions: health.branch_model_versions,
              prefilterLabel,
            }),
          );
        } else {
          dispatch(setConnectionState("offline"));
          dispatch(
            setBackendMeta({
              device: "offline",
              dbDialect: "unconnected",
            }),
          );
        }
      });
    };
    probe();
    const timer =
      connectionState === "offline" ? window.setInterval(probe, 10000) : null;
    return () => {
      active = false;
      if (timer !== null) window.clearInterval(timer);
    };
  }, [dispatch, connectionState]);

  const handleToggleCollapsed = () => {
    persistSidebarCollapsed(!collapsed);
  };

  const renderSidebarBody = (isCollapsed: boolean, isMobileDrawer = false) => {
    const noticeSummary = `Prototype kit notice: TI ADS1299EEGFE-PDK + MMB0 is an evaluation kit, not an IEC 60601-1 certified device. ${sampleRateSps} SPS · 0x96 · CH1 H / CH2 V · Runtime: ${backendDevice}`;

    return (
      <div
        className={cn(
          "flex h-full flex-col overflow-hidden",
          isCollapsed ? "items-center px-2 py-4" : "p-4",
        )}
      >
        {/* Top brand + collapse/expand control (anchored) */}
        <div
          className={cn(
            "shrink-0",
            isCollapsed
              ? "mb-5 flex flex-col items-center gap-3"
              : "mb-6 flex items-center justify-between px-2 pt-1",
          )}
        >
          <Link
            href="/"
            className="flex items-center gap-2.5 text-primary-text"
            onClick={() => setMobileOpen(false)}
            title="EOG Frontier"
            aria-label="EOG Frontier home"
          >
            <svg
              width="20"
              height="20"
              viewBox="0 0 20 20"
              fill="none"
              aria-hidden="true"
              className="shrink-0"
            >
              <rect
                x="1"
                y="1"
                width="18"
                height="18"
                rx="5"
                stroke="#14b8a6"
                strokeWidth="1.5"
              />
              <path
                d="M4 10H7L8.5 6.5L10.5 13.5L12.5 8.5L14 10H16"
                stroke="#14b8a6"
                strokeWidth="1.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
            {isCollapsed ? null : (
              <span className="truncate text-[15px] font-semibold tracking-tight">
                EOG Frontier
              </span>
            )}
          </Link>

          {isMobileDrawer ? (
            <Button
              variant="ghost"
              size="icon"
              onClick={() => setMobileOpen(false)}
              aria-label="Close navigation"
            >
              <X size={16} strokeWidth={1.5} />
            </Button>
          ) : (
            <Button
              variant="ghost"
              size="icon"
              onClick={handleToggleCollapsed}
              aria-label={isCollapsed ? "Expand sidebar" : "Collapse sidebar"}
              aria-expanded={!isCollapsed}
              title={isCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            >
              {isCollapsed ? (
                <PanelLeftOpen size={16} strokeWidth={1.5} />
              ) : (
                <PanelLeftClose size={16} strokeWidth={1.5} />
              )}
            </Button>
          )}
        </div>

        {/* Internal scrollable nav list (only scrolls on short viewports) */}
        <nav
          className={cn(
            "flex min-h-0 w-full flex-1 flex-col gap-1 overflow-x-hidden overflow-y-auto",
            isCollapsed && "items-center",
          )}
          aria-label="Primary navigation"
        >
          {isCollapsed ? null : (
            <div className="shrink-0 px-2 pb-1 text-xs text-muted-text">
              Workbench
            </div>
          )}
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = pathname === item.href;
            const tooltip =
              item.href === "/reports" && reportsCount > 0
                ? `${item.label} (${reportsCount})`
                : item.label;
            return (
              <Link
                key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                title={isCollapsed ? tooltip : undefined}
                aria-label={item.label}
                aria-current={active ? "page" : undefined}
                className={cn(
                  "relative flex h-[34px] shrink-0 items-center rounded-lg text-sm transition-[background-color,color] duration-150",
                  isCollapsed
                    ? "w-10 justify-center px-0"
                    : "w-full justify-between px-2",
                  active
                    ? "bg-raised text-primary-text shadow-[inset_0_1px_0_rgba(255,255,255,0.08)]"
                    : "text-secondary-text hover:bg-raised/60 hover:text-primary-text",
                )}
              >
                <span className="flex items-center gap-2.5">
                  <Icon
                    size={16}
                    strokeWidth={1.5}
                    className={active ? "text-accent" : "text-muted-text"}
                  />
                  {isCollapsed ? null : (
                    <span className="truncate">{item.label}</span>
                  )}
                </span>
                {item.href === "/reports" && reportsCount > 0 ? (
                  isCollapsed ? (
                    <span
                      aria-hidden="true"
                      className="absolute top-1.5 right-1.5 h-1.5 w-1.5 rounded-full bg-accent"
                    />
                  ) : (
                    <span className="font-mono text-xs text-muted-text tabular-nums">
                      {reportsCount}
                    </span>
                  )
                ) : null}
              </Link>
            );
          })}
        </nav>

        {/* Bottom anchored prototype kit notice */}
        <div className={cn("shrink-0 pt-3", isCollapsed ? "" : "w-full")}>
          {isCollapsed ? (
            <div
              role="note"
              title={noticeSummary}
              aria-label={noticeSummary}
              tabIndex={0}
              className="flex h-10 w-10 items-center justify-center rounded-xl border border-hairline bg-card text-warning focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60"
            >
              <ShieldAlert size={16} strokeWidth={1.5} />
            </div>
          ) : (
            <div className="flex flex-col gap-3 rounded-xl border border-hairline bg-card p-3">
              <div className="flex items-center gap-2 text-xs text-secondary-text">
                <ShieldAlert
                  size={14}
                  strokeWidth={1.5}
                  className="shrink-0 text-warning"
                />
                <span className="truncate">Prototype kit notice</span>
              </div>
              <p className="text-xs leading-relaxed text-muted-text">
                TI ADS1299EEGFE-PDK + MMB0 is an evaluation kit, not an IEC
                60601-1 certified device.
              </p>
              <div className="flex flex-col gap-1 border-t border-hairline pt-2 font-mono text-[11px] text-muted-text">
                <div className="flex justify-between gap-2">
                  <span>Rate</span>
                  <span className="truncate text-secondary-text">
                    {sampleRateSps} SPS · 0x96
                  </span>
                </div>
                <div className="flex justify-between gap-2">
                  <span>Channels</span>
                  <span className="truncate text-secondary-text">
                    CH1 H · CH2 V
                  </span>
                </div>
                <div className="flex justify-between gap-2">
                  <span>Runtime</span>
                  <span className="truncate text-secondary-text">
                    {backendDevice}
                  </span>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    );
  };

  return (
    <div className="flex h-screen w-full overflow-hidden bg-page text-primary-text print:block print:h-auto print:overflow-visible">
      <aside
        data-collapsed={collapsed ? "true" : "false"}
        className={cn(
          "hidden h-screen shrink-0 overflow-hidden border-r border-hairline bg-sidebar transition-[width] duration-200 ease-[var(--ease-ui)] md:block print:hidden",
          collapsed ? "w-[64px]" : "w-[240px]",
        )}
      >
        {renderSidebarBody(collapsed, false)}
      </aside>

      {mobileOpen ? (
        <div className="fixed inset-0 z-50 flex md:hidden print:hidden">
          <div className="h-screen w-[260px] border-r border-hairline bg-sidebar">
            {renderSidebarBody(false, true)}
          </div>
          <button
            type="button"
            className="flex-1 bg-black/60"
            onClick={() => setMobileOpen(false)}
            aria-label="Dismiss menu backdrop"
          />
        </div>
      ) : null}

      <div className="flex h-screen min-w-0 flex-1 flex-col overflow-hidden print:block print:h-auto print:overflow-visible">
        <header className="z-30 flex h-14 shrink-0 items-center justify-between gap-4 border-b border-hairline bg-page/95 px-4 backdrop-blur-sm sm:px-6 print:hidden">
          <div className="flex items-center gap-3">
            <Button
              variant="ghost"
              size="icon"
              className="md:hidden"
              onClick={() => setMobileOpen(true)}
              aria-label="Open navigation"
            >
              <Menu size={18} strokeWidth={1.5} />
            </Button>
            <div className="hidden items-center gap-2 font-mono text-xs text-muted-text sm:flex">
              <span className="rounded-md border border-hairline bg-raised px-2 py-0.5 text-secondary-text">
                CH1 H-EOG
              </span>
              <span className="rounded-md border border-hairline bg-raised px-2 py-0.5 text-secondary-text">
                CH2 V-EOG
              </span>
              <span>CH3–8 PD (0x81)</span>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <Badge variant="neutral" className="hidden font-mono sm:inline-flex">
              {formatModeLabel(operatingMode)}
            </Badge>
            <Badge
              variant={
                isRecording
                  ? "positive"
                  : connectionState === "live"
                    ? "positive"
                    : connectionState === "backend_online"
                      ? "accent"
                      : "warning"
              }
            >
              <span
                className={cn(
                  "h-1.5 w-1.5 rounded-full",
                  isRecording || connectionState === "live"
                    ? "bg-positive"
                    : connectionState === "backend_online"
                      ? "bg-accent"
                      : "bg-warning",
                )}
              />
              {isRecording
                ? "Recording live"
                : connectionState === "live"
                  ? "Live ADS1299 stream"
                  : connectionState === "backend_online"
                    ? "Backend online · waiting"
                    : "Disconnected"}
            </Badge>
          </div>
        </header>

        <main className="min-h-0 flex-1 overflow-y-auto print:h-auto print:overflow-visible">
          <div className="mx-auto w-full max-w-[1480px] px-4 py-6 sm:px-6 lg:px-8 print:max-w-none print:p-0">
            {children}
          </div>
        </main>
      </div>

      {splashPhase !== "gone" ? (
        <div
          aria-hidden={splashPhase === "fading"}
          className={cn(
            "fixed inset-0 z-[100] flex items-center justify-center bg-[#0a0f12]/95 transition-opacity duration-300 print:hidden",
            splashPhase === "fading"
              ? "pointer-events-none opacity-0"
              : "opacity-100",
          )}
        >
          <EogLoader size="splash" ariaLabel="Loading" />
        </div>
      ) : null}
    </div>
  );
}

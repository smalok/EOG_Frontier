"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
  AlertTriangle,
  ArrowRight,
  Check,
  CheckCircle2,
  Circle,
  Copy,
  Eye,
  EyeOff,
  Maximize2,
  Pause,
  Play,
  Plus,
  Radio,
  RefreshCw,
  ShieldAlert,
  Square,
  Trash2,
  Usb,
  Volume2,
  VolumeX,
  Waves,
  Wifi,
  WifiOff,
} from "lucide-react";
import {
  OculomotorStimulusOverlay,
  tryEnterStimulusFullscreen,
  tryExitStimulusFullscreen,
  unlockStimulusAudio,
  type StimulusOverlayPhase,
} from "@/components/features/OculomotorStimulusOverlay";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
} from "@/components/ui/Card";
import { InfoPopover } from "@/components/ui/InfoPopover";
import { Input } from "@/components/ui/Input";
import {
  RawOscilloscopeBuffer,
  WaveformCanvas,
  type YScaleMode,
} from "@/components/waveform/WaveformCanvas";
import {
  connectUsbSerial,
  createPatient,
  disconnectUsbSerial,
  fetchAcquisitionStatus,
  fetchPatients,
  fetchUsbPorts,
  mapAcquisitionStatus,
  mapRecordingStatus,
  setPreviewEnabled,
  startTimedRecording,
  stopTimedRecording,
  switchAcquisitionMode,
  type RawAcquisitionStatus,
  type RawRecordingStatus,
} from "@/lib/api";
import { getTelemetrySocket } from "@/lib/socket";
import { formatDurationSeconds } from "@/lib/utils";
import { useAppDispatch, useAppSelector } from "@/store";
import {
  setActiveSessionId,
  setConnectionState,
  setLeadOffWarning,
  setOperatingMode,
  setRecordingActive,
} from "@/store/telemetrySlice";
import type {
  AcquisitionMode,
  AcquisitionStatus,
  PatientRecord,
  RecordingStatus,
  UsbPortInfo,
} from "@/types/clinical";

const DURATION_OPTIONS = [
  { sec: 30, label: "30s" },
  { sec: 60, label: "1 min" },
  { sec: 120, label: "2 min" },
  { sec: 180, label: "3 min" },
  { sec: 240, label: "4 min" },
] as const;

export function LiveMonitorView() {
  const dispatch = useAppDispatch();
  const telemetry = useAppSelector((s) => s.telemetry);
  const [acqStatus, setAcqStatus] = useState<AcquisitionStatus | null>(null);
  const [usbPorts, setUsbPorts] = useState<UsbPortInfo[]>([]);
  const [selectedPort, setSelectedPort] = useState<string>("");
  const [sessionInput, setSessionInput] = useState<string | null>(null);
  const [patients, setPatients] = useState<PatientRecord[]>([]);
  const [selectedPatientId, setSelectedPatientId] = useState<string>("");
  const [durationSec, setDurationSec] = useState<number>(60);
  const [showQuickCreate, setShowQuickCreate] = useState(false);
  const [quickCode, setQuickCode] = useState("");
  const [quickName, setQuickName] = useState("");
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [copiedWs, setCopiedWs] = useState(false);
  const [yScaleMode, setYScaleMode] = useState<YScaleMode>("auto");
  const [windowSec, setWindowSec] = useState<5 | 10>(10);
  const [displayPaused, setDisplayPaused] = useState(false);
  const [stimulusEnabled, setStimulusEnabled] = useState(true);
  const [audioCueEnabled, setAudioCueEnabled] = useState(true);
  const [stimulusPhase, setStimulusPhase] =
    useState<StimulusOverlayPhase>("closed");
  const [stimulusDurationSec, setStimulusDurationSec] = useState<number>(60);
  const [stimulusInitialElapsedSec, setStimulusInitialElapsedSec] =
    useState<number>(0);
  const [liveStats, setLiveStats] = useState({
    samplesReceived: 0,
    leadOffOk: true,
    hasData: false,
    sampleRateSps: 250,
  });

  const isStimulusOverlayOpen = stimulusPhase !== "closed";
  const socketEnabled = telemetry.connectionState !== "offline";
  const activeSessionId = telemetry.activeSessionId;
  const sessionDraft = sessionInput ?? activeSessionId;
  const oscBufferRef = useRef<RawOscilloscopeBuffer>(new RawOscilloscopeBuffer(2500));
  const isLiveRef = useRef(false);
  const prevRecordingRef = useRef(false);
  const urlAppliedRef = useRef(false);
  const stimulusOpenRef = useRef(false);
  const stimulusPhaseRef = useRef<StimulusOverlayPhase>("closed");
  const startResolvedRef = useRef(false);
  const countdownDoneRef = useRef(false);
  const cancelledDuringStartRef = useRef(false);
  const recordStartGenRef = useRef(0);
  const trackingWallStartMsRef = useRef<number | null>(null);

  useEffect(() => {
    stimulusOpenRef.current = isStimulusOverlayOpen;
    stimulusPhaseRef.current = stimulusPhase;
  }, [isStimulusOverlayOpen, stimulusPhase]);

  // Throttled 4 Hz UI stats sampler decoupled from the 25 Hz chunk stream & 60 FPS canvas.
  // Skips DOM updates while the full-screen stimulus overlay occludes this view.
  useEffect(() => {
    const syncStats = () => {
      if (stimulusOpenRef.current) return;
      const buf = oscBufferRef.current;
      setLiveStats((prev) => {
        const hasData = buf.count >= 2;
        if (
          prev.samplesReceived === buf.totalSamplesReceived &&
          prev.leadOffOk === buf.lastLeadOffOk &&
          prev.hasData === hasData &&
          prev.sampleRateSps === buf.sampleRateSps
        ) {
          return prev;
        }
        return {
          samplesReceived: buf.totalSamplesReceived,
          leadOffOk: buf.lastLeadOffOk,
          hasData,
          sampleRateSps: buf.sampleRateSps,
        };
      });
    };
    if (!isStimulusOverlayOpen) {
      syncStats();
    }
    const id = window.setInterval(syncStats, 250);
    return () => window.clearInterval(id);
  }, [isStimulusOverlayOpen]);

  useEffect(() => {
    if (urlAppliedRef.current) return;
    urlAppliedRef.current = true;
    const params = new URLSearchParams(window.location.search);
    const requested = params.get("session")?.trim();
    if (requested && requested !== activeSessionId) {
      dispatch(setActiveSessionId(requested));
    }
  }, [activeSessionId, dispatch]);

  const refreshPorts = useCallback(async () => {
    try {
      const ports = await fetchUsbPorts();
      setUsbPorts(ports);
      setSelectedPort((prev) => {
        if (prev && ports.some((p) => p.device === prev)) return prev;
        const preferred = ports.find((p) => p.isLikelyEsp32) ?? ports[0];
        return preferred?.device ?? "";
      });
    } catch {
      // Backend might be offline; status banner already reflects connectivity.
    }
  }, []);

  const refreshWifiStatus = useCallback(async () => {
    try {
      const next = await fetchAcquisitionStatus();
      setAcqStatus(next);
      dispatch(setRecordingActive(next.recording.isRecording));
    } catch {
      // Backend might be offline; status banner already reflects connectivity.
    }
  }, [dispatch]);

  useEffect(() => {
    if (!socketEnabled) return;
    let active = true;
    Promise.all([fetchAcquisitionStatus(), fetchPatients(), fetchUsbPorts()])
      .then(([status, pts, ports]) => {
        if (!active) return;
        setAcqStatus(status);
        dispatch(setRecordingActive(status.recording.isRecording));
        dispatch(
          setOperatingMode(
            status.activeMode === "mode1_usb"
              ? "mode_1_usb_isolated"
              : "mode_2_battery_wireless",
          ),
        );
        setPatients(pts);
        const urlPatientId =
          new URLSearchParams(window.location.search).get("patient")?.trim() ||
          null;
        setSelectedPatientId((prev) => {
          if (
            urlPatientId &&
            pts.some((p) => p.id === urlPatientId && p.consentActive)
          ) {
            return urlPatientId;
          }
          if (prev && pts.some((p) => p.id === prev && p.consentActive)) {
            return prev;
          }
          return pts.find((p) => p.consentActive)?.id ?? "";
        });
        setUsbPorts(ports);
        setSelectedPort((prev) => {
          if (prev && ports.some((p) => p.device === prev)) return prev;
          const preferred = ports.find((p) => p.isLikelyEsp32) ?? ports[0];
          return preferred?.device ?? "";
        });
      })
      .catch(() => undefined);
    const poll = window.setInterval(() => {
      void fetchAcquisitionStatus()
        .then((next) => {
          if (!active) return;
          setAcqStatus(next);
          dispatch(setRecordingActive(next.recording.isRecording));
          const sock = getTelemetrySocket();
          if (!sock.connected) {
            sock.connect();
          }
        })
        .catch(() => undefined);
    }, 3000);
    return () => {
      active = false;
      window.clearInterval(poll);
    };
  }, [socketEnabled, dispatch]);

  useEffect(() => {
    if (!socketEnabled) return;
    const socket = getTelemetrySocket();

    const joinRoom = () => {
      socket.emit("join_session", {
        session_id: activeSessionId,
        role: "clinician",
      });
    };

    const onRawChunk = (payload: {
      sample_rate_sps?: number;
      h_eog_uv?: number[];
      v_eog_uv?: number[];
      lead_off_ok?: boolean;
    }) => {
      if (
        !Array.isArray(payload.h_eog_uv) ||
        !Array.isArray(payload.v_eog_uv) ||
        payload.h_eog_uv.length === 0 ||
        payload.h_eog_uv.length !== payload.v_eog_uv.length
      ) {
        return;
      }
      const loff = payload.lead_off_ok ?? true;
      oscBufferRef.current.push(
        payload.h_eog_uv,
        payload.v_eog_uv,
        loff,
        typeof payload.sample_rate_sps === "number"
          ? payload.sample_rate_sps
          : 250,
      );
      if (loff) {
        dispatch(setLeadOffWarning(null));
      }
      if (!isLiveRef.current) {
        isLiveRef.current = true;
        dispatch(setConnectionState("live"));
      }
    };

    const onAcquisitionStatus = (raw: RawAcquisitionStatus) => {
      if (!raw || typeof raw.active_mode !== "string") return;
      const mapped = mapAcquisitionStatus(raw);
      setAcqStatus(mapped);
      dispatch(setRecordingActive(mapped.recording.isRecording));
      dispatch(
        setOperatingMode(
          mapped.activeMode === "mode1_usb"
            ? "mode_1_usb_isolated"
            : "mode_2_battery_wireless",
        ),
      );
    };

    const onRecordingStatus = (raw: RawRecordingStatus) => {
      if (!raw || typeof raw.is_recording !== "boolean") return;
      const rec: RecordingStatus = mapRecordingStatus(raw);
      dispatch(setRecordingActive(rec.isRecording));
      setAcqStatus((prev) => (prev ? { ...prev, recording: rec } : prev));
    };

    const onLeadOffWarning = (payload: {
      affected_channels?: string[];
      message?: string;
    }) => {
      dispatch(
        setLeadOffWarning({
          affectedChannels: Array.isArray(payload.affected_channels)
            ? payload.affected_channels
            : [],
          message:
            payload.message ??
            "Electrode contact warning detected. Re-prep skin and verify reference lead.",
        }),
      );
    };

    socket.on("connect", joinRoom);
    socket.io.on("reconnect", joinRoom);
    socket.on("raw_chunk", onRawChunk);
    socket.on("acquisition_status", onAcquisitionStatus);
    socket.on("recording_status", onRecordingStatus);
    socket.on("lead_off_warning", onLeadOffWarning);

    if (socket.connected) {
      joinRoom();
    } else {
      socket.connect();
    }

    return () => {
      isLiveRef.current = false;
      socket.off("connect", joinRoom);
      socket.io.off("reconnect", joinRoom);
      socket.off("raw_chunk", onRawChunk);
      socket.off("acquisition_status", onAcquisitionStatus);
      socket.off("recording_status", onRecordingStatus);
      socket.off("lead_off_warning", onLeadOffWarning);
      socket.disconnect();
    };
  }, [dispatch, socketEnabled, activeSessionId]);

  const activeMode: AcquisitionMode =
    acqStatus?.activeMode ??
    (telemetry.operatingMode === "mode_1_usb_isolated"
      ? "mode1_usb"
      : "mode2_wifi");
  const recording = acqStatus?.recording ?? null;
  const isRecording = Boolean(recording?.isRecording);
  const previewEnabled = Boolean(acqStatus?.previewEnabled);
  const streamActive = Boolean(acqStatus?.streamActive ?? (isRecording || previewEnabled));
  const activeTransportConnected =
    activeMode === "mode1_usb"
      ? Boolean(acqStatus?.usb.connected)
      : Boolean(acqStatus?.wifi.connected);
  const { leadOffWarning } = telemetry;

  useEffect(() => {
    if (prevRecordingRef.current && !isRecording) {
      setDisplayPaused(false);
      isLiveRef.current = false;
      trackingWallStartMsRef.current = null;
      if (
        stimulusPhaseRef.current === "tracking" ||
        stimulusPhaseRef.current === "starting"
      ) {
        setStimulusPhase("complete");
      }
    }
    prevRecordingRef.current = isRecording;
  }, [isRecording]);

  const handleClearScope = () => {
    oscBufferRef.current.clear();
    setLiveStats({
      samplesReceived: 0,
      leadOffOk: true,
      hasData: false,
      sampleRateSps: telemetry.sampleRateSps,
    });
  };

  const handleTogglePreview = async () => {
    if (!activeTransportConnected || isRecording) return;
    const nextEnabled = !previewEnabled;
    setActionError(null);
    setBusyAction("preview-toggle");
    try {
      if (nextEnabled) {
        oscBufferRef.current.clear();
        setLiveStats({
          samplesReceived: 0,
          leadOffOk: true,
          hasData: false,
          sampleRateSps: telemetry.sampleRateSps,
        });
        setDisplayPaused(false);
        isLiveRef.current = false;
      } else {
        isLiveRef.current = false;
      }
      const next = await setPreviewEnabled(nextEnabled);
      setAcqStatus(next);
    } catch (err: unknown) {
      setActionError(
        err instanceof Error ? err.message : "Could not toggle preview",
      );
    } finally {
      setBusyAction(null);
    }
  };

  const handleModeSwitch = async (mode: AcquisitionMode) => {
    setActionError(null);
    setBusyAction(`mode-${mode}`);
    try {
      oscBufferRef.current.clear();
      setLiveStats({
        samplesReceived: 0,
        leadOffOk: true,
        hasData: false,
        sampleRateSps: telemetry.sampleRateSps,
      });
      setDisplayPaused(false);
      isLiveRef.current = false;
      const next = await switchAcquisitionMode(mode);
      setAcqStatus(next);
      dispatch(
        setOperatingMode(
          mode === "mode1_usb"
            ? "mode_1_usb_isolated"
            : "mode_2_battery_wireless",
        ),
      );
      if (mode === "mode1_usb") {
        await refreshPorts();
      }
    } catch (err: unknown) {
      setActionError(err instanceof Error ? err.message : "Mode switch failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleConnectUsb = async () => {
    if (!selectedPort) {
      setActionError("Select a COM port before connecting.");
      return;
    }
    const targetRoom = sessionDraft.trim() || activeSessionId;
    setActionError(null);
    setBusyAction("usb-connect");
    try {
      if (targetRoom !== activeSessionId) {
        dispatch(setActiveSessionId(targetRoom));
      } else {
        const sock = getTelemetrySocket();
        if (sock.connected) {
          sock.emit("join_session", {
            session_id: targetRoom,
            role: "clinician",
          });
        } else {
          sock.connect();
        }
      }
      const next = await connectUsbSerial({
        port: selectedPort,
        baud: 115200,
        sessionId: targetRoom,
      });
      oscBufferRef.current.clear();
      setLiveStats({
        samplesReceived: 0,
        leadOffOk: true,
        hasData: false,
        sampleRateSps: telemetry.sampleRateSps,
      });
      setDisplayPaused(false);
      isLiveRef.current = false;
      setAcqStatus(next);
    } catch (err: unknown) {
      setActionError(err instanceof Error ? err.message : "USB connect failed");
    } finally {
      setBusyAction(null);
    }
  };

  const handleDisconnectUsb = async () => {
    setActionError(null);
    setBusyAction("usb-disconnect");
    try {
      const next = await disconnectUsbSerial();
      isLiveRef.current = false;
      setAcqStatus(next);
    } catch (err: unknown) {
      setActionError(
        err instanceof Error ? err.message : "USB disconnect failed",
      );
    } finally {
      setBusyAction(null);
    }
  };

  const handleQuickCreatePatient = async () => {
    const code = quickCode.trim();
    const name = quickName.trim();
    if (!code || !name) return;
    setActionError(null);
    setBusyAction("quick-patient");
    try {
      const created = await createPatient({
        externalCode: code,
        displayName: name,
      });
      setPatients((prev) => [created, ...prev]);
      setSelectedPatientId(created.id);
      setQuickCode("");
      setQuickName("");
      setShowQuickCreate(false);
    } catch (err: unknown) {
      setActionError(
        err instanceof Error ? err.message : "Could not register patient",
      );
    } finally {
      setBusyAction(null);
    }
  };

  const beginTimedRecording = useCallback(
    async (
      targetDurationSec: number,
      fromStimulus: boolean,
      warmupSec: number,
    ) => {
      const gen = ++recordStartGenRef.current;
      startResolvedRef.current = false;
      setActionError(null);
      setBusyAction("rec-start");
      try {
        oscBufferRef.current.clear();
        setLiveStats({
          samplesReceived: 0,
          leadOffOk: true,
          hasData: false,
          sampleRateSps: telemetry.sampleRateSps,
        });
        setDisplayPaused(false);
        isLiveRef.current = false;
        const rec = await startTimedRecording({
          patientId: selectedPatientId,
          durationSec: targetDurationSec,
          mode: activeMode,
          sessionId: sessionDraft.trim() || activeSessionId,
          warmupSec,
        });
        if (fromStimulus && cancelledDuringStartRef.current) {
          // User cancelled during the POST roundtrip — abort the newly created warm-up session.
          try {
            const stopped = await stopTimedRecording();
            setAcqStatus((prev) =>
              prev
                ? { ...prev, previewEnabled: false, streamActive: false, recording: stopped }
                : prev,
            );
          } catch {
            // Best-effort abort; UI already returned to idle.
          }
          return;
        }
        startResolvedRef.current = true;
        setAcqStatus((prev) =>
          prev ? { ...prev, streamActive: true, recording: rec } : prev,
        );
        if (fromStimulus && recordStartGenRef.current === gen && countdownDoneRef.current) {
          trackingWallStartMsRef.current = performance.now();
          setStimulusInitialElapsedSec(0);
          setStimulusPhase((curr) => (curr === "starting" ? "tracking" : curr));
        }
      } catch (err: unknown) {
        if (recordStartGenRef.current === gen) {
          setActionError(
            err instanceof Error ? err.message : "Could not start recording",
          );
          if (fromStimulus) {
            setStimulusPhase("closed");
            void tryExitStimulusFullscreen();
          }
        }
      } finally {
        if (recordStartGenRef.current === gen) {
          setBusyAction(null);
        }
      }
    },
    [
      activeMode,
      activeSessionId,
      selectedPatientId,
      sessionDraft,
      telemetry.sampleRateSps,
    ],
  );

  const handleStartRecording = () => {
    if (!selectedPatientId) {
      setActionError("Select or register a patient before recording.");
      return;
    }
    if (!activeTransportConnected) {
      setActionError(
        activeMode === "mode1_usb"
          ? "Connect your ESP32-S3 COM port before starting a timed recording."
          : "Connect your battery ESP32-S3 over Wi-Fi before starting a timed recording.",
      );
      return;
    }
    if (!stimulusEnabled) {
      // Free-gaze capture: automatic 3.0 s sensor settle discard before clean duration_sec save.
      void beginTimedRecording(durationSec, false, 3);
      return;
    }
    setActionError(null);
    if (audioCueEnabled) {
      unlockStimulusAudio();
    }
    // Option A: open 4.0 s countdown and start backend 4.0 s RAM pre-roll discard simultaneously.
    cancelledDuringStartRef.current = false;
    countdownDoneRef.current = false;
    trackingWallStartMsRef.current = null;
    setStimulusDurationSec(durationSec);
    setStimulusInitialElapsedSec(0);
    setStimulusPhase("countdown");
    void tryEnterStimulusFullscreen();
    void beginTimedRecording(durationSec, true, 4);
  };

  const handleCountdownComplete = useCallback(() => {
    if (cancelledDuringStartRef.current) return;
    countdownDoneRef.current = true;
    if (startResolvedRef.current) {
      trackingWallStartMsRef.current = performance.now();
      setStimulusInitialElapsedSec(0);
      setStimulusPhase("tracking");
    } else {
      setStimulusPhase("starting");
    }
  }, []);

  const handleCancelCountdown = useCallback(() => {
    recordStartGenRef.current += 1;
    cancelledDuringStartRef.current = true;
    countdownDoneRef.current = false;
    const wasStarted = startResolvedRef.current;
    startResolvedRef.current = false;
    setStimulusPhase("closed");
    setBusyAction(null);
    void tryExitStimulusFullscreen();
    if (wasStarted) {
      void stopTimedRecording()
        .then((stopped) => {
          isLiveRef.current = false;
          setAcqStatus((prev) =>
            prev
              ? { ...prev, previewEnabled: false, streamActive: false, recording: stopped }
              : prev,
          );
        })
        .catch(() => undefined);
    }
  }, []);

  const handleMinimizeStimulus = useCallback(() => {
    setStimulusPhase("closed");
    void tryExitStimulusFullscreen();
  }, []);

  const handleReopenStimulus = useCallback(() => {
    if (!isRecording) return;
    if (audioCueEnabled) {
      unlockStimulusAudio();
    }
    const target = recording?.targetDurationSec ?? stimulusDurationSec;
    const wallElapsedSec =
      trackingWallStartMsRef.current !== null
        ? Math.max(0, (performance.now() - trackingWallStartMsRef.current) / 1000)
        : 0;
    const resumedElapsedSec = Math.max(recording?.elapsedSec ?? 0, wallElapsedSec);
    setStimulusDurationSec(target);
    setStimulusInitialElapsedSec(Math.min(target, resumedElapsedSec));
    setStimulusPhase("tracking");
    void tryEnterStimulusFullscreen();
  }, [
    audioCueEnabled,
    isRecording,
    recording?.elapsedSec,
    recording?.targetDurationSec,
    stimulusDurationSec,
  ]);

  const handleStimulusDurationReached = useCallback(() => {
    setStimulusPhase((curr) => (curr === "tracking" ? "complete" : curr));
  }, []);

  const handleCloseStimulusComplete = useCallback(() => {
    setStimulusPhase("closed");
    void tryExitStimulusFullscreen();
  }, []);

  const handleStopRecording = async () => {
    setActionError(null);
    setBusyAction("rec-stop");
    try {
      const rec = await stopTimedRecording();
      isLiveRef.current = false;
      setAcqStatus((prev) =>
        prev
          ? { ...prev, previewEnabled: false, streamActive: false, recording: rec }
          : prev,
      );
    } catch (err: unknown) {
      setActionError(
        err instanceof Error ? err.message : "Could not stop recording",
      );
    } finally {
      setBusyAction(null);
    }
  };

  const handleJoinRoom = () => {
    const cleaned = sessionDraft.trim();
    if (!cleaned) return;
    dispatch(setActiveSessionId(cleaned));
    setSessionInput(null);
  };

  const handleCopyWsUrl = async () => {
    const url = acqStatus?.wifi.primaryWsUrl;
    if (!url) return;
    try {
      await navigator.clipboard.writeText(url);
      setCopiedWs(true);
      window.setTimeout(() => setCopiedWs(false), 1800);
    } catch {
      // Clipboard may be unavailable in restricted contexts.
    }
  };

  const progressPct =
    recording && recording.isRecording && recording.targetSamples
      ? Math.min(
          100,
          Math.round((recording.recordedSamples / recording.targetSamples) * 100),
        )
      : recording && recording.isRecording && recording.targetDurationSec
        ? Math.min(
            100,
            Math.round((recording.elapsedSec / recording.targetDurationSec) * 100),
          )
        : 0;

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div className="flex items-center gap-2">
          <h1 className="text-2xl font-medium tracking-tight text-primary-text">
            Live biopotential dashboard
          </h1>
          <InfoPopover label="About live biopotential dashboard">
            Pure-raw continuous 250 SPS oscilloscope and lossless recording.
            Causal filtering (0.5–40 Hz + notch), Two-Stage denoising, 1 s
            epoch segmentation, feature extraction, and 4-branch classification
            run post-capture on{" "}
            <Link
              href="/analysis"
              className="text-primary-text underline underline-offset-2"
            >
              Analysis
            </Link>
            . Evaluation kit output is not an IEC 60601-1 clinical diagnosis.
          </InfoPopover>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button
            size="sm"
            variant={activeMode === "mode1_usb" ? "accent" : "secondary"}
            disabled={!socketEnabled || busyAction !== null}
            onClick={() => void handleModeSwitch("mode1_usb")}
          >
            <Usb size={14} strokeWidth={1.5} />
            Mode 1 USB (2× MOPP)
          </Button>
          <Button
            size="sm"
            variant={activeMode === "mode2_wifi" ? "accent" : "secondary"}
            disabled={!socketEnabled || busyAction !== null}
            onClick={() => void handleModeSwitch("mode2_wifi")}
          >
            <Radio size={14} strokeWidth={1.5} />
            Mode 2 Battery Wi-Fi
          </Button>
        </div>
      </div>

      {actionError ? (
        <div
          role="alert"
          className="rounded-lg border border-warning/35 bg-warning-muted px-4 py-2.5 text-xs text-warning"
        >
          {actionError}
        </div>
      ) : null}

      {acqStatus?.usb.lastError ? (
        <div
          role="alert"
          className="rounded-lg border border-negative/35 bg-negative-muted px-4 py-2.5 text-xs text-negative"
        >
          USB acquisition error: {acqStatus.usb.lastError}
        </div>
      ) : null}

      {acqStatus?.usb.connected &&
      acqStatus.streamActive &&
      !acqStatus.usb.lastError &&
      acqStatus.usb.consumerStalled ? (
        <div
          role="alert"
          className="rounded-lg border border-warning/35 bg-warning-muted px-4 py-2.5 text-xs text-warning"
        >
          Receiving serial frames ({acqStatus.usb.framesParsed} frames) but live raw display stream paused ({acqStatus.usb.stallSeconds.toFixed(1)}s since last chunk).
        </div>
      ) : null}

      {acqStatus && acqStatus.usb.droppedPreviewChunks > 0 ? (
        <div
          role="alert"
          className="rounded-lg border border-warning/35 bg-warning-muted px-4 py-2.5 text-xs text-warning"
        >
          Display preview dropped {acqStatus.usb.droppedPreviewChunks} old chunk{acqStatus.usb.droppedPreviewChunks === 1 ? "" : "s"} under UI load. Continuous raw recording remains lossless.
        </div>
      ) : null}

      {/* Transport Connection Panel (Mode 1 USB direct COM picker OR Mode 2 Wi-Fi LAN info) */}
      <Card>
        <CardContent className="flex flex-col gap-3 p-4">
          {activeMode === "mode1_usb" ? (
            <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
              <div className="flex flex-wrap items-center gap-2">
                <label
                  htmlFor="usb-port-select"
                  className="text-xs text-muted-text"
                >
                  USB serial port
                </label>
                <select
                  id="usb-port-select"
                  value={selectedPort}
                  onChange={(e) => setSelectedPort(e.target.value)}
                  disabled={Boolean(acqStatus?.usb.connected) || !socketEnabled}
                  className="h-8 min-w-[220px] rounded-lg border border-hairline bg-raised px-2.5 font-mono text-xs text-primary-text focus-visible:border-accent/60 focus-visible:outline-none disabled:opacity-50"
                >
                  {usbPorts.length === 0 ? (
                    <option value="">No serial ports detected</option>
                  ) : (
                    usbPorts.map((p) => (
                      <option key={p.device} value={p.device}>
                        {p.device}
                        {p.isLikelyEsp32 ? " (ESP32/CP210x)" : ""} — {p.description}
                      </option>
                    ))
                  )}
                </select>
                <Button
                  size="sm"
                  variant="ghost"
                  disabled={!socketEnabled || Boolean(acqStatus?.usb.connected)}
                  onClick={() => void refreshPorts()}
                  aria-label="Refresh serial ports"
                >
                  <RefreshCw size={14} strokeWidth={1.5} />
                  Refresh
                </Button>
                {acqStatus?.usb.connected ? (
                  <Button
                    size="sm"
                    variant="destructive"
                    disabled={busyAction === "usb-disconnect"}
                    onClick={() => void handleDisconnectUsb()}
                  >
                    Disconnect
                  </Button>
                ) : (
                  <Button
                    size="sm"
                    variant="accent"
                    disabled={
                      !socketEnabled ||
                      !selectedPort ||
                      busyAction === "usb-connect"
                    }
                    onClick={() => void handleConnectUsb()}
                  >
                    <Usb size={14} strokeWidth={1.5} />
                    {busyAction === "usb-connect" ? "Opening..." : "Connect USB"}
                  </Button>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-3 text-xs">
                <Badge
                  variant={
                    !acqStatus?.usb.connected
                      ? "neutral"
                      : streamActive
                        ? "positive"
                        : "neutral"
                  }
                >
                  {!acqStatus?.usb.connected
                    ? "USB disconnected"
                    : streamActive
                      ? `USB live · ${acqStatus.usb.port}`
                      : `USB standby · ${acqStatus.usb.port}`}
                </Badge>
                {acqStatus?.usb.connected ? (
                  streamActive || acqStatus.usb.samplesEmitted > 0 ? (
                    <span className="font-mono text-muted-text tabular-nums">
                      {acqStatus.usb.framesParsed.toLocaleString()} frames ·{" "}
                      {acqStatus.usb.samplesEmitted.toLocaleString()} streamed
                      {streamActive && acqStatus.usb.effectiveSps > 0
                        ? ` · ${acqStatus.usb.effectiveSps.toFixed(0)} SPS`
                        : " · standby"}
                    </span>
                  ) : (
                    <span className="text-muted-text">
                      Standby — serial buffer drained with zero idle streaming
                    </span>
                  )
                ) : (
                  <span className="text-muted-text">
                    Requires 2× MOPP USB isolator during skin contact
                  </span>
                )}
              </div>
            </div>
          ) : (
            <div className="flex flex-col gap-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-sm font-medium text-primary-text">
                  {acqStatus?.wifi.connected ? (
                    <Wifi size={16} strokeWidth={1.5} className="text-positive" />
                  ) : (
                    <WifiOff size={16} strokeWidth={1.5} className="text-muted-text" />
                  )}
                  <span>Wi-Fi receiver (Mode 2 battery-only)</span>
                  <InfoPopover label="About Wi-Fi discovery and safety">
                    UDP auto-discovery is active on port{" "}
                    <code className="font-mono text-primary-text">
                      {acqStatus?.wifi.discoveryPort ?? 4210}
                    </code>{" "}
                    (no hardcoded laptop IP needed). Keep USB unplugged from
                    ESP32-S3 and MMB0, power from an external 5 V battery only
                    (no pass-through charging), and use 10–47 kΩ series
                    resistors (Type BF ≤ 100 µA normal).
                  </InfoPopover>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <Button
                    size="sm"
                    variant="ghost"
                    disabled={!socketEnabled}
                    onClick={() => void refreshWifiStatus()}
                    aria-label="Refresh Wi-Fi devices"
                  >
                    <RefreshCw size={14} strokeWidth={1.5} />
                    Refresh
                  </Button>
                  <Badge
                    variant={
                      !acqStatus?.wifi.connected
                        ? "warning"
                        : streamActive
                          ? "positive"
                          : "neutral"
                    }
                  >
                    {!acqStatus?.wifi.connected
                      ? "Waiting for battery ESP32-S3 over Wi-Fi..."
                      : streamActive
                        ? `Wi-Fi live (${acqStatus.wifi.connectedClients})`
                        : `Wi-Fi standby (${acqStatus.wifi.connectedClients})`}
                  </Badge>
                </div>
              </div>

              {acqStatus && acqStatus.wifi.devices.length > 0 ? (
                <div className="flex flex-col gap-2">
                  {acqStatus.wifi.devices.map((dev) => (
                    <div
                      key={dev.sid}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-hairline bg-page px-3 py-2 text-xs"
                    >
                      <div className="flex flex-wrap items-center gap-3">
                        <span className="font-mono font-medium text-primary-text">
                          {dev.deviceId}
                        </span>
                        <span className="font-mono text-muted-text">
                          {dev.ip ?? "IP pending"}
                        </span>
                        {dev.rssi !== null ? (
                          <span className="font-mono text-muted-text tabular-nums">
                            {dev.rssi} dBm
                          </span>
                        ) : null}
                        <span className="font-mono text-muted-text">
                          {dev.fwMode}
                        </span>
                      </div>
                      <Badge variant={streamActive ? "positive" : "neutral"}>
                        {isRecording
                          ? "Recording live"
                          : previewEnabled
                            ? "Preview live"
                            : "Standby"}
                      </Badge>
                    </div>
                  ))}
                </div>
              ) : null}

              <div className="grid grid-cols-1 gap-2 rounded-lg border border-hairline bg-page p-3 text-xs lg:grid-cols-12 lg:items-center">
                <div className="flex items-center gap-2 lg:col-span-6">
                  <code className="truncate font-mono text-primary-text">
                    {acqStatus?.wifi.primaryWsUrl ??
                      "ws://<PC_LAN_IP>:8000/socket.io/?EIO=4&transport=websocket"}
                  </code>
                  <Button
                    size="sm"
                    variant="ghost"
                    className="h-7 shrink-0 px-2"
                    onClick={() => void handleCopyWsUrl()}
                    aria-label="Copy WebSocket URL"
                  >
                    {copiedWs ? (
                      <Check size={13} strokeWidth={1.5} className="text-positive" />
                    ) : (
                      <Copy size={13} strokeWidth={1.5} />
                    )}
                  </Button>
                </div>

                <div className="flex items-center gap-2 lg:col-span-6 lg:justify-end">
                  <label
                    htmlFor="live-session-id"
                    className="whitespace-nowrap text-muted-text"
                  >
                    Session room
                  </label>
                  <Input
                    id="live-session-id"
                    value={sessionDraft}
                    onChange={(e) => setSessionInput(e.target.value)}
                    placeholder="live-eog-01"
                    className="h-8 max-w-[180px] font-mono text-xs"
                  />
                  <Button size="sm" variant="secondary" onClick={handleJoinRoom}>
                    Join
                  </Button>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-4 text-xs text-muted-text">
                <span className="flex items-center gap-1.5">
                  <ShieldAlert size={13} strokeWidth={1.5} className="text-warning" />
                  External 5 V battery only · unplug USB
                </span>
                <span>10–47 kΩ series resistors</span>
              </div>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Timed Recording Control Bar */}
      <Card>
        <CardContent className="flex flex-col gap-3 p-4">
          <div className="flex flex-col gap-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <label
                  htmlFor="record-patient-select"
                  className="text-xs text-muted-text"
                >
                  Patient
                </label>
                <select
                  id="record-patient-select"
                  value={selectedPatientId}
                  onChange={(e) => setSelectedPatientId(e.target.value)}
                  disabled={isRecording || !socketEnabled}
                  className="h-8 min-w-[220px] rounded-lg border border-hairline bg-raised px-2.5 text-xs text-primary-text focus-visible:border-accent/60 focus-visible:outline-none disabled:opacity-50"
                >
                  {patients.filter((p) => p.consentActive).length === 0 ? (
                    <option value="">No active patients</option>
                  ) : (
                    patients
                      .filter((p) => p.consentActive)
                      .map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.displayName} ({p.externalCode})
                        </option>
                      ))
                  )}
                </select>
                <Button
                  size="sm"
                  variant="ghost"
                  disabled={isRecording || !socketEnabled}
                  onClick={() => setShowQuickCreate((v) => !v)}
                >
                  <Plus size={14} strokeWidth={1.5} />
                  New patient
                </Button>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {isRecording ? (
                  <>
                    {stimulusPhase === "closed" ? (
                      <Button
                        size="sm"
                        variant="secondary"
                        onClick={handleReopenStimulus}
                      >
                        <Maximize2 size={13} strokeWidth={1.5} />
                        Re-open Stimulus
                      </Button>
                    ) : null}
                    <Button
                      size="sm"
                      variant="destructive"
                      disabled={busyAction === "rec-stop"}
                      onClick={() => void handleStopRecording()}
                    >
                      <Square size={13} strokeWidth={1.5} />
                      Stop recording
                    </Button>
                  </>
                ) : (
                  <Button
                    size="sm"
                    variant="accent"
                    disabled={
                      !socketEnabled ||
                      !selectedPatientId ||
                      !activeTransportConnected ||
                      busyAction === "rec-start" ||
                      isStimulusOverlayOpen
                    }
                    onClick={handleStartRecording}
                  >
                    <Circle size={12} strokeWidth={2} />
                    Start recording
                  </Button>
                )}
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-hairline/70 pt-2.5">
              <div className="flex flex-wrap items-center gap-1.5">
                {DURATION_OPTIONS.map((opt) => (
                  <Button
                    key={opt.sec}
                    size="sm"
                    variant={durationSec === opt.sec ? "default" : "secondary"}
                    disabled={isRecording || isStimulusOverlayOpen}
                    onClick={() => setDurationSec(opt.sec)}
                  >
                    {opt.label}
                  </Button>
                ))}
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <Button
                  size="sm"
                  variant={stimulusEnabled ? "secondary" : "ghost"}
                  aria-pressed={stimulusEnabled}
                  disabled={isRecording || isStimulusOverlayOpen}
                  onClick={() => setStimulusEnabled((v) => !v)}
                >
                  {stimulusEnabled ? (
                    <Eye size={13} strokeWidth={1.5} className="text-accent" />
                  ) : (
                    <EyeOff size={13} strokeWidth={1.5} />
                  )}
                  Guided Eye Stimulus (Full-Screen)
                </Button>
                <Button
                  size="sm"
                  variant={
                    stimulusEnabled && audioCueEnabled ? "secondary" : "ghost"
                  }
                  aria-pressed={audioCueEnabled}
                  disabled={!stimulusEnabled || isStimulusOverlayOpen}
                  onClick={() => setAudioCueEnabled((v) => !v)}
                  aria-label="Audio Cue"
                  title={
                    audioCueEnabled
                      ? "Audio Cue enabled (soft chime)"
                      : "Audio Cue muted"
                  }
                >
                  {audioCueEnabled && stimulusEnabled ? (
                    <Volume2 size={13} strokeWidth={1.5} />
                  ) : (
                    <VolumeX size={13} strokeWidth={1.5} />
                  )}
                  Audio Cue
                </Button>
              </div>
            </div>
          </div>

          {showQuickCreate && !isRecording ? (
            <div className="flex flex-col gap-2 rounded-lg border border-hairline bg-page p-3 sm:flex-row">
              <Input
                value={quickCode}
                onChange={(e) => setQuickCode(e.target.value)}
                placeholder="Code (e.g. PT-002)"
                className="h-8 text-xs"
              />
              <Input
                value={quickName}
                onChange={(e) => setQuickName(e.target.value)}
                placeholder="Display name"
                className="h-8 text-xs"
              />
              <Button
                size="sm"
                variant="accent"
                disabled={busyAction === "quick-patient"}
                onClick={() => void handleQuickCreatePatient()}
              >
                Create &amp; select
              </Button>
            </div>
          ) : null}

          {isRecording && recording ? (
            recording.isWarmingUp ? (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-hairline-strong bg-raised/70 px-3 py-2.5 text-xs">
                <div className="flex items-center gap-2 text-primary-text">
                  <Badge variant="warning">
                    Settling sensors ({Math.max(1, Math.ceil(recording.warmupRemainingSec || recording.warmupSec))}s)...
                  </Badge>
                  <span className="text-muted-text">
                    Discarding startup hardware transient before saving exact{" "}
                    {formatDurationSeconds(recording.targetDurationSec ?? durationSec)}
                  </span>
                </div>
                <span className="font-mono text-muted-text tabular-nums">
                  Pre-roll · {recording.warmupSec}s discard
                </span>
              </div>
            ) : (
              <div className="flex flex-col gap-1.5 rounded-lg border border-accent/30 bg-accent-muted px-3 py-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-medium text-primary-text">
                    Recording {recording.patientExternalCode ?? "patient"} ·{" "}
                    {recording.mode === "mode1_usb" ? "USB" : "Wi-Fi"}
                  </span>
                  <span className="font-mono text-accent tabular-nums">
                    {formatDurationSeconds(recording.elapsedSec)} /{" "}
                    {formatDurationSeconds(recording.targetDurationSec ?? durationSec)} ·{" "}
                    {recording.recordedSamples.toLocaleString()}
                    {recording.targetSamples
                      ? ` / ${recording.targetSamples.toLocaleString()}`
                      : ""}{" "}
                    samples saved
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-page">
                  <div
                    className="h-full rounded-full bg-accent transition-[width] duration-200"
                    style={{ width: `${progressPct}%` }}
                  />
                </div>
              </div>
            )
          ) : recording?.lastCompletedSessionId ? (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-positive/30 bg-positive-muted px-3 py-2.5 text-xs">
              <div className="flex items-center gap-2 text-primary-text">
                <CheckCircle2 size={15} strokeWidth={1.5} className="text-positive" />
                <span>
                  Recording finished ({recording.lastCompletedReason?.replaceAll("_", " ") ?? "completed"} ·{" "}
                  {recording.lastCompletedSamples.toLocaleString()} samples ·{" "}
                  {formatDurationSeconds(recording.lastCompletedDurationSec ?? 0)} ·{" "}
                  {recording.lastCompletedValidity ?? "pending"}).
                </span>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <Link
                  href={`/patients?session=${encodeURIComponent(recording.lastCompletedSessionId)}`}
                  className="inline-flex h-7 items-center gap-1 rounded-md border border-hairline bg-card px-2.5 text-xs text-primary-text hover:border-hairline-strong"
                >
                  View full waveform
                </Link>
                <Link
                  href={`/analysis?session=${encodeURIComponent(recording.lastCompletedSessionId)}`}
                  className="inline-flex h-7 items-center gap-1 rounded-md bg-accent px-2.5 text-xs font-medium text-accent-ink hover:bg-accent/90"
                >
                  Run full analysis
                  <ArrowRight size={13} strokeWidth={1.5} />
                </Link>
              </div>
            </div>
          ) : !activeTransportConnected ? (
            <div className="text-xs text-warning">
              {activeMode === "mode1_usb"
                ? "Connect your ESP32-S3 COM port above before starting a timed recording."
                : "Connect your battery ESP32-S3 over Wi-Fi before starting a timed recording."}
            </div>
          ) : previewEnabled ? (
            <div className="text-xs text-muted-text">
              Manual preview active — checking live electrode contact without saving recordings or running ML. Click Pause preview to return to Standby.
            </div>
          ) : (
            <div className="text-xs text-muted-text">
              Standby mode active — serial buffer stays drained with zero idle streaming. Select a duration and click Start recording, or click Preview to check electrode contact.
            </div>
          )}
        </CardContent>
      </Card>

      {/* Live electrode lead-off warning banner */}
      {leadOffWarning || (liveStats.hasData && !liveStats.leadOffOk) ? (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-xl border border-warning/35 bg-warning-muted px-4 py-3 text-sm text-warning"
        >
          <AlertTriangle
            size={18}
            strokeWidth={1.5}
            className="mt-0.5 shrink-0"
          />
          <div className="flex flex-col gap-0.5">
            <span className="font-medium text-primary-text">
              Electrode lead-off warning
              {leadOffWarning && leadOffWarning.affectedChannels.length > 0
                ? ` (${leadOffWarning.affectedChannels.join(", ")})`
                : ""}
            </span>
            <span className="text-xs text-secondary-text">
              {leadOffWarning?.message ??
                "Open electrode contact detected. Repeat Nuprep + 70% isopropyl alcohol skin prep and verify mastoid reference."}
            </span>
          </div>
        </div>
      ) : null}

      {/* Pure-raw DAQ telemetry strip */}
      <section
        className="grid grid-cols-2 gap-4 lg:grid-cols-4"
        aria-label="Live DAQ stream metrics"
      >
        <Card>
          <CardHeader className="pb-1">
            <CardDescription>Sampling rate</CardDescription>
          </CardHeader>
          <CardContent className="pt-0">
            <div className="font-mono text-[28px] leading-tight font-medium text-primary-text tabular-nums">
              {streamActive && acqStatus?.usb.connected && acqStatus.usb.effectiveSps > 0
                ? `${acqStatus.usb.effectiveSps.toFixed(1)} SPS`
                : `${liveStats.sampleRateSps} SPS`}
            </div>
            <div className="mt-1 font-mono text-xs text-muted-text">
              CONFIG1=0x96 · G=12×
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-1">
            <CardDescription>Live samples</CardDescription>
          </CardHeader>
          <CardContent className="pt-0">
            <div className="font-mono text-[28px] leading-tight font-medium text-primary-text tabular-nums">
              {liveStats.hasData
                ? liveStats.samplesReceived.toLocaleString()
                : "—"}
            </div>
            <div className="mt-1 text-xs text-muted-text">
              {liveStats.hasData
                ? `${(liveStats.samplesReceived / Math.max(1, liveStats.sampleRateSps)).toFixed(1)} s ${streamActive ? "streamed raw" : "last captured"}`
                : "Standby — idle until recording or preview"}
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-1">
            <CardDescription>Oscilloscope scale</CardDescription>
          </CardHeader>
          <CardContent className="pt-0">
            <div className="font-mono text-[28px] leading-tight font-medium text-primary-text tabular-nums">
              {yScaleMode === "auto"
                ? "Auto"
                : yScaleMode === "250uv"
                  ? "±250 µV"
                  : "±2 mV"}
            </div>
            <div className="mt-1 font-mono text-xs text-muted-text">
              {windowSec} s rolling window
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-1">
            <CardDescription>Lead-off status</CardDescription>
          </CardHeader>
          <CardContent className="pt-0">
            <div className="flex items-center gap-2 text-[22px] leading-tight font-medium text-primary-text">
              {!liveStats.hasData ? (
                <span className="text-muted-text">Waiting</span>
              ) : liveStats.leadOffOk && !leadOffWarning ? (
                <>
                  <CheckCircle2
                    size={20}
                    strokeWidth={1.5}
                    className="text-positive"
                  />
                  <span>Contact ok</span>
                </>
              ) : (
                <>
                  <AlertTriangle
                    size={20}
                    strokeWidth={1.5}
                    className="text-warning"
                  />
                  <span>Check prep</span>
                </>
              )}
            </div>
            <div className="mt-1 text-xs text-muted-text">
              Valid clinical window 1–4 min
            </div>
          </CardContent>
        </Card>
      </section>

      {/* Full-width 60 FPS pure-raw scrolling oscilloscope */}
      <section className="rounded-2xl border border-hairline bg-card p-2">
        <div className="flex flex-wrap items-center justify-between gap-2 px-3 pt-2 pb-3">
          <div className="flex items-center gap-2">
            <Waves size={16} strokeWidth={1.5} className="text-accent" />
            <span className="text-sm font-medium">
              Live pure-raw 2-channel oscilloscope
            </span>
            <InfoPopover label="About live oscilloscope">
              Unprocessed raw DAQ stream with zero live filtering, denoising, or
              ML inference. Adjust vertical scale (Auto / ±250 µV / ±2 mV) and
              rolling window (5 s / 10 s) to inspect electrode contact.
            </InfoPopover>
            {isRecording ? (
              <Badge variant="positive">Recording live</Badge>
            ) : previewEnabled ? (
              <Badge variant="positive">Preview live</Badge>
            ) : activeTransportConnected ? (
              <Badge variant="neutral">Standby</Badge>
            ) : null}
            {isRecording && displayPaused ? (
              <Badge variant="warning">Display paused</Badge>
            ) : null}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {(
              [
                ["auto", "Auto"],
                ["250uv", "±250 µV"],
                ["2mv", "±2 mV"],
              ] as const
            ).map(([mode, label]) => (
              <Button
                key={mode}
                size="sm"
                variant={yScaleMode === mode ? "default" : "ghost"}
                onClick={() => setYScaleMode(mode)}
              >
                {label}
              </Button>
            ))}
            <span className="mx-1 h-4 w-px bg-hairline" aria-hidden="true" />
            {([5, 10] as const).map((sec) => (
              <Button
                key={sec}
                size="sm"
                variant={windowSec === sec ? "secondary" : "ghost"}
                onClick={() => setWindowSec(sec)}
              >
                {sec}s
              </Button>
            ))}
            {isRecording ? (
              <Button
                size="sm"
                variant="secondary"
                onClick={() => setDisplayPaused((p) => !p)}
                aria-label={displayPaused ? "Resume display" : "Pause display"}
              >
                {displayPaused ? (
                  <Play size={14} strokeWidth={1.5} />
                ) : (
                  <Pause size={14} strokeWidth={1.5} />
                )}
              </Button>
            ) : (
              <Button
                size="sm"
                variant={previewEnabled ? "default" : "secondary"}
                disabled={
                  !socketEnabled ||
                  !activeTransportConnected ||
                  busyAction !== null
                }
                onClick={() => void handleTogglePreview()}
              >
                {previewEnabled ? (
                  <>
                    <Pause size={14} strokeWidth={1.5} />
                    Pause preview
                  </>
                ) : (
                  <>
                    <Play size={14} strokeWidth={1.5} />
                    Preview
                  </>
                )}
              </Button>
            )}
            <Button
              size="sm"
              variant="ghost"
              onClick={handleClearScope}
              aria-label="Clear oscilloscope buffer"
            >
              <Trash2 size={14} strokeWidth={1.5} />
            </Button>
          </div>
        </div>

        <WaveformCanvas
          bufferRef={oscBufferRef}
          windowSec={windowSec}
          yScaleMode={yScaleMode}
          paused={isRecording && displayPaused}
          occluded={isStimulusOverlayOpen}
          isLive={streamActive}
          emptyMessage={
            telemetry.connectionState === "offline"
              ? "Backend disconnected — start uvicorn to connect USB or Wi-Fi hardware"
              : activeMode === "mode1_usb"
                ? acqStatus?.usb.connected
                  ? streamActive
                    ? `Connected to ${acqStatus.usb.port ?? "USB"} — waiting for raw ADS1299 samples...`
                    : `Connected to ${acqStatus.usb.port ?? "USB"} (Standby) — select duration and click Start recording`
                  : "Select your COM port above and click Connect USB (starts in Standby)"
                : acqStatus?.wifi.connected
                  ? streamActive
                    ? "Wi-Fi device connected — waiting for raw ADS1299 samples..."
                    : "Wi-Fi device connected (Standby) — select duration and click Start recording"
                  : "Waiting for battery ESP32-S3 stream over Wi-Fi..."
          }
        />

        <div className="flex flex-wrap items-center justify-between gap-2 px-3 pt-2.5 pb-1 text-xs text-muted-text">
          <div className="flex items-center gap-4">
            <span className="flex items-center gap-1.5">
              <span className="h-0.5 w-3 bg-accent" />
              CH1 H-EOG (raw µV)
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-0.5 w-3 bg-primary-text" />
              CH2 V-EOG (raw µV)
            </span>
          </div>
        </div>
      </section>

      <OculomotorStimulusOverlay
        phase={stimulusPhase}
        durationSec={stimulusDurationSec}
        initialElapsedSec={stimulusInitialElapsedSec}
        audioCueEnabled={audioCueEnabled}
        onCountdownComplete={handleCountdownComplete}
        onCancelCountdown={handleCancelCountdown}
        onMinimize={handleMinimizeStimulus}
        onDurationReached={handleStimulusDurationReached}
        onCloseComplete={handleCloseStimulusComplete}
      />
    </div>
  );
}

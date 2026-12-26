"""Async UDP LAN auto-discovery responder for Mode 2 / Unified ESP32-S3 firmware."""

from __future__ import annotations

import asyncio
import json
import logging
import socket
from typing import Any

from app.realtime.usb_acquisition import detect_lan_ipv4_addresses

logger = logging.getLogger(__name__)


def resolve_reachable_ipv4(sender_ip: str, sender_port: int = 4210, *, fallback_port: int = 8000) -> str | None:
    """Return the host IPv4 address reachable by ``sender_ip`` via the OS routing table."""
    if sender_ip and not sender_ip.startswith("127."):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect((sender_ip, max(1, int(sender_port))))
                local_ip = str(probe.getsockname()[0])
                if local_ip and not local_ip.startswith("127."):
                    return local_ip
        except OSError:
            pass
    if sender_ip.startswith("127."):
        return "127.0.0.1"
    info = detect_lan_ipv4_addresses(port=fallback_port)
    lan_ip = info.get("lan_ip")
    return str(lan_ip) if isinstance(lan_ip, str) and lan_ip else None


def build_discovery_reply(
    raw: bytes,
    sender_addr: tuple[str, int],
    *,
    ws_port: int = 8000,
    discovery_port: int = 4210,
) -> bytes | None:
    """Parse an ESP32-S3 discovery beacon and build a compact JSON reply payload."""
    try:
        text = raw.decode("utf-8", errors="ignore").strip()
    except Exception:
        return None
    if not text:
        return None

    is_discover = False
    if text.startswith("EOG_DISCOVER"):
        is_discover = True
    elif text.startswith("{"):
        try:
            parsed: Any = json.loads(text)
            if isinstance(parsed, dict) and parsed.get("type") == "eog_discover":
                is_discover = True
        except json.JSONDecodeError:
            return None

    if not is_discover:
        return None

    host = resolve_reachable_ipv4(sender_addr[0], sender_addr[1], fallback_port=ws_port)
    if not host:
        return None

    reply = {
        "type": "eog_backend",
        "host": host,
        "port": int(ws_port),
        "path": "/socket.io/?EIO=4&transport=websocket",
        "discovery_port": int(discovery_port),
    }
    return json.dumps(reply, separators=(",", ":")).encode("utf-8")


class _DiscoveryProtocol(asyncio.DatagramProtocol):
    def __init__(self, *, ws_port: int, discovery_port: int) -> None:
        self._ws_port = ws_port
        self._discovery_port = discovery_port
        self._transport: asyncio.DatagramTransport | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self._transport = transport  # type: ignore[assignment]

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        if self._transport is None:
            return
        reply = build_discovery_reply(
            data,
            addr,
            ws_port=self._ws_port,
            discovery_port=self._discovery_port,
        )
        if reply is not None:
            try:
                self._transport.sendto(reply, addr)
                logger.info("udp_discovery_replied peer=%s:%d", addr[0], addr[1])
            except OSError as exc:
                logger.warning("udp_discovery_reply_failed peer=%s:%d error=%s", addr[0], addr[1], exc)


class UdpDiscoveryResponder:
    """Lifecycle-managed UDP discovery responder bound to ``0.0.0.0:<discovery_port>``."""

    def __init__(self) -> None:
        self._transport: asyncio.DatagramTransport | None = None
        self.active_port: int | None = None

    async def start(
        self,
        *,
        host: str = "0.0.0.0",
        discovery_port: int = 4210,
        ws_port: int = 8000,
    ) -> bool:
        await self.stop()
        loop = asyncio.get_running_loop()
        try:
            transport, _protocol = await loop.create_datagram_endpoint(
                lambda: _DiscoveryProtocol(ws_port=ws_port, discovery_port=discovery_port),
                local_addr=(host, discovery_port),
                allow_broadcast=True,
                reuse_port=False,
            )
            self._transport = transport
            sock = transport.get_extra_info("socket")
            self.active_port = int(sock.getsockname()[1]) if sock is not None else discovery_port
            logger.info(
                "udp_discovery_listening host=%s port=%d ws_port=%d",
                host,
                self.active_port,
                ws_port,
            )
            return True
        except OSError as exc:
            logger.warning(
                "udp_discovery_bind_failed host=%s port=%d error=%s",
                host,
                discovery_port,
                exc,
            )
            return False

    async def stop(self) -> None:
        if self._transport is not None:
            self._transport.close()
            self._transport = None
            self.active_port = None
            logger.info("udp_discovery_stopped")


udp_discovery_responder = UdpDiscoveryResponder()

"""TI ADS1299 24-bit SPI frame decoder and protocol constants.

Decodes raw 27-byte ADS1299 RDATAC/RDATA frames consisting of a 3-byte status
word followed by eight 24-bit two's-complement channel samples. Default runtime
configuration locks acquisition to 250 SPS (CONFIG1 = 0x96) with CH1 = H-EOG,
CH2 = V-EOG, and CH3-CH8 powered down (CHxSET = 0x81).
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_SAMPLE_RATE_SPS: int = 250
AUX_SAMPLE_RATE_SPS: int = 500
ADS1299_FRAME_BYTES: int = 27
ADS1299_CHANNEL_COUNT: int = 8
SDATAC_OPCODE: int = 0x11
CONFIG1_250SPS: int = 0x96
CONFIG2_SELF_TEST_1HZ: int = 0xD0
CHXSET_EOG_NORMAL_G12: int = 0x50
CHXSET_SELF_TEST_G12: int = 0x55
CHXSET_POWER_DOWN: int = 0x81
VREF_VOLTS: float = 4.5
DEFAULT_PGA_GAIN: int = 12

_FULL_SCALE_24BIT_POS: int = (1 << 23) - 1
_SIGN_BIT_24: int = 1 << 23
_WRAP_24: int = 1 << 24


def sign_extend_24bit(b2: int, b1: int, b0: int) -> int:
    """Convert a big-endian 24-bit two's-complement triplet into a signed int."""
    for byte_val in (b2, b1, b0):
        if not 0 <= byte_val <= 0xFF:
            raise ValueError(f"Byte value out of range 0..255: {byte_val}")
    raw = (b2 << 16) | (b1 << 8) | b0
    if raw & _SIGN_BIT_24:
        raw -= _WRAP_24
    return raw


def raw_to_microvolts(
    raw: int,
    vref: float = VREF_VOLTS,
    gain: int = DEFAULT_PGA_GAIN,
) -> float:
    """Convert a signed 24-bit ADS1299 ADC code to differential microvolts."""
    if gain <= 0:
        raise ValueError(f"PGA gain must be positive, got {gain}")
    if vref <= 0.0:
        raise ValueError(f"Reference voltage must be positive, got {vref}")
    lsb_uv = (vref / (gain * _FULL_SCALE_24BIT_POS)) * 1_000_000.0
    return float(raw) * lsb_uv


@dataclass(frozen=True, slots=True)
class DecodedFrame:
    """Parsed 27-byte ADS1299 biopotential frame."""

    status_word: int
    loff_statp: int
    loff_statn: int
    gpio_bits: int
    channels_raw: list[int]
    channels_uv: list[float]
    h_eog_uv: float
    v_eog_uv: float
    lead_off_ok: bool
    affected_channels: list[int]
    sample_rate_sps: int = DEFAULT_SAMPLE_RATE_SPS


class ADS1299FrameDecoder:
    """Stateless decoder for 27-byte ADS1299 frames (status + 8x24-bit CH)."""

    def __init__(self, vref: float = VREF_VOLTS, active_channels: tuple[int, ...] = (1, 2)) -> None:
        if vref <= 0.0:
            raise ValueError(f"Reference voltage must be positive, got {vref}")
        for ch in active_channels:
            if not 1 <= ch <= ADS1299_CHANNEL_COUNT:
                raise ValueError(f"Channel index must be in 1..8, got {ch}")
        self.vref = vref
        self.active_channels = active_channels

    def decode_frame(
        self,
        raw_bytes: bytes,
        gain: int = DEFAULT_PGA_GAIN,
        sample_rate_sps: int = DEFAULT_SAMPLE_RATE_SPS,
    ) -> DecodedFrame:
        """Decode exactly 27 raw bytes from an ADS1299 SPI burst read."""
        if len(raw_bytes) != ADS1299_FRAME_BYTES:
            raise ValueError(
                f"Expected {ADS1299_FRAME_BYTES}-byte ADS1299 frame, got {len(raw_bytes)} bytes"
            )
        if sample_rate_sps <= 0:
            raise ValueError(f"sample_rate_sps must be positive, got {sample_rate_sps}")

        status_word = (raw_bytes[0] << 16) | (raw_bytes[1] << 8) | raw_bytes[2]
        loff_statp = (status_word >> 12) & 0xFF
        loff_statn = (status_word >> 4) & 0xFF
        gpio_bits = status_word & 0x0F

        affected_channels: list[int] = []
        for ch in self.active_channels:
            bit_mask = 1 << (ch - 1)
            if (loff_statp & bit_mask) or (loff_statn & bit_mask):
                affected_channels.append(ch)
        lead_off_ok = len(affected_channels) == 0

        channels_raw: list[int] = []
        channels_uv: list[float] = []
        for idx in range(ADS1299_CHANNEL_COUNT):
            offset = 3 + idx * 3
            raw_val = sign_extend_24bit(
                raw_bytes[offset],
                raw_bytes[offset + 1],
                raw_bytes[offset + 2],
            )
            channels_raw.append(raw_val)
            channels_uv.append(raw_to_microvolts(raw_val, vref=self.vref, gain=gain))

        return DecodedFrame(
            status_word=status_word,
            loff_statp=loff_statp,
            loff_statn=loff_statn,
            gpio_bits=gpio_bits,
            channels_raw=channels_raw,
            channels_uv=channels_uv,
            h_eog_uv=channels_uv[0],
            v_eog_uv=channels_uv[1],
            lead_off_ok=lead_off_ok,
            affected_channels=affected_channels,
            sample_rate_sps=sample_rate_sps,
        )

    def decode_hex(
        self,
        hex_frame: str,
        gain: int = DEFAULT_PGA_GAIN,
        sample_rate_sps: int = DEFAULT_SAMPLE_RATE_SPS,
    ) -> DecodedFrame:
        """Decode a whitespace/colon-delimited hex string representing one frame."""
        cleaned = hex_frame.replace(" ", "").replace(":", "").replace("-", "").strip()
        try:
            raw_bytes = bytes.fromhex(cleaned)
        except ValueError as exc:
            raise ValueError(f"Invalid hex string for ADS1299 frame: {exc}") from exc
        return self.decode_frame(raw_bytes, gain=gain, sample_rate_sps=sample_rate_sps)

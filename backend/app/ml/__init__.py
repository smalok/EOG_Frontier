"""Production ML signal-conditioning, inference, and verification package.

Strictly isolated from offline training code (``training/``) and raw datasets.
"""

from .ads1299_protocol import (
    ADS1299_FRAME_BYTES,
    AUX_SAMPLE_RATE_SPS,
    CHXSET_EOG_NORMAL_G12,
    CHXSET_POWER_DOWN,
    CHXSET_SELF_TEST_G12,
    CONFIG1_250SPS,
    CONFIG2_SELF_TEST_1HZ,
    DEFAULT_PGA_GAIN,
    DEFAULT_SAMPLE_RATE_SPS,
    SDATAC_OPCODE,
    VREF_VOLTS,
    ADS1299FrameDecoder,
    DecodedFrame,
    raw_to_microvolts,
    sign_extend_24bit,
)
from .chatbot import ChatbotGuidance, PlainLanguageChatbot
from .classifier import (
    DEFAULT_THRESHOLDS,
    DISEASES,
    DiseaseThresholds,
    EEGNetBiLSTMAttention,
)
from .emg_fatigue import EmgFatigueMetrics, compute_emg_fatigue_metrics
from .ensemble import (
    BranchPrediction,
    EnsemblePrediction,
    ParallelScreeningEnsemble,
    compute_saliency_focus_score,
    select_device,
)
from .signal_filter import (
    DEFAULT_HIGHCUT_HZ,
    DEFAULT_LOWCUT_HZ,
    DEFAULT_NOTCH_HZ,
    DEFAULT_NOTCH_Q,
    CausalEogPrefilter,
    PrefilterConfig,
)
from .signal_quality import SignalQualityAuditor, SignalQualityReport
from .stage1_autoencoder import AdaptiveAutoEncoder
from .stage2_wavelet_nn import DenoisedResult, TwoStageDenoiser, WaveletArtifactNet
from .verification_loop import TwoStageVerificationEngine, VerificationDecision

__all__ = [
    "ADS1299_FRAME_BYTES",
    "AUX_SAMPLE_RATE_SPS",
    "CHXSET_EOG_NORMAL_G12",
    "CHXSET_POWER_DOWN",
    "CHXSET_SELF_TEST_G12",
    "CONFIG1_250SPS",
    "CONFIG2_SELF_TEST_1HZ",
    "DEFAULT_PGA_GAIN",
    "DEFAULT_SAMPLE_RATE_SPS",
    "DEFAULT_THRESHOLDS",
    "DISEASES",
    "SDATAC_OPCODE",
    "VREF_VOLTS",
    "ADS1299FrameDecoder",
    "AdaptiveAutoEncoder",
    "BranchPrediction",
    "CausalEogPrefilter",
    "ChatbotGuidance",
    "DEFAULT_HIGHCUT_HZ",
    "DEFAULT_LOWCUT_HZ",
    "DEFAULT_NOTCH_HZ",
    "DEFAULT_NOTCH_Q",
    "DecodedFrame",
    "DenoisedResult",
    "DiseaseThresholds",
    "EEGNetBiLSTMAttention",
    "EmgFatigueMetrics",
    "EnsemblePrediction",
    "ParallelScreeningEnsemble",
    "PlainLanguageChatbot",
    "PrefilterConfig",
    "SignalQualityAuditor",
    "SignalQualityReport",
    "TwoStageDenoiser",
    "TwoStageVerificationEngine",
    "VerificationDecision",
    "WaveletArtifactNet",
    "compute_emg_fatigue_metrics",
    "compute_saliency_focus_score",
    "raw_to_microvolts",
    "select_device",
    "sign_extend_24bit",
]

from dataclasses import dataclass


@dataclass
class VADConfig:
    # Audio capture
    sample_rate: int = 16000
    chunk_size: int = 512
    channels: int = 1

    # Silero model
    model_repo: str = "snakers4/silero-vad"
    model_name: str = "silero_vad"
    force_reload: bool = False

    # Noise suppression
    enable_noise_suppression: bool = True

    # Speech detection thresholds (hysteresis)
    speech_start_threshold: float = 0.5
    speech_end_threshold: float = 0.35

    # State machine timing (milliseconds)
    might_end_ms: int = 300
    about_to_end_ms: int = 800
    speech_end_ms: int = 1200
    resume_window_ms: int = 800

    @property
    def chunk_duration_ms(self) -> float:
        return (self.chunk_size / self.sample_rate) * 1000

    @property
    def might_end_chunks(self) -> int:
        return max(1, int(self.might_end_ms / self.chunk_duration_ms))

    @property
    def about_to_end_chunks(self) -> int:
        return max(1, int(self.about_to_end_ms / self.chunk_duration_ms))

    @property
    def speech_end_chunks(self) -> int:
        return max(1, int(self.speech_end_ms / self.chunk_duration_ms))

import torch
import numpy as np

from vad.config import VADConfig


class SileroVADWrapper:
    def __init__(self, config: VADConfig | None = None):
        self.config = config or VADConfig()
        self._model = None

    def load_model(self) -> None:
        """Load Silero VAD model via torch.hub."""
        try:
            self._model, _ = torch.hub.load(
                repo_or_dir=self.config.model_repo,
                model=self.config.model_name,
                force_reload=self.config.force_reload,
                trust_repo=True,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load Silero VAD model: {e}") from e

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def get_speech_probability(self, audio_chunk: bytes) -> float:
        """Convert raw PCM int16 bytes to tensor and return speech probability."""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        audio_array = np.frombuffer(audio_chunk, dtype=np.int16).astype(np.float32)
        audio_array /= 32768.0
        tensor = torch.from_numpy(audio_array)

        with torch.no_grad():
            probability = self._model(tensor, self.config.sample_rate).item()

        return probability

    def reset_states(self) -> None:
        """Reset model internal LSTM states between audio sessions."""
        if self._model is not None:
            self._model.reset_states()

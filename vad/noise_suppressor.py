import numpy as np


class NoiseSuppressor:
    """Wraps pyrnnoise to denoise int16 PCM audio.

    pyrnnoise handles resampling (16kHz <-> 48kHz) and 480-frame buffering
    internally via its in_graph/out_graph — we just pass chunks through
    ``denoise_chunk`` and collect the output.
    """

    def __init__(self, input_sample_rate: int = 16000, chunk_size: int = 512):
        self._input_sr = input_sample_rate
        self._chunk_size = chunk_size
        self._denoiser = None

        # Output buffer to absorb frame-size rounding differences
        self._out_buf = np.array([], dtype=np.int16)

    def initialize(self) -> None:
        """Load the RNNoise model. Call once before process()."""
        try:
            from pyrnnoise import RNNoise
            self._denoiser = RNNoise(sample_rate=self._input_sr)
        except ImportError:
            raise RuntimeError(
                "pyrnnoise is not installed. Run: pip install pyrnnoise"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize pyrnnoise: {e}") from e

    @property
    def is_initialized(self) -> bool:
        return self._denoiser is not None

    def process(self, audio_chunk: bytes) -> bytes:
        """Denoise a PCM int16 chunk and return an equal-sized PCM int16 chunk.

        Always returns exactly ``chunk_size`` samples (as bytes) to keep the
        downstream Silero VAD pipeline in sync.
        """
        if not self.is_initialized:
            raise RuntimeError(
                "NoiseSuppressor not initialized. Call initialize() first."
            )

        # Decode bytes → int16 array, shape [1, num_samples] for mono
        audio = np.frombuffer(audio_chunk, dtype=np.int16).reshape(1, -1)

        # denoise_chunk handles resampling + 480-frame slicing internally
        for _, denoised_frame in self._denoiser.denoise_chunk(audio):
            # denoised_frame shape: [1, N] — flatten and append to buffer
            self._out_buf = np.concatenate([
                self._out_buf, denoised_frame.flatten()
            ])

        # Return exactly chunk_size samples
        if len(self._out_buf) >= self._chunk_size:
            out = self._out_buf[: self._chunk_size]
            self._out_buf = self._out_buf[self._chunk_size :]
        else:
            # Not enough denoised data yet (startup edge case) — pad with zeros
            out = np.zeros(self._chunk_size, dtype=np.int16)
            available = len(self._out_buf)
            if available > 0:
                out[:available] = self._out_buf
                self._out_buf = np.array([], dtype=np.int16)

        return out.astype(np.int16).tobytes()

    def reset(self) -> None:
        """Clear internal buffers and pyrnnoise state between audio sessions."""
        self._out_buf = np.array([], dtype=np.int16)
        if self._denoiser is not None:
            self._denoiser.reset()

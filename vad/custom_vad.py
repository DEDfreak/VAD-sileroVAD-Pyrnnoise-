import time
import threading
import queue
from enum import Enum, auto
from typing import Callable, Any

import pyaudio

from vad.config import VADConfig
from vad.noise_suppressor import NoiseSuppressor
from vad.silero_vad_wrapper import SileroVADWrapper


VALID_EVENTS = frozenset({
    "speech_started",
    "speech_might_end",
    "speech_resumed",
    "speech_about_to_end",
    "speech_ended",
})


class VADState(Enum):
    SILENCE = auto()
    SPEAKING = auto()
    SHORT_PAUSE = auto()
    ENDING = auto()


class EventEmitter:
    def __init__(self):
        self._listeners: dict[str, list[Callable]] = {}
        self._listener_lock = threading.Lock()

    def on(self, event_name: str) -> Callable:
        """Decorator to register an event listener."""
        def decorator(func: Callable) -> Callable:
            with self._listener_lock:
                self._listeners.setdefault(event_name, []).append(func)
            return func
        return decorator

    def _emit(self, event_name: str, **kwargs: Any) -> None:
        """Fire all listeners for an event."""
        with self._listener_lock:
            listeners = list(self._listeners.get(event_name, []))
        for listener in listeners:
            try:
                listener(**kwargs)
            except Exception as e:
                print(f"[VAD] Error in listener for '{event_name}': {e}")


class CustomVAD(EventEmitter):
    def __init__(self, config: VADConfig | None = None):
        super().__init__()
        self.config = config or VADConfig()
        self._wrapper = SileroVADWrapper(self.config)

        # Noise suppression
        self._noise_suppressor: NoiseSuppressor | None = None
        if self.config.enable_noise_suppression:
            self._noise_suppressor = NoiseSuppressor(
                input_sample_rate=self.config.sample_rate,
                chunk_size=self.config.chunk_size,
            )

        # State
        self._state = VADState.SILENCE
        self._silence_chunks = 0
        self._speech_start_time: float | None = None
        self._current_probability = 0.0

        # Threading
        self._audio_queue: queue.Queue[bytes] = queue.Queue(maxsize=100)
        self._running = False
        self._pa: pyaudio.PyAudio | None = None
        self._stream = None

        # Stats
        self._turn_count = 0
        self._total_speech_duration = 0.0

    def on(self, event_name: str) -> Callable:
        """Register a listener, validating the event name."""
        if event_name not in VALID_EVENTS:
            raise ValueError(
                f"Unknown event '{event_name}'. Valid events: {sorted(VALID_EVENTS)}"
            )
        return super().on(event_name)

    # --- Audio capture ---

    def _audio_callback(self, in_data, frame_count, time_info, status):
        if status:
            print(f"[VAD] PyAudio status: {status}")
        try:
            self._audio_queue.put_nowait(in_data)
        except queue.Full:
            pass  # drop frame rather than block audio thread
        return (None, pyaudio.paContinue)

    def _open_audio_stream(self) -> None:
        self._pa = pyaudio.PyAudio()
        try:
            self._pa.get_default_input_device_info()
        except IOError:
            self._pa.terminate()
            self._pa = None
            raise RuntimeError(
                "No microphone found. Check your audio input devices."
            )

        self._stream = self._pa.open(
            format=pyaudio.paInt16,
            channels=self.config.channels,
            rate=self.config.sample_rate,
            input=True,
            frames_per_buffer=self.config.chunk_size,
            stream_callback=self._audio_callback,
        )

    def _close_audio_stream(self) -> None:
        if self._stream is not None:
            self._stream.stop_stream()
            self._stream.close()
            self._stream = None
        if self._pa is not None:
            self._pa.terminate()
            self._pa = None

    # --- State machine ---

    def _process_chunk(self, chunk: bytes) -> None:
        # Denoise before VAD if noise suppression is enabled
        if self._noise_suppressor is not None:
            chunk = self._noise_suppressor.process(chunk)

        prob = self._wrapper.get_speech_probability(chunk)
        self._current_probability = prob
        now = time.time()

        is_speech = prob >= self.config.speech_start_threshold
        is_silence = prob < self.config.speech_end_threshold

        if self._state == VADState.SILENCE:
            if is_speech:
                self._state = VADState.SPEAKING
                self._silence_chunks = 0
                self._speech_start_time = now
                self._turn_count += 1
                self._emit("speech_started", time=now, probability=prob)

        elif self._state == VADState.SPEAKING:
            if is_silence:
                self._silence_chunks += 1
                if self._silence_chunks >= self.config.might_end_chunks:
                    self._state = VADState.SHORT_PAUSE
                    self._emit(
                        "speech_might_end",
                        time=now,
                        silence_ms=self._silence_chunks * self.config.chunk_duration_ms,
                    )
            else:
                self._silence_chunks = 0

        elif self._state == VADState.SHORT_PAUSE:
            if is_speech:
                self._state = VADState.SPEAKING
                self._silence_chunks = 0
                self._emit("speech_resumed", time=now, probability=prob)
            else:
                self._silence_chunks += 1
                if self._silence_chunks >= self.config.about_to_end_chunks:
                    self._state = VADState.ENDING
                    self._emit(
                        "speech_about_to_end",
                        time=now,
                        silence_ms=self._silence_chunks * self.config.chunk_duration_ms,
                    )

        elif self._state == VADState.ENDING:
            if is_speech:
                self._state = VADState.SPEAKING
                self._silence_chunks = 0
                self._emit("speech_resumed", time=now, probability=prob)
            else:
                self._silence_chunks += 1
                if self._silence_chunks >= self.config.speech_end_chunks:
                    duration = now - (self._speech_start_time or now)
                    self._total_speech_duration += duration
                    self._state = VADState.SILENCE
                    self._silence_chunks = 0
                    self._speech_start_time = None
                    self._wrapper.reset_states()
                    if self._noise_suppressor is not None:
                        self._noise_suppressor.reset()
                    self._emit("speech_ended", time=now, duration=duration)

    # --- Public API ---

    def start(self, on_chunk_callback: Callable | None = None) -> None:
        """Load model, open mic, and block in the processing loop.

        Args:
            on_chunk_callback: Optional callable invoked after each chunk is
                processed. Useful for live display updates.
        """
        self._wrapper.load_model()
        if self._noise_suppressor is not None:
            self._noise_suppressor.initialize()
        self._open_audio_stream()
        self._running = True
        self._stream.start_stream()

        try:
            while self._running:
                try:
                    chunk = self._audio_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                self._process_chunk(chunk)
                if on_chunk_callback is not None:
                    on_chunk_callback()
        finally:
            self._close_audio_stream()

    def stop(self) -> None:
        """Signal the processing loop to exit."""
        self._running = False

    @property
    def state(self) -> VADState:
        return self._state

    @property
    def probability(self) -> float:
        return self._current_probability

    def get_stats(self) -> dict:
        return {
            "turn_count": self._turn_count,
            "total_speech_duration": self._total_speech_duration,
            "avg_turn_duration": (
                self._total_speech_duration / self._turn_count
                if self._turn_count > 0
                else 0.0
            ),
        }

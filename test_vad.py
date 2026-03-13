import sys
import signal
import time

from vad.config import VADConfig
from vad.custom_vad import CustomVAD, VADState


def format_timestamp(t: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(t))


def main():
    config = VADConfig()
    vad = CustomVAD(config)

    # ── Event handlers ──────────────────────────────────────────────

    @vad.on("speech_started")
    def on_start(time, probability, **_):
        ts = format_timestamp(time)
        print(f"\n  [{ts}] SPEECH STARTED  (prob={probability:.2f})")

    @vad.on("speech_might_end")
    def on_might_end(time, silence_ms, **_):
        ts = format_timestamp(time)
        print(f"\n  [{ts}] SPEECH MIGHT END  (silence={silence_ms:.0f}ms)")

    @vad.on("speech_resumed")
    def on_resumed(time, probability, **_):
        ts = format_timestamp(time)
        print(f"\n  [{ts}] SPEECH RESUMED  (prob={probability:.2f})")

    @vad.on("speech_about_to_end")
    def on_about_to_end(time, silence_ms, **_):
        ts = format_timestamp(time)
        print(f"\n  [{ts}] SPEECH ABOUT TO END  (silence={silence_ms:.0f}ms)")

    @vad.on("speech_ended")
    def on_ended(time, duration, **_):
        ts = format_timestamp(time)
        print(f"\n  [{ts}] SPEECH ENDED  (duration={duration:.2f}s)")

    # ── ASCII display callback ──────────────────────────────────────

    BAR_LEN = 20

    def display_indicator():
        prob = vad.probability
        state = vad.state
        filled = int(prob * BAR_LEN)

        if state == VADState.SILENCE:
            bar = "." * BAR_LEN
            label = "SILENCE "
        elif state == VADState.SPEAKING:
            bar = "#" * filled + "." * (BAR_LEN - filled)
            label = "SPEECH  "
        elif state in (VADState.SHORT_PAUSE, VADState.ENDING):
            bar = "?" * BAR_LEN
            label = "UNCERTAIN"
        else:
            bar = "." * BAR_LEN
            label = "UNKNOWN  "

        print(f"\r  [{bar}] {label} prob={prob:.2f}  ", end="", flush=True)

    # ── Signal handling ─────────────────────────────────────────────

    def handle_sigint(sig, frame):
        print("\n\nStopping...")
        vad.stop()

    signal.signal(signal.SIGINT, handle_sigint)

    # ── Run ──────────────────────────────────────────────────────────

    print("=" * 55)
    print("  Custom VAD — Live Microphone Test")
    print("  Press Ctrl+C to stop")
    print("=" * 55)
    print()

    try:
        vad.start(on_chunk_callback=display_indicator)
    except RuntimeError as e:
        print(f"\nError: {e}")
        sys.exit(1)
    finally:
        stats = vad.get_stats()
        print("\n")
        print("=" * 55)
        print("  Summary")
        print("-" * 55)
        print(f"  Total speech turns:      {stats['turn_count']}")
        print(f"  Total speech duration:   {stats['total_speech_duration']:.2f}s")
        print(f"  Average turn duration:   {stats['avg_turn_duration']:.2f}s")
        print("=" * 55)


if __name__ == "__main__":
    main()

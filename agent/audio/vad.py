"""Voice activity / end-of-speech detection (e.g. Silero VAD). Drives turn ends and the 5 s silence reprompt."""


class EndOfSpeechDetector:
    def __init__(self, silence_ms: int = 600):
        self.silence_ms = silence_ms

    def feed(self, frame: bytes) -> bool:
        raise NotImplementedError("VAD is not wired up yet")

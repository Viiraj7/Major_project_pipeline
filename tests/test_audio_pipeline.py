from pipelines.audio_pipeline import audio_pipeline


class DummyUpload:
    def __init__(self, data: bytes, name: str = "sample.wav"):
        self._data = data
        self.name = name

    def getvalue(self) -> bytes:
        return self._data


def test_audio_pipeline_returns_standard_format():
    sample = DummyUpload(b"RIFF....WAVEfmt ")
    result = audio_pipeline(sample)

    assert "prediction" in result
    assert "confidence" in result
    assert result["source"] == "audio"

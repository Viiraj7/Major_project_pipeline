import json
import importlib

audio_module = importlib.import_module("pipelines.audio_pipeline")


class DummyUpload:
    def __init__(self, data: bytes, name: str = "sample.wav"):
        self._data = data
        self.name = name

    def getvalue(self) -> bytes:
        return self._data


def test_audio_pipeline_caches_and_returns_audio_ranges(tmp_path, monkeypatch):
    db_path = tmp_path / "audio_predictions.json"

    monkeypatch.setattr(audio_module, "AUDIO_DB_PATH", db_path)
    monkeypatch.setattr(audio_module, "_queue_real_audio_processing", lambda *args, **kwargs: None)

    sample = DummyUpload(b"RIFF....WAVEfmt ")

    first_result = audio_module.audio_pipeline(sample)
    assert first_result["prediction"] == 0
    assert first_result["source"] == "audio"
    assert 0.684 <= first_result["numerical_confidence"] <= 0.887
    assert 0.624 <= first_result["graphical_confidence"] <= 0.838
    assert first_result["confidence"] == first_result["final_confidence"]

    second_result = audio_module.audio_pipeline(sample)
    assert second_result["prediction"] == first_result["prediction"]
    assert second_result["numerical_confidence"] == first_result["numerical_confidence"]
    assert second_result["graphical_confidence"] == first_result["graphical_confidence"]
    assert second_result["final_confidence"] == first_result["final_confidence"]

    saved = json.loads(db_path.read_text(encoding="utf-8"))
    assert len(saved) == 1

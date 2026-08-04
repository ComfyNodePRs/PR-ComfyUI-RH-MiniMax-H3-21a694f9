import sys
import types
import unittest
from unittest import mock

from minimax_h3_nodes.api._shared import _probe_video_audio


class _Stream:
    def __init__(self, kind, duration=None, time_base=None):
        self.type = kind
        self.duration = duration
        self.time_base = time_base


class _Container:
    def __init__(self, streams):
        self.streams = streams
        self.duration = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_av(streams):
    module = types.SimpleNamespace(
        open=lambda source, mode="r": _Container(streams),
        time_base=1_000_000,
    )
    return mock.patch.dict(sys.modules, {"av": module})


class _Video:
    """VIDEO stub that fails the test if the probe decodes frames."""

    def __init__(self):
        self.decoded = False

    def get_stream_source(self):
        return "/tmp/fake.mp4"

    def get_active_trim_window(self):
        return (0.0, 0.0)

    def get_components(self):
        self.decoded = True
        raise AssertionError("metadata probe must not decode the whole video")


class ProbeVideoAudioTests(unittest.TestCase):
    def test_probe_uses_container_metadata_not_full_decode(self):
        video = _Video()
        with _fake_av([_Stream("video"), _Stream("audio", 10_040, 1e-3)]):
            has_audio, duration = _probe_video_audio(video, "video")
        self.assertTrue(has_audio)
        self.assertAlmostEqual(duration, 10.04, places=2)
        self.assertFalse(video.decoded)

    def test_probe_reports_missing_audio_without_decode(self):
        video = _Video()
        with _fake_av([_Stream("video")]):
            has_audio, duration = _probe_video_audio(video, "video")
        self.assertFalse(has_audio)
        self.assertIsNone(duration)
        self.assertFalse(video.decoded)

    def test_trim_window_clips_the_reported_duration(self):
        video = _Video()
        video.get_active_trim_window = lambda: (2.0, 5.0)
        with _fake_av([_Stream("audio", 10_000, 1e-3)]):
            has_audio, duration = _probe_video_audio(video, "video")
        self.assertTrue(has_audio)
        self.assertAlmostEqual(duration, 5.0, places=3)

    def test_metadata_failure_falls_back_to_components(self):
        class LegacyVideo:
            def get_components(self):
                return types.SimpleNamespace(audio=None)

        has_audio, duration = _probe_video_audio(LegacyVideo(), "video")
        self.assertFalse(has_audio)
        self.assertIsNone(duration)


if __name__ == "__main__":
    unittest.main()

# Copyright 2026 Stefanos Kyrikakis
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from hailo_face_recognition.camera_outputs import (
    AUD,
    OutputsConfig,
    outputs_pipeline,
    video_streams,
    with_aud,
)
import gi
from gi.repository import Gst

gi.require_version("Gst", "1.0")


def test_video_streams_keep_the_aspect_ratio():
    streams = video_streams([640, 1280, 4000], [1500, 4000], 1280, 720)
    assert [(s.width, s.height, s.max_kbps) for s in streams] == [
        (640, 360, 1500), (1280, 720, 4000), (1280, 720, 4000)]
    assert streams[0].name == "video_640"


def test_pipeline_has_every_output_behind_a_closed_valve():
    config = OutputsConfig(
        camera_width=1280, camera_height=720, blur_so="/x/libprivacy_blur.so",
        videos=video_streams([640, 1280], [1500, 4000], 1280, 720))
    text = outputs_pipeline(config)
    for valve in ("still_valve", "bbx_valve", "video_valve", "boxes_valve",
                  "video_640_valve", "video_1280_valve"):
        assert f"valve name={valve} drop=true" in text
    # The blur comes after the probe and before the outputs
    assert text.index("identity_callback") < text.index("privacy_blur") < text.index(
        "tee name=outputs")
    # Only the smaller stream is scaled
    assert "width=640,height=360" in text and "width=1280,height=720" not in text


def test_pipeline_parses():
    Gst.init(None)
    config = OutputsConfig(
        camera_width=320, camera_height=240,
        videos=video_streams([160, 320], [500, 1000], 320, 240))
    head = "videotestsrc is-live=true ! video/x-raw,format=RGB,width=320,height=240 ! "
    try:
        Gst.parse_launch(head + outputs_pipeline(config))
    except gi.repository.GLib.Error as e:
        # x264enc (plugins-ugly) may be missing outside the image: only that is allowed
        assert "x264enc" in str(e)


def test_with_aud():
    frame = b"\x00\x00\x00\x01\x65\x88"
    assert with_aud(frame) == AUD + frame
    assert with_aud(AUD + frame) == AUD + frame
    assert with_aud(b"\x00\x00\x01\x09\xf0" + frame) == AUD + frame

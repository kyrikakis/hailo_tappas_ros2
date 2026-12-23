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
# !/usr/bin/env python3
"""The camera's outputs, made by the pipeline's own (C/C++) elements after face recognition.

The frame never passes through Python: after the pad probe (detections, the gallery's
recognition) and the privacy blur (unrecognised faces pixelated, privacy_blur.cpp), a tee
feeds one branch per output, each behind a valve that stays closed while nobody subscribes:

- still: JPEG, no boxes (photos, keyframes): its valve opens for one frame every
  1 / still_fps s (at most at the node's update rate, 2 a second) and closes again when
  that frame is out, so only the frames published are encoded
- video_<width>: H.264 (x264, baseline, a keyframe every second, an access unit
  delimiter before each frame), boxes drawn in only while boxes are switched on
- image_bbx: JPEG with the boxes drawn in (hailooverlay), as the node always published

Python only opens and closes the valves and publishes what the appsinks hand over.
"""

from dataclasses import dataclass, field
import time
from typing import Callable, Dict, List, Optional

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

# A branch must never hold the pipeline up: each starts with a leaky queue (old frames
# dropped) that has its own thread
LEAKY_QUEUE = (
    "queue name={name} leaky=downstream max-size-buffers={n} max-size-bytes=0 "
    "max-size-time=0"
)
OVERLAY = (
    "hailooverlay name={name} qos=false show-confidence=false local-gallery=false "
    "line-thickness={line} font-thickness={font} landmark-point-radius={point}"
)
APPSINK = (
    "appsink name={name} emit-signals=true sync=false async=false max-buffers={n} "
    "drop={drop}"
)


@dataclass
class VideoStream:
    """One H.264 output: the topic is video_<width>."""

    width: int
    height: int
    max_kbps: int

    @property
    def name(self) -> str:
        return f"video_{self.width}"


@dataclass
class OutputsConfig:
    """What the pipeline offers after face recognition."""

    camera_width: int
    camera_height: int
    blur_so: Optional[str] = None       # privacy blur filter; None: no blur
    still_fps: float = 2.0              # 0: no still output
    overlay: bool = True                # image_bbx (JPEG with boxes)
    videos: List[VideoStream] = field(default_factory=list)
    video_crf: int = 23
    jpeg_quality: int = 85


def video_streams(widths: List[int], max_kbps: List[int], camera_width: int,
                  camera_height: int) -> List[VideoStream]:
    """Video streams for the given widths (even heights, the camera's aspect ratio)."""
    streams = []
    for i, width in enumerate(widths):
        width = min(int(width), camera_width) // 2 * 2
        height = round(width * camera_height / camera_width / 2) * 2
        kbps = int(max_kbps[i] if i < len(max_kbps) else max_kbps[-1])
        streams.append(VideoStream(width, height, kbps))
    return streams


def scaled_overlay(name: str, width: int) -> str:
    """Hailooverlay with line and text sizes for a picture this wide."""
    scale = width / 1280.0
    return OVERLAY.format(
        name=name, line=max(1, round(5 * scale)), font=max(1, round(2 * scale)),
        point=max(1, round(8 * scale)))


def outputs_pipeline(config: OutputsConfig) -> str:
    """Return the pipeline from the probe on (the probe's identity is identity_callback)."""
    jpeg = f"videoconvert n-threads=2 qos=false ! jpegenc quality={config.jpeg_quality}"
    parts = [
        "queue name=identity_callback_q leaky=no max-size-buffers=30 max-size-bytes=0 "
        "max-size-time=0 ! identity name=identity_callback ! "
    ]
    if config.blur_so:
        parts.append(
            "queue name=privacy_blur_q leaky=no max-size-buffers=30 max-size-bytes=0 "
            f"max-size-time=0 ! hailofilter name=privacy_blur so-path={config.blur_so} "
            "use-gst-buffer=true qos=false ! "
        )
    parts.append("tee name=outputs ")
    # The pipeline's end as before: frames are done here
    parts.append(
        "outputs. ! " + LEAKY_QUEUE.format(name="sink_q", n=3)
        + " ! fakesink name=sink sync=false async=false "
    )
    if config.still_fps > 0:
        # No videorate: in this pipeline its max-rate let 4-5 frames a second through
        # (2026-12-23); the valve is opened for one frame at a time instead
        parts.append(
            "outputs. ! " + LEAKY_QUEUE.format(name="still_q", n=1)
            + f" ! valve name=still_valve drop=true ! {jpeg} ! "
            + APPSINK.format(name="still_sink", n=2, drop="true") + " "
        )
    if config.overlay:
        parts.append(
            "outputs. ! " + LEAKY_QUEUE.format(name="bbx_q", n=1)
            + " ! valve name=bbx_valve drop=true ! "
            + scaled_overlay("bbx_overlay", config.camera_width) + f" ! {jpeg} ! "
            + APPSINK.format(name="bbx_sink", n=2, drop="true") + " "
        )
    if config.videos:
        # Boxes on the video: a second path through hailooverlay, chosen live by an
        # input-selector (sink_0 plain, sink_1 boxes); the boxes path's valve is open
        # only while it is chosen
        parts.append(
            "input-selector name=video_sel sync-streams=false cache-buffers=false ! "
            "tee name=video_out "
        )
        parts.append(
            "outputs. ! " + LEAKY_QUEUE.format(name="video_q", n=2)
            + " ! valve name=video_valve drop=true ! tee name=video_in "
            "video_in. ! " + LEAKY_QUEUE.format(name="video_plain_q", n=2)
            + " ! video_sel.sink_0 "
            "video_in. ! " + LEAKY_QUEUE.format(name="video_boxes_q", n=2)
            + " ! valve name=boxes_valve drop=true ! "
            + scaled_overlay("video_overlay", config.camera_width) + " ! video_sel.sink_1 "
        )
        for video in config.videos:
            scale = ""
            if video.width != config.camera_width:
                scale = (
                    "videoscale n-threads=2 qos=false ! "
                    f"video/x-raw,width={video.width},height={video.height} ! "
                )
            parts.append(
                "video_out. ! " + LEAKY_QUEUE.format(name=f"{video.name}_q", n=2)
                + f" ! valve name={video.name}_valve drop=true ! {scale}"
                "videoconvert n-threads=2 qos=false ! video/x-raw,format=I420 ! "
                # pass=qual: constant quality (x264's crf = quantizer), bitrate the
                # ceiling (VBV, 1 s buffer)
                f"x264enc name={video.name}_enc speed-preset=ultrafast tune=zerolatency "
                f"key-int-max=15 bframes=0 pass=qual quantizer={config.video_crf} "
                f"bitrate={video.max_kbps} vbv-buf-capacity=1000 byte-stream=true "
                "aud=true ! "
                "video/x-h264,profile=baseline,stream-format=byte-stream,alignment=au ! "
                "h264parse config-interval=-1 ! "
                # H.264 frames depend on each other: none dropped after the encoder
                + APPSINK.format(name=f"{video.name}_sink", n=0, drop="false") + " "
            )
    return "".join(parts)


AUD = b"\x00\x00\x00\x01\x09\xf0"     # H.264 access unit delimiter (any picture type)


def with_aud(unit: bytes) -> bytes:
    """Make an access unit start with a delimiter (the robot's player splits on it)."""
    i = unit.find(b"\x00\x00\x01")
    if i >= 0 and i + 3 < len(unit) and unit[i + 3] & 0x1F == 9:
        return unit if unit.startswith(b"\x00\x00\x00\x01") else b"\x00" + unit
    return AUD + unit


def sink_pad(element: Gst.Element, name: str) -> Optional[Gst.Pad]:
    """An element's sink pad by name (request pads included, unlike get_static_pad)."""
    found = []

    def check(pad):
        if pad.get_name() == name:
            found.append(pad)

    element.iterate_sink_pads().foreach(check)
    return found[0] if found else None


class CameraOutputs:
    """Open and close the output branches, and hand what they make to publish callbacks.

    publish(name, data, pts): name is "still", "image_bbx" or a VideoStream's name; pts
    the frame's buffer PTS (the stamp of its detections).
    """

    def __init__(self, pipeline: Gst.Pipeline, config: OutputsConfig,
                 publish: Callable[[str, bytes, int], None]):
        self.pipeline = pipeline
        self.config = config
        self.publish = publish
        self.open: Dict[str, bool] = {}
        self.boxes = False
        self.selected = None        # the selector's pad last set
        self.still_at = -1e9        # when the still's valve was last opened
        sinks = {}
        if config.still_fps > 0:
            sinks["still"] = "still_sink"
        if config.overlay:
            sinks["image_bbx"] = "bbx_sink"
        for video in config.videos:
            sinks[video.name] = f"{video.name}_sink"
        for name, sink in sinks.items():
            element = pipeline.get_by_name(sink)
            element.connect("new-sample", self._on_sample, name)
        self.names = list(sinks)

    def _valve(self, name: str) -> Optional[Gst.Element]:
        valve = {"still": "still_valve", "image_bbx": "bbx_valve"}.get(name, f"{name}_valve")
        return self.pipeline.get_by_name(valve)

    def set_wanted(self, wanted: Dict[str, bool]):
        """Open the branches someone subscribes to, close the others (every 0.5 s)."""
        for name in self.names:
            on = bool(wanted.get(name))
            if name == "still":
                self._still(on)
                continue
            if self.open.get(name) != on:
                self.open[name] = on
                self._valve(name).set_property("drop", not on)
        if self.config.videos:
            any_video = any(self.open.get(v.name) for v in self.config.videos)
            self.pipeline.get_by_name("video_valve").set_property("drop", not any_video)
            self._apply_boxes(any_video)

    def _still(self, wanted: bool):
        """Let one frame through if a still is due (the sample callback closes it)."""
        now = time.monotonic()
        if wanted and now - self.still_at >= 1.0 / self.config.still_fps - 0.05:
            self.still_at = now
            self._valve("still").set_property("drop", False)
        elif not wanted:
            self._valve("still").set_property("drop", True)

    def set_boxes(self, on: bool):
        """Draw the detections' boxes into the video streams (live)."""
        self.boxes = bool(on)
        if self.config.videos:
            self._apply_boxes(any(self.open.get(v.name) for v in self.config.videos))

    def _apply_boxes(self, video_on: bool):
        """Called on every update (0.5 s): the selector is checked, not only switched.

        Switched on before the video's first subscriber, the boxes never showed (seen
        2026-12-23 with the test video); a pad set again here is logged.
        """
        boxes = self.boxes and video_on
        selector = self.pipeline.get_by_name("video_sel")
        valve = self.pipeline.get_by_name("boxes_valve")
        want = "sink_1" if boxes else "sink_0"
        if boxes:
            valve.set_property("drop", False)
        active = selector.get_property("active-pad")
        if active is None or active.get_name() != want:
            if video_on and self.selected == want:
                print(f"video boxes: the selector had {active and active.get_name()}, "
                      f"set {want} again")
            selector.set_property("active-pad", sink_pad(selector, want))
            self.selected = want
        if not boxes:
            valve.set_property("drop", True)

    def _on_sample(self, sink, name):
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK
        buffer = sample.get_buffer()
        ok, info = buffer.map(Gst.MapFlags.READ)
        if not ok:
            return Gst.FlowReturn.OK
        try:
            data = bytes(info.data)
        finally:
            buffer.unmap(info)
        if name == "still":
            self._valve("still").set_property("drop", True)    # one frame per opening
        elif name.startswith("video_"):
            data = with_aud(data)
        self.publish(name, data, buffer.pts)
        return Gst.FlowReturn.OK

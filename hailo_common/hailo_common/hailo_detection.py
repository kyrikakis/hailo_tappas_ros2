# Copyright 2025 Stefanos Kyrikakis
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


from hailo_apps_infra.hailo_rpi_common import (
    app_callback_class,
)
from hailo_common.embeddings_gallery import (
    Gallery,
)
from vision_msgs.msg import (
    Detection2D,
    ObjectHypothesisWithPose,
    BoundingBox2D,
)
import hailo
from typing import (
    Callable,
    List,
)
from gi.repository import Gst
import gi

gi.require_version("Gst", "1.0")


class HailoDetection(app_callback_class):
    """The pipeline's pad probe: the gallery's recognition and the detections.

    No frame is touched here: the pictures (video, stills, the overlay) are made by the
    pipeline's own elements after it (face_recognition_pipeline). detections_callback gets
    the frame's buffer PTS too, so its outputs can carry the detections' stamp.
    """

    def __init__(
        self,
        gallery: Gallery,
        detections_callback: Callable[[List[Detection2D], int], None],
    ):
        app_callback_class.__init__(self)
        self.detections_callback = detections_callback
        self.gallery = gallery

    # This is the callback function that will be called when data is available from the pipeline
    def app_callback(
        self, pad: gi.repository.Gst.Pad, info: gi.repository.Gst.PadProbeInfo
    ):
        # Get the GstBuffer from the probe info
        buffer = info.get_buffer()
        # Check if the buffer is valid
        if buffer is None:
            return Gst.PadProbeReturn.OK

        # Get the detections from the buffer
        roi = hailo.get_roi_from_buffer(buffer)
        detections = roi.get_objects_typed(hailo.HAILO_DETECTION)
        # Recognition first: the privacy blur after this probe reads its results
        self.gallery.update(detections)
        detections_2d = map_to_ros2_detection_2d_array(detections)
        self.detections_callback(detections_2d, buffer.pts)
        return Gst.PadProbeReturn.OK


def map_to_ros2_detection_2d_array(
    detections: List[hailo.HAILO_DETECTION],
) -> List[Detection2D]:
    detections_2d = []
    for detection in detections:
        label = detection.get_label()
        confidence = detection.get_confidence()
        person_embeddings = detection.get_objects_typed(hailo.HAILO_CLASSIFICATION)
        if len(person_embeddings) > 0:
            label += f": {person_embeddings[0].get_label()}"
        track_id = 0
        track = detection.get_objects_typed(hailo.HAILO_UNIQUE_ID)

        detection_2d = Detection2D()
        if len(track) >= 1:
            track_id = track[0].get_id()
            detection_2d.id = str(track_id)

        detection_2d.bbox = hailo_bbox_to_bounding_box_2d(detection.get_bbox())
        # Add ObjectHypothesisWithPose
        hypothesis = ObjectHypothesisWithPose()
        hypothesis.hypothesis.class_id = str(label)
        hypothesis.hypothesis.score = float(confidence)
        detection_2d.results.append(hypothesis)
        detections_2d.append(detection_2d)
    return detections_2d


def hailo_bbox_to_bounding_box_2d(hailo_bbox: hailo.HailoBBox) -> BoundingBox2D:
    bounding_box_2d = BoundingBox2D()

    # Calculate center of the bounding box
    center_x = hailo_bbox.xmin() + hailo_bbox.width() / 2.0
    center_y = hailo_bbox.ymin() + hailo_bbox.height() / 2.0

    bounding_box_2d.center.position.x = center_x
    bounding_box_2d.center.position.y = center_y
    bounding_box_2d.center.theta = 0.0  # Assuming no rotation

    bounding_box_2d.size_x = hailo_bbox.width()
    bounding_box_2d.size_y = hailo_bbox.height()

    return bounding_box_2d

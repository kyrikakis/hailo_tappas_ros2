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

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CompressedImage
from hailo_msgs.srv import (
    SaveGalleryItem,
    DeleteGalleryItem,
)
from hailo_common.hailo_detection import (
    HailoDetection
)
from hailo_common.embeddings_gallery import (
    Gallery,
    GalleryAppendStatus,
    GalleryDeletionStatus,
)
from rclpy import Parameter
from rcl_interfaces.msg import SetParametersResult
from hailo_face_recognition.face_recognition_pipeline import GStreamerFaceRecognitionApp
from hailo_face_recognition.camera_outputs import (
    CameraOutputs,
    OutputsConfig,
    video_streams,
)
from collections import OrderedDict
from threading import Lock, Thread
import os
from typing import (
    List,
)
from vision_msgs.msg import (
    Detection2DArray,
    Detection2D,
)

# The privacy blur filter, built into the image (cpp/privacy_blur.cpp)
PRIVACY_BLUR_SO = "/usr/local/lib/hailo_tappas_ros2/libprivacy_blur.so"


class FaceRecognitionNode(Node):
    """Face recognition and object detection on the Hailo, and the camera's outputs.

    Topics (each picture made only while someone subscribes; see camera_outputs):
    ~/detections, ~/still/compressed (JPEG, no boxes, at most still_fps),
    ~/video_<width> (CompressedImage, format "h264": one access unit per message, a
    keyframe every second), ~/image_bbx/compressed (JPEG with the boxes drawn in).
    Every picture of a frame and its detections carry the same stamp.

    blur_unknown_faces: every face the gallery does not recognise is pixelated before
    any picture is made. video_boxes (live): the boxes drawn into the video too.
    """

    def __init__(self):
        Node.__init__(self, "hailo_face_recognition")

        self.image_publisher_compressed = self.create_publisher(
            CompressedImage, "~/image_bbx/compressed", 10
        )
        self.image_publisher = self.create_publisher(Image, "~/image_bbx", 10)
        self.still_publisher = self.create_publisher(
            CompressedImage, "~/still/compressed", 10
        )

        self.detections_publisher = self.create_publisher(
            Detection2DArray, "~/detections", 10
        )

        self.create_service(SaveGalleryItem, "~/save_face", self.add_face_callback)

        self.create_service(
            DeleteGalleryItem, "~/delete_face", self.delete_face_callback
        )

        self.declare_parameters(
            namespace="",
            parameters=[
                ("input", Parameter.Type.STRING),
                ("local_gallery_file", Parameter.Type.STRING),
                ("similarity_threshhold", Parameter.Type.DOUBLE),
                ("video_width", Parameter.Type.INTEGER),
                ("video_height", Parameter.Type.INTEGER),
                ("video_fps", Parameter.Type.INTEGER),
                ("object_detection", Parameter.Type.BOOL),
                ("draw_overlay", True),
                ("hflip", False),
                ("vflip", False),
                ("blur_unknown_faces", False),
                ("still_fps", 2.0),
                ("video_widths", [640, 1280]),
                ("video_max_kbps", [1500, 4000]),
                ("video_crf", 23),
                ("video_boxes", False),
            ],
        )
        input = self.get_parameter("input").get_parameter_value().string_value
        local_gallery_file = (
            self.get_parameter("local_gallery_file").get_parameter_value().string_value
        )
        similarity_threshhold = (
            self.get_parameter("similarity_threshhold")
            .get_parameter_value()
            .double_value
        )
        video_width = (
            self.get_parameter("video_width").get_parameter_value().integer_value
        )
        video_height = (
            self.get_parameter("video_height").get_parameter_value().integer_value
        )
        video_fps = self.get_parameter("video_fps").get_parameter_value().integer_value
        object_detection = self.get_parameter("object_detection").get_parameter_value().bool_value
        draw_overlay = self.get_parameter("draw_overlay").get_parameter_value().bool_value
        hflip = self.get_parameter("hflip").get_parameter_value().bool_value
        vflip = self.get_parameter("vflip").get_parameter_value().bool_value

        gallery_file_path = self._get_absolute_file_path_in_build_dir(
            local_gallery_file
        )
        # The gallery is written on the first saved face: its folder must exist
        os.makedirs(os.path.dirname(gallery_file_path), exist_ok=True)
        self.gallery = Gallery(
            json_file_path=gallery_file_path,
            similarity_thr=similarity_threshhold,
        )

        self.face_recognition = HailoDetection(
            self.gallery,
            self.detection_callback,
        )

        param = self.get_parameter
        blur = param("blur_unknown_faces").value
        outputs = OutputsConfig(
            camera_width=video_width,
            camera_height=video_height,
            blur_so=PRIVACY_BLUR_SO if blur else None,
            still_fps=float(param("still_fps").value),
            overlay=draw_overlay,
            videos=video_streams(
                list(param("video_widths").value), list(param("video_max_kbps").value),
                video_width, video_height,
            ),
            video_crf=int(param("video_crf").value),
        )
        self.get_logger().info(
            f"outputs: blur unknown faces {'on' if blur else 'off'}, still "
            f"{outputs.still_fps} fps, video {[v.width for v in outputs.videos]}"
        )
        self.video_publishers = {
            v.name: self.create_publisher(CompressedImage, f"~/{v.name}", 10)
            for v in outputs.videos
        }
        # Buffer PTS -> the stamp of that frame's detections (its pictures get it too)
        self.stamps = OrderedDict()
        self.stamps_lock = Lock()

        gstreamer_app = GStreamerFaceRecognitionApp(
            input,
            video_width,
            video_height,
            video_fps,
            object_detection,
            outputs,
            self.face_recognition.app_callback,
            hflip,
            vflip,
        )
        self.outputs = CameraOutputs(gstreamer_app.pipeline, outputs, self.publish_picture)
        self.outputs.set_boxes(param("video_boxes").value)
        self.add_on_set_parameters_callback(self.on_parameters)
        self.update_outputs()
        self.create_timer(0.5, self.update_outputs)

        self.detection_thread = Thread(target=gstreamer_app.run)
        self.detection_thread.start()

    def on_parameters(self, params):
        for p in params:
            if p.name == "video_boxes":
                self.outputs.set_boxes(bool(p.value))
        return SetParametersResult(successful=True)

    def update_outputs(self):
        """Open the outputs someone subscribes to, close the others."""
        publishers = {
            "still": self.still_publisher,
            "image_bbx": self.image_publisher_compressed,
            **self.video_publishers,
        }
        self.outputs.set_wanted(
            {name: pub.get_subscription_count() > 0 for name, pub in publishers.items()}
        )

    def _get_absolute_file_path_in_build_dir(self, file: str) -> str:
        # Get the directory of the current Python file
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # Construct the absolute file path (an absolute file is kept as it is)
        absolute_file_path = os.path.join(current_dir, "resources", file)
        return absolute_file_path

    def add_face_callback(
        self, request: SaveGalleryItem.Request, response: SaveGalleryItem.Response
    ):
        self.get_logger().info(
            f"Incoming request: Add face {request.id} (track {request.track_id})"
        )
        status = self.gallery.append_new_item(
            request.id, request.append, request.track_id
        )
        match status:
            case GalleryAppendStatus.SUCCESS:
                response.result = 0
                response.message = "Person added"
            case GalleryAppendStatus.ID_FOUND_WITH_SIMILAR_EMBEDDING:
                response.result = 1
                response.message = (
                    "Similar embedding found with the same id. Aborted, "
                    "Consider calling with append=true"
                )
            case GalleryAppendStatus.SIMILAR_EMBEDDING_FOUND_WITH_DIFFERENT_ID:
                response.result = 1
                response.message = (
                    "Similar embedding found with different id. Aborted, "
                    "Consider calling with append=true"
                )
            case GalleryAppendStatus.ID_FOUND_WITH_DISTANT_EMBEDDING:
                response.result = 1
                response.message = (
                    "The id exists with distant embedding(s). Aborted, "
                    "Consider calling with append=true"
                )
            case GalleryAppendStatus.MULTIPLE_EMBEDDINGS_FOUND:
                response.result = 2
                response.message = "Error: Multiple faces found"
            case GalleryAppendStatus.NO_EMBEDDINGS_FOUND:
                response.result = 3
                response.message = (
                    f"Error: No face with track id {request.track_id} found"
                    if request.track_id
                    else "Error: No faces found"
                )
            case _:
                response.result = 4
                response.message = "Failed, see the logs for more details"

        return response

    def delete_face_callback(
        self, request: DeleteGalleryItem.Request, response: DeleteGalleryItem.Response
    ):
        self.get_logger().info(f"Incoming request: Delete face {request.id}")
        status = self.gallery.delete_item_by_external_id(request.id)
        match status:
            case GalleryDeletionStatus.SUCCESS:
                response.result = 0
                response.message = "Face deleted"
            case GalleryDeletionStatus.NOT_FOUND:
                response.result = 1
                response.message = "Id not found"
            case _:
                response.result = 2
                response.message = "Failed, see the logs for more details"

        return response

    def detection_callback(self, detections: List[Detection2D], pts: int):
        msg = Detection2DArray()
        msg.header.frame_id = "camera_frame"
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.detections = detections
        with self.stamps_lock:
            self.stamps[pts] = msg.header.stamp
            while len(self.stamps) > 90:     # 6 s at 15 fps: the encoders are far quicker
                self.stamps.popitem(last=False)

        for detection in msg.detections:
            detection.header.frame_id = "camera_frame"
            detection.header.stamp = msg.header.stamp

        self.detections_publisher.publish(msg)

    def publish_picture(self, name: str, data: bytes, pts: int):
        """A picture from one of the outputs (an appsink's thread)."""
        with self.stamps_lock:
            stamp = self.stamps.get(pts)
        msg = CompressedImage()
        msg.header.frame_id = "camera_frame"
        msg.header.stamp = stamp if stamp is not None else self.get_clock().now().to_msg()
        msg.data = data
        if name.startswith("video_"):
            msg.format = "h264"
            self.video_publishers[name].publish(msg)
        else:
            msg.format = "jpeg"
            if name == "still":
                self.still_publisher.publish(msg)
            else:
                self.image_publisher_compressed.publish(msg)


def main(args=None):
    rclpy.init(args=args)

    detection = FaceRecognitionNode()

    rclpy.spin(detection)
    if hasattr(detection, "detection_thread") and detection.detection_thread.is_alive():
        detection.detection_thread.join()  # Wait for the thread to finish
        print("Detection thread joined.")
    detection.destroy_node()
    rclpy.shutdown()


# Main program logic follows:
if __name__ == "__main__":
    main()

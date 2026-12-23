/**
 * Copyright 2026 Stefanos Kyrikakis
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Privacy blur, run by hailofilter (use-gst-buffer=true) on the full-size frame after face
 * recognition: every face the gallery did not recognise is pixelated in place, so no output
 * of the pipeline (video, stills, the overlay) carries it.
 *
 * A face is recognised when it carries a "recognition_result" classification: the gallery
 * (hailo_common.embeddings_gallery, run in the node's pad probe just before this filter) adds
 * it, and the tracker keeps it on the face from frame to frame. A face seen for the first time
 * stays pixelated until the gallery matched it (a few frames).
 */

#include <gst/video/video.h>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <string>

#include "hailo_common.hpp"
#include "hailo_objects.hpp"
#include "image.hpp"

namespace
{
const std::string FACE_LABEL = "face";
const std::string RECOGNITION_TYPE = "recognition_result";
constexpr float MARGIN = 0.15f;  // of the box's size on each side: hair, ears, chin
constexpr int BLOCKS = 8;        // pixel blocks across the face's width

bool recognised(const HailoDetectionPtr &detection)
{
    for (auto &obj : detection->get_objects_typed(HAILO_CLASSIFICATION))
    {
        auto classification = std::dynamic_pointer_cast<HailoClassification>(obj);
        if (classification && classification->get_classification_type() == RECOGNITION_TYPE)
        {
            return true;
        }
    }
    return false;
}

// Pixelate a box (normalized 0-1) of the image in place
void pixelate(cv::Mat &image, const HailoBBox &bbox)
{
    float mx = bbox.width() * MARGIN;
    float my = bbox.height() * MARGIN;
    int x0 = std::max(0, static_cast<int>((bbox.xmin() - mx) * image.cols));
    int y0 = std::max(0, static_cast<int>((bbox.ymin() - my) * image.rows));
    int x1 = std::min(image.cols, static_cast<int>((bbox.xmax() + mx) * image.cols) + 1);
    int y1 = std::min(image.rows, static_cast<int>((bbox.ymax() + my) * image.rows) + 1);
    if (x1 - x0 < 2 || y1 - y0 < 2)
    {
        return;
    }
    cv::Mat area = image(cv::Rect(x0, y0, x1 - x0, y1 - y0));
    int w = std::max(1, std::min(BLOCKS, area.cols));
    int h = std::max(1, std::min(area.rows, w * area.rows / area.cols));
    cv::Mat small;
    cv::resize(area, small, cv::Size(w, h), 0, 0, cv::INTER_AREA);
    cv::resize(small, area, area.size(), 0, 0, cv::INTER_NEAREST);
}
}  // namespace

G_BEGIN_DECLS
void filter(HailoROIPtr roi, GstVideoFrame *frame, gchar *current_stream_id)
{
    GstVideoFormat format = GST_VIDEO_INFO_FORMAT(&frame->info);
    if (format != GST_VIDEO_FORMAT_RGB && format != GST_VIDEO_FORMAT_BGR &&
        format != GST_VIDEO_FORMAT_RGBA && format != GST_VIDEO_FORMAT_BGRA)
    {
        GST_WARNING("privacy_blur: unsupported format %d, nothing blurred", format);
        return;
    }
    cv::Mat image = get_mat_from_gst_frame(frame);
    for (auto &detection : hailo_common::get_hailo_detections(roi))
    {
        if (detection->get_label() == FACE_LABEL && !recognised(detection))
        {
            pixelate(image, detection->get_bbox());
        }
    }
}
G_END_DECLS

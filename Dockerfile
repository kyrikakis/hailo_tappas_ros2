FROM --platform=linux/arm64 debian:trixie

# Pins. HailoRT must match the host's driver exactly: Raspberry Pi OS Trixie's hailo-all
# (HailoRT 4.23.0, TAPPAS core 5.1.0); its Bookworm repo stops at 4.20.
ARG HAILORT_VERSION=4.23.0
ARG PYTHON3_HAILORT_VERSION=4.23.0-1
ARG HAILO_TAPPAS_VERSION=5.1.0
# ROS 2 Lyrical for Raspberry Pi OS Trixie (arm64), built by Ar-Ray-code/rpi-bullseye-ros2
# (the official ROS repos have no Debian binaries). Talks to the robot's Jazzy over Fast DDS.
ARG ROS_DEB=ros-lyrical-desktop-0.3.3_20260607_arm64.deb
ARG ROS_DEB_SHA256=81f3aff3fb0c162f07e3cda8eada27f4695e3809f20471ed9e80d1b4ea9c5cc0
ARG VISION_MSGS_TAG=4.1.1
ARG HAILO_APPS_INFRA_TAG=2025/03-internal-1

SHELL ["/bin/bash", "-c"]

ENV ROS_DISTRO=lyrical
# Same middleware as the robot container (Jazzy), whatever Lyrical's default
ENV RMW_IMPLEMENTATION=rmw_fastrtps_cpp
ENV LANG=C.UTF-8
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y wget ca-certificates gnupg python3-pytest

RUN wget -q https://github.com/Ar-Ray-code/rpi-bullseye-ros2/releases/download/v0.3.3/${ROS_DEB} && \
    echo "${ROS_DEB_SHA256}  ${ROS_DEB}" | sha256sum -c - && \
    apt-get install -y ./${ROS_DEB} && rm ${ROS_DEB}

# Raspberry Pi's repository, for the Hailo and camera packages. Its key from the keyring
# package the host has (the older raspberrypi.gpg.key is SHA-1 bound: Trixie's apt rejects it)
ARG RPI_KEYRING_DEB=raspberrypi-archive-keyring_2025.1+rpt1_all.deb
ARG RPI_KEYRING_SHA256=2e727149d7acb8cc7f604e66d0049161039c8aa1eaf1175e54f9e69d963d60e4
RUN wget -q http://archive.raspberrypi.com/debian/pool/main/r/raspberrypi-archive-keyring/${RPI_KEYRING_DEB} && \
    echo "${RPI_KEYRING_SHA256}  ${RPI_KEYRING_DEB}" | sha256sum -c - && \
    dpkg -i ${RPI_KEYRING_DEB} && rm ${RPI_KEYRING_DEB} && \
    printf "Types: deb\nURIs: http://archive.raspberrypi.com/debian/\nSuites: trixie\nComponents: main\nSigned-By: /usr/share/keyrings/raspberrypi-archive-keyring.pgp\n" \
        > /etc/apt/sources.list.d/raspi.sources

# hailo-all's packages, pinned to the host's (no hailort-pcie-driver: the host has it).
# python3-hailo-tappas carries an explicit epoch (0:), which apt's =version must include.
RUN apt-get update && apt-get install -y \
    hailort=${HAILORT_VERSION} python3-hailort=${PYTHON3_HAILORT_VERSION} \
    hailo-tappas-core=${HAILO_TAPPAS_VERSION} python3-hailo-tappas=0:${HAILO_TAPPAS_VERSION} \
    rpicam-apps rpicam-apps-hailo-postprocess \
    ffmpeg x11-utils python-gi-dev libcairo2-dev libgirepository1.0-dev \
    libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev libgstreamer-plugins-bad1.0-dev \
    libzmq3-dev rsync gstreamer1.0-plugins-base gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad gstreamer1.0-libav gstreamer1.0-tools gstreamer1.0-x \
    gstreamer1.0-libcamera libopencv-dev python3-opencv python3-setproctitle \
    python3-venv meson ninja-build python3-picamera2 sudo supervisor vim

# Face detection post-process: TAPPAS 5.1's libscrfd_post.so looks for the old TAPPAS model's
# layer names (conv47...); the SCRFD models HailoRT 4.23 accepts (Model Zoo) name them
# conv41... TAPPAS master has exactly that rename and nothing else: built from it.
ARG TAPPAS_SCRFD_COMMIT=1ba67e973609c1d4b63851577df03b423be1e0d3
ARG SCRFD_CPP_SHA256=d179190eba13b56494016dedf652fe738bffa31a773a90b798e74d5af2c7716f
ARG SCRFD_HPP_SHA256=5b39eafe0fb417adc426aa40de7d0da4a5346be42f9dd3f91e6412d43d7fc264
RUN mkdir -p /tmp/scrfd /usr/local/lib/hailo_tappas_ros2 && cd /tmp/scrfd && \
    for f in scrfd.cpp scrfd.hpp; do \
        wget -q https://raw.githubusercontent.com/hailo-ai/tappas/${TAPPAS_SCRFD_COMMIT}/core/hailo/libs/postprocesses/detection/$f; \
    done && \
    echo "${SCRFD_CPP_SHA256}  scrfd.cpp" | sha256sum -c - && \
    echo "${SCRFD_HPP_SHA256}  scrfd.hpp" | sha256sum -c - && \
    g++ -shared -fPIC -O2 -std=c++17 $(pkg-config --cflags hailo-tappas-core) scrfd.cpp \
        -o /usr/local/lib/hailo_tappas_ros2/libscrfd_post.so $(pkg-config --libs hailo-tappas-core) && \
    rm -rf /tmp/scrfd

# Download Raspberry Pi examples
RUN git clone --depth 1 https://github.com/raspberrypi/rpicam-apps.git

RUN echo "export ROS_DOMAIN_ID=20" >> ~/.bashrc && \
    echo "source /opt/ros/$ROS_DISTRO/setup.bash" >> ~/.bashrc && \
    echo "source /workspaces/install/setup.bash" >> ~/.bashrc && \
    echo "export TAPPAS_POST_PROC_DIR=$(pkg-config --variable=tappas_postproc_lib_dir hailo-tappas-core)" >> ~/.bashrc

RUN mkdir -p /workspaces/src/
RUN source /opt/ros/$ROS_DISTRO/setup.bash && \
    cd /workspaces/src && \
    git clone --depth 1 --branch ${VISION_MSGS_TAG} https://github.com/ros-perception/vision_msgs.git && \
    cd /workspaces && \
    colcon build --symlink-install --packages-skip vision_msgs_rviz_plugins \
        --cmake-args -DBUILD_TESTING=OFF

# Checkout and build hailo-apps-infra fork, ported to TAPPAS 5.1's tensor API
# (vstream_info() became quant_info()/format()/nms_shape()) by a patch.
# Its own requirements (numpy<2) do not exist for Python 3.13: numpy 2, OpenCV and
# setproctitle come from Debian (--no-deps).
COPY patches/hailo-apps-infra-tappas5.patch /tmp/
RUN cd / && git clone https://github.com/kyrikakis/hailo-apps-infra.git && \
    cd hailo-apps-infra && \
    git checkout tags/${HAILO_APPS_INFRA_TAG} && \
    git apply /tmp/hailo-apps-infra-tappas5.patch && \
    sed 's|https://github.com/kyrikakis/hailo-apps-infra.git|git@github.com:kyrikakis/hailo-apps-infra.git|g' \
        .git/config > .git/config.tmp && \
    mv .git/config.tmp .git/config && \
    pip install -v --no-deps --no-build-isolation -e . --break-system-packages

# x264enc (the H.264 video outputs); a layer of its own so the ones above stay cached
RUN apt-get update && apt-get install -y gstreamer1.0-plugins-ugly

RUN mkdir -p /workspaces/src/hailo_tappas_ros2/
COPY . /workspaces/src/hailo_tappas_ros2/

# The privacy blur (hailofilter): unrecognised faces pixelated before any output
RUN g++ -shared -fPIC -O2 -std=c++17 \
        $(pkg-config --cflags hailo-tappas-core gstreamer-video-1.0) \
        /workspaces/src/hailo_tappas_ros2/hailo_face_recognition/cpp/privacy_blur.cpp \
        -o /usr/local/lib/hailo_tappas_ros2/libprivacy_blur.so \
        $(pkg-config --libs hailo-tappas-core gstreamer-video-1.0)
RUN cp /workspaces/src/hailo_tappas_ros2/supervisor/hailo.conf /etc/supervisor/conf.d/

# Install requirements (hailo-apps-infra is installed above; numpy and OpenCV from Debian)
RUN cd /workspaces/src/hailo_tappas_ros2 && \
    pip install --no-deps -r requirements.txt --break-system-packages && \
    ./download_resources.sh

# Build project
RUN source /opt/ros/$ROS_DISTRO/setup.bash && \
    cd /workspaces && \
    colcon build --symlink-install --packages-skip vision_msgs vision_msgs_rviz_plugins

# Test project. pytest named explicitly: Trixie's setuptools ignores tests_require, which is
# how colcon found pytest (without it: unittest, no tests ran)
RUN source /opt/ros/$ROS_DISTRO/setup.bash && \
    cd /workspaces && \
    colcon test --packages-skip vision_msgs vision_msgs_rviz_plugins --python-testing pytest \
        --return-code-on-test-failure --event-handlers console_direct+

COPY ros_entrypoint.sh /ros_entrypoint.sh
RUN chmod +x  /ros_entrypoint.sh
ENTRYPOINT ["/ros_entrypoint.sh"]

USER $USERNAME
# terminal colors with xterm
ENV TERM=xterm
WORKDIR /workspaces/src/hailo_tappas_ros2
CMD ["/bin/sh", "-c", "bash"]

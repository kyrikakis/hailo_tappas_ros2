FROM --platform=linux/arm64 debian:bookworm

SHELL ["/bin/bash", "-c"]

ENV ROS_DISTRO jazzy
ENV LANG en_US.UTF-8

# Install generic requirements
RUN apt-get update && \
    apt-get install -y software-properties-common wget

# Need to create a sources.list file for apt-add-repository to work correctly:
# https://groups.google.com/g/linux.debian.bugs.dist/c/6gM_eBs4LgE
RUN echo "# See sources.lists.d directory" > /etc/apt/sources.list

# ROS 2 Jazzy desktop for Debian bookworm (arm64), built by Ar-Ray-code/rpi-bullseye-ros2.
# Its wasabisys mirror is gone (404); the same package is on the project's GitHub release.
ARG ROS_DEB=ros-jazzy-desktop-0.3.2_20240525_arm64.deb
ARG ROS_DEB_SHA256=ddf1a5d9fea69f9dc2cd1a905eb8bb423b9f8404dd3b289c1d61e3f268600d32
RUN wget https://github.com/Ar-Ray-code/rpi-bullseye-ros2/releases/download/ros2-0.3.2/${ROS_DEB} && \
    echo "${ROS_DEB_SHA256}  ${ROS_DEB}" | sha256sum -c - && \
    apt install -y ./${ROS_DEB} && rm ${ROS_DEB} && \
    pip install --break-system-packages vcstool psutil colcon-common-extensions

# Add Raspberry Pi repository, as this is where we will get the Hailo deb packages
RUN apt-key adv --keyserver keyserver.ubuntu.com --recv-keys 82B129927FA3303E && \
    apt-add-repository -y -S deb http://archive.raspberrypi.com/debian/ bookworm main

# Dependencies for hailo-tappas-core
RUN apt-get update && apt-get install -y python3 ffmpeg x11-utils python3-dev python3-pip \
    gcc-12 g++-12 python-gi-dev pkg-config libcairo2-dev \
    libgirepository1.0-dev libgstreamer1.0-dev cmake \
    libgstreamer-plugins-base1.0-dev libzmq3-dev rsync git \
    libgstreamer-plugins-bad1.0-dev gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-libav \
    gstreamer1.0-tools gstreamer1.0-x gstreamer1.0-libcamera libopencv-dev \
    python3-opencv

# Dependencies for rpicam-apps-hailo-postprocess
# hailo-all's packages, pinned: HailoRT must match the host's driver (4.20.0). The repo
# no longer has hailo-all 4.20.0, and 4.20.0+1 adds hailo-dkms (a kernel module build).
RUN apt-get update && apt-get install -y rpicam-apps hailo-tappas-core=3.31.0+1-1 \
    hailort=4.20.0-1 hailofw=4.20.0-1 python3-hailort=4.20.0-1 rpicam-apps-hailo-postprocess

# Dependencies for hailo-rpi5-examples
RUN apt-get update && apt-get install -y python3-venv meson python3-picamera2 sudo

# Dependencies for vision_msgs
RUN apt-get update && apt-get install -y cppcheck

# Supervisor
RUN apt-get install -y supervisor vim

# Download Raspberry Pi examples
RUN git clone --depth 1 https://github.com/raspberrypi/rpicam-apps.git

RUN echo "export ROS_DOMAIN_ID=20" >> ~/.bashrc && \
    echo "source /opt/ros/$ROS_DISTRO/setup.bash" >> ~/.bashrc && \
    echo "source /workspaces/install/setup.bash" >> ~/.bashrc && \
    echo "export TAPPAS_POST_PROC_DIR=$(pkg-config --variable=tappas_postproc_lib_dir hailo-tappas-core)" >> ~/.bashrc

# packages em and empy build under the same namespace: https://github.com/ros/genmsg/issues/63
RUN pip uninstall em --break-system-packages && pip install empy==3.3.4 --break-system-packages

RUN mkdir -p /workspaces/src/
RUN source /opt/ros/jazzy/setup.bash && \
    cd /workspaces/src && \
    git clone --depth 1 --branch 4.1.1 https://github.com/ros-perception/vision_msgs.git && \
    cd /workspaces && \
    colcon build --symlink-install --packages-skip vision_msgs_rviz_plugins

# Checkout and build hailo-apps-infra fork
# 2025/03-internal-1 👈 fork version
RUN cd / && git clone https://github.com/kyrikakis/hailo-apps-infra.git && \
    cd hailo-apps-infra && \
    git checkout tags/2025/03-internal-1 && \
    sed 's|https://github.com/kyrikakis/hailo-apps-infra.git|git@github.com:kyrikakis/hailo-apps-infra.git|g' \
        .git/config > .git/config.tmp && \
    mv .git/config.tmp .git/config && \
    pip install -v -e . --break-system-packages

RUN mkdir -p /workspaces/src/hailo_tappas_ros2/
COPY . /workspaces/src/hailo_tappas_ros2/
RUN cp /workspaces/src/hailo_tappas_ros2/supervisor/hailo.conf /etc/supervisor/conf.d/

# Install requirements
RUN cd /workspaces/src/hailo_tappas_ros2 && \
    pip install -r requirements.txt --break-system-packages && \
    ./download_resources.sh

# Build project
RUN source /opt/ros/jazzy/setup.bash && \
    cd /workspaces && \
    colcon build --symlink-install --packages-skip vision_msgs vision_msgs_rviz_plugins

# pytest 9 (pulled in unpinned by colcon-common-extensions above) dropped a hook argument
# that ROS Jazzy's launch_testing plugin uses: pytest does not start. 8.3.5 worked.
RUN pip install --break-system-packages pytest==8.3.5

# Test project
RUN source /opt/ros/jazzy/setup.bash && \
    cd /workspaces && \
    colcon test --packages-skip vision_msgs vision_msgs_rviz_plugins \
        --return-code-on-test-failure --event-handlers console_direct+

COPY ros_entrypoint.sh /ros_entrypoint.sh
RUN chmod +x  /ros_entrypoint.sh
ENTRYPOINT ["/ros_entrypoint.sh"]

USER $USERNAME
# terminal colors with xterm
ENV TERM xterm
WORKDIR /workspaces/src/hailo_tappas_ros2
CMD ["/bin/sh", "-c", "bash"]

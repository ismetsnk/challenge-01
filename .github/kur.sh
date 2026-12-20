#!/usr/bin/env bash
# TI derleme araçları (AM67A, 11_00_06_00) + Python 3.10 ortamı: $HOME/tidl_env, $HOME/tidl_tools
set -euo pipefail
BASE=https://software-dl.ti.com/jacinto7/esd/tidl-tools/11_00_06_00
sudo apt-get -qq update && sudo apt-get -qq install -y libyaml-cpp-dev libglib2.0-0 graphviz > /dev/null
python3.10 -m venv "$HOME/tidl_env"; source "$HOME/tidl_env/bin/activate"
pip -q install --upgrade pip
cd "$HOME"
wget -nv "$BASE/TIDL_TOOLS/AM67A/tidl_tools.tar.gz" && tar -xzf tidl_tools.tar.gz
[ -e tidl_tools/libvx_tidl_rt.so.1.0 ] || ln -s libvx_tidl_rt.so tidl_tools/libvx_tidl_rt.so.1.0
pip -q install "$BASE/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04/onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl"
pip -q install numpy==1.23.0 onnx==1.14.0 protobuf==3.20.3 opencv-python-headless==4.8.1.78
echo "TIDL_TOOLS_PATH=$HOME/tidl_tools" >> "$GITHUB_ENV"
echo "LD_LIBRARY_PATH=$HOME/tidl_tools:${LD_LIBRARY_PATH:-}" >> "$GITHUB_ENV"
echo "$HOME/tidl_env/bin" >> "$GITHUB_PATH"

#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# Creates the conda environments under envs/ and the simulator checkouts under third_party/.
#   bash scripts/setup.sh [all|train|serve|libero|robotwin|gr1]
set -euo pipefail
cd "$(dirname "$0")/.."
ENVS=$(realpath -m "${ENVS:-envs}")
TP=$(realpath -m "${THIRD_PARTY:-third_party}")
mkdir -p "$ENVS" "$TP"

new_env() {  # <name> <python version>
  [ -x "$ENVS/$1/bin/python" ] || conda create -y -q -p "$ENVS/$1" "python=$2"
}
pip_in() {  # <env> <pip install args...>
  local e=$1; shift
  "$ENVS/$e/bin/python" -m pip install -q "$@"
}
clone() {  # <url> <dir> [commit]
  [ -d "$2/.git" ] || git clone -q "$1" "$2"
  if [ -n "${3:-}" ]; then git -C "$2" checkout -q "$3"; fi
}

setup_train() {
  new_env train 3.10
  pip_in train torch==2.6.0 torchvision==0.21.0 ninja packaging psutil wheel
  pip_in train -r <(grep -v '^flash-attn' requirements/train.txt)
  pip_in train --no-build-isolation "$(grep '^flash-attn' requirements/train.txt)"
}

setup_serve() {
  new_env serve 3.12
  pip_in serve -r requirements/serve.txt
}

setup_libero() {
  new_env libero 3.10
  clone https://github.com/Lifelong-Robot-Learning/LIBERO "$TP/LIBERO"
  pip_in libero -r "$TP/LIBERO/requirements.txt" -e "$TP/LIBERO"
  pip_in libero -r requirements/libero.txt
}

setup_robotwin() {
  new_env robotwin 3.10
  clone https://github.com/RoboTwin-Platform/RoboTwin "$TP/RoboTwin" \
    bf44be51cf5717a5595ce59447f2cf5263d2aa95
  (cd "$TP/RoboTwin" && export PATH="$ENVS/robotwin/bin:$PATH" &&
    bash script/_install.sh && bash script/_download_assets.sh)
  pip_in robotwin -r requirements/robotwin.txt
}

setup_gr1() {
  new_env gr1 3.10
  clone https://github.com/ARISE-Initiative/robosuite "$TP/robosuite" 51cc01785bab80ffeed20da15e67d7dd4140e76a
  clone https://github.com/robocasa/robocasa-gr1-tabletop-tasks "$TP/robocasa-gr1-tabletop-tasks" \
    4840e671596f93ca03651524b9f72ffb1aadfeff
  clone https://github.com/starVLA/starVLA "$TP/starVLA" 236f584ef603817e019b002924b2506a71311f2b
  pip_in gr1 -e "$TP/robosuite" -e "$TP/robocasa-gr1-tabletop-tasks" -r requirements/gr1.txt
  (cd "$TP/robocasa-gr1-tabletop-tasks" && "$ENVS/gr1/bin/python" robocasa/scripts/download_tabletop_assets.py -y)
  ldconfig -p | grep -q libOSMesa || conda install -y -q -p "$ENVS/gr1" -c conda-forge mesalib
}

case "${1:-all}" in
  all) for e in train serve libero robotwin gr1; do "setup_$e"; done ;;
  train | serve | libero | robotwin | gr1) "setup_$1" ;;
  *) echo "usage: $0 [all|train|serve|libero|robotwin|gr1]" >&2; exit 1 ;;
esac

#!/usr/bin/env bash
# Deploy and run the live traversability node (ros2/rover_traversability) in the rover container from the
# laptop. Run with --help for usage.
#
# 'deploy' copies the package, the model code (wayfaster/), the converter's pose code (preprocessing/src) and,
# with --checkpoint, the weights into the container (default /opt/traversability), then builds the package in
# its own colcon workspace on top of the rover's (/opt/ws). Nothing in indomitus-rover-core changes. The copy
# lives in the container: deploy again after the container is re-created.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

source "${SCRIPT_DIR}/lib/net.sh"

# DEFAULTS (flags override them; environment variables set the defaults), as in record_bag.sh
JETSON_USER="${ROVER_USER:-indomitus-rover}"
JETSON_HOTSPOT_IP="10.42.0.1"
JETSON_ETHERNET_IP="indomitus-rover-computer.local"
JETSON_IP="${ROVER_IP:-$JETSON_HOTSPOT_IP}"
CONTAINER_NAME="${ROVER_CONTAINER:-}"      # default depends on --local, set after parsing
ROS_DISTRO_NAME="${ROVER_ROS_DISTRO:-humble}"
WORKSPACE_DIR="${ROVER_WORKSPACE:-/opt/ws}"
DEST="${TRAVERSABILITY_DIR:-/opt/traversability}"
WIFI_SSID="${ROVER_WIFI_SSID:-ERC_UCUSpaceRobotics_A}"
WIFI_PASS="${ROVER_WIFI_PASS:-19283746}"
CHECKPOINT=""
COMPARE_CHECKPOINT=""
VIDEO_OUT=""
VIDEO_DIR="recordings"
VIDEO_SECONDS=0
USE_ETH=false
NO_WIFI=false
LOCAL=false

# What 'deploy' copies, relative to the repository root
COPY_PATHS=(ros2/rover_traversability wayfaster/wayfaster wayfaster/configs preprocessing/src)

success() { echo -e "\e[32m[SUCCESS]\e[0m $1"; }
warning() { echo -e "\e[33m[WARNING]\e[0m $1"; }
error()   { echo -e "\e[31m[ERROR]\e[0m $1" >&2; exit 1; }
step()    { echo -e "\n\e[34m>>> $1\e[0m"; }

show_help() {
  cat << EOF
Usage: $0 COMMAND [OPTIONS] [LAUNCH ARGUMENTS]

Runs the live traversability map (ros2/rover_traversability) in the rover container.

Commands:
  deploy        Copy the package, model code and (with --checkpoint) weights into the container, then build.
  check         Show PyTorch/CUDA, setuptools, the deployed checkpoint and whether the input topics exist.
  video         Record the node's picture to a video on this computer, with the run's metrics (needs the node
                running). Stops after --seconds or on Ctrl+C; also saves <file>.summary.txt (read it first),
                .metrics.csv, .resources.csv and .status.txt.
  run           Start the node (ros2 launch rover_traversability traversability.launch.py) until Ctrl+C.
                Launch arguments are passed on, e.g. checkpoint:=checkpoints/other.ckpt, device:=cpu or precision:=fp16

Options:
  --checkpoint FILE   deploy: copy this .ckpt to ${DEST}/checkpoints/model.ckpt (the default the node loads)
  --compare-checkpoint FILE
                      deploy: a second .ckpt to ${DEST}/checkpoints/compare.ckpt; run it next to the first with
                      compare_checkpoint:=checkpoints/compare.ckpt
  --out-dir DIR       video: folder on this computer for the files (Default: recordings; each recording gets its own subfolder)
  --out NAME          video: name of the video file in that folder (Default: traversability_<date>.mp4)
  --seconds N         video: stop after N seconds (Default: until Ctrl+C)
  --dest DIR          Directory in the container (Default: ${DEST}, env TRAVERSABILITY_DIR)
  --local             Use a container on this computer instead of the rover (default container: rover_dev)
  --eth               Use wired Ethernet connection (${JETSON_ETHERNET_IP}) instead of hotspot.
  --no-wifi, -n       Skip the Wi-Fi auto-connect and ssh straight to the Jetson.
  --user USER         Jetson SSH username (Default: ${JETSON_USER}, env ROVER_USER)
  --ip IP             Jetson IP address (Default: ${JETSON_IP}, env ROVER_IP)
  --container NAME    Docker container name (Default: rover_prod, env ROVER_CONTAINER)
  --ros-distro DIST   ROS 2 distribution in the container (Default: ${ROS_DISTRO_NAME})
  --workspace DIR     Rover ROS 2 workspace in the container (Default: ${WORKSPACE_DIR})
  --ssid SSID         Wi-Fi SSID of the Jetson hotspot (Default: ${WIFI_SSID})
  --pass PASS         Wi-Fi password of the hotspot (Default: env ROVER_WIFI_PASS)
  -h, --help          Show this help

Examples:
  $0 deploy --checkpoint wayfaster/checkpoints/finetune_rover_vib/checkpoint_epoch=4-valid_loss=0.0123.ckpt
  $0 check
  $0 run
  $0 run device:=cpu
EOF
}

need_arg() { [[ "$2" -ge 2 ]] || error "$1 requires an argument."; }

# ==========================================
# ARGUMENT PARSING
# ==========================================

[[ "$#" -gt 0 ]] || { show_help; exit 1; }
COMMAND="$1"; shift
case "$COMMAND" in
  deploy|check|run|video) ;;
  -h|--help) show_help; exit 0;;
  *) error "Unknown command: '${COMMAND}'.\nRun '$0 --help' for usage.";;
esac

LAUNCH_ARGS=()
while [[ "$#" -gt 0 ]]; do
  case $1 in
    --checkpoint) need_arg "$1" "$#"; CHECKPOINT="$2"; shift 2;;
    --compare-checkpoint) need_arg "$1" "$#"; COMPARE_CHECKPOINT="$2"; shift 2;;
    --out-dir)    need_arg "$1" "$#"; VIDEO_DIR="$2"; shift 2;;
    --out)        need_arg "$1" "$#"; VIDEO_OUT="$2"; shift 2;;
    --seconds)    need_arg "$1" "$#"; VIDEO_SECONDS="$2"; shift 2;;
    --dest)       need_arg "$1" "$#"; DEST="$2"; shift 2;;
    --local)      LOCAL=true; shift;;
    --eth)        USE_ETH=true; JETSON_IP="${JETSON_ETHERNET_IP}"; shift;;
    --no-wifi|-n) NO_WIFI=true; shift;;
    --user)       need_arg "$1" "$#"; JETSON_USER="$2"; shift 2;;
    --ip)         need_arg "$1" "$#"; JETSON_IP="$2"; shift 2;;
    --container)  need_arg "$1" "$#"; CONTAINER_NAME="$2"; shift 2;;
    --ros-distro) need_arg "$1" "$#"; ROS_DISTRO_NAME="$2"; shift 2;;
    --workspace)  need_arg "$1" "$#"; WORKSPACE_DIR="$2"; shift 2;;
    --ssid)       need_arg "$1" "$#"; WIFI_SSID="$2"; shift 2;;
    --pass)       need_arg "$1" "$#"; WIFI_PASS="$2"; shift 2;;
    -h|--help)    show_help; exit 0;;
    *:=*)         [[ "$COMMAND" == run ]] || error "Launch arguments work only with run: '$1'."
                  LAUNCH_ARGS+=("$1"); shift;;
    *)            error "Unknown option: '$1'.\nRun '$0 --help' for usage.";;
  esac
done

[[ -z "$VIDEO_OUT" && "$VIDEO_DIR" == recordings && "$VIDEO_SECONDS" == 0 || "$COMMAND" == video ]] || error "--out, --out-dir and --seconds work only with video."
[[ "$VIDEO_SECONDS" =~ ^[0-9]+([.][0-9]+)?$ ]] || error "--seconds needs a number, got: ${VIDEO_SECONDS}"
[[ -z "$CHECKPOINT" || "$COMMAND" == deploy ]] || error "--checkpoint works only with deploy."
[[ -z "$CHECKPOINT" || -f "$CHECKPOINT" ]] || error "Checkpoint not found: ${CHECKPOINT}"
[[ -z "$COMPARE_CHECKPOINT" || "$COMMAND" == deploy ]] || error "--compare-checkpoint works only with deploy."
[[ -z "$COMPARE_CHECKPOINT" || -f "$COMPARE_CHECKPOINT" ]] || error "Checkpoint not found: ${COMPARE_CHECKPOINT}"
CONTAINER_NAME="${CONTAINER_NAME:-$($LOCAL && echo rover_dev || echo rover_prod)}"
TARGET="${JETSON_USER}@${JETSON_IP}"

if [[ -t 0 && -t 1 ]]; then DOCKER_TTY="-it"; else DOCKER_TTY="-i"; fi

SSH_OPTS=(
  -o ControlMaster=auto
  -o "ControlPath=/tmp/ssh_mux_%h_%p_%r"
  -o ControlPersist=10m
  -o StrictHostKeyChecking=accept-new
)

cleanup() {
  $LOCAL || ssh -q -O exit "${SSH_OPTS[@]}" "${TARGET}" 2>/dev/null || true
}
trap cleanup EXIT

# ==========================================
# HELPERS
# ==========================================

# Run a shell command string on the rover host (or on this computer with --local); stdin is passed on.
host_run() {
  if $LOCAL; then bash -c "$1"; else ssh -q "${SSH_OPTS[@]}" "${TARGET}" "$1"; fi
}

# Same, with a terminal when we have one (Ctrl+C then reaches the node).
host_run_tty() {
  if $LOCAL || [[ "$DOCKER_TTY" != "-it" ]]; then host_run "$1"
  else ssh -tq "${SSH_OPTS[@]}" "${TARGET}" "$1"; fi
}

# Print the command string that runs a bash command in the container with ROS and the rover workspace sourced.
container_cmd() {
  local flags="$1" ws_setup="${WORKSPACE_DIR}/install/setup.bash" inner
  inner="source $(printf '%q' "/opt/ros/${ROS_DISTRO_NAME}/setup.bash")"
  inner+=" && { [ ! -f $(printf '%q' "$ws_setup") ] || source $(printf '%q' "$ws_setup"); } && $2"
  printf 'docker exec %s %q bash -c %q' "$flags" "$CONTAINER_NAME" "$inner"
}

connect() {
  if ! $LOCAL; then
    if $NO_WIFI; then
      echo "--no-wifi: skipping Wi-Fi auto-connect, ssh'ing directly"
    else
      ensure_wifi_connection "$WIFI_SSID" "$WIFI_PASS" "$USE_ETH"
    fi
    wait_for_ssh "$TARGET" 30 "$USE_ETH" || exit 1
  fi
  local state
  state=$(host_run "docker inspect -f '{{.State.Running}}' $(printf '%q' "$CONTAINER_NAME") 2>/dev/null" || true)
  [[ "$state" == "true" ]] || error "Container '${CONTAINER_NAME}' is not running. Start the rover stack first (e.g. enter_container.sh rover)."
}

# ==========================================
# COMMANDS
# ==========================================

deploy() {
  local dest_q
  dest_q=$(printf '%q' "$DEST")
  step "Copying ${COPY_PATHS[*]} to ${CONTAINER_NAME}:${DEST}"
  # Old copies are replaced; checkpoints/ and the build stay.
  tar -C "$REPO_ROOT" --exclude='__pycache__' -cf - "${COPY_PATHS[@]}" \
    | host_run "docker exec -i $(printf '%q' "$CONTAINER_NAME") sh -c $(printf '%q' \
        "rm -rf ${dest_q}/ros2 ${dest_q}/wayfaster ${dest_q}/preprocessing && mkdir -p ${dest_q}/checkpoints && tar -C ${dest_q} -xf -")"
  if [[ -n "$CHECKPOINT" ]]; then
    step "Copying $(basename "$CHECKPOINT") to ${DEST}/checkpoints/model.ckpt"
    host_run "docker exec -i $(printf '%q' "$CONTAINER_NAME") sh -c $(printf '%q' "cat > ${dest_q}/checkpoints/model.ckpt")" < "$CHECKPOINT"
  fi
  if [[ -n "$COMPARE_CHECKPOINT" ]]; then
    step "Copying $(basename "$COMPARE_CHECKPOINT") to ${DEST}/checkpoints/compare.ckpt"
    host_run "docker exec -i $(printf '%q' "$CONTAINER_NAME") sh -c $(printf '%q' "cat > ${dest_q}/checkpoints/compare.ckpt")" < "$COMPARE_CHECKPOINT"
  fi
  step "Building rover_traversability in ${DEST}"
  host_run "$(container_cmd -i "cd ${dest_q} && colcon build --base-paths ${dest_q}/ros2")" \
    || error "Build failed. If the log shows canonicalize_version(): pip upgraded setuptools, see ros2/rover_traversability/README.md."
  success "Deployed. Next: $0 check, then $0 run"
}

check() {
  local dest_q
  dest_q=$(printf '%q' "$DEST")
  host_run "$(container_cmd -i "
    python3 -c 'import torch, torchvision; ok = torch.cuda.is_available(); print(\"torch\", torch.__version__, \"torchvision\", torchvision.__version__, \"CUDA:\", torch.cuda.get_device_name(0) if ok else \"NOT AVAILABLE\")' \
      || echo '[MISSING] PyTorch/torchvision: install the Jetson wheels (README.md)'
    python3 -c 'import setuptools, sys; print(\"setuptools\", setuptools.__version__); sys.exit(int(setuptools.__version__.split(\".\")[0]) > 59)' \
      || echo '[WARNING] setuptools newer than 59.6 (Ubuntu 22.04) breaks colcon builds: pip3 uninstall setuptools (README.md)'
    ls -l ${dest_q}/checkpoints/model.ckpt 2>/dev/null || echo '[MISSING] ${dest_q}/checkpoints/model.ckpt: deploy --checkpoint FILE'
    [ -f ${dest_q}/install/setup.bash ] && echo 'package built' || echo '[MISSING] package not built: deploy'
    topics=\$(ros2 topic list)
    for t in /rover/zed2i/rgb/image_rect_color /rover/zed2i/depth/depth_registered /rover/zed2i/rgb/camera_info /rover/odom /tf_static; do
      echo \"\$topics\" | grep -qx \"\$t\" && echo \"topic \$t\" || echo \"[MISSING] topic \$t (camera in record mode? rover.launch.py running?)\"
    done")"
}

run() {
  local args="" dest_q
  dest_q=$(printf '%q' "$DEST")
  for arg in "repo_root:=${DEST}" ${LAUNCH_ARGS[@]+"${LAUNCH_ARGS[@]}"}; do args+=" $(printf '%q' "$arg")"; done
  step "Starting the node (Ctrl+C to stop)"
  host_run_tty "$(container_cmd "$DOCKER_TTY" \
    "source ${dest_q}/install/setup.bash && ros2 launch rover_traversability traversability.launch.py${args}")"
}

video() {
  local name="${VIDEO_OUT:-traversability_$(date +%Y%m%d_%H%M%S).mp4}"
  # one folder per recording: recordings/<name without .mp4>/<name>[.summary.txt ...]
  mkdir -p "${VIDEO_DIR}/${name%.mp4}" || error "Cannot create the folder ${VIDEO_DIR}/${name%.mp4}."
  local out="${VIDEO_DIR}/${name%.mp4}/${name}" tmp="/tmp/traversability_video_$$" py cq group=""
  py="${tmp}.py"; cq=$(printf '%q' "$CONTAINER_NAME")
  step "Copying the recorder to ${CONTAINER_NAME}"
  host_run "docker exec -i ${cq} sh -c $(printf '%q' "cat > ${py}")" < "${SCRIPT_DIR}/record_traversability_video.py"
  # tegrastats (GPU load, temperatures, power) exists on the Jetson host, not in the container: stream its lines
  # into a file in the container, where the recorder reads them when it stops.
  if host_run "command -v tegrastats >/dev/null && command -v stdbuf >/dev/null"; then
    group=$(host_run "setsid sh -c $(printf '%q' "stdbuf -oL tegrastats --interval 1000 | docker exec -i ${cq} sh -c 'cat > ${tmp}.tegrastats.txt'") >/dev/null 2>&1 </dev/null & echo \$!") || group=""
  else
    $LOCAL || warning "tegrastats (or stdbuf) not found on the host: no GPU load, temperature or power in the summary."
  fi
  step "Recording /rover/traversability/image/compressed$([[ "$VIDEO_SECONDS" == 0 ]] && echo ' until Ctrl+C' || echo " for ${VIDEO_SECONDS} s")"
  local status=0
  host_run_tty "$(container_cmd "$DOCKER_TTY" "python3 ${py} --output ${tmp}.mp4 --seconds ${VIDEO_SECONDS} --tegrastats-file ${tmp}.tegrastats.txt")" || status=$?
  [[ -z "$group" ]] || host_run "kill -- -${group} 2>/dev/null; true"
  step "Copying the files to ${out}"
  local suffix copied=false
  for suffix in summary.txt metrics.csv resources.csv status.txt model.txt tegrastats.txt; do
    if host_run "docker exec ${cq} test -s ${tmp}.mp4.${suffix} -o -s ${tmp}.${suffix}"; then
      host_run "docker exec ${cq} sh -c $(printf '%q' "cat ${tmp}.mp4.${suffix} 2>/dev/null || cat ${tmp}.${suffix}")" > "${out}.${suffix}" && copied=true
    fi
  done
  if host_run "docker exec ${cq} test -s ${tmp}.mp4"; then
    host_run "docker exec ${cq} cat ${tmp}.mp4" > "$out"
    success "Saved ${out} ($(du -h "$out" | cut -f1)) and ${out}.{summary.txt,metrics.csv,resources.csv,status.txt,model.txt$([[ -s "${out}.tegrastats.txt" ]] && echo ,tegrastats.txt)}"
  else
    warning "No video was written (no frames received?): is the node running and the picture topic subscribed? Exit code ${status}."
    $copied && echo "The summary and the logs were saved as ${out}.summary.txt etc."
  fi
  host_run "docker exec ${cq} sh -c $(printf '%q' "rm -f ${py} ${tmp}.mp4 ${tmp}.mp4.* ${tmp}.tegrastats.txt")" || true
}

connect
"$COMMAND"

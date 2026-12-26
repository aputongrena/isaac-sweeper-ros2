#!/usr/bin/env bash
# sweeper_ros2_nav_v3: PhysX diff-drive sweeper + online occupancy mapping + hand-written A* + Pure Pursuit navigation, 30 s @30fps
set +u
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="$DIR/src"
PROBE="${ROS2_PRELOAD_DIR:-$SRC_DIR}"
OUT="$DIR/out"
PY="${ISAACLAB_PYTHON:-python3}"
RESULT="$DIR/RESULT.txt"
FRAMES=900

cd "$DIR" || exit 1
: > "$RESULT"
echo "[stage] start $(date '+%F %T')" | tee -a "$RESULT"

# ---- env: bundled ROS2 humble runtime ----
ENV_SCRIPT="$PROBE/ros2_env.sh"
if [ -f "$ENV_SCRIPT" ]; then
  # shellcheck disable=SC1090
  source "$ENV_SCRIPT"
elif [ -z "${ISAACSIM_ROS2_CORE:-}" ]; then
  echo "[stage] ERROR: $ENV_SCRIPT not found and ISAACSIM_ROS2_CORE is unset (see src/ros2_env.sh.example)" | tee -a "$RESULT"
  exit 1
fi
PY="${ISAACLAB_PYTHON:-$PY}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-77}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export ROS2_PRELOAD_DIR="$PROBE"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"
export ISAACSIM_ASSET_REGION_PROFILE="${ISAACSIM_ASSET_REGION_PROFILE:-china}"

# ---- pick a free RTX 5090 (used<4000 MiB, util<20%, lowest memory first) ----
GPU=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
      | awk -F', *' '$2 < 4000 && $3 < 20 {print $2, $1}' | sort -n | head -1 | awk '{print $2}')
if [ -z "${GPU:-}" ]; then echo "[stage] NO FREE GPU" | tee -a "$RESULT"; exit 2; fi
export CUDA_VISIBLE_DEVICES=$GPU
echo "[stage] GPU=$GPU" | tee -a "$RESULT"

rm -rf "$OUT"; mkdir -p "$OUT/frames_main"

# ---- process A: simulation ----
setsid nohup env CUDA_VISIBLE_DEVICES="$GPU" OMNI_KIT_ACCEPT_EULA="$OMNI_KIT_ACCEPT_EULA" \
  ISAACSIM_ASSET_REGION_PROFILE="$ISAACSIM_ASSET_REGION_PROFILE" \
  ISAACSIM_ROS2_CORE="$ISAACSIM_ROS2_CORE" ROS2_PRELOAD_DIR="$ROS2_PRELOAD_DIR" \
  ROS_DOMAIN_ID="$ROS_DOMAIN_ID" RMW_IMPLEMENTATION="$RMW_IMPLEMENTATION" \
  "$PY" "$SRC_DIR/ros_nav_sim.py" --out "$OUT" --frames "$FRAMES" --fps 30 > "$DIR/sim.log" 2>&1 < /dev/null &
SIM_PID=$!
sleep 3
echo "[stage] SIM_PID=${SIM_PID:-none}" | tee -a "$RESULT"
echo "${SIM_PID:-0}" > "$OUT/pids.txt"

# wait for the sim to start publishing (max 150 s)
for i in $(seq 1 150); do
  if grep -q "RUNNING pid" "$DIR/sim.log" 2>/dev/null; then break; fi
  sleep 1
done
grep -m1 "RUNNING pid" "$DIR/sim.log" | tee -a "$RESULT"

# ---- process B: external ROS2 navigation node (mapping / A* / pure pursuit) ----
setsid nohup env ISAACSIM_ROS2_CORE="$ISAACSIM_ROS2_CORE" \
  ROS_DOMAIN_ID="$ROS_DOMAIN_ID" RMW_IMPLEMENTATION="$RMW_IMPLEMENTATION" \
  "$PY" "$SRC_DIR/nav_planner_node.py" "$OUT" > "$DIR/nav.log" 2>&1 < /dev/null &
NAV_PID=$!
sleep 2
echo "[stage] NAV_PID=${NAV_PID:-none}" | tee -a "$RESULT"
echo "${NAV_PID:-0}" >> "$OUT/pids.txt"
grep -m1 "RUNNING pid" "$DIR/nav.log" | tee -a "$RESULT"

# ---- wait for sim to finish ----
for i in $(seq 1 1200); do
  if ! kill -0 "$SIM_PID" 2>/dev/null; then break; fi
  sleep 1
done
echo "[stage] sim exited $(date '+%T')" | tee -a "$RESULT"
for i in $(seq 1 90); do kill -0 "$NAV_PID" 2>/dev/null || break; sleep 1; done
kill "$NAV_PID" 2>/dev/null || true

NFRAMES=$(ls "$OUT/frames_main" 2>/dev/null | wc -l)
echo "[stage] frames=$NFRAMES" | tee -a "$RESULT"

# ---- encode ----
MP4=$OUT/sweeper_ros2_nav_v3_30fps.mp4
ffmpeg -y -v warning -framerate 30 -i "$OUT/frames_main/%06d.png" \
  -c:v libx264 -preset medium -pix_fmt yuv420p -b:v 6M -minrate 4M -maxrate 9M -bufsize 14M \
  -x264-params nal-hrd=cbr:force-cfr=1 "$MP4" >> "$DIR/encode.log" 2>&1
echo "[stage] mp4 rc=$? -> $MP4" | tee -a "$RESULT"

# ---- report ----
"$PY" "$SRC_DIR/report_gen_nav_v3.py" "$OUT" | tee -a "$RESULT"
echo "--- ffprobe ---" | tee -a "$RESULT"
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames \
  -show_entries format=bit_rate,duration -of default=noprint_wrappers=1 "$MP4" | tee -a "$RESULT"
echo "ALL_DONE" >> "$RESULT"

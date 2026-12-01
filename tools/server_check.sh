#!/usr/bin/env bash
# Report the resources of the server and propose the options for run_all.py.
# Usage:  bash tools/server_check.sh
set -u
line() { printf '%s\n' "------------------------------------------------------------"; }
line; echo "SERVER CHECK  $(date '+%Y-%m-%d %H:%M:%S')  host: $(hostname)  user: $(whoami)"; line

CORES=$(nproc 2>/dev/null || echo 1)
MEM_GB=$(awk '/MemTotal/ {printf "%d", $2/1048576}' /proc/meminfo 2>/dev/null || echo 0)
# inside a container the usable CPU and memory can be lower than what the kernel reports
if [ -r /sys/fs/cgroup/cpu.max ]; then
  read -r QUOTA PERIOD < /sys/fs/cgroup/cpu.max
  if [ "$QUOTA" != "max" ] && [ "${PERIOD:-0}" -gt 0 ]; then
    CG=$(( QUOTA / PERIOD )); [ "$CG" -ge 1 ] && [ "$CG" -lt "$CORES" ] && CORES=$CG
  fi
fi
if [ -r /sys/fs/cgroup/memory.max ]; then
  M=$(cat /sys/fs/cgroup/memory.max)
  if [ "$M" != "max" ]; then CGM=$(( M / 1073741824 )); [ "$CGM" -ge 1 ] && [ "$CGM" -lt "$MEM_GB" ] && MEM_GB=$CGM; fi
fi
echo "CPU cores usable : $CORES   ($(awk -F: '/model name/ {print $2; exit}' /proc/cpuinfo | sed 's/^ //'))"
echo "Memory usable    : ${MEM_GB} GB"

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "GPU              : $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -4 | tr '\n' ';')"
else
  echo "GPU              : nvidia-smi not found (the GPU step E6b will be skipped)"
fi

echo "Python           : $(python3 --version 2>&1)   venv module: $(python3 -c 'import venv, ensurepip; print("yes")' 2>/dev/null || echo no)"
echo "conda / uv       : $(command -v conda >/dev/null 2>&1 && echo conda) $(command -v uv >/dev/null 2>&1 && echo uv)"
echo "sudo without pw  : $(sudo -n true 2>/dev/null && echo yes || echo no)"
echo "tmux / screen    : $(command -v tmux >/dev/null 2>&1 && echo tmux) $(command -v screen >/dev/null 2>&1 && echo screen)"
for d in "$HOME" /data /tmp; do
  [ -d "$d" ] && echo "Disk $d : $(df -h "$d" 2>/dev/null | awk 'NR==2 {print $4 " free of " $2 " (" $1 ")"}')   writable: $([ -w "$d" ] && echo yes || echo no)"
done
code() { c=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "$1" 2>/dev/null); [ "${c:-000}" = "000" ] && echo "no connection" || echo "HTTP $c"; }
echo "Internet         : PyPI: $(code https://pypi.org/simple/numpy/)   Hugging Face: $(code https://huggingface.co)   GitHub: $(code https://github.com)"

PROCS=$CORES
[ "$MEM_GB" -gt 0 ] && [ "$PROCS" -gt "$MEM_GB" ] && PROCS=$MEM_GB
[ "$PROCS" -gt 2 ] && PROCS=$(( PROCS - 1 ))
[ "$PROCS" -gt 64 ] && PROCS=64
[ "$PROCS" -lt 1 ] && PROCS=1
line
echo "Suggested number of worker processes:  --procs $PROCS"
echo "(one process per core, at most one per GB of memory, one core left for the system)"
N=$(find data/host -type f \( -name '*.png' -o -name '*.jpg' \) 2>/dev/null | grep -vc '/\._' || echo 0)
if [ "$N" -gt 0 ]; then
  # about 16 CPU-minutes per image for the complete protocol (measured in the pilot run)
  echo "Images in data/host: $N   estimated time of the complete protocol: about $(( N * 16 / PROCS / 60 + 1 )) h with --procs $PROCS"
  D=$N; [ "$D" -gt 60 ] && D=60
  [ "$N" -gt 60 ] && echo "with --design-limit 10 (E4, E5, E9 on 10 images per modality): about $(( (N * 24 + D * 136) / 10 / PROCS / 60 + 1 )) h"
fi
line

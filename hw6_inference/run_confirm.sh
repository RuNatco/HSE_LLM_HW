#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

run_config() {
  name="$1"
  shift
  test "$(df --output=avail -BG . | tail -1 | tr -dc '0-9')" -gt 30
  test "$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100
  printf '%s\n' "$*" > "logs/${name}_args.txt"
  sudo -n docker run -d --pull=never --name "nata-hw6-$name" \
    --gpus device=1 --ipc=host \
    -v "$PWD/hf-cache:/root/.cache/huggingface" \
    -v "$PWD/results:/homework/results" \
    nata-hw6 bash serve.sh "$@"

  trap 'sudo -n docker logs "nata-hw6-$name" > "logs/server_$name.log" 2>&1; sudo -n docker stop "nata-hw6-$name" >/dev/null' EXIT
  ready=0
  for ((i=0; i<240; i++)); do
    if sudo -n docker exec "nata-hw6-$name" curl -fsS http://localhost:8000/health >/dev/null 2>&1; then
      ready=1
      break
    fi
    test "$(sudo -n docker inspect -f '{{.State.Running}}' "nata-hw6-$name")" = true
    sleep 5
  done
  test "$ready" = 1
  sudo -n docker exec "nata-hw6-$name" bash benchmark.sh "results/$name"
  sudo -n docker logs "nata-hw6-$name" > "logs/server_$name.log" 2>&1
  sudo -n docker stop "nata-hw6-$name" >/dev/null
  trap - EXIT
  sudo -n chown -R "$(id -u):$(id -g)" "results/$name"
  echo "CONFIG_COMPLETE $name"
}

run_config baseline-repeat
run_config chunk4096-repeat --max-num-batched-tokens 4096
name=sla-chunk4096
test "$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 100
sudo -n docker run -d --pull=never --name "nata-hw6-$name" --gpus device=1 --ipc=host -v "$PWD/hf-cache:/root/.cache/huggingface" -v "$PWD/results:/homework/results" nata-hw6 bash serve.sh --max-num-batched-tokens 4096
trap 'sudo -n docker logs "nata-hw6-$name" > "logs/server_$name.log" 2>&1; sudo -n docker stop "nata-hw6-$name" >/dev/null' EXIT
ready=0
for ((i=0;i<240;i++)); do
  if sudo -n docker exec "nata-hw6-$name" curl -fsS http://localhost:8000/health >/dev/null 2>&1; then ready=1; break; fi
  test "$(sudo -n docker inspect -f '{{.State.Running}}' "nata-hw6-$name")" = true
  sleep 5
done
test "$ready" = 1
for rpm in 165 175; do
  sudo -n docker exec "nata-hw6-$name" bash load_test.sh "$rpm" "results/$name-${rpm}rpm" > "logs/$name-${rpm}rpm.log" 2>&1
  sudo -n chown -R "$(id -u):$(id -g)" "results/$name-${rpm}rpm"
  echo "POINT_COMPLETE $name $rpm"
done
sudo -n docker logs "nata-hw6-$name" > "logs/server_$name.log" 2>&1
sudo -n docker stop "nata-hw6-$name" >/dev/null
trap - EXIT
echo SERIES_COMPLETE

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

run_config ngram3 --speculative-config '{"method":"ngram","num_speculative_tokens":3,"prompt_lookup_min":3,"prompt_lookup_max":5}'
run_config ngram5 --speculative-config '{"method":"ngram","num_speculative_tokens":5,"prompt_lookup_min":3,"prompt_lookup_max":5}'
echo SERIES_COMPLETE

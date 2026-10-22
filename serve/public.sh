#!/usr/bin/env bash
# Public hosting: the loom with its own history on :$PUBLIC_LOOM_PORT (llama url defaults to $PUBLIC_LLM_URL), and on
# :$PUBLIC_LLM_PORT serve/public_proxy.py, which forwards only the loom's endpoints to the lens server (start that with
# serve/up.sh). Both listen on localhost only; point the tunnel at them. Logs and pids in serve/logs.
# usage: serve/public.sh [start|stop|status]
source "$(dirname "$0")/config.sh"
mkdir -p "$SV/logs" "$(dirname "$PUBLIC_HISTORY")"
busy() { ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$1\$"; }
case "${1:-start}" in
start)
  curl -s -m 2 "http://127.0.0.1:$LENS_PORT/health" | grep -q ok || echo "warning: no lens server on :$LENS_PORT (serve/up.sh)"
  if busy "$PUBLIC_LLM_PORT"; then echo "port $PUBLIC_LLM_PORT is in use"; else
    nohup python3 "$SV/public_proxy.py" --port "$PUBLIC_LLM_PORT" --upstream "127.0.0.1:$LENS_PORT" >> "$SV/logs/public_proxy.log" 2>&1 &
    echo $! > "$SV/logs/public_proxy.pid"
  fi
  if busy "$PUBLIC_LOOM_PORT"; then echo "port $PUBLIC_LOOM_PORT is in use"; else
    LOOM_HOST=127.0.0.1 LOOM_PORT="$PUBLIC_LOOM_PORT" LOOM_HISTORY="$PUBLIC_HISTORY" LOOM_DEFAULT_SERVER="$PUBLIC_LLM_URL/completion" \
      nohup bash "$SV/loom.sh" >> "$SV/logs/public_loom.log" 2>&1 &
    echo $! > "$SV/logs/public_loom.pid"
  fi
  sleep 3
  bash "$0" status ;;
stop)
  for n in public_loom public_proxy; do
    f="$SV/logs/$n.pid"
    [ -f "$f" ] || continue
    p=$(cat "$f")
    pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null && echo "stopped $n ($p)"
    rm -f "$f"
  done ;;
status)
  curl -s -m 2 -o /dev/null "http://127.0.0.1:$PUBLIC_LOOM_PORT/" && echo "loom   :$PUBLIC_LOOM_PORT  up (history $PUBLIC_HISTORY)" || echo "loom   :$PUBLIC_LOOM_PORT  down"
  curl -s -m 2 "http://127.0.0.1:$PUBLIC_LLM_PORT/health" | grep -q ok && echo "model  :$PUBLIC_LLM_PORT  up (-> lens server :$LENS_PORT; public url $PUBLIC_LLM_URL)" || echo "model  :$PUBLIC_LLM_PORT  down" ;;
esac

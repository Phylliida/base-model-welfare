#!/usr/bin/env bash
# The private loom for this machine and the LAN: the private history ($LAN_HISTORY; other loom servers may share the
# file), the lens server's endpoints served from the loom's own address, and only this machine and $LAN_ALLOW get an
# answer (nothing forwarded by a proxy or tunnel). The lens server must be running (serve/up.sh). Logs and pid in
# serve/logs. usage: serve/lan.sh [start|stop|status]
source "$(dirname "$0")/config.sh"
mkdir -p "$SV/logs"
busy() { ss -ltn 2>/dev/null | awk '{print $4}' | grep -qE "[:.]$1\$"; }
case "${1:-start}" in
start)
  curl -s -m 2 "http://127.0.0.1:$LENS_PORT/health" | grep -q ok || echo "warning: no lens server on :$LENS_PORT (serve/up.sh)"
  if busy "$LAN_LOOM_PORT"; then echo "port $LAN_LOOM_PORT is in use"; else
    LOOM_HOST=0.0.0.0 LOOM_PORT="$LAN_LOOM_PORT" LOOM_HISTORY="$LAN_HISTORY" LOOM_DEFAULT_SERVER=origin \
      LOOM_LLM_UPSTREAM="http://127.0.0.1:$LENS_PORT" LOOM_ALLOW="$LAN_ALLOW" nohup bash "$SV/loom.sh" >> "$SV/logs/lan_loom.log" 2>&1 &
    echo $! > "$SV/logs/lan_loom.pid"
  fi
  sleep 3
  bash "$0" status ;;
stop)
  f="$SV/logs/lan_loom.pid"
  if [ -f "$f" ]; then p=$(cat "$f"); pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null && echo "stopped lan_loom ($p)"; rm -f "$f"; fi ;;
status)
  if curl -s -m 2 -o /dev/null "http://127.0.0.1:$LAN_LOOM_PORT/"; then
    ip=$(ip -4 -o addr show scope global 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | while read a; do python3 -c "import ipaddress,sys; sys.exit(0 if any(ipaddress.ip_address('$a') in ipaddress.ip_network(n.strip()) for n in '$LAN_ALLOW'.split(',')) else 1)" && echo "$a" && break; done)
    echo "loom :$LAN_LOOM_PORT up: http://localhost:$LAN_LOOM_PORT/${ip:+ and http://$ip:$LAN_LOOM_PORT/} (history $LAN_HISTORY; allows $LAN_ALLOW)"
  else
    echo "loom :$LAN_LOOM_PORT down"
  fi ;;
esac

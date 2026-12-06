#!/usr/bin/env bash
# Runs ChuStockfish on a chu-server via chu-bridge (floodgate-600-10F by
# default, JSON logs, 30 s auto-restart loop, Ctrl-C stops cleanly).
#
# Usage: tools/play_server.sh [SERVER] [NET_PATH]
#   SERVER    host:port of chu-server (default: $SERVER or panda97.local:4081)
#   NET_PATH  .nnue file (default: models/chustockfish-v2-w1024.nnue)
#
# env: BOT_NAME (chustockfish), LEAGUE (floodgate-600-10F), PASSWORD (bots),
#      MOVETIME_MS (10000), THREADS (8), HASH (256), QDEPTH (6), PVS (true),
#      ADVANCE (2), ROOT_GUARD_NODES (2000), MARGIN_MS (1000), GAMES (1000000),
#      BRIDGE (path to chu-bridge), OUT (log dir; temp dir by default)
set -uo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
SERVER=${SERVER:-panda97.local:4081}
if [[ $# -gt 0 && $1 != *.nnue ]]; then SERVER=$1; shift; fi
NET=${1:-$ROOT/models/chustockfish-v2-w1024.nnue}

host=${SERVER%:*}
port=${SERVER##*:}
if [[ $host != *.* && $host != localhost ]] && ! getent hosts "$host" >/dev/null 2>&1; then
  if getent hosts "${host}.local" >/dev/null 2>&1; then
    echo "note: resolving $host via mDNS -> ${host}.local:$port" >&2
    SERVER="${host}.local:${port}"
  fi
fi

BOT_NAME=${BOT_NAME:-chustockfish}
[[ "$BOT_NAME" =~ ^[A-Za-z0-9_-]{1,32}$ ]] || { echo "bad bot name: $BOT_NAME" >&2; exit 2; }
[[ -f "$NET" ]] || { echo "no such NNUE file: $NET" >&2; exit 2; }
NET=$(realpath "$NET")

BRIDGE=${BRIDGE:-$ROOT/../chu-server/target/release/chu-bridge}
[[ -x "$BRIDGE" ]] || { echo "chu-bridge not found at $BRIDGE (set BRIDGE=/path/to/chu-bridge)" >&2; exit 2; }

LEAGUE=${LEAGUE:-floodgate-600-10F}
PASSWORD=${PASSWORD:-bots}
MOVETIME_MS=${MOVETIME_MS:-10000}
THREADS=${THREADS:-8}
HASH=${HASH:-256}
QDEPTH=${QDEPTH:-6}
PVS=${PVS:-true}
ADVANCE=${ADVANCE:-2}
ROOT_GUARD_NODES=${ROOT_GUARD_NODES:-2000}
MARGIN_MS=${MARGIN_MS:-1000}
GAMES=${GAMES:-1000000}
OUT=${OUT:-$(mktemp -d)}

ENG=$ROOT/chustockfish
make -s -C "$ROOT" chustockfish

mkdir -p "$OUT"
LOG="$OUT/bridge_${BOT_NAME}.log"
echo "bot:      $BOT_NAME"
echo "server:   $SERVER (league: $LEAGUE)"
echo "engine:   $ENG"
echo "net:      $NET"
echo "settings: MoveTimeMs=$MOVETIME_MS Threads=$THREADS Hash=$HASH QDepth=$QDEPTH PVS=$PVS Advance=$ADVANCE RootGuardNodes=$ROOT_GUARD_NODES margin_ms=$MARGIN_MS"
echo "log:      $LOG"

child=""
trap '[[ -n "$child" ]] && kill "$child" 2>/dev/null; wait 2>/dev/null; exit 0' INT TERM EXIT

while :; do
  "$BRIDGE" \
    --server "$SERVER" \
    --name "$BOT_NAME" \
    --password "$PASSWORD" \
    --game "$LEAGUE" \
    --games "$GAMES" \
    --margin-ms "$MARGIN_MS" \
    --log-format json \
    --engine "$ENG" \
    --usi-option "EvalFile=$NET" \
    --usi-option "Hash=$HASH" \
    --usi-option "QDepth=$QDEPTH" \
    --usi-option "PVS=$PVS" \
    --usi-option "Advance=$ADVANCE" \
    --usi-option "RootGuardNodes=$ROOT_GUARD_NODES" \
    --usi-option "Threads=$THREADS" \
    --usi-option "MoveTimeMs=$MOVETIME_MS" \
    2>> "$LOG" &
  child=$!
  wait "$child"
  rc=$?
  echo "{\"message\":\"play_server.sh: chu-bridge exited ($rc); restarting in 30 s\"}" >> "$LOG"
  sleep 30 &
  child=$!
  wait "$child"
done

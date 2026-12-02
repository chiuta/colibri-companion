#!/bin/sh
# usage: run.sh <fresh|keep> steps...   (run inside xvfb-run; see README.md)
DIR=$(cd "$(dirname "$0")" && pwd)
cd "$DIR/../.." || exit 1
H=${CCHOME:-/tmp/cc-home}
if [ "$1" = fresh ]; then rm -rf "$H" && mkdir -p "$H"; fi
shift
export LIBGL_ALWAYS_SOFTWARE=1 HOME=$H XDG_CONFIG_HOME=$H/.config XDG_DATA_HOME=$H/.local
mkdir -p /tmp/cc-shot
target/debug/colibri-companion $CCARGS >/tmp/cc-run.log 2>&1 &
P=$!
sleep 10
python3 -I "$DIR/drive.py" "$@"
kill $P

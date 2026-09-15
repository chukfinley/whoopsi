#!/bin/sh
# Run a queue of raw_run.py specs one at a time, appending to raw_queue.log.
# Sequential on purpose: the box is already oversubscribed, so running two
# evaluations at once makes both slower without finishing the queue sooner.
# Each argument is a spec, optionally suffixed with "|screen" for the cheap
# 3-fold / 150-iteration scoring used to rank candidates.
cd /home/user/git/whoop/algokit/tuning || exit 1
for arg in "$@"; do
  spec=${arg%%|*}
  mode=""
  case "$arg" in *"|screen") mode="screen" ;; esac
  echo "=== $arg  $(date +%H:%M:%S)" >> raw_queue.log
  python3 -u raw_run.py "$spec" $mode >> raw_queue.log 2>&1 \
    || echo "FAILED $arg" >> raw_queue.log
done
echo "=== queue done $(date +%H:%M:%S)" >> raw_queue.log

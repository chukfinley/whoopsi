#!/bin/bash
# Wait for the dps prep, sync compact files, run the comparison experiments.
cd "$(dirname "$0")/.."
until ssh dps 'grep -q PREPDONE /mnt/10TB/psg/prep.log'; do sleep 120; done
rsync -a dps:/mnt/10TB/psg/out/ sleep_psg/data/compact/
for tr in walch,hmc whoop walch,hmc,whoop; do
  nice python3 sleep_psg/train.py --train $tr --epochs 40 --seeds 3 2>&1 | grep -v '^feat'
done

#!/bin/bash
cd "$(dirname "$0")/.."
TR=walch,hmc,slpdb,psgwatch,newcastle,aauwss,whoop
run(){ tag=$1; shift; nice python3 sleep_psg/train.py --train $TR --seeds 3 --tag $tag "$@" > sleep_psg/data/$tag.log 2>&1; }
run sw_h128 --epochs 40 --hidden 128
run sw_e80 --epochs 80
run sw_h128_e80 --epochs 80 --hidden 128
run sw_l3 --epochs 60 --hidden 96 --layers 3
run sw_crop1400 --epochs 60 --crop 1400

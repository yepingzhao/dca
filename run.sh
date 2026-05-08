#!/usr/bin/env bash

dca --transpose \
    --type zinb \
    --threads 8 \
    -b 32 \
    -e 300 \
    --testsplit \
    --mae-layer source \
    --mae-viz \
    data/stereo-cell/mixed/mixed_maped.h5ad \
    results/dca_mixed_maped_zinb
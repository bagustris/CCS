#!/bin/bash
# usage : ./run_test.sh logs_path/model_name (see config file)
# example : ./run_test.sh logs_CCS/batch32/panns

# DIR=logs/panns

for i in $1/*.pt; do
    echo -n "$(basename $i) "; python test.py -c $1/config.json -cp $i | grep UAR 
done

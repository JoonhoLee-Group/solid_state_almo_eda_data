#!/bin/bash

# Input file with rows of numbers
KPOINTS_FILE="../k_path.txt"
# Template file with KX, KY, KZ placeholders
TEMPLATE_FILE="MoS2WSe2_eda.in"
# Output file name in each directory
OUTPUT_FILE="MoS2WSe2_eda.in"

idx=0

mkdir output_files
mkdir err_files

while read -r line; do
    # Read and split the line into three variables
    read -r X Y Z <<<"$line"
    
    # Make sure all three are present
    if [[ -z $X || -z $Y || -z $Z ]]; then
        continue
    fi

    dir="inputs/kpt_${idx}"
    mkdir -p "$dir"
    
    # Substitute KX, KY, KZ and write to output file
    sed -e "s/KX/$X/g" -e "s/KY/$Y/g" -e "s/KZ/$Z/g" "$TEMPLATE_FILE" > "$dir/$OUTPUT_FILE"

    idx=$((idx+1))
done < "$KPOINTS_FILE"

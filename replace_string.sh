#!/bin/bash

if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <directory> <search_string> <replace_string>"
    exit 1
fi

DIR="$1"
SEARCH="$2"
REPLACE="$3"

if [ ! -d "$DIR" ]; then
    echo "Error: '$DIR' is not a directory"
    exit 1
fi

for file in "$DIR"/*; do
    [ -f "$file" ] || continue
    sed -i "s|${SEARCH}|${REPLACE}|g" "$file"
    echo "Processed: $file"
done

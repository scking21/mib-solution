#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Error: missing input_pdf_dir" >&2
    exit 1
fi
input_dir="$1"

if [[ $# -lt 2 ]]; then
    echo "Error: missing output_path" >&2
    exit 1
fi
output_path="$2"

exec python3 -m mib.cli "$input_dir" "$output_path"
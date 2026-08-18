#!/bin/sh
set -eu

missing=0

require_file() {
    if [ ! -f "$1" ]; then
        echo "Missing required runtime asset: $1" >&2
        missing=1
    fi
}

require_file "${LLM_MODEL_PATH}"
require_file "${PRICE_MODEL_PATH}"
require_file "${PRICE_METADATA_PATH}"
require_file "${ITEM_UNIT_INDEX_PATH}"
require_file "${MARKET_INDEX_PATH}"

if [ "$missing" -ne 0 ]; then
    echo "Mount the model, prediction artifacts, item index, and market data as documented." >&2
    exit 78
fi

exec "$@"

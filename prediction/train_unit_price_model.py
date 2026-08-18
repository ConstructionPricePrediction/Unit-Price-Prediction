from __future__ import annotations

import sys

from prediction.training_config import DEFAULT_CONFIG
from prediction.training_pipeline import train_unit_price_model


def main() -> None:
    if len(sys.argv) > 1:
        raise SystemExit(
            "No CLI options are supported. Edit prediction/training_config.py instead."
        )
    train_unit_price_model(DEFAULT_CONFIG)


if __name__ == "__main__":
    main()

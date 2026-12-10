"""Inputs and access boundaries for position-based screening."""

from typing import Final

MINUTE_MS: Final = 60_000
FEED_MINUTE_OPENS_MS: Final = range(946_684_800_000, 4_102_444_800_000)
HOLDOUT_START_MS: Final = 1_640_988_000_000
HOLDOUT_END_MS: Final = 1_767_218_400_000

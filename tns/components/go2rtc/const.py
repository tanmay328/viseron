"""go2rtc constants."""

import os
from typing import Final

from tns.const import TEMP_DIR

COMPONENT: Final = "go2rtc"

GO2RTC_CONFIG = os.path.join(TEMP_DIR, "go2rtc.yaml")

# CONFIG_SCHEMA constants
DESC_COMPONENT = (
    "go2rtc configuration. See the "
    "<a href='https://github.com/AlexxIT/go2rtc'>go2rtc documentation</a> "
    "for more information on available options."
)

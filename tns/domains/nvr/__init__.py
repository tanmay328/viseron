"""NVR domain."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tns.components.nvr.const import DOMAIN
from tns.domains import AbstractDomain

if TYPE_CHECKING:
    from tns import TNS


class AbstractNVR(AbstractDomain):
    """Abstract NVR class."""

    def __init__(self, vis: TNS, config, identifier: str) -> None:
        self._vis = vis
        self._camera_identifier = identifier
        self._config = config

    def __post_init__(self, *args, **kwargs):
        """Post init hook."""
        self._vis.register_domain(DOMAIN, self._camera_identifier, self)

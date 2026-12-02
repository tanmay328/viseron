"""Config API Handler."""

import logging

from tns.components.webserver.api.handlers import BaseAPIHandler
from tns.components.webserver.auth import Role
from tns.const import CONFIG_PATH

LOGGER = logging.getLogger(__name__)


class ConfigAPIHandler(BaseAPIHandler):
    """Handler for API calls related to config."""

    routes = [
        {
            "requires_role": [Role.ADMIN],
            "path_pattern": r"/config",
            "supported_methods": ["GET"],
            "method": "get_config",
        },
    ]

    async def get_config(self) -> None:
        """Return TNS config."""

        def read_config() -> str:
            with open(CONFIG_PATH, encoding="utf-8") as config_file:
                return config_file.read()

        config = await self.run_in_executor(read_config)
        await self.response_success(response=config)

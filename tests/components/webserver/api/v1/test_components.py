"""Tests for the /api/v1/components API and component registry."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import pytest
from tornado.web import create_signed_value

from tns import TNS
from tns.components import (
    Component,
    ComponentError,
    ComponentErrorSource,
    ComponentState,
)
from tns.components.registry import COMPONENT_REGISTRY
from tns.components.storage import Storage
from tns.components.storage.const import COMPONENT as STORAGE_COMPONENT
from tns.const import FAILED, LOADED, LOADING
from tns.reload import ReloadResult
from tns.tns_types import Domain

from tests.components.webserver.common import (
    AUTH_STORAGE_DATA,
    READ_REFRESH_TOKEN_ID,
    READ_USER_ID,
    STATIC_ASSET_KEY,
    TestAppBaseAuth,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

CONFIG_PATH_TARGET = "tns.components.webserver.api.v1.components.CONFIG_PATH"
RELOAD_CONFIG_TARGET = "tns.components.webserver.api.v1.components.reload_config"


@pytest.fixture(autouse=True)
def mock_storage_for_webserver() -> Iterator[None]:
    """Avoid PostgreSQL and tier path dependencies during components API tests."""

    def _fake_storage_setup(vis: TNS, _config: object) -> bool:
        storage = MagicMock(spec=Storage)
        storage.camera_requested_files_count = {}
        vis.data[STORAGE_COMPONENT] = storage
        return True

    with (
        patch("tns.components.storage.config._check_path_exists"),
        patch("tns.components.storage.setup", side_effect=_fake_storage_setup),
        patch.object(TNS, "start_event_writer"),
    ):
        yield

OPTIONAL_PACKAGES: tuple[str, ...] = (
    "codeprojectai",
    "compreface",
    "deepstack",
    "dlib",
    "face_recognition",
    "fast_alpr",
    "gi",
    "hailo_platform",
    "onvif",
    "paho",
    "pycoral",
    "telegram",
    "tflite_runtime",
    "ultralytics",
    "zeep",
)


class TestComponentsAPIHandler(TestAppBaseAuth):
    """Test the ComponentsAPIHandler."""

    def setUp(self) -> None:
        """Set up temp config directory for isolated component tests."""
        super().setUp()
        self.config_dir = tempfile.mkdtemp()
        self.config_path = os.path.join(self.config_dir, "config.yaml")
        self.initial_yaml = (
            "# TNS main configuration\n"
            "logger:\n"
            "  default_level: info  # keep info level\n"
            "\n"
            "mqtt:\n"
            "  broker: mqtt.example.local\n"
            "  port: 1883\n"
            "  username: !secret mqtt_user\n"
            "  password: !secret mqtt_pass  # preserved secret\n"
        )
        with open(self.config_path, "w", encoding="utf-8") as config_file:
            config_file.write(self.initial_yaml)

    def tearDown(self) -> None:
        """Remove temp config directory."""
        shutil.rmtree(self.config_dir, ignore_errors=True)
        super().tearDown()

    def _fetch_as_read_user(self, path: str, **kwargs: Any):
        """Perform an authenticated request as a Role.READ user."""
        os.makedirs(
            os.path.dirname(self.webserver.auth._auth_store.path),
            exist_ok=True,
        )
        with open(
            self.webserver.auth._auth_store.path,
            "w",
            encoding="utf-8",
        ) as auth_file:
            json.dump(AUTH_STORAGE_DATA, auth_file)

        headers = dict(kwargs.pop("headers", {}))
        refresh_token = self.webserver.auth.get_refresh_token(READ_REFRESH_TOKEN_ID)
        refresh_token_cookie = create_signed_value(
            self._app.settings["cookie_secret"],
            "refresh_token",
            "read_token",
        ).decode()
        static_cookie = create_signed_value(
            self._app.settings["cookie_secret"],
            "static_asset_key",
            STATIC_ASSET_KEY,
        ).decode()
        headers["Cookie"] = (
            f"refresh_token={refresh_token_cookie};"
            f"user={READ_USER_ID};"
            f"static_asset_key={static_cookie};"
        )
        access_token = self.webserver.auth.generate_access_token(
            refresh_token, "dummy.lan"
        )
        headers["Authorization"] = f"Bearer {access_token}"
        return self.fetch(path, raise_error=False, headers=headers, **kwargs)

    def test_list_components_and_auth_rbac(self) -> None:
        """Test listing components, include_internal flag, and auth/RBAC checks."""
        unauth_resp = self.fetch("/api/v1/components", raise_error=False)
        assert unauth_resp.code == 401

        read_resp = self._fetch_as_read_user("/api/v1/components", method="GET")
        assert read_resp.code == 403

        resp = self.fetch_with_auth("/api/v1/components", method="GET")
        assert resp.code == 200
        data = json.loads(resp.body)
        components = data["components"]
        assert len(components) == 24
        names = {item["name"] for item in components}
        assert "data_stream" not in names
        assert all(item["internal"] is False for item in components)
        for item in components:
            assert "viseron" not in item["description"].lower()
            assert "viseron" not in item["title"].lower()

        resp_all = self.fetch_with_auth(
            "/api/v1/components?include_internal=true", method="GET"
        )
        assert resp_all.code == 200
        all_components = json.loads(resp_all.body)["components"]
        assert len(all_components) == 25
        internal_items = [c for c in all_components if c["name"] == "data_stream"]
        assert len(internal_items) == 1
        assert internal_items[0]["internal"] is True
        assert "viseron" not in internal_items[0]["description"].lower()

    def test_live_component_states(self) -> None:
        """Test loaded, loading, retrying, failed, missing_dependency, and disabled."""
        loaded_comp = Component(self.vis, "tns.components.logger", "logger", {})
        loaded_comp.state = ComponentState.LOADED
        self.vis.data[LOADED]["logger"] = loaded_comp

        loading_comp = Component(self.vis, "tns.components.nvr", "nvr", {})
        loading_comp.state = ComponentState.LOADING
        self.vis.data[LOADING]["nvr"] = loading_comp

        retrying_comp = Component(self.vis, "tns.components.edgetpu", "edgetpu", {})
        retrying_comp.state = ComponentState.RETRYING
        retrying_comp.add_error(ComponentErrorSource.SETUP, "TPU not ready")
        self.vis.data[LOADING]["edgetpu"] = retrying_comp

        failed_comp = Component(self.vis, "tns.components.discord", "discord", {})
        failed_comp.state = ComponentState.FAILED
        failed_comp.validation_error = "Invalid webhook_url"
        failed_comp.add_error(ComponentErrorSource.SETUP, "Connection failed")
        self.vis.data[FAILED]["discord"] = failed_comp
        self.vis.domain_registry.register(
            component_name="ffmpeg",
            component_path="tns.components.ffmpeg",
            domain=Domain.CAMERA,
            identifier="front_door",
            config={},
        )

        mqtt_failed = Component(self.vis, "tns.components.mqtt", "mqtt", {})
        mqtt_failed.state = ComponentState.FAILED
        mqtt_failed.add_error(ComponentErrorSource.IMPORT, "No module named 'paho'")
        self.vis.data[FAILED]["mqtt"] = mqtt_failed

        def _mock_find_spec(pkg_name: str) -> object | None:
            if pkg_name == "paho":
                return None
            return object()

        with (
            patch(
                "tns.components.registry.importlib.util.find_spec",
                side_effect=_mock_find_spec,
            ),
            patch("tns.components.registry.find_ffmpeg_binary", return_value=None),
            patch("tns.components.registry.find_ffprobe_binary", return_value=None),
            patch("tns.components.registry.find_go2rtc_binary", return_value="go2rtc"),
        ):
            resp = self.fetch_with_auth(
                "/api/v1/components?include_internal=true", method="GET"
            )

        assert resp.code == 200
        by_name = {item["name"]: item for item in json.loads(resp.body)["components"]}

        assert by_name["logger"]["state"] == "loaded"
        assert by_name["logger"]["raw_state"] == "loaded"

        assert by_name["nvr"]["state"] == "loaded"
        assert by_name["nvr"]["raw_state"] == "loading"

        assert by_name["edgetpu"]["state"] == "loaded"
        assert by_name["edgetpu"]["raw_state"] == "retrying"
        assert len(by_name["edgetpu"]["errors"]) == 1
        assert by_name["edgetpu"]["errors"][0]["source"] == "setup"

        assert by_name["discord"]["state"] == "failed"
        assert by_name["discord"]["raw_state"] == "failed"
        assert by_name["discord"]["validation_error"] == "Invalid webhook_url"
        assert by_name["discord"]["errors"][0]["message"] == "Connection failed"

        assert by_name["mqtt"]["state"] == "missing_dependency"
        assert by_name["mqtt"]["raw_state"] == "failed"
        assert "paho" in by_name["mqtt"]["dependencies"]["missing_packages"]

        assert by_name["ffmpeg"]["state"] == "missing_dependency"
        assert by_name["ffmpeg"]["raw_state"] is None
        assert by_name["ffmpeg"]["dependencies"]["satisfied"] is False
        assert by_name["ffmpeg"]["dependencies"]["missing_binaries"] == [
            "ffmpeg",
            "ffprobe",
        ]
        assert len(by_name["ffmpeg"]["domain_entries"]) == 1

        assert by_name["webhook"]["state"] == "disabled"
        assert by_name["webhook"]["raw_state"] is None
        assert by_name["webhook"]["dependencies"]["satisfied"] is True

        if sys.platform == "win32":
            assert by_name["hailo"]["state"] == "missing_dependency"
            assert by_name["hailo"]["dependencies"]["platform_supported"] is False

    def test_get_all_25_component_details_without_optional_deps(self) -> None:
        """Test GET /api/v1/components/<name> for all 25 components."""
        blocked_modules: dict[str, Any] = dict.fromkeys(OPTIONAL_PACKAGES)
        with (
            patch(CONFIG_PATH_TARGET, self.config_path),
            patch.dict(sys.modules, blocked_modules),
        ):
            for name in COMPONENT_REGISTRY:
                resp = self.fetch_with_auth(f"/api/v1/components/{name}", method="GET")
                assert resp.code == 200, f"Component {name} failed: {resp.body}"
                detail = json.loads(resp.body)
                assert detail["name"] == name
                if name == "data_stream":
                    assert detail["schema"] is None
                    assert detail["internal"] is True
                else:
                    assert isinstance(detail["schema"], list)
                    assert len(detail["schema"]) > 0

                if name in ("ffmpeg", "gstreamer"):
                    camera_node = detail["schema"][0]["value"][0]
                    assert camera_node["name"] == "camera"
                    assert len(camera_node["value"]) > 0

                if name == "storage":
                    storage_keys = {
                        entry["name"] for entry in detail["schema"][0]["value"]
                    }
                    assert {"recorder", "snapshots", "timelapse"} <= storage_keys

    def test_get_component_masks_secrets_and_404_unknown(self) -> None:
        """Test !secret tags stay masked and unknown component returns 404."""
        self.vis.config["mqtt"] = {
            "broker": "mqtt.example.local",
            "username": "resolved_plaintext_user",
            "password": "resolved_plaintext_password",
        }
        with patch(CONFIG_PATH_TARGET, self.config_path):
            mqtt_resp = self.fetch_with_auth("/api/v1/components/mqtt", method="GET")
            unknown_resp = self.fetch_with_auth(
                "/api/v1/components/does_not_exist", method="GET"
            )

        assert mqtt_resp.code == 200
        mqtt_data = json.loads(mqtt_resp.body)
        assert mqtt_data["config"]["username"] == "!secret mqtt_user"
        assert mqtt_data["config"]["password"] == "!secret mqtt_pass"
        assert "resolved_plaintext_password" not in mqtt_resp.body.decode("utf-8")
        assert "!secret mqtt_pass" in mqtt_data["yaml_snippet"]

        assert unknown_resp.code == 404

    def test_update_component_preserves_comments_and_secrets(self) -> None:
        """Test PUT updates valid config and preserves comments & !secret tags."""
        body = json.dumps(
            {
                "config": {
                    "default_level": "debug",
                    "logs": {"tns.core": "warning"},
                }
            }
        )
        with patch(CONFIG_PATH_TARGET, self.config_path):
            resp = self.fetch_with_auth(
                "/api/v1/components/logger",
                method="PUT",
                body=body,
            )

        assert resp.code == 200
        payload = json.loads(resp.body)
        assert payload["success"] is True

        with open(self.config_path, encoding="utf-8") as config_file:
            updated_text = config_file.read()

        assert "# TNS main configuration" in updated_text
        assert "# preserved secret" in updated_text
        assert "!secret mqtt_pass" in updated_text
        assert "default_level: debug" in updated_text
        assert "tns.core: warning" in updated_text

    def test_post_component_config_yaml_and_secret_roundtrip(self) -> None:
        """Test POST /api/v1/components/<name>/config with YAML and !secret."""
        yaml_snippet = (
            "webhook:\n"
            "  cool_hook:\n"
            "    trigger:\n"
            "      event: camera_1/motion_detected\n"
            "    url: http://example.com/hook\n"
            "    headers:\n"
            "      Authorization: !secret webhook_token  # keep inline comment\n"
        )
        with patch(CONFIG_PATH_TARGET, self.config_path):
            resp = self.fetch_with_auth(
                "/api/v1/components/webhook/config",
                method="POST",
                body=json.dumps({"yaml": yaml_snippet}),
            )

        assert resp.code == 200
        with open(self.config_path, encoding="utf-8") as config_file:
            updated_text = config_file.read()
        assert "cool_hook:" in updated_text
        assert "!secret webhook_token" in updated_text
        assert "# keep inline comment" in updated_text

    def test_update_component_validation_errors_and_disable_and_reload(self) -> None:
        """Test validation errors, disable removal, internal guard, and reload."""
        with patch(CONFIG_PATH_TARGET, self.config_path):
            invalid_logger = self.fetch_with_auth(
                "/api/v1/components/logger",
                method="PUT",
                body=json.dumps({"config": {"default_level": "invalid_level"}}),
            )
            invalid_ffmpeg = self.fetch_with_auth(
                "/api/v1/components/ffmpeg",
                method="PUT",
                body=json.dumps(
                    {
                        "config": {
                            "camera": {
                                "front": {
                                    "host": "127.0.0.1",
                                }
                            }
                        }
                    }
                ),
            )
            internal_resp = self.fetch_with_auth(
                "/api/v1/components/data_stream",
                method="PUT",
                body=json.dumps({"config": {}}),
            )
            unknown_resp = self.fetch_with_auth(
                "/api/v1/components/unknown_comp",
                method="PUT",
                body=json.dumps({"config": {}}),
            )

        assert invalid_logger.code == 400
        assert invalid_ffmpeg.code == 400
        assert internal_resp.code == 400
        assert unknown_resp.code == 404

        with open(self.config_path, encoding="utf-8") as config_file:
            assert config_file.read() == self.initial_yaml

        with (
            patch(CONFIG_PATH_TARGET, self.config_path),
            patch(
                RELOAD_CONFIG_TARGET,
                return_value=ReloadResult(success=True, restart_required=False),
            ) as mocked_reload,
        ):
            disable_resp = self.fetch_with_auth(
                "/api/v1/components/mqtt",
                method="PUT",
                body=json.dumps({"enabled": False, "reload": True}),
            )

        assert disable_resp.code == 200
        disable_data = json.loads(disable_resp.body)
        assert disable_data["success"] is True
        assert disable_data["enabled"] is False
        assert disable_data["restart_required"] is False
        mocked_reload.assert_called_once_with(self.vis)

        with open(self.config_path, encoding="utf-8") as config_file:
            after_disable = config_file.read()
        assert "mqtt:" not in after_disable
        assert "# TNS main configuration" in after_disable
        assert "logger:" in after_disable

        failed_reload = ReloadResult(
            success=False,
            restart_required=False,
            errors=[
                ComponentError(
                    source=ComponentErrorSource.VALIDATION,
                    message="Reload failed",
                    component_name="logger",
                )
            ],
        )
        with (
            patch(CONFIG_PATH_TARGET, self.config_path),
            patch(RELOAD_CONFIG_TARGET, return_value=failed_reload),
        ):
            fail_resp = self.fetch_with_auth(
                "/api/v1/components/logger",
                method="PUT",
                body=json.dumps(
                    {"config": {"default_level": "warning"}, "reload": True}
                ),
            )

        assert fail_resp.code == 400
        fail_data = json.loads(fail_resp.body)
        assert fail_data["success"] is False
        assert fail_data["errors"][0]["source"] == "validation"

    def test_update_component_auth_and_rbac(self) -> None:
        """Test PUT and POST require ADMIN role."""
        with patch(CONFIG_PATH_TARGET, self.config_path):
            unauth = self.fetch(
                "/api/v1/components/logger",
                method="PUT",
                body=json.dumps({"config": {"default_level": "debug"}}),
                raise_error=False,
            )
            read_put = self._fetch_as_read_user(
                "/api/v1/components/logger",
                method="PUT",
                body=json.dumps({"config": {"default_level": "debug"}}),
            )
            read_post = self._fetch_as_read_user(
                "/api/v1/components/logger/config",
                method="POST",
                body=json.dumps({"config": {"default_level": "debug"}}),
            )

        assert unauth.code == 401
        assert read_put.code == 403
        assert read_post.code == 403

    def test_put_component_restores_secret_tags_and_validates_with_secrets_file(
        self,
    ) -> None:
        """Test JSON `'!secret <key>'` writes `!secret <key>` tag on disk."""
        secrets_path = os.path.join(self.config_dir, "secrets.yaml")
        with open(secrets_path, "w", encoding="utf-8") as secrets_file:
            secrets_file.write("discord_hook: https://discord.com/api/webhooks/1/abc\n")

        body = json.dumps(
            {
                "config": {
                    "webhook_url": "!secret discord_hook",
                    "cameras": {"camera_1": {}},
                }
            }
        )
        with patch(CONFIG_PATH_TARGET, self.config_path):
            resp = self.fetch_with_auth(
                "/api/v1/components/discord",
                method="PUT",
                body=body,
            )

        assert resp.code == 200
        with open(self.config_path, encoding="utf-8") as config_file:
            saved_text = config_file.read()
        assert "webhook_url: !secret discord_hook" in saved_text

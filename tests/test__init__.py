"""Test TNS."""

from unittest.mock import MagicMock, patch

import pytest

from tns import TNS, setup_tns
from tns.components.nvr.const import COMPONENT as NVR_COMPONENT
from tns.const import LOADED

from tests.common import MockCamera, MockComponent


def test_setup_tns_nvr_loaded(vis, caplog):
    """Test setup tns when NVR is loaded."""
    vis.data[LOADED] = {NVR_COMPONENT: "Testing"}
    MockCamera(vis=vis, identifier="camera1")
    MockCamera(vis=vis, identifier="camera2")

    with (
        patch("tns.TNS", return_value=vis),
        patch("tns.setup_components") as mocked_setup_components,
        patch("tns.setup_domains") as mocked_setup_domains,
        patch("tns.load_config", return_value="Testing") as mocked_load_config,
        patch("tns.components.get_component"),
    ):
        setup_tns(vis)

    mocked_setup_components.assert_called_once()
    mocked_setup_domains.assert_called_once()
    mocked_load_config.assert_called_once()
    assert (
        "Camera with identifier camera1 is not enabled under component nvr. "
        "This camera will not be processed" in caplog.text
    )
    assert (
        "Camera with identifier camera2 is not enabled under component nvr. "
        "This camera will not be processed" in caplog.text
    )
    caplog.clear()


def test_setup_tns_nvr_missing(vis, caplog):
    """Test setup tns when NVR is NOT loaded."""
    MockCamera(vis=vis, identifier="camera1")
    MockCamera(vis=vis, identifier="camera2")

    with (
        patch("tns.TNS", return_value=vis),
        patch("tns.setup_components") as mocked_setup_components,
        patch("tns.setup_component") as mocked_setup_component,
        patch("tns.setup_domains") as mocked_setup_domains,
        patch("tns.load_config", return_value="Testing") as mocked_load_config,
        patch("tns.components.get_component"),
    ):
        setup_tns(vis)

    mocked_setup_components.assert_called_once()
    mocked_setup_component.assert_called_once()
    mocked_setup_domains.assert_called_once()
    mocked_load_config.assert_called_once()
    assert (
        "Manually setting up component nvr with identifier camera1. "
        "Consider adding it your config.yaml instead" in caplog.text
    )
    assert (
        "Manually setting up component nvr with identifier camera2. "
        "Consider adding it your config.yaml instead" in caplog.text
    )
    caplog.clear()


def test_setup_tns_cameras_missing(vis, caplog):
    """Test setup tns when no cameras are loaded."""
    with (
        patch("tns.TNS", return_value=vis),
        patch("tns.setup_components") as mocked_setup_components,
        patch("tns.setup_component"),
        patch("tns.setup_domains") as mocked_setup_domains,
        patch("tns.load_config", return_value="Testing") as mocked_load_config,
        patch("tns.components.get_component"),
    ):
        setup_tns(vis)

    mocked_setup_components.assert_called_once()
    mocked_setup_domains.assert_called_once()
    mocked_load_config.assert_called_once()
    caplog.clear()


def test_setup_tns_cameras_missing_nvr_loaded(vis, caplog):
    """Test setup tns when no cameras are loaded but nvr is loaded."""
    vis.data[LOADED] = {NVR_COMPONENT: "Testing"}

    with (
        patch("tns.TNS", return_value=vis),
        patch("tns.setup_components") as mocked_setup_components,
        patch("tns.setup_component") as mocked_setup_component,
        patch("tns.setup_domains") as mocked_setup_domains,
        patch("tns.load_config", return_value="Testing") as mocked_load_config,
        patch("tns.components.get_component"),
    ):
        setup_tns(vis)

    mocked_setup_components.assert_called_once()
    mocked_setup_component.assert_not_called()
    mocked_setup_domains.assert_called_once()
    mocked_load_config.assert_called_once()
    caplog.clear()


class TestAddEntity:
    """Tests for TNS.add_entity."""

    def test_rejects_a_domain_without_an_identifier(self, vis):
        """A domain without an identifier must not be silently dropped."""
        MockComponent(vis, "test_comp")

        with pytest.raises(ValueError, match="domain and identifier"):
            # add_entity is mocked on MockTNS, call the real implementation
            TNS.add_entity(
                vis,
                "test_comp",
                MagicMock(),
                "face_recognition",  # type: ignore[call-overload]
            )

    def test_rejects_an_identifier_without_a_domain(self, vis):
        """An identifier without a domain must not be silently dropped."""
        MockComponent(vis, "test_comp")

        with pytest.raises(ValueError, match="domain and identifier"):
            TNS.add_entity(
                vis,
                "test_comp",
                MagicMock(),
                identifier="cam_a",  # type: ignore[call-overload]
            )

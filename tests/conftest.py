import pytest


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path, monkeypatch):
    """Each test gets its own settings .ini, so nothing reads or writes the user's registry
    settings and saved choices never leak between tests."""
    monkeypatch.setenv("UP4K_SETTINGS_INI", str(tmp_path / "settings.ini"))
    yield

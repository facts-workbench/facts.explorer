import sys

import pytest
from streamlit import config


@pytest.fixture
def private_config():
    """AppTest runs the script in this process, so st.get_option reads these."""
    old = {k: config.get_option(k) for k in ("server.address", "browser.gatherUsageStats")}
    config.set_option("server.address", "localhost"); config.set_option("browser.gatherUsageStats", False)
    yield
    for k, v in old.items():
        config.set_option(k, v)


@pytest.fixture(autouse=True)
def app_argv(monkeypatch):
    """The app reads sys.argv[1] as a run folder; under pytest that would be pytest's own argument."""
    monkeypatch.setattr(sys, "argv", ["app.py"])

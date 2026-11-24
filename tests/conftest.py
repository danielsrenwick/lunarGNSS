"""Pytest configuration: make the repository modules importable from tests,
and start each test without the LUNARGNSS_CONFIG environment variable."""
import contextlib
import copy
import os
import sys

import pytest

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

for path in (REPO_DIR, TESTS_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

# the name of the variable in config.py (config.CONFIG_ENV). It is written
# here, so that this file does not import config (and read a settings file)
CONFIG_ENV = "LUNARGNSS_CONFIG"


# config.load() (main.py --config, dataPrep.py --config) sets
# LUNARGNSS_CONFIG in os.environ, so that worker processes read the same
# file. Without this fixture, a test that calls it would give its settings
# file to every later test that starts a process or reads config_file()
@pytest.fixture(autouse=True)
def _no_config_env(monkeypatch):
    monkeypatch.delenv(CONFIG_ENV, raising=False)


# config.load() changes the shared settings object in place (main.main
# loads the settings stored with each run, and --config loads a file), and
# a test can set a value directly. shared_settings_restored() gives the
# shared object back the values that it had before the block, so that a
# test cannot give its settings to later tests. A section is put back (as a
# copy) only when its values changed, so the objects of the other sections
# stay the same. config is not imported here: only a test process that has
# already imported it can have changed it
@contextlib.contextmanager
def shared_settings_restored():
    module = sys.modules.get("config")
    if module is None:
        yield
        return
    shared = module.settings
    saved = {name: copy.deepcopy(getattr(shared, name))
             for name in type(shared).model_fields}
    try:
        yield
    finally:
        for name, value in saved.items():
            if getattr(shared, name) != value:
                setattr(shared, name, value)


# every test runs in shared_settings_restored()
@pytest.fixture(autouse=True)
def _restore_shared_settings():
    with shared_settings_restored():
        yield

"""Tests of the project files that set up the software environment.

pyproject.toml, uv.lock and .python-version decide which versions uv
installs. These tests read them as data (no network, no installation) and
check that they agree with each other and with the README, and that the
old conda route (environment.yml, Orekit 10.3) is gone.
"""
import os
import subprocess
import sys
import tomllib

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _path(name):
    return os.path.join(REPO_DIR, name)


def _read(name):
    with open(_path(name), encoding="utf-8") as handle:
        return handle.read()


def _pyproject():
    with open(_path("pyproject.toml"), "rb") as handle:
        return tomllib.load(handle)


def _lock():
    with open(_path("uv.lock"), "rb") as handle:
        return tomllib.load(handle)


# the direct dependencies of the project, by normalised name
def _requirements():
    reqs = [Requirement(text) for text in _pyproject()["project"]["dependencies"]]
    return {req.name.lower(): req for req in reqs}


# the locked version of each package, by name. A package can appear more
# than once in a lock with forks; the project has none, so one is expected
def _locked_versions():
    versions = {}
    for package in _lock()["package"]:
        if "version" in package:
            versions.setdefault(package["name"].lower(), []).append(
                Version(package["version"]))
    return versions


def test_pyproject_names_the_project():
    project = _pyproject()["project"]
    assert project["name"] == "lunargnss"
    assert Version(project["version"]) >= Version("0.2.0")


def test_pyproject_requires_python_314_or_later():
    spec = SpecifierSet(_pyproject()["project"]["requires-python"])
    assert "3.14.0" in spec
    assert "3.13.9" not in spec


def test_python_version_file_selects_python_314():
    version = _read(".python-version").strip()
    assert version == "3.14"
    spec = SpecifierSet(_pyproject()["project"]["requires-python"])
    assert version + ".0" in spec


@pytest.mark.parametrize("name, lowest", [
    ("orekit-jpype", "13.1.9"),
    ("jdk4py", "25"),
    ("numpy", "2.5"),
    ("scipy", "1.18"),
    ("pandas", "3.1"),
    ("tqdm", "4.70"),
    ("pymoo", "0.6.2"),
])
def test_pyproject_needs_at_least_the_tested_version(name, lowest):
    req = _requirements()[name]
    assert lowest in req.specifier
    # a version below the tested one must not be allowed
    below = Version(lowest).release
    older = ".".join(str(x) for x in below[:-1] + (below[-1] - 1, ))
    assert older not in req.specifier


def test_pymoo_is_limited_to_the_06_api():
    # main.py and dataPrep.py use the pymoo 0.6 module layout
    spec = _requirements()["pymoo"].specifier
    assert "0.6.2" in spec
    assert "0.5.0" not in spec
    assert "0.7.0" not in spec


def test_orekit_comes_from_orekit_jpype_13_only():
    reqs = _requirements()
    # the JCC "orekit" package was conda-only and is no longer used
    assert "orekit" not in reqs
    spec = reqs["orekit-jpype"].specifier
    assert "13.1.9" in spec
    assert "14.0" not in spec


def test_pyproject_has_no_platform_markers():
    # jdk4py 25 has builds for every supported platform, so no dependency
    # needs an environment marker any more
    for req in _requirements().values():
        assert req.marker is None, str(req)


def test_pyproject_has_no_unused_dependencies():
    # nothing in the repository imports plotly
    assert "plotly" not in _requirements()


def test_dev_group_has_pytest():
    groups = _pyproject()["dependency-groups"]
    assert any(Requirement(text).name == "pytest" for text in groups["dev"])


def test_uv_does_not_build_the_scripts_as_a_package():
    assert _pyproject()["tool"]["uv"]["package"] is False


def test_pytest_settings_are_in_pyproject():
    options = _pyproject()["tool"]["pytest"]["ini_options"]
    assert options["testpaths"] == ["tests"]
    assert any(m.startswith("shipped_data:") for m in options["markers"])
    assert "not shipped_data" in options["addopts"]
    # the tests that need the real Orekit and a JVM are opt-in too
    assert any(m.startswith("orekit:") for m in options["markers"])
    assert "not orekit" in options["addopts"]
    assert not os.path.exists(_path("pytest.ini"))


def test_uv_lock_uses_the_same_python_range():
    assert (SpecifierSet(_lock()["requires-python"])
            == SpecifierSet(_pyproject()["project"]["requires-python"]))


def test_uv_lock_satisfies_every_direct_dependency():
    locked = _locked_versions()
    for name, req in _requirements().items():
        assert name in locked, name
        assert len(locked[name]) == 1, (name, locked[name])
        assert locked[name][0] in req.specifier, (name, locked[name])


def test_uv_lock_has_the_pymoo_06_and_jdk4py_25():
    locked = _locked_versions()
    assert locked["pymoo"][0].release[:2] == (0, 6)
    assert locked["jdk4py"][0] >= Version("25")


def test_conda_route_is_removed():
    assert not os.path.exists(_path("environment.yml"))
    readme = _read("README").lower()
    assert "conda" not in readme
    assert "environment.yml" not in readme
    assert "jcc" not in readme


def test_readme_gives_the_uv_commands():
    readme = _read("README")
    for command in ("uv sync", "uv run python main.py",
                    "uv run python dataPrep.py", "uv run pytest",
                    "uv run pytest -m shipped_data", "uv run pytest -m orekit",
                    "uv lock --upgrade"):
        assert command in readme, command
    assert "Python 3.14" in readme


def test_venv_is_not_in_git():
    lines = [line.strip() for line in _read(".gitignore").splitlines()]
    assert ".venv/" in lines


# ---------------------------------------------------------------------------
# pytest set-up: the orekit marker and the LUNARGNSS_CONFIG fixture
# ---------------------------------------------------------------------------
def _pytest(args, cwd, env=None):
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider"] + args,
        cwd=cwd, env=env, capture_output=True, text=True, timeout=120)


def test_orekit_tests_are_opt_in(tmp_path):
    # a synthetic test file with the settings of this repository
    (tmp_path / "test_marked.py").write_text(
        "import pytest\n\n"
        "@pytest.mark.orekit\n"
        "def test_needs_the_jvm():\n"
        "    pass\n\n"
        "def test_plain():\n"
        "    pass\n")
    settings = ["-c", _path("pyproject.toml"), "--rootdir", str(tmp_path),
                "-q", str(tmp_path / "test_marked.py")]

    default = _pytest(settings, str(tmp_path))
    assert default.returncode == 0, default.stdout + default.stderr
    assert "1 passed, 1 deselected" in default.stdout

    opted_in = _pytest(settings + ["-m", "orekit"], str(tmp_path))
    assert opted_in.returncode == 0, opted_in.stdout + opted_in.stderr
    assert "1 passed, 1 deselected" in opted_in.stdout


def test_config_env_is_removed_for_each_test():
    # tests/conftest.py removes it, so no test reads a settings file that
    # an earlier test gave to config.load()
    assert "LUNARGNSS_CONFIG" not in os.environ


def test_config_env_from_outside_does_not_reach_a_test():
    env = dict(os.environ, LUNARGNSS_CONFIG=_path("config.yaml"))
    node = ("tests/test_environment.py::"
            "test_config_env_is_removed_for_each_test")
    result = _pytest(["-q", node], REPO_DIR, env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout

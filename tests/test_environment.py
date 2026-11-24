"""Tests for F10: the pinned versions in environment.yml and the README.

The files are read as plain text, so no YAML library is needed.
"""
import os
import re

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read(name):
    with open(os.path.join(REPO_DIR, name)) as handle:
        return handle.read()


def _dependencies(text):
    """The '- name...' items of environment.yml, without comments."""
    items = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line.startswith("- "):
            items.append(line[2:].strip())
    return items


def test_environment_pins_the_tested_versions():
    deps = _dependencies(_read("environment.yml"))
    for pin in ("python=3.8", "orekit=10.3", "scipy=1.6.3", "numpy=1.21",
                "pandas=1.3", "pymoo==0.4.2.2"):
        assert pin in deps, pin
    assert "tqdm" in deps
    assert re.search(r"^channels:\s*\n\s*- conda-forge", _read("environment.yml"),
                     re.M)


def test_environment_has_no_unpinned_pymoo_or_orekit():
    deps = _dependencies(_read("environment.yml"))
    names = [re.split(r"[=<>!]", item, 1)[0] for item in deps]
    assert names.count("pymoo") == 1
    assert names.count("orekit") == 1


def test_readme_does_not_tell_the_user_to_upgrade_pymoo():
    readme = _read("README")
    # the only "pip install -U pymoo" left is in the warning not to run it
    for match in re.finditer(r"pip install -U pymoo", readme):
        start = readme.rfind("\n", 0, match.start()) + 1
        assert "Do NOT" in readme[start:match.end()]
    assert "conda env create -f environment.yml" in readme
    for pin in ("python=3.8", "orekit=10.3", "scipy=1.6.3", "pymoo==0.4.2.2"):
        assert pin in readme, pin


# ---------------------------------------------------------------------------
# pyproject.toml, uv.lock and .python-version (the uv route)
#
# Python 3.11+ has tomllib to read TOML files. On Python 3.8 to 3.10 the
# tests use tomli if it is installed (pytest needs it on those versions, so
# it usually is) and otherwise the small reader _mini_toml below, so that
# these tests also run on the Python 3.8 of the conda route
# ---------------------------------------------------------------------------

def _toml_module():
    try:
        import tomllib
        return tomllib
    except ImportError:
        pass
    try:
        import tomli
        return tomli
    except ImportError:
        return None


# removes a "# comment" from one line of TOML, but not a "#" in a string
def _strip_toml_comment(line):
    quote = None
    for index, char in enumerate(line):
        if quote:
            if char == quote and line[index - 1] != "\\":
                quote = None
        elif char in "\"'":
            quote = char
        elif char == "#":
            return line[:index]
    return line


# converts one TOML value of the subset used in pyproject.toml: a string, a
# boolean or an array of strings. Other values (for example the inline
# tables) are kept as their text
def _toml_value(text):
    text = text.strip()
    if text in ("true", "false"):
        return text == "true"
    if text.startswith("["):
        return re.findall(r'"((?:[^"\\]|\\.)*)"', text[1:-1])
    if text.startswith('"') and text.endswith('"'):
        return text[1:-1].replace('\\"', '"')
    return text


# a minimal TOML reader for pyproject.toml: [tables] with dotted names,
# key = value lines and arrays that run over more than one line. It is
# only a fallback for a Python without tomllib and tomli
def _mini_toml(text):
    data = {}
    table = data
    pending = None
    for raw in text.splitlines():
        line = _strip_toml_comment(raw).strip()
        if pending is not None:
            pending[1].append(line)
            if line.endswith("]"):
                table[pending[0]] = _toml_value(" ".join(pending[1]))
                pending = None
            continue
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            table = data
            for part in line.strip("[]").split("."):
                table = table.setdefault(part.strip(), {})
            continue
        key, value = [part.strip() for part in line.split("=", 1)]
        if value.startswith("[") and not value.endswith("]"):
            pending = (key, [value])
        else:
            table[key] = _toml_value(value)
    return data


def _pyproject():
    module = _toml_module()
    if module is not None:
        with open(os.path.join(REPO_DIR, "pyproject.toml"), "rb") as handle:
            return module.load(handle)
    return _mini_toml(_read("pyproject.toml"))


# splits a requirement such as 'orekit-jpype[jdk4py]>=13.1,<14' into its
# normalised name, its extras and its version specifier
def _requirement(text):
    match = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[([^\]]*)\])?\s*(.*)$",
                     text)
    name = re.sub(r"[-_.]+", "-", match.group(1)).lower()
    extras = [item.strip() for item in (match.group(2) or "").split(",")
              if item.strip()]
    return name, extras, match.group(3).split(";", 1)[0].strip()


def _requirements():
    return dict((name, (extras, spec)) for name, extras, spec in
                (_requirement(item) for item in _pyproject()["project"]["dependencies"]))


def _version(text):
    return tuple(int(part) for part in text.strip().split("."))


# True if the version (for example "3.9") meets a specifier such as
# ">=3.8,<3.10". Missing parts count as 0, so "3.9" < "3.10"
def _allowed(spec, version):
    checks = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b,
              ">": lambda a, b: a > b, "<": lambda a, b: a < b,
              "==": lambda a, b: a == b, "!=": lambda a, b: a != b}
    for clause in spec.split(","):
        operator, bound = re.match(r"\s*(>=|<=|==|!=|>|<)\s*([0-9.]+)\s*$",
                                   clause).groups()
        left, right = _version(version), _version(bound)
        size = max(len(left), len(right))
        left += (0,) * (size - len(left))
        right += (0,) * (size - len(right))
        if not checks[operator](left, right):
            return False
    return True


# the versions that environment.yml pins with "name=version" (conda) or
# "name==version" (pip), for example {"scipy": "1.6.3", "numpy": "1.21"}
def _environment_pins():
    pins = {}
    for item in _dependencies(_read("environment.yml")):
        match = re.match(r"^([A-Za-z0-9._-]+)\s*==?\s*([0-9][0-9.]*)$", item)
        if match:
            pins[match.group(1).lower()] = match.group(2)
    return pins


def test_mini_toml_reads_the_subset_used_by_pyproject():
    data = _mini_toml(
        '[project]\n'
        'name = "x"  # a comment\n'
        'deps = [\n'
        '    # a comment line\n'
        '    "a==1.0",\n'
        '    "b[c]>=2,<3",\n'
        ']\n'
        '[tool.uv]\n'
        'package = false\n'
        '[tool.uv.extra]\n'
        'p = [{ requirement = "numpy", match-runtime = true }]\n'
        'q = "#not a comment"\n')
    assert data["project"] == {"name": "x", "deps": ["a==1.0", "b[c]>=2,<3"]}
    assert data["tool"]["uv"]["package"] is False
    assert data["tool"]["uv"]["extra"]["q"] == "#not a comment"
    assert data["tool"]["uv"]["extra"]["p"] == ["numpy"]


def test_mini_toml_agrees_with_tomllib_on_pyproject():
    module = _toml_module()
    if module is None:
        import pytest
        pytest.skip("neither tomllib nor tomli is installed")
    with open(os.path.join(REPO_DIR, "pyproject.toml"), "rb") as handle:
        real = module.load(handle)
    mini = _mini_toml(_read("pyproject.toml"))
    for key in ("name", "version", "requires-python", "dependencies"):
        assert mini["project"][key] == real["project"][key], key
    assert mini["dependency-groups"] == real["dependency-groups"]
    assert mini["tool"]["uv"]["package"] == real["tool"]["uv"]["package"]
    assert (mini["tool"]["pytest"]["ini_options"]
            == real["tool"]["pytest"]["ini_options"])


def test_allowed_compares_versions_by_number():
    assert _allowed(">=3.8,<3.10", "3.8")
    assert _allowed(">=3.8,<3.10", "3.9")
    assert not _allowed(">=3.8,<3.10", "3.10")
    assert not _allowed(">=3.8,<3.10", "3.7")
    assert _allowed("==1.6.3", "1.6.3")
    assert not _allowed("==1.6.3", "1.6.4")


def test_pyproject_names_the_project():
    project = _pyproject()["project"]
    assert project["name"] == "lunargnss"
    assert project["version"] == "0.1.0"
    assert project["description"]


def test_pyproject_requires_python_38_or_39():
    # pymoo 0.4.2.2 and scipy 1.6.3 have no builds for Python 3.10+
    spec = _pyproject()["project"]["requires-python"]
    assert spec.replace(" ", "") == ">=3.8,<3.10"
    assert _allowed(spec, "3.8") and _allowed(spec, "3.9")
    assert not _allowed(spec, "3.10")
    # the Python of the conda route is allowed too
    assert _allowed(spec, _environment_pins()["python"])


def test_pyproject_pins_agree_with_environment_yml():
    requirements = _requirements()
    pins = _environment_pins()
    shared = [name for name in pins if name in requirements]
    # the packages that both routes must pin to the same tested version
    for name in ("numpy", "scipy", "pandas", "pymoo"):
        assert name in shared, name
    for name in shared:
        spec = requirements[name][1].replace(" ", "")
        # "numpy=1.21" (conda) is the same as "numpy==1.21.*" (pip);
        # "scipy=1.6.3" is the same as "scipy==1.6.3"
        assert spec in ("==" + pins[name], "==" + pins[name] + ".*"), (name, spec)
    assert requirements["scipy"][1] == "==1.6.3"
    assert requirements["pymoo"][1] == "==0.4.2.2"
    assert "tqdm" in requirements


def test_pyproject_uses_orekit_jpype():
    requirements = _requirements()
    # the JCC "orekit" package is only on conda-forge (environment.yml)
    assert "orekit" not in requirements
    extras, spec = requirements["orekit-jpype"]
    # not the extra [jdk4py]: on Python 3.8 it gives jdk4py 17.0.3, whose
    # Java runtime has no jdk.zipfs (see the next test)
    assert extras == []
    # Orekit 13 (the API that the code was checked with), not a later major
    assert _allowed(spec, "13.1.9.0")
    assert not _allowed(spec, "14.0")


# the environment markers of PEP 508 for a Python version and a platform,
# as packaging.markers evaluates them
def _environment(python, system, machine):
    return {"python_version": python, "python_full_version": python + ".0",
            "sys_platform": system, "platform_machine": machine,
            "platform_system": "", "os_name": "", "implementation_name":
            "cpython", "platform_release": "", "platform_version": "",
            "platform_python_implementation": "CPython",
            "implementation_version": python + ".0", "extra": ""}


def test_pyproject_gives_jdk4py_21_only_where_it_has_builds():
    from packaging.requirements import Requirement
    items = [item for item in _pyproject()["project"]["dependencies"]
             if _requirement(item)[0] == "jdk4py"]
    assert len(items) == 1
    jdk4py = Requirement(items[0])
    # jdk4py 17.0.3 (the last one for Python 3.8) has no jdk.zipfs, which
    # JPype needs; jdk4py 21.0.2.1 has it
    assert not jdk4py.specifier.contains("17.0.3.0")
    assert jdk4py.specifier.contains("21.0.2.1")
    # jdk4py 21+ has wheels for these platforms only, and no source package
    for python, system, machine, expected in (
            ("3.9", "linux", "x86_64", True),
            ("3.9", "win32", "AMD64", True),
            ("3.9", "darwin", "x86_64", True),
            ("3.9", "darwin", "arm64", True),
            ("3.9", "linux", "aarch64", False),
            ("3.8", "linux", "x86_64", False),
            ("3.8", "win32", "AMD64", False)):
        assert jdk4py.marker.evaluate(
            _environment(python, system, machine)) is expected, \
            (python, system, machine)


def test_uv_lock_has_no_jdk4py_without_zipfs():
    versions = re.findall(r'^name = "jdk4py"\nversion = "([^"]+)"$',
                          _read("uv.lock"), re.M)
    assert versions
    for version in versions:
        assert _version(version)[0] >= 21, version


def test_pyproject_has_no_unused_dependencies():
    # plotly is not imported by the code or the notebook
    assert "plotly" not in _requirements()


def test_dev_group_has_pytest():
    groups = _pyproject()["dependency-groups"]
    assert "pytest" in [_requirement(item)[0] for item in groups["dev"]]


def test_uv_does_not_build_the_scripts_as_a_package():
    assert _pyproject()["tool"]["uv"]["package"] is False


def test_pytest_settings_are_in_pyproject():
    # pytest.ini would take precedence over pyproject.toml, so it must be gone
    assert not os.path.exists(os.path.join(REPO_DIR, "pytest.ini"))
    options = _pyproject()["tool"]["pytest"]["ini_options"]
    assert options["testpaths"] == ["tests"]
    assert any(marker.startswith("shipped_data:") for marker in options["markers"])
    assert options["addopts"] == '-m "not shipped_data"'


def test_python_version_file_is_allowed_by_pyproject():
    version = _read(".python-version").strip()
    assert version == "3.9"
    assert _allowed(_pyproject()["project"]["requires-python"], version)


def test_uv_lock_has_the_pinned_versions():
    lock = _read("uv.lock")
    for name, version in (("scipy", "1.6.3"), ("pymoo", "0.4.2.2"),
                          ("numpy", "1.21.6"), ("pandas", "1.3.5")):
        assert re.search(r'^name = "%s"\nversion = "%s"$' % (name, re.escape(version)),
                         lock, re.M), name
    assert re.search(r'^name = "orekit-jpype"\nversion = "13\.', lock, re.M)


def test_venv_is_not_in_git():
    lines = [line.strip() for line in _read(".gitignore").splitlines()]
    assert ".venv/" in lines


def test_readme_gives_the_uv_commands():
    readme = _read("README")
    for command in ("uv sync", "uv run python main.py", "uv run python dataPrep.py",
                    "uv run pytest", "uv run pytest -m shipped_data"):
        assert command in readme, command
    # uv is the main route; conda is the alternative with the JCC Orekit 10.3
    assert readme.index("uv sync") < readme.index("conda env create -f environment.yml")
    assert "JCC" in readme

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

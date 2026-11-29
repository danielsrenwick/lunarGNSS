"""A stand-in for config.settings that fails on every read.

A test puts it in place of the `settings` name of a module (with
monkeypatch.setattr(module, "settings", NoSettings())). A function that
gets all its values as arguments must then still work; a function that
still reads the settings itself fails with the name of the setting.
"""


class SettingsRead(AssertionError):
    """A function read the settings although it got every value."""


class NoSettings(object):
    def __getattr__(self, name):
        raise SettingsRead("settings.%s was read" % name)


# replaces the module-level `settings` of each module with NoSettings
def forbid_settings(monkeypatch, *modules):
    for module in modules:
        monkeypatch.setattr(module, "settings", NoSettings())

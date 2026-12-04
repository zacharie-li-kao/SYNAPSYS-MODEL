"""Japanese edition of the characterisation GUI.

Same program as keithley_analyser.py (one source file); only the display language
differs. The language is chosen before keithley_analyser is imported, because
ui_i18n.install() runs at the very top of that module.

A static `import` (not runpy) so PyInstaller bundles keithley_analyser and its
dependencies when the executable is built from THIS file. keithley_analyser's
logo lookup (`resource_path`) uses sys._MEIPASS when frozen, so logo.png must be
listed in the spec's `datas` exactly as for the English build.
"""

import os

os.environ["SYNAPSYS_LANG"] = "ja"

import keithley_analyser  # noqa: E402  (builds the window at import, as when run as a script)

if __name__ == "__main__":
    keithley_analyser.root.mainloop()

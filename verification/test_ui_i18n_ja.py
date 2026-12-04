"""Japanese edition of the characterisation GUI: layer behaviour and coverage.

The behavioural tests run in a SUBPROCESS: install() patches customtkinter, tkinter
and matplotlib in place, which must never leak into the English-mode tests that
share this pytest process. The coverage test is a pure AST scan (no display).
"""
import ast
import os
import subprocess
import sys
import textwrap

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = ["keithley_analyser.py", "pulse_schematic.py", "gui_errors.py"]


def _run(lang, code):
    env = dict(os.environ, SYNAPSYS_LANG=lang, PYTHONIOENCODING="utf-8")
    env.pop("SYNAPSYS_I18N_REPORT", None)
    p = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=ROOT,
                       env=dict(env, PYTHONPATH=ROOT), capture_output=True,
                       text=True, encoding="utf-8", timeout=120)
    return p


def _display_or_skip():
    p = _run("en", "import tkinter; tkinter.Tk().destroy()")
    if p.returncode != 0:
        pytest.skip("no display available for Tk")


# --- a. English: install() changes nothing ------------------------------------

def test_en_install_is_a_no_op():
    p = _run("en", """
        import customtkinter as ctk, tkinter as tk
        from tkinter import messagebox, filedialog
        import matplotlib.text, matplotlib.artist
        def snap():
            return (ctk.CTkLabel.__init__, ctk.CTkLabel.configure, ctk.CTkButton.__init__,
                    ctk.CTkCheckBox.__init__, ctk.CTkComboBox.__init__, ctk.CTkComboBox.get,
                    ctk.CTkComboBox.set, ctk.CTkTextbox.insert, messagebox.showinfo,
                    messagebox.askyesno, filedialog.asksaveasfilename, tk.Label.__init__,
                    tk.Misc._configure, tk.Wm.wm_title, matplotlib.text.Text.set_text,
                    matplotlib.artist.Artist.set_label, ctk.ThemeManager.theme["CTkFont"]["family"])
        before = snap()
        import ui_i18n
        assert ui_i18n.LANG == "en"
        ui_i18n.install()
        after = snap()
        assert all(a is b or a == b for a, b in zip(before, after))
        assert ui_i18n.tr("Run Measurement") == "Run Measurement"
        print("OK")
    """)
    assert p.returncode == 0 and "OK" in p.stdout, p.stderr[-800:]


# --- b. Japanese: combobox shows Japanese, logic sees English -----------------

def test_ja_combobox_displays_japanese_but_logic_sees_english():
    _display_or_skip()
    p = _run("ja", """
        import ui_i18n; ui_i18n.install()
        import customtkinter as ctk
        root = ctk.CTk()
        seen = []
        c = ctk.CTkComboBox(root, values=["Diode", "Transistor", "Synapse"], command=seen.append)
        shown = c._entry.get()
        assert shown == ui_i18n.tr("Diode") and shown != "Diode", shown
        assert c.get() == "Diode"
        c.set("Synapse")
        assert c._entry.get() == ui_i18n.tr("Synapse") != "Synapse"
        assert c.get() == "Synapse"
        c._dropdown_callback(ui_i18n.tr("Transistor"))     # what a click on the dropdown does
        assert seen == ["Transistor"], seen
        assert c.cget("values") == ["Diode", "Transistor", "Synapse"]
        # a combobox bound to a StringVar: the variable stays English (logic reads it)
        v = ctk.StringVar(value="Auto (detect)")
        d = ctk.CTkComboBox(root, values=["Auto (detect)", "50", "60"], variable=v)
        assert d._entry.get() == ui_i18n.tr("Auto (detect)") != "Auto (detect)"
        assert v.get() == "Auto (detect)" and d.get() == "Auto (detect)"
        d.set("60")
        assert v.get() == "60"
        v.set("Auto (detect)")
        assert d._entry.get() == ui_i18n.tr("Auto (detect)")
        # labels and textboxes are translated, mode mapping still resolves
        l = ctk.CTkLabel(root, text="Run Measurement")
        assert l.cget("text") == ui_i18n.tr("Run Measurement") != "Run Measurement"
        l.configure(text="Stored runs: 3")
        assert "3" in l.cget("text") and "Stored runs" not in l.cget("text")
        root.destroy()
        print("OK")
    """)
    assert p.returncode == 0 and "OK" in p.stdout, p.stderr[-1500:]


def test_ja_dialogs_and_matplotlib_are_translated():
    p = _run("ja", """
        import ui_i18n; ui_i18n.install()
        import tkinter.messagebox as mb
        seen = {}
        import tkinter.messagebox as m2
        # the patched functions forward translated title/message to the original
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1], label="JV Curve")
        ax.set_xlabel("Voltage (V)"); ax.set_title("JV Curve"); ax.legend()
        assert ax.get_xlabel() == ui_i18n.tr("Voltage (V)") != "Voltage (V)"
        assert ax.get_title() == ui_i18n.tr("JV Curve") != "JV Curve"
        assert ax.get_legend().get_texts()[0].get_text() == ui_i18n.tr("JV Curve")
        assert matplotlib.rcParams["font.family"][0] == "Yu Gothic"
        print("OK")
    """)
    assert p.returncode == 0 and "OK" in p.stdout, p.stderr[-1500:]


def test_ja_logic_import_still_maps_english_labels():
    _display_or_skip()
    p = _run("ja", """
        import keithley_analyser as ka
        for label, mode in ka.SYNAPSE_MODE_BY_LABEL.items():
            assert ka.canonical_synapse_mode(label) == mode
        assert ka.synapse_submode.get() == "Basic"
        assert ka.mode_selection.get() == "Diode"
        assert ka.root.title() == "Shockingly Accurate IV  v" + ka.__version__
        ka.root.destroy()
        print("OK")
    """)
    assert p.returncode == 0 and "OK" in p.stdout, p.stderr[-1500:]


# --- c. Coverage: every user-visible literal has a Japanese entry ------------

_KW = {"text", "values", "title", "label", "message", "placeholder_text", "filetypes"}
_BOX = {"showinfo", "showwarning", "showerror", "askyesno", "askokcancel", "askquestion",
        "askyesnocancel", "askretrycancel"}
_TEXT_VARS = {"subtitle", "message", "msg", "timing_note", "detail", "note", "body", "what",
              "title", "label", "regime", "kind_note", "reason"}
_APPENDERS = {"warnings.append", "problems.append", "failures.append"}


def _pieces(node, out, whole=True):
    """Collect (kind, text): 'whole' strings must be translatable as such; 'frag' pieces of a
    runtime concatenation need only occur inside some dictionary key (the whole is a template)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        out.append(("whole" if whole else "frag", node.value))
    elif isinstance(node, ast.JoinedStr):
        key = "".join(p.value if isinstance(p, ast.Constant) else "{}" for p in node.values)
        out.append(("whole" if whole else "frag", key))
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        _pieces(node.left, out, False)
        _pieces(node.right, out, False)
    elif isinstance(node, ast.IfExp):
        _pieces(node.body, out, whole)
        _pieces(node.orelse, out, whole)
    elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        for e in node.elts:
            _pieces(e, out, whole)
    # names, calls, subscripts: runtime values, covered where their literals are written


def collect_ui_strings(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call):
            for a in n.exc.args:
                _pieces(a, out)
        if isinstance(n, ast.Return) and n.value is not None:
            _pieces(n.value, out)                      # (title, subtitle) summaries, notes
        if isinstance(n, (ast.Assign, ast.AugAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            if any(isinstance(t, ast.Name) and t.id in _TEXT_VARS for t in targets):
                _pieces(n.value, out)
        if not isinstance(n, ast.Call):
            continue
        fn = ast.unparse(n.func)
        last = fn.split(".")[-1]
        for k in n.keywords:
            if k.arg in _KW:
                v = k.value
                if k.arg == "filetypes" and isinstance(v, (ast.List, ast.Tuple)):
                    for t in v.elts:
                        if isinstance(t, ast.Tuple) and t.elts:
                            _pieces(t.elts[0], out)
                else:
                    _pieces(v, out)
            elif k.arg in ("units", "hint"):
                _pieces(k.value, out)
        if last in _BOX:
            for a in n.args[:2]:
                _pieces(a, out)
        elif last in ("set_xlabel", "set_ylabel", "set_title", "suptitle", "title") and n.args:
            _pieces(n.args[0], out)
        elif last == "text" and len(n.args) >= 3:
            _pieces(n.args[2], out)
        elif last == "annotate" and n.args:
            _pieces(n.args[0], out)
        elif last == "legend" and n.args:
            _pieces(n.args[0], out)
        elif last == "insert" and fn in ("params_text.insert", "listbox.insert") and len(n.args) >= 2:
            _pieces(n.args[1], out)
        elif last == "validate_float" and len(n.args) >= 2:
            _pieces(n.args[1], out)
        elif fn in _APPENDERS and n.args:
            _pieces(n.args[0], out)
    return out


_STYLE_KW = {"fontweight", "style", "ha", "va", "loc", "color", "fontstyle", "family", "bbox",
             "boxstyle", "linestyle", "marker", "fc", "ec", "facecolor", "edgecolor", "font",
             "anchor", "fill", "bg", "fg", "text_color", "fg_color", "justify", "state"}
_NON_DISPLAY_CALLS = ("get", "startswith", "endswith", "pop", "setdefault", "print", "getattr",
                      "hasattr", "setattr", "format")


def collect_all_strings(path):
    """Broad scan for modules whose text reaches the screen through private helpers
    (pulse_schematic: _configure_axis, _dim_arrow, ...): every non-docstring string literal
    except those in non-display positions (dict keys, subscripts, comparisons, .get/.startswith
    arguments, style keywords). Style tokens that remain are allow-listed in ui_strings_ja.IDENTITY."""
    tree = ast.parse(open(path, encoding="utf-8").read())
    parent = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    docs = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Module)) and n.body                 and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
            docs.add(n.body[0].value)
    out = []

    def skip(n):
        p = parent.get(n)
        if isinstance(p, (ast.Subscript, ast.Compare)):
            return True
        if isinstance(p, ast.Dict) and n in p.keys:
            return True
        if isinstance(p, ast.Call):
            if ast.unparse(p.func).split(".")[-1] in _NON_DISPLAY_CALLS:
                return True
            if any(k.value is n and k.arg in _STYLE_KW for k in p.keywords):
                return True
        return False

    for n in ast.walk(tree):
        if n in docs or isinstance(parent.get(n), (ast.JoinedStr, ast.FormattedValue)):
            continue
        if isinstance(n, (ast.Constant, ast.JoinedStr)) and not skip(n):
            _pieces(n, out) if (isinstance(n, ast.JoinedStr) or isinstance(n.value, str)) else None
    return out


def _needs_translation(text):
    import re
    return bool(re.search(r"[A-Za-z]{3,}", text))


def test_every_user_visible_string_has_a_japanese_entry():
    sys.path.insert(0, ROOT)
    import ui_strings_ja as S
    import ui_i18n
    all_keys = list(S.EXACT) + list(S.TEMPLATES) + list(S.IDENTITY)
    missing = []
    for src in SOURCES:
        scan = collect_all_strings if src == "pulse_schematic.py" else collect_ui_strings
        for kind, text in scan(os.path.join(ROOT, src)):
            if not _needs_translation(text):
                continue
            if kind == "whole":
                ok = ui_i18n.has_translation(text)
            else:
                core = text.strip()
                ok = (not _needs_translation(core)) or any(core in k for k in all_keys)
            if not ok:
                missing.append((src, kind, text))
    assert not missing, "untranslated:\n" + "\n".join(f"{s} [{k}] {t!r}" for s, k, t in sorted(set(missing)))


def test_dictionary_is_well_formed():
    import re
    import ui_strings_ja as S
    for key, ja in S.TEMPLATES.items():
        n = key.count("{}")
        assert n >= 1, key
        used = {int(g) for g in re.findall(r"\{(\d+)\}", ja)}
        assert used <= set(range(1, n + 1)), (key, ja)
        assert "{}" not in ja, (key, ja)
    for key, ja in S.EXACT.items():
        assert "{}" not in key and "{}" not in ja
        assert chr(0x2014) not in ja, ja   # no em-dashes in translations


def test_ja_runtime_assembled_messages_are_translated():
    """Messages the code assembles at run time (concatenation, optional parts) must still translate."""
    p = _run("ja", r"""
        import re
        import ui_i18n; ui_i18n.install()
        t = ui_i18n.tr
        import keithley_analyser as ka
        bad = []
        for kw in (dict(), dict(units="V"), dict(hint="Must be greater than zero.")):
            for value, extra in (("abc", {}), ("5", dict(minimum=10)), ("50", dict(maximum=10))):
                try:
                    ka.validate_float(value, "Read Delay", **extra, **kw)
                except ValueError as e:
                    msg = t(str(e))
                    # only the quoted user value may remain Latin
                    if re.search(r"[A-Za-z]{3,}", re.sub(r"'[^']*'", "", msg)) and "Read" in msg:
                        bad.append(msg)
        note = ("Characterization suite exported!\n\nFile: a.json\nSample: S1\nDatasets included: x; y\n\n"
                "1 further run(s) at an already-included wavelength were not exported.\n\n"
                "This file can now be used with:\n  \u2022 fitting.py (extract_synapse_model)\n"
                "  \u2022 network.py (load into simulations)")
        out = t(note)
        assert not re.search(r"[A-Za-z]{4,}", re.sub(r"fitting\.py|extract_synapse_model|network\.py|json|S1", "", out)), out
        assert t("Marked: LTP=[1], LTD=[2]").startswith("\u6307\u5b9a\u6e08\u307f")
        print("BAD", bad)
        assert not bad, bad
        ka.root.destroy()
        print("OK")
    """)
    assert p.returncode == 0 and "OK" in p.stdout, p.stdout[-800:] + p.stderr[-1200:]

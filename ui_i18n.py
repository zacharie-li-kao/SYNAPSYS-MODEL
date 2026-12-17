"""Display-language layer for the characterisation GUI (keithley_analyser.py).

LANG comes from the environment variable SYNAPSYS_LANG ("en" default, "ja"). When
the GUI runs as a program and the variable is unset, the language last used there
applies (`load_saved_language`); importing the module never reads that file.
`install()` patches the toolkits in place, BEFORE keithley_analyser creates any
widget or binds `from tkinter import messagebox` / `asksaveasfilename`, so every
text that reaches the screen is translated at the display boundary and the
program logic never sees Japanese. In English `tr` returns its argument. Each
patched widget keeps its English source, so `set_language` can switch the open
window in place:

* CTk label/button/checkbox/radio/switch: `text=` in __init__ and configure().
* CTkComboBox: the dropdown and entry SHOW Japanese, but get(), set(), cget('values'),
  the `command` callback and a bound `variable=` StringVar all stay English. The
  code compares combo values with English strings and maps the English labels to
  engine modes (`SYNAPSE_MODE_BY_LABEL`); that must never change.
* CTkTextbox.insert, tkinter Label/Button text, Listbox.insert, wm_title.
* tkinter.messagebox show*/ask* and filedialog (title, message, filetype names).
  Patching the module attributes before keithley_analyser does its
  `from ... import name` is the robust route: the names it binds are already the
  wrapped functions, and late `from tkinter import messagebox` (gui_errors) sees
  the patched module object anyway.
* matplotlib: Text.set_text (axis labels, titles, ax.text, annotate, legend
  entries, tick labels). Japanese glyphs come from a fallback font, so the
  English look of the plots is unchanged.

`tr(s)`: exact dictionary lookup, then ordered regex templates (EN f-string with
`{}` for each substituted value -> JA with `{1}`, `{2}`...). Anything unmatched
is returned unchanged. With SYNAPSYS_I18N_REPORT=1 each top-level miss is
appended (deduplicated) to ./i18n_missing.txt.
"""

import os
import re

LANG = os.environ.get("SYNAPSYS_LANG", "en").strip().lower() or "en"
if LANG not in ("en", "ja"):
    raise ValueError(f"SYNAPSYS_LANG must be 'en' or 'ja', got {LANG!r}")

LANGUAGES = {"English": "en", "日本語": "ja"}
LANG_FILE = os.path.join(os.path.expanduser("~"), ".synapsys_language")


def load_saved_language():
    """Adopt the language saved by the last run, unless SYNAPSYS_LANG is set."""
    global LANG
    if "SYNAPSYS_LANG" in os.environ or not os.path.exists(LANG_FILE):
        return
    with open(LANG_FILE, encoding="utf-8", errors="replace") as fh:
        saved = fh.read().strip()
    if saved in LANGUAGES.values():
        LANG = saved
    else:
        print(f"⚠️  Ignoring unknown language {saved!r} in {LANG_FILE}")


def save_language():
    """Remember the current language for the next start."""
    try:
        with open(LANG_FILE, "w", encoding="utf-8") as fh:
            fh.write(LANG)
    except OSError as e:
        print(f"⚠️  Language choice not saved: {e}")


REPORT = os.environ.get("SYNAPSYS_I18N_REPORT") == "1"
REPORT_FILE = "i18n_missing.txt"

_installed = False
_seen_missing = set()
_templates = None            # list of (compiled regex, ja_template), longest literal first
_exact = None
_identity = None

_PLACEHOLDER = re.compile(r"\{\}")
_NUMBERED = re.compile(r"\{(\d+)\}")
_HAS_WORDS = re.compile(r"[A-Za-z]{3,}")
_HAS_CJK = re.compile(r"[぀-ヿ一-鿿]")


def _load():
    global _templates, _exact, _identity
    if _templates is not None:
        return
    import ui_strings_ja as S
    _exact = S.EXACT
    _identity = S.IDENTITY
    built = []
    for key, ja in S.TEMPLATES.items():
        parts = _PLACEHOLDER.split(key)
        pattern = "^" + "(.*?)".join(re.escape(p) for p in parts) + "$"
        built.append((sum(len(p) for p in parts), re.compile(pattern, re.DOTALL), ja))
    built.sort(key=lambda t: -t[0])
    _templates = [(rx, ja) for _, rx, ja in built]


def _lookup(s, lines=True):
    """Translation of s, or None. Exact, trimmed core, templates, then (lines=True) line by line.

    The line-wise fallback is for messages the code assembles from optional parts
    (the suite-export note block, metric listings); a line without an entry is
    recorded as missing and left in English."""
    hit = _exact.get(s)
    if hit is not None:
        return hit
    core = s.strip()
    if core and core != s:
        hit = _exact.get(core)
        if hit is not None:
            i = s.index(core)
            return s[:i] + hit + s[i + len(core):]
    for rx, ja in _templates:
        m = rx.match(s)
        if m:
            groups = m.groups()
            return _NUMBERED.sub(lambda g: _translate_inner(groups[int(g.group(1)) - 1]), ja)
    if lines and "\n" in s:
        parts = s.split("\n")
        done = [_lookup(p, lines=False) for p in parts]
        if any(d is not None for d in done):
            for p, d in zip(parts, done):
                if d is None:
                    _maybe_report(p)
            return "\n".join(p if d is None else d for p, d in zip(parts, done))
    return None


def _translate_inner(s):
    hit = _lookup(s)
    return s if hit is None else hit


def has_translation(s):
    """True if s has a Japanese entry (exact, trimmed or template). For the coverage test."""
    _load()
    return s in _identity or _lookup(s, lines=False) is not None


def _record_missing(s):
    if s in _seen_missing:
        return
    _seen_missing.add(s)
    with open(REPORT_FILE, "a", encoding="utf-8") as fh:
        fh.write(repr(s) + "\n")


def _maybe_report(s):
    if REPORT and _HAS_WORDS.search(s) and not _HAS_CJK.search(s) and s not in _identity:
        _record_missing(s)


def tr(s):
    """Display translation of s (non-strings and unmatched strings pass through)."""
    if LANG != "ja" or not isinstance(s, str) or not s:
        return s
    _load()
    hit = _lookup(s)
    if hit is not None:
        return hit
    _maybe_report(s)
    return s


# --------------------------------------------------------------------------
# Patching
# --------------------------------------------------------------------------

JA_FONTS_MPL = ["Yu Gothic", "Meiryo", "MS Gothic"]


def _wrap_text_kw(cls, init=True, configure=True, key="text"):
    """Translate kwargs[key] in cls.__init__ and cls.configure (patched in place)."""
    if init:
        o_init = cls.__init__

        def __init__(self, *a, **k):
            if isinstance(k.get(key), str):
                self._i18n_text = k[key]
                k[key] = tr(k[key])
            o_init(self, *a, **k)
        cls.__init__ = __init__
    if configure:
        o_conf = cls.configure

        def configure_(self, *a, **k):
            if isinstance(k.get(key), str):
                self._i18n_text = k[key]
                k[key] = tr(k[key])
            return o_conf(self, *a, **k)
        cls.configure = configure_
        if getattr(cls, "config", None) is o_conf:
            cls.config = configure_


_CTK_TEXT = ("CTkLabel", "CTkButton", "CTkCheckBox", "CTkRadioButton", "CTkSwitch")


def _patch_ctk(ctk, tk):
    for name in _CTK_TEXT:
        _wrap_text_kw(getattr(ctk, name))

    o_insert, o_delete = ctk.CTkTextbox.insert, ctk.CTkTextbox.delete

    def insert(self, index, text, tags=None):
        self.__dict__.setdefault("_i18n_log", []).append((index, text, tags))
        return o_insert(self, index, tr(text), tags)

    def delete(self, index1, index2=None):
        if index1 in ("0.0", "1.0") and index2 == "end":
            self._i18n_log = []
        return o_delete(self, index1, index2)
    ctk.CTkTextbox.insert, ctk.CTkTextbox.delete = insert, delete

    _patch_combobox(ctk.CTkComboBox, tk)


def _patch_combobox(cls, tk):
    o_init, o_conf, o_set, o_get, o_cget = cls.__init__, cls.configure, cls.set, cls.get, cls.cget

    def _show(self, values):
        """Remember the English values, return the Japanese ones for display."""
        en = list(values)
        shown = [tr(v) for v in en]
        self._i18n_en = en
        self._i18n_ja2en = {j: e for j, e in zip(shown, en)}
        return shown

    def _en(self, text):
        return self._i18n_ja2en.get(text, text)

    def _wrap_cmd(self, cmd):
        if not callable(cmd):
            return cmd
        return lambda shown: cmd(_en(self, shown))

    def __init__(self, *a, **k):
        self._i18n_en = []
        self._i18n_ja2en = {}
        if k.get("values") is not None:
            k["values"] = _show(self, k["values"])
        if "command" in k:
            k["command"] = _wrap_cmd(self, k["command"])
        user_var = k.pop("variable", None)
        if user_var is not None:
            # The code reads this StringVar and compares it with English labels,
            # so it keeps English; the widget gets a private display variable.
            shown_var = tk.StringVar(master=user_var._root, value=tr(user_var.get()))
            k["variable"] = shown_var
        o_init(self, *a, **k)
        if user_var is not None:
            def to_en(*_):
                en = _en(self, shown_var.get())
                if user_var.get() != en:
                    user_var.set(en)

            def to_shown(*_):
                sh = tr(user_var.get())
                if shown_var.get() != sh:
                    shown_var.set(sh)
            shown_var.trace_add("write", to_en)
            user_var.trace_add("write", to_shown)
            self._i18n_vars = (user_var, shown_var)

    def configure(self, *a, **k):
        if k.get("values") is not None:
            k["values"] = _show(self, k["values"])
        if "command" in k:
            k["command"] = _wrap_cmd(self, k["command"])
        return o_conf(self, *a, **k)

    def set_(self, value):
        return o_set(self, tr(value))

    def get(self):
        return _en(self, o_get(self))

    def cget(self, name):
        if name == "values":
            return list(self._i18n_en)
        return o_cget(self, name)

    cls.__init__, cls.configure, cls.set, cls.get, cls.cget = __init__, configure, set_, get, cget


def _patch_tk(tk):
    import tkinter.messagebox as mb
    import tkinter.filedialog as fd

    for name in ("showinfo", "showwarning", "showerror", "askquestion", "askokcancel",
                 "askyesno", "askyesnocancel", "askretrycancel"):
        orig = getattr(mb, name)

        def make(orig):
            def wrapped(title=None, message=None, **options):
                return orig(tr(title), tr(message), **options)
            return wrapped
        setattr(mb, name, make(orig))

    for name in ("asksaveasfilename", "askopenfilename", "askopenfilenames",
                 "askdirectory", "asksaveasfile", "askopenfile"):
        orig = getattr(fd, name, None)
        if orig is None:
            continue

        def make_fd(orig):
            def wrapped(*a, **options):
                if isinstance(options.get("title"), str):
                    options["title"] = tr(options["title"])
                if options.get("filetypes"):
                    options["filetypes"] = [(tr(d), p) for d, p in options["filetypes"]]
                return orig(*a, **options)
            return wrapped
        setattr(fd, name, make_fd(orig))

    # Plain tkinter widgets (the export dialog) and window titles.
    _wrap_text_kw(tk.Label, configure=False)
    _wrap_text_kw(tk.Button, configure=False)
    o_cfg = tk.Misc._configure

    def _configure(self, cmd, cnf, kw):
        if isinstance(kw.get("text"), str):
            kw = dict(kw, text=tr(kw["text"]))
        return o_cfg(self, cmd, cnf, kw)
    tk.Misc._configure = _configure

    o_title = tk.Wm.wm_title

    def wm_title(self, string=None):
        return o_title(self, tr(string))
    tk.Wm.wm_title = tk.Wm.title = wm_title

    o_lb = tk.Listbox.insert

    def lb_insert(self, index, *elements):
        return o_lb(self, index, *[tr(e) for e in elements])
    tk.Listbox.insert = lb_insert


def _patch_matplotlib():
    import matplotlib
    import matplotlib.text as mtext

    o_set_text = mtext.Text.set_text

    def set_text(self, s):
        # Drawing sets each text to itself; that must not replace the English source.
        if s != getattr(self, "_text", None):
            self._i18n_text = s
        return o_set_text(self, tr(s) if isinstance(s, str) else s)
    mtext.Text.set_text = set_text

    matplotlib.rcParams["font.family"] = ["DejaVu Sans"] + _ja_fonts()


def _ja_fonts():
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in JA_FONTS_MPL if f in have]


def _require_ja_font():
    if not _ja_fonts():
        # Every kana/kanji would render as an empty box.
        raise RuntimeError(f"None of {JA_FONTS_MPL} is installed; install a Japanese font "
                           "(Yu Gothic, Meiryo or MS Gothic) to use the Japanese interface.")


def _walk(widget):
    yield widget
    for child in widget.winfo_children():
        yield from _walk(child)


def set_language(lang, root, figures=()):
    """Switch the open window to `lang`, in place: nothing is rebuilt, so every
    setting, measurement and plot stays."""
    global LANG
    import customtkinter as ctk
    from matplotlib.text import Text
    if lang not in LANGUAGES.values():
        raise ValueError(f"language must be one of {list(LANGUAGES.values())}, got {lang!r}")
    if lang == "ja":
        _require_ja_font()
    widgets = list(_walk(root))
    # English values and untouched logs, read BEFORE the language changes.
    combos = [(w, w.get()) for w in widgets if isinstance(w, ctk.CTkComboBox) and w._i18n_en]
    logs = [w for w in widgets if isinstance(w, ctk.CTkTextbox) and getattr(w, "_i18n_log", None)
            and w.get("1.0", "end-1c") == "".join(tr(t) for _, t, _ in w._i18n_log)]
    LANG = lang
    text_classes = tuple(getattr(ctk, name) for name in _CTK_TEXT)
    for w in widgets:
        if isinstance(w, text_classes) and hasattr(w, "_i18n_text"):
            w.configure(text=w._i18n_text)
    for w, value in combos:
        w.configure(values=w._i18n_en)
        w.set(value)
    for w in logs:
        pieces = w._i18n_log
        w.delete("1.0", "end")
        for piece in pieces:
            w.insert(*piece)
    for fig in figures:
        for t in fig.findobj(Text):
            t.set_text(getattr(t, "_i18n_text", t.get_text()))
        fig.canvas.draw_idle()


def install():
    """Install the translation layer (once)."""
    global _installed
    if _installed:
        return
    if LANG == "ja":
        _require_ja_font()
    import tkinter as tk
    import customtkinter as ctk
    _patch_tk(tk)
    _patch_ctk(ctk, tk)
    _patch_matplotlib()
    _installed = True

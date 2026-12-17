"""Language selector of the characterisation GUI: one program, two languages."""

import keithley_analyser as ka
import ui_i18n


def test_saved_language_round_trip(monkeypatch, tmp_path):
    monkeypatch.delenv("SYNAPSYS_LANG", raising=False)
    monkeypatch.setattr(ui_i18n, "LANG_FILE", str(tmp_path / "lang"))
    monkeypatch.setattr(ui_i18n, "LANG", "ja")
    ui_i18n.save_language()
    ui_i18n.LANG = "en"
    ui_i18n.load_saved_language()
    assert ui_i18n.LANG == "ja"

    (tmp_path / "lang").write_text("xx", encoding="utf-8")
    ui_i18n.LANG = "en"
    ui_i18n.load_saved_language()
    assert ui_i18n.LANG == "en"


def _screen():
    """Everything shown: widget texts, combo displays, the log and the plot."""
    import customtkinter as ctk
    from matplotlib.text import Text
    out = []
    for w in ui_i18n._walk(ka.root):
        if isinstance(w, ctk.CTkComboBox):
            out.append(w._entry.get())
        elif isinstance(w, (ctk.CTkLabel, ctk.CTkButton, ctk.CTkCheckBox)):
            out.append(w.cget("text"))
    out.append(ka.params_text.get("1.0", "end"))
    return out + [t.get_text() for t in ka.fig.findobj(Text)]


def test_switching_in_place_keeps_everything_and_is_reversible(monkeypatch, tmp_path):
    monkeypatch.setattr(ui_i18n, "LANG_FILE", str(tmp_path / "lang"))
    ka.params_text.insert("end", "Retention Results\n")
    ka.stim_level_entry.delete(0, "end")
    ka.stim_level_entry.insert(0, "4.2")
    ka.synapse_submode.set("Cycle")
    ka.compliance.set("10µA")
    ka.fig.canvas.draw()          # fills the tick labels
    before = _screen()
    try:
        ka.switch_language("日本語")
        ka.fig.canvas.draw()      # drawing must not lose the English source
        japanese = _screen()
        assert sum(a != b for a, b in zip(before, japanese)) > 100
        assert "Retention Results" not in ka.params_text.get("1.0", "end")
        # Logic still sees English, and typed values are untouched.
        assert ka.synapse_submode.get() == "Cycle" and ka.compliance.get() == "10µA"
        assert ka.stim_level_entry.get() == "4.2"
        assert (tmp_path / "lang").read_text(encoding="utf-8") == "ja"
    finally:
        ka.switch_language("English")
    assert _screen() == before

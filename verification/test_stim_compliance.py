"""The stim channel has its own current limit.

A light source on the stim channel was limited by the device compliance: at
1 uA the LED driver never reached its voltage and the light stayed off.
"""

import re

import pytest

import keithley_analyser as ka
import synapse_engine as se
from fake_instrument import FakeKeithley

READ, STIM = 1e-7, 0.1
BASE = dict(mode="visual", stim_drive_type="V", stim_level=5.0, stim_width_ms=5.0,
            stim_period_ms=100.0, n_pulses=2, read_voltage=0.1, read_delay_ms=2.0,
            read_settle_delay_ms=1.0, read_width_ms=10.0, compliance_A=READ, nplc=0.1,
            measure_avg=1, settle_ms=5, line_freq_hz=50, max_voltage=200.0,
            light_pulse_voltage=5.0, pulse_width_ms=50.0, pulse_period_ms=100.0,
            sample_interval_ms=10.0)


def _standard(p):
    inst = FakeKeithley(model="2636A")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(se, "supports_lua_execution", lambda inst: False)
        if p["mode"] == "stdp":
            se.measure_stdp(inst, "smua", "smub", p, [20.0])
        else:
            se.pulse_read_sequence(inst, "smua", "smub", p)
    return "\n".join(map(str, inst.writes))


PATHS = {
    "pulse_read_lua": lambda p: se.generate_pulse_read_lua_script("smua", "smub", p),
    "pulse_read_standard": _standard,
    "visual": lambda p: se.generate_visual_synapse_lua_script("smua", "smub", p),
    "visual_continuous": lambda p: se.generate_visual_continuous_lua_script("smua", "smub", p),
    "stdp_lua": lambda p: se.generate_stdp_lua_script("smua", "smub", p, 20.0),
    "stdp_standard": lambda p: _standard(dict(p, mode="stdp")),
    "cycle_dual": lambda p: se.generate_cycle_lua_script(
        dict(p, topology="dual", write_ch="smua", read_ch="smub"), None, 1, 0, 0)[0],
}


def _limits(text, ch):
    return {float(v) for v in re.findall(rf"{ch}\.source\.limiti = (\S+)", text)}


@pytest.mark.parametrize("path", PATHS)
def test_stim_limit_is_separate_from_the_device_limit(path):
    text = PATHS[path](dict(BASE, stim_compliance_A=STIM))
    assert _limits(text, "smua") == {STIM}
    assert _limits(text, "smub") == {READ}
    # Without the key, the device compliance protects both channels.
    assert _limits(PATHS[path](dict(BASE)), "smua") == {READ}


def test_single_channel_cycle_keeps_the_device_limit():
    cfg = dict(BASE, stim_compliance_A=STIM, topology="single", write_ch="smua", read_ch="smua")
    assert _limits(se.generate_cycle_lua_script(cfg, None, 1, 0, 0)[0], "smua") == {READ}


@pytest.mark.parametrize("bad", [0, -1e-3, float("nan"), float("inf")])
def test_invalid_stim_limit_is_refused(bad):
    with pytest.raises(ValueError, match="stim_compliance_A"):
        se.stim_compliance(dict(BASE, stim_compliance_A=bad))


def test_gui_default_does_not_follow_the_device_compliance(monkeypatch):
    assert ka.get_compliance_value(ka.stim_compliance.get()) == pytest.approx(0.1)
    seen = {}
    monkeypatch.setattr(ka.compliance, "get", lambda: "100nA")
    monkeypatch.setattr(ka.synapse_mode_selection, "get", lambda: "Electrical")
    monkeypatch.setattr(ka.simulate_var, "get", lambda: 1)
    monkeypatch.setattr(se, "simulate_pulse_read", lambda p: seen.update(p) or 1 / 0)
    monkeypatch.setattr(ka.messagebox, "showerror", lambda *a, **k: None)
    ka.run_synapse_mode()
    assert seen["stim_compliance_A"] == pytest.approx(0.1)
    assert seen["compliance_A"] == pytest.approx(1e-7)


def test_voltage_warning_starts_above_5_v(monkeypatch):
    asked = []
    monkeypatch.setattr(se.messagebox, "askyesno", lambda *a, **k: asked.append(a) or False)
    assert se.safety_check(5.0) is True and not asked
    assert se.safety_check(5.1) is False and asked

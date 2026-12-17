# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['keithley_analyser.py'],
    pathex=[],
    binaries=[],
    datas=[('logo.png', '.')],
    hiddenimports=['pyvisa_py'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['Cython',
              # Present in the global Python, unused by this GUI.
              'pandas', 'torch', 'numba', 'pyarrow', 'IPython', 'ipykernel', 'jedi',
              'pytest', 'PySide6', 'openpyxl', 'lxml', 'sqlalchemy', 'sympy', 'networkx',
              'botocore', 'fsspec', 'paramiko', 'aiohttp', 'pythonnet', 'zmq'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='keithley_analyser',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['voiced_app.py'],
    pathex=[],
    binaries=[],
    datas=[('frontend', 'frontend'), ('model', 'model'), ('security', 'security'), ('dashboard', 'dashboard'), ('dataset', 'dataset'), ('dataset_augmented', 'dataset_augmented'), ('evaluation', 'evaluation'), ('robustness', 'robustness')],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='VOICED',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='VOICED',
)

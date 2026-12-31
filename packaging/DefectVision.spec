# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

root = Path(SPECPATH).resolve().parent
a = Analysis(
    [str(root / "packaging" / "portable_launcher.py")],
    pathex=[str(root)],
    binaries=collect_dynamic_libs("onnxruntime"),
    datas=[(str(root / "src/service/static"), "src/service/static")]
          + collect_data_files("onnxruntime"),
    hiddenimports=collect_submodules("uvicorn")
        + ["sqlalchemy.dialects.sqlite.pysqlite", "onnxruntime"],
    hookspath=[],
    excludes=["PyQt5", "PyQt6", "PySide2", "PySide6", "torch", "tensorflow"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="DefectVision",
    debug=False,
    strip=False,
    upx=False,
    console=False,
)
coll = COLLECT(
    exe, a.binaries, a.datas,
    strip=False, upx=False, name="DefectVision",
)

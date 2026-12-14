import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from src import i18n
from src.i18n import STRINGS, tr


def test_key_parity():
    en = set(STRINGS["en"])
    for code in ("fr", "es"):
        assert set(STRINGS[code]) == en, (code, en ^ set(STRINGS[code]))


def test_placeholders_match():
    import re
    ph = lambda s: sorted(re.findall(r"\{(\w+)\}", s))  # noqa: E731
    for code in ("fr", "es"):
        for k, v in STRINGS[code].items():
            assert ph(v) == ph(STRINGS["en"][k]), (code, k)


def test_fallback_and_set_lang():
    i18n.set_lang("fr")
    assert tr("btn.start") == "Démarrer"
    i18n.set_lang("xx")
    assert i18n.get_lang() == "en" and tr("btn.start") == "Start"
    assert tr("no.such.key") == "no.such.key"


def test_gui_switch(tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path))
    from src.gui import MainWindow
    import time
    app = QApplication.instance() or QApplication([])
    w = MainWindow(lang="en")
    t0 = time.time()
    while w.hw is None:   # background hardware detection (O5); status says "Detecting..." until then
        app.processEvents()
        time.sleep(0.01)
        assert time.time() - t0 < 60
    assert w.btn_start.text() == "Start"
    w.lang_cb.setCurrentIndex(w.lang_cb.findData("es"))
    assert w.btn_start.text() == "Iniciar" and w.g_in.title() == "Entrada"
    assert "Elige" in w.status.text()
    w.lang_cb.setCurrentIndex(w.lang_cb.findData("en"))
    assert w.btn_start.text() == "Start"


def test_engine_error_str_stays_english():
    from src.upscaler_engine import EngineError
    e = EngineError("encode failed", "err.encode_failed", detail="boom")
    assert str(e) == "encode failed: boom" and e.key == "err.encode_failed"
    assert str(EngineError("no video stream")) == "no video stream"


def test_engine_error_keys_exist():
    import re
    from pathlib import Path
    src = (Path(__file__).parent.parent / "src" / "upscaler_engine.py").read_text(encoding="utf-8")
    keys = set(re.findall(r'"(err\.[a-z_]+)"', src))
    assert len(keys) >= 11
    for code in STRINGS:
        assert keys <= set(STRINGS[code]), (code, keys - set(STRINGS[code]))


def test_gui_engine_error_and_notice_translate(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QMessageBox
    QSettings.setDefaultFormat(QSettings.IniFormat)
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path))
    from src.gui import MainWindow
    from src.upscaler_engine import EngineError
    QApplication.instance() or QApplication([])
    shown = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a: shown.append(a[2]))
    w = MainWindow(lang="fr")
    e = EngineError("out of GPU memory even at tile 64", "err.oom", tile=64)
    w.on_failed(e.message, e.key, e.params, e.detail)
    assert "Mémoire GPU" in shown[-1] and "64" in shown[-1]
    w.lang_cb.setCurrentIndex(w.lang_cb.findData("es"))
    e = EngineError("encode failed", "err.encode_failed", detail="raw ffmpeg text")
    w.on_failed(e.message, e.key, e.params, e.detail)
    assert shown[-1] == "Falló la codificación: raw ffmpeg text"
    w.on_failed("RuntimeError: x", "", {}, "")
    assert shown[-1] == "RuntimeError: x"
    # OOM notice follows language switches
    w.on_engine_event("err.oom_retry", {"old": 300, "new": 150})
    assert "mosaico 300" in w.status.text()
    w.lang_cb.setCurrentIndex(w.lang_cb.findData("fr"))
    assert "tuiles 300" in w.status.text()

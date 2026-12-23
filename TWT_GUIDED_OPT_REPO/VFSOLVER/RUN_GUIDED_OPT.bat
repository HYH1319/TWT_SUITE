@echo off
cd /d "%~dp0"
python "PYQT_NOLine__GUIDED_OPT_VCBEAM_GUI.py"
if errorlevel 1 pause

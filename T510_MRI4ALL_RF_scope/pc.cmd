@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not defined T510_PYTHON if exist ".venv\Scripts\python.exe" set "T510_PYTHON=%CD%\.venv\Scripts\python.exe"
if not defined T510_PYTHON if exist "..\..\work\mri4all_group_plot\matplotlib\__init__.py" if exist "%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" (
    set "T510_PYTHON=%USERPROFILE%\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
    set "PYTHONPATH=%CD%;%CD%\..\..\work\mri4all_group_deps;%CD%\..\..\work\mri4all_group_plot;%PYTHONPATH%"
)
if defined T510_PYTHON (
    "%T510_PYTHON%" -B %*
) else (
    where python.exe >nul 2>nul
    if errorlevel 1 (
        py -3 -B %*
    ) else (
        python -B %*
    )
)
set "result=%ERRORLEVEL%"
popd
exit /b %result%

@echo off
call "%~dp0pc.cmd" bench/run_mri_sequence.py %*
exit /b %errorlevel%

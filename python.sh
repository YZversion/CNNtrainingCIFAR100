#!/usr/bin/env bash
# Wrapper so you can type `./python.sh script.py` or `./python.sh -m jupyter notebook`
# from any bash terminal on this machine.
PYEXE="/c/Program Files/WindowsApps/PythonSoftwareFoundation.Python.3.11_3.11.2544.0_x64__qbz5n2kfra8p0/python3.11.exe"
"$PYEXE" "$@"

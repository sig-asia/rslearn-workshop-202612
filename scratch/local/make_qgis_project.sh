#!/usr/bin/env bash
# Runs make_qgis_project.py with the Python, GDAL and PyQGIS bundled in QGIS.app.
# Usage (from this folder): ./make_qgis_project.sh <window group> <output prefix> '<image date label>'
set -euo pipefail

QGIS_RESOURCES=/Applications/QGIS.app/Contents/Resources
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$SCRIPT_DIR"
PYTHONHOME=$QGIS_RESOURCES \
PYTHONPATH=$QGIS_RESOURCES/python3.12:$QGIS_RESOURCES/python3.12/lib-dynload:$QGIS_RESOURCES/python3.12/site-packages:$QGIS_RESOURCES/qgis/python \
PROJ_DATA=$QGIS_RESOURCES/qgis/proj \
GTIFF_SRS_SOURCE=EPSG \
QT_QPA_PLATFORM=offscreen \
    /Applications/QGIS.app/Contents/MacOS/python3.12 make_qgis_project.py "$@" 2>&1 \
    | grep -v '^qt\.\|propagateSizeHints'

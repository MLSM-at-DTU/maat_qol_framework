"""
maat.config
-----------
This module contains configuration constants for MAAT.
All values are intended to be imported and used throughout the codebase.
"""

from pathlib import Path
# Path where the directory is located
CODE_PATH = Path(__file__).resolve().parent.parent

# Path to the data directory locally and in the O-drive
DATA_LOCATION_LOCAL = ""
DATA_LOCATION_O_DRIVE = ""

# Projection strings for geographic coordinates
CRS_25832 = 'epsg:25832' # ETRS89 / UTM zone 32N
CRS_4326 = 'epsg:4326' # WGS 84
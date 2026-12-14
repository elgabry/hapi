import os
import sys

# netCDF4 and h5py bundle different HDF5 runtimes; whichever initializes first
# wins the process. If any test touches h5py first (test_gerd_scientific_inputs
# writes an .h5), every later netCDF4 open in the SAME process fails with
# "NetCDF: HDF error" -- which broke the GRACE granule tests depending on suite
# order. Initializing netCDF4 first is compatible with later h5py use (verified
# both orders empirically, 2026-11-08), so claim the HDF5 runtime here, before
# any test module imports h5py.
try:
    import netCDF4  # noqa: F401
except ImportError:
    pass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

#!/usr/bin/env python
# ============================================================================
# 00b_inspect_cross_sites.py - confirm shapes/vars in the cross-site files
# ============================================================================
# We only need to verify the NON-Drang-Drung files here, because the cross-site
# physics script reads vel/N/head/zs/zb/moulin/waterinput from each and assumes
# (time, vertices) orientation. This prints exactly what's present so the
# loader can be patched against reality (not assumptions).
#
# Run from project root:
#   python 00b_inspect_cross_sites.py
# ============================================================================
import numpy as np
import h5py
import scipy.io as sio
from pathlib import Path

DATA_DIR = Path('data')
FILES = [
    'Helheim_big_seasonal_bigmelt_for_Mash.mat',
    'Helheim_big_seasonal_firn_for_Mash.mat',
    'Helheim_big_seasonal_low_for_Mash.mat',
    'Helheim_11points_pump_heal_for_Mash.mat',
    'Thwaites_11points_for_Mash.mat',
    'NW_IS_MERRA2_for_Mash.mat',
]
WANT = ['vel', 'vx', 'vy', 'N', 'head', 'zs', 'zb',
        'waterinput', 'moulin', 'time', 'x', 'y']


def stats(name, a):
    a = np.asarray(a)
    if a.dtype.kind not in 'fiu':            # non-numeric
        print(f"    {name:12s} shape={a.shape}  dtype={a.dtype}  (non-numeric)")
        return
    f = a.ravel().astype(np.float64)
    f = f[np.isfinite(f)]
    if f.size == 0:
        print(f"    {name:12s} shape={a.shape}  all NaN"); return
    print(f"    {name:12s} shape={str(a.shape):16s} "
          f"min={f.min():.4g} max={f.max():.4g} mean={f.mean():.4g}")


for fn in FILES:
    fp = DATA_DIR / fn
    print("=" * 80)
    print(f"FILE: {fn}")
    if not fp.exists():
        print("  NOT FOUND - skipped"); continue
    try:
        if h5py.is_hdf5(fp):
            with h5py.File(fp, 'r') as f:
                present = [k for k in f.keys() if k not in ('#refs#', '#subsystem#')]
                print(f"  v7.3 | variables present: {present}")
                for k in WANT:
                    if k in f and isinstance(f[k], h5py.Dataset):
                        if f[k].dtype.kind in ('O', 'V'):
                            print(f"    {k:12s} (refs/complex - skipped)")
                        else:
                            stats(k, f[k][:])
        else:
            m = sio.loadmat(fp)
            present = [k for k in m if not k.startswith('__')]
            print(f"  v7  | variables present: {present}")
            for k in WANT:
                if k in m:
                    stats(k, m[k])
    except Exception as e:
        print(f"  ERROR: {e}")
print("=" * 80)
print("Paste this output back to confirm the cross-site loader.")

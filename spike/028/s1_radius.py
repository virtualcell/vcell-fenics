"""S1: the membrane's x-y radius per bundle segment (mean and max over membrane vertices), from the VTU meshes."""
import sys, glob
import numpy as np
import pyvista as pv
for f in sorted(glob.glob(sys.argv[1] + "/mesh/pm.vtu") + glob.glob(sys.argv[1] + "/seg*/mesh/pm.vtu")):
    m = pv.read(f)
    r = np.linalg.norm(np.asarray(m.points)[:, :2], axis=1)
    R = np.linalg.norm(np.asarray(m.points), axis=1)
    print(f.split("/")[-3], f"rxy max {r.max():.5f}  |x| mean {R.mean():.5f} min {R.min():.5f} max {R.max():.5f}")

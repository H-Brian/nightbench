from copy import copy

import numpy as np
from scipy.spatial import ConvexHull


def visual_model(m):
    # Coarse convex occlusion geometry for each robot link, rendering ONLY.
    v = copy(m)
    j = np.arange(64)
    z = 1.0 - 2.0 * (j + 0.5) / len(j)
    phi = j * 2.399963229728653
    u = np.sqrt(1 - z * z)
    dirs = np.vstack([u * np.cos(phi), u * np.sin(phi), z]).astype(np.float32)
    for i, start in enumerate(v.mesh_vertadr):
        verts = v.mesh_vert[start : start + v.mesh_vertnum[i]]
        pick = np.unique((verts @ dirs).argmax(axis=0))
        hull = ConvexHull(verts[pick])
        idx = pick[hull.simplices]
        a, b, c = verts[idx].transpose(1, 0, 2)
        flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(axis=1) < 0
        idx[flip] = idx[flip, ::-1]
        start = v.mesh_faceadr[i]
        assert len(idx) <= v.mesh_facenum[i]
        v.mesh_facenum[i] = len(idx)
        v.mesh_face[start : start + len(idx)] = idx
        v.mesh_facenormal[start : start + len(idx)] = 0
    v.vis.quality.offsamples = 0
    assert m.mesh_facenum.sum() > 100000
    return v

"""Inspect the original seam midpoints from six orthographic directions."""
import json
import numpy as np
import trimesh

from scripts.phase2_geometry import OUT, SOURCE, prepare_scene, save


def visible_views(point, triangles):
    edges_a = triangles[:,1]-triangles[:,0]
    edges_b = triangles[:,2]-triangles[:,0]
    visible = []
    for index,axis in enumerate(np.eye(3)):
        for sign in (-1,1):
            direction = sign*axis
            origin = point - direction*400
            h = np.cross(direction,edges_b)
            determinant = (edges_a*h).sum(1)
            valid = np.abs(determinant)>1e-10
            inv = np.divide(1.,determinant,out=np.zeros_like(determinant),where=valid)
            s = origin-triangles[:,0]
            u = inv*(s*h).sum(1)
            q = np.cross(s,edges_a)
            v = inv*(q@direction)
            distance = inv*(edges_b*q).sum(1)
            hits = distance[valid & (u>=-1e-9) & (v>=-1e-9) & (u+v<=1+1e-9) & (distance>0)]
            if len(hits) and abs(min(hits)-400)<.01:
                visible.append(("+" if sign>0 else "-")+"XYZ"[index])
    return visible


if __name__ == "__main__":
    report = json.loads((OUT/"self_intersection_analysis.json").read_text())
    scene = prepare_scene(trimesh.load_scene(SOURCE,process=False),scale=1000)
    triangles = np.concatenate([m.triangles for m in scene.geometry.values()])
    for rows in report["source"].values():
        for row in rows:
            visible = visible_views(np.array(row["location_mm"]),triangles)
            row["visible_probe_directions"] = visible
            row["visible_surface_effect"] = ("seam midpoint visible in sampled views" if visible else
                                             "midpoint occluded in six orthographic views")
            row["deformation_stability"] = "Intersection fails the topology gate; local numerical instability was not observed independently"
    report["visibility_method"] = "First opaque triangle hit within 0.01 mm of intersection midpoint, six axial views; lens transparency excluded."
    save("self_intersection_analysis",report)

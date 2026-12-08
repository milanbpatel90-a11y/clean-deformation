from mesh76 import *
import sys, platform, datetime
from scipy.spatial import cKDTree

def roundtrip(path,parts):
    scene=trimesh.load(path,force='scene',process=False);result={}
    for n,m in parts.items():
        transform,g=scene.graph[n];r=scene.geometry[g];x=trimesh.transform_points(r.vertices,transform)*1000
        err=float(cKDTree(x).query(m.vertices)[0].max());back=float(cKDTree(m.vertices).query(x)[0].max());result[n]={'vertices':len(r.vertices),'triangles':len(r.faces),'max_roundtrip_vertex_error_mm':max(err,back),'watertight':bool(r.is_watertight)}
        assert len(r.faces)==len(m.faces) and len(r.vertices)==len(m.vertices) and max(err,back)<.0001
    assert len(scene.geometry)==len(parts)
    return result

def main(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True);a=Asset(root/'templates/round_acetate.glb');assert sha(a.path)=='9947bb1e19395b76d3039fab066d8fedad592f28221c5936eca5130bd06c473b'
    targets=json.loads((root/'targets.json').read_text());assert targets['targets']==TARGET and targets['physical_ground_truth'] is False
    old={n:mesh(v,f) for n,(v,f,_) in a.mesh.items() if n!='Frame'};before=validate(old);parts,mats,pivots,curves,details,seats=build(a);after=validate(parts)
    path=out/'Jigu_V76_Catalog_Diagnostic.glb';export(a,parts,mats,pivots,path);rt=roundtrip(path,parts)
    report={'version':'7.6.0','source':SOURCE,'source_asset_sha256':sha(a.path),'execution_environment':platform.platform(),'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'targets':targets,'source_template':a.registry(),'dimensions':dimensions(parts,details),'temples':details,'lens_seating':seats,'hinge_helpers_mm':pivots,'centerlines_mm':{k:v.tolist() for k,v in curves.items()},'before':before,'after':after,'roundtrip':rt,'changes':{'hinge_and_temple_root_x_inward_mm':2.5,'hinge_and_temple_root_z_rearward_mm':1.6,'bridge_half_span_mm':9.25,'rim_rebuilt_from_source_lens_polygon':True,'separate_endpiece_replaced_by_integrated_rim':True,'hinge_box_pin_union':True},'production_ready':False,'blockers':['No independently measured product or verified camera geometry','No exact SKU image fitting performed','Missing adjustable nose pads, actual spring hinge mechanism and tortoiseshell texture','Expected attachment contacts not mechanically validated; surface screen misses containment and adjacent-face crossings','Official Khronos validation not executed unless separate validator report supplied','Commercial rights and VTO testing pending'],'diagnostic_glb_sha256':sha(path)}
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps({k:report[k] for k in ['dimensions','temples','changes','production_ready']},indent=2));print('Intra flags',before['intra_component_flags'],after['intra_component_flags']);print('Unexpected cross flags',before['unexpected_cross_component_flags'],after['unexpected_cross_component_flags']);print('Expected contact flags',sum(x['surface_contact_or_intersection_pairs'] for x in after['cross_component_pairs'] if x['expected_attachment_pair']));print('Max GLB roundtrip error',max(x['max_roundtrip_vertex_error_mm'] for x in rt.values()))
if __name__=='__main__':main(*sys.argv[1:3])

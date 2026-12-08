import numpy as np,cv2,pytest
from landmarks72 import landmark,snap_path,match_views,triangulate,bend_landmark

def simple():
    m=np.zeros((200,400),np.uint8);cv2.line(m,(65,75),(330,75),1,15); f=np.zeros_like(m);f[30:120,45:62]=1; legs=m.copy();legs[70:80,58:66]=1
    return m.astype(bool),f.astype(bool),legs.astype(bool),np.array([[x,75.] for x in range(65,331,3)])

def test_contact_tip():
    m,f,l,p=simple();g,q=landmark(p,m,f,l,'oblique');assert g['hinge'] and g['ear_tip'];assert g['physical_length_mm'] is None;assert not g['complete_physical_temple']
def test_reverse():
    m,f,l,p=simple();g,q=landmark(p[::-1],m,f,l,'oblique');assert q[0,0]<q[-1,0]
def test_missing_contact():
    m,f,l,p=simple();f[:]=False;g,q=landmark(p,m,f,l,'side',{'cut_x_px':65});assert g['hinge'] is None and g['ear_tip']
def test_ambiguous_orientation():
    m,f,l,p=simple();f[:]=False;g,q=landmark(p,m,f,l,'oblique');assert q is None and g['hinge'] is None
def test_no_bend_straight():
    m,f,l,p=simple();assert bend_landmark(p,m) is None
def test_snap_near_and_far():
    m=np.zeros((30,40),bool);m[10:15,5:35]=True;p=np.array([[5.5,12.5],[15.5,9.5],[25.5,12.5]]);q,n=snap_path(p,m);assert n==1 and m[int(q[1,1]),int(q[1,0])];p[1,1]=4;assert snap_path(p,m)[0] is None
def desc(i):
    d=[0.]*24
    for j in (i,8+i,16+i):d[j]=1.
    return {'lab_hist':d,'relative_width_profile':[1.]*9}
def item(n,i):return {'region':n,'descriptor':desc(i)}
def test_match_distinct():
    a=[item('a',1),item('b',5)];b=[item('c',5),item('d',1)];r=match_views(a,b);assert r['matches'][0]['oblique_region']=='d' and not r['matches'][0]['verified']
def test_match_ambiguous():
    assert match_views([item('a',1),item('b',1)],[item('c',1),item('d',1)])['matches']==[]
def test_match_missing():
    assert match_views([item('a',1)],[])['status']=='insufficient_two_arm_evidence'
def cam(t):return {'K':[[800,0,320],[0,800,240],[0,0,1]],'R':np.eye(3).tolist(),'t':t,'calibration_verified':True,'units':'mm','undistorted':True}
def test_triangulation():
    c=[cam([0,0,0]),cam([-100,0,0])];r=triangulate([[336,248],[176,248]],c,correspondence_verified=True);assert np.allclose(r['xyz_mm'],[10,5,500],atol=1e-6)
def test_calibration_gate():
    c=cam([0,0,0]);c['calibration_verified']=False
    with pytest.raises(ValueError):triangulate([[0,0],[1,1]],[c,cam([100,0,0])],correspondence_verified=True)
def test_parallax_gate():
    with pytest.raises(ValueError):triangulate([[336,248],[336,248]],[cam([0,0,0]),cam([0,0,0])],correspondence_verified=True)
def test_reprojection_gate():
    with pytest.raises(ValueError):triangulate([[336,248],[176,290]],[cam([0,0,0]),cam([-100,0,0])],correspondence_verified=True)

def test_correspondence_gate():
    with pytest.raises(ValueError,match="correspondence"):triangulate([[336,248],[176,248]],[cam([0,0,0]),cam([-100,0,0])])

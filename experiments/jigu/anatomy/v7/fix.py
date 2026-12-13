from pathlib import Path
import numpy as np,cv2 as c,csv,hashlib
R=Path(__file__).resolve().parent
V=R.parent/'v6'
Q=list(csv.DictReader(open(V/'queue.csv')))
def name(i):return 'real_%06d.png'%i
def read(folder,i):return c.imread(str(V/folder/name(i)),1 if folder=='crops' else 0)
# Local crop pixel vertices, separated by / where hidden by an occluder.
paths={
94:'113 78 120 81 113 105 108 106 107 101',
95:'123 76 140 76 136 83 130 86 125 84 / 141 23 148 20 154 22 155 25',
278:'163 84 166 76 172 73 177 76 178 85 173 102 166 118 159 124 162 104',
302:'62 101 79 80 88 69 98 64 103 68 100 76 89 90 74 102 60 109',
862:'98 80 107 74 110 76 104 91 91 108 84 109 88 99 97 89',
914:'115 80 122 80 124 87 116 105 105 124 100 124 100 117 106 98',
934:'131 76 135 75 134 81 123 105 119 108 121 99',
946:'70 108 83 84 98 65 106 60 112 62 111 72 101 89 84 107 73 113',
974:'182 78 187 76 191 80 190 97 183 116 174 128 167 129 174 110',
994:'70 105 76 77 83 58 90 53 96 56 97 68 91 87 81 106 71 111',
442:'95 71 100 72 98 78 83 109 78 109 80 102',
606:'70 95 75 102 70 118 62 125 58 124 58 120',
290:'184 63 189 66 185 75 161 119 155 117 158 108 175 76',
936:'65 76 67 85 61 111 55 124 49 126 58 104 / 149 70 156 96 159 115 156 124 150 127 145 121 141 100 142 82',
303:'129 80 136 52 144 38 151 34 157 38 157 52 151 76 143 91 137 95 129 94 126 89 / 149 32 177 34 171 56 166 67 157 70 151 68',
915:'134 49 154 50 153 68 147 83 136 94 130 92 128 87 129 69 / 154 53 175 54 173 70 163 83 151 83 154 68 / 144 41 148 34 159 34 173 40 175 46',
935:'139 35 151 37 159 52 161 73 158 84 151 86 144 81 141 62 / 157 39 177 40 185 59 183 66 174 69 166 65',
947:'131 51 153 52 148 70 137 86 129 92 122 92 120 85 / 153 52 172 54 167 72 160 76 149 75 / 132 37 146 28 159 25 168 27 174 33 174 42',
995:'142 38 145 27 152 23 160 26 162 40 / 168 40 171 28 179 24 188 26 193 31 193 41 / 145 49 167 50 166 70 162 80 155 81 150 76 / 170 50 193 51 191 70 186 75 178 75 173 69',
443:'138 46 157 46 157 65 153 78 145 86 139 85 136 77 / 158 46 178 46 175 68 169 76 161 78 157 73',
627:'129 38 144 38 145 56 136 78 128 85 122 83 121 76 / 147 38 168 40 164 64 159 73 150 75 144 70 / 146 27 153 21 161 22 166 28',
563:'78 67 87 46 94 42 103 47 100 59 96 70 / 101 42 109 33 120 31 128 36 133 48 130 64 125 73 115 73 107 61 / 73 83 91 83 84 92 72 96',
675:'118 60 123 55 132 54 139 61 / 132 53 139 47 151 47 160 52 165 60 140 60'
}
def draw(i,v):
 m=np.zeros((160,200),np.uint8)
 if i in paths:
  for part in paths[i].split('/'):
   a=np.array(part.split(),np.int32).reshape(-1,2)
   c.fillPoly(m,[a],1 if v==2 else (10 if v==3 and a[:,0].mean()>100 else 11))
  edge=c.dilate(m,np.ones((3,3),np.uint8))>0
  m[edge&(m==0)]=255
 if i==96:
  for x,y in [(40,110),(164,110)]:c.ellipse(m,(x,y),(7,15),15 if x<100 else -15,0,360,255,-1)
 return m
if __name__=='__main__':
 for f in ['fixed','before','source']:(R/f).mkdir(exist_ok=True)
 log=[];tiles=[]
 for r in sorted(Q,key=lambda r:r['id']):
  if r['status']=='REVIEW':continue
  i=int(r['id'][-6:]);v=int(r['view']);im=read('crops',i);m=draw(i,v);old=read('labels',i)
  assert (int(r['draft_pixels'])==0 or i in paths)
  for folder,z in [('source',im),('before',old),('fixed',m)]:c.imwrite(str(R/folder/name(i)),z)
  fg=(m!=255)&(m>0)
  action='retrace' if i in paths else 'occluded' if i==96 else 'no separate pad visible'
  note='partial under temple' if i in [95,563,675] else 'check exact boundary' if i in paths else 'behind frame, ignore uncertain slivers' if i==96 else 'molded or continuous rim'
  log.append([r['id'],r['split'],v,r['category'],r['status'],action,note,r['draft_pixels'],r['predicted_pixels'],int(fg.sum()),int((old!=m).sum()),r['source_status'],'AI_REVIEW_ONLY'])
  if i in paths:
   im[fg]=im[fg]*.45+[0,0,135];c.putText(im,str(i),(0,14),0,.45,(0,0,220));tiles.append(im)
 assert len(log)==102 and len(tiles)==len(paths)
 with open(R/'corrections.csv','w') as f:
  w=csv.writer(f);w.writerow('id split view category previous_status decision note old_area predicted_area corrected_area changed_pixels historical_status review'.split());w.writerows(log)
 tiles.extend([tiles[0]*0]*(-len(tiles)%6));c.imwrite(str(R/'trace.jpg'),np.vstack([np.hstack(tiles[j:j+6]) for j in range(0,len(tiles),6)]))

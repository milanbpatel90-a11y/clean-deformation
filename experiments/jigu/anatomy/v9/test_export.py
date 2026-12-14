from predict import *
if __name__=='__main__':
 for r in rows:
  if r['split'] not in ('test','val'):continue
  i=int(r['id'][-6:])
  g,m,full=predict([c.imread(str(root.parent/'images'/('real_%06d.jpg'%j))) for j in (i-2,i-1,i)])
  assert np.array_equal(m,read(r['id'],'combined')) and set(np.unique(full))<={0,1},i
 print('All twelve model outputs match')

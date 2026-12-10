"""Builds assets/jacket-deel-mask.png: a precise cutout of the deel in the 1:52 frame.
GrabCut against the sky, then hand-traced keep-outs (face, hands, bow, fiddle, knee armour)
and colour keys (skin, bright strings/ornaments), edge-refined with a guided filter.
  pip install pillow numpy opencv-contrib-python-headless && python3 tools/make-deel-mask.py
"""
import numpy as np, cv2
from PIL import Image
import os
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","assets")+"/"
im=np.array(Image.open(D+"jacket-1-52.webp").convert("RGB")); H,W,_=im.shape
bgr=im[:,:,::-1].copy()
P=lambda pts:np.array(pts,np.int32)
def poly(pts,val=255):
    m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[P(pts)],val); return m
# generous outer body (silhouette incl. feathers) -> GrabCut against the sky
outer=[(560,240),(700,232),(800,200),(900,160),(950,150),(960,215),(1060,230),(1110,200),(1240,250),(1300,290),(1360,350),(1365,480),(1250,500),(1245,666),(760,666),(790,520),(720,450),(620,410),(560,360)]
inner=[(700,330),(800,300),(900,270),(1100,270),(1260,320),(1320,380),(1320,440),(1220,440),(1210,600),(820,600),(820,460),(720,400)]
gc=np.full((H,W),cv2.GC_BGD,np.uint8)
gc[poly(outer)>0]=cv2.GC_PR_BGD
hsv=cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV); V=hsv[:,:,2]
dark=(V<70)
gc[(poly(outer)>0)&dark]=cv2.GC_PR_FGD
gc[(poly(inner)>0)&(V<55)]=cv2.GC_FGD
bm=np.zeros((1,65),np.float64); fm=np.zeros((1,65),np.float64)
cv2.grabCut(bgr,gc,None,bm,fm,6,cv2.GC_INIT_WITH_MASK)
fg=np.where((gc==cv2.GC_FGD)|(gc==cv2.GC_PR_FGD),1.0,0.0).astype(np.float32)
# --- things that are not the deel ---
cut=np.zeros((H,W),np.float32)
def line(p,q,w): 
    m=np.zeros((H,W),np.uint8); cv2.line(m,p,q,255,w,cv2.LINE_AA); return m/255.
def add(m): 
    global cut; cut=np.maximum(cut,m)
add(poly([(955,60),(1085,60),(1085,180),(1075,215),(1060,238),(1040,251),(1010,254),(994,246),(981,226),(969,200),(958,178)])/255.)  # face, beard, neck
add(poly([(946,460),(1150,486),(1150,666),(902,666),(920,620),(938,510)])/255.)    # fiddle body
add(poly([(770,575),(905,575),(905,666),(770,666)])/255.)      # left knee armour
add(poly([(1100,560),(1250,560),(1250,666),(1100,666)])/255.)  # right knee armour
bow=np.zeros((H,W),np.uint8); cv2.polylines(bow,[P([(545,250),(640,296),(700,324),(800,377),(900,432),(1000,478),(1085,514)])],False,255,17,cv2.LINE_AA); add(bow/255.)                              # bow stick + hair
add(line((1298,150),(985,650),30))                              # fiddle neck with medallions
add(line((1170,500),(1105,640),14))                             # bridge / string holder
# skin (hands, face) and saturated teal decoration
h,s,v=hsv[:,:,0].astype(np.float32),hsv[:,:,1]/255.,V/255.
skin=((h<25)|(h>165))&(s>0.18)&(v>0.30)
add(cv2.dilate(skin.astype(np.uint8),np.ones((7,7),np.uint8)).astype(np.float32))
add(poly([(580,258),(650,262),(668,300),(655,335),(625,350),(590,335)])/255.)   # left hand
add(poly([(1215,200),(1290,185),(1300,245),(1270,282),(1240,290),(1215,270)])/255.)  # right hand
add(cv2.dilate(((v>0.55)&(poly(outer)>0)).astype(np.uint8),np.ones((3,3),np.uint8)).astype(np.float32))  # braid, ornaments, strings
m=fg*(1-cut)
# clean: open small specks, keep largest components
mu=(m>0.5).astype(np.uint8)
mu=cv2.morphologyEx(mu,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
n,lab,st,_=cv2.connectedComponentsWithStats(mu)
keep=np.zeros_like(mu)
for i in range(1,n):
    if st[i,cv2.CC_STAT_AREA]>800: keep[lab==i]=1
# soft edge: guided by image (edge-aware) -> slight feather
# fill small holes (specks inside the cloth)
inv=(1-keep).astype(np.uint8); n2,lab2,st2,_=cv2.connectedComponentsWithStats(inv)
for i in range(1,n2):
    if st2[i,cv2.CC_STAT_AREA]<500: keep[lab2==i]=1
alpha=keep.astype(np.float32)
guide=im.astype(np.float32)/255.
alpha=cv2.ximgproc.guidedFilter(guide,alpha,3,1e-3)
alpha=np.clip(alpha,0,1)
alpha=cv2.GaussianBlur(alpha,(0,0),0.6)
alpha=alpha*(1-cut)   # hard keep-out stays sharp-ish (cut was AA'd)
Image.fromarray((alpha*255).astype(np.uint8)).save(D+"jacket-deel-mask.png",optimize=True)
print("wrote", D+"jacket-deel-mask.png")

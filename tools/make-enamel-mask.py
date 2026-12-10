"""Builds assets/horsehead-enamel-mask.png: a precise mask of the enamel on the horse head (3:55 frame).
The sky is the same teal as the enamel, so: GrabCut cuts the carved head out of the sky first
(hand-traced outline incl. the sky gap under the jaw), then a saturation key inside it keeps only
enamel (silver filigree, dark recesses, horsehair, braid and gems stay real). Edges refined with a
guided filter.   pip install pillow numpy opencv-contrib-python-headless && python3 tools/make-enamel-mask.py
"""
import os, numpy as np, cv2
from PIL import Image
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets") + "/"
im = np.array(Image.open(D + "horsehead-3-55.webp").convert("RGB")); H, W, _ = im.shape
bgr = im[:, :, ::-1].copy()
P = lambda pts: np.array(pts, np.int32)
def poly(pts):
    m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [P(pts)], 1); return m
outer = [(495,262),(540,212),(610,180),(700,138),(790,95),(850,60),(885,35),(905,8),(935,0),(1110,0),(1110,150),(1062,190),(1100,262),(1150,360),(1175,452),(1190,560),(1195,666),(420,666),(432,588),(475,518),(540,470),(622,455),(700,466),(760,430),(805,398),(835,372),(700,392),(640,392),(580,372),(510,330),(485,290)]
gap = [(640,400),(700,398),(820,385),(790,415),(745,440),(700,452),(640,445)]          # sky under the jaw
inner = [(560,250),(640,200),(760,130),(880,90),(930,40),(940,150),(1000,250),(1060,350),(1110,450),(1130,560),(1140,660),(820,660),(860,520),(880,420),(860,360),(700,360),(600,330)]
gc = np.full((H, W), cv2.GC_BGD, np.uint8)
gc[poly(outer) > 0] = cv2.GC_PR_BGD
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32); h, s, v = hsv[..., 0], hsv[..., 1] / 255, hsv[..., 2] / 255
sky_like = (np.abs(h - 91.5) < 4) & (np.abs(s - .5) < .08) & (np.abs(v - .61) < .06)
gc[(poly(outer) > 0) & ~sky_like] = cv2.GC_PR_FGD
gc[(poly(inner) > 0)] = cv2.GC_FGD
gc[poly(gap) > 0] = cv2.GC_BGD
bm = np.zeros((1, 65)); fm = np.zeros((1, 65))
cv2.grabCut(bgr, gc, None, bm, fm, 6, cv2.GC_INIT_WITH_MASK)
obj = ((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)).astype(np.float32)
obj = cv2.ximgproc.guidedFilter(im.astype(np.float32) / 255, obj, 2, 1e-3).clip(0, 1)
# enamel = saturated teal/blue inside the object (silver is grey, recesses are near black)
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
en = ss(.26, .40, s) * ss(.035, .09, v) * ((h > 80) & (h < 125)).astype(np.float32)
# glossy highlights sitting on enamel are part of it: close small gaps
enb = (en > .5).astype(np.uint8)
closed = cv2.morphologyEx(enb, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
inv = (1 - closed).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(inv)
for i in range(1, n):
    if st[i, cv2.CC_STAT_AREA] < 400: closed[lab == i] = 1
en = np.maximum(en, closed.astype(np.float32) * (s < .30) * (v > .45))   # white specular spots on enamel
# keep-outs: braid on the mane, gems
cut = np.zeros((H, W), np.float32)
br = np.zeros((H, W), np.uint8)
cv2.polylines(br, [P(BRAID := [(965,160),(1010,190),(1050,235),(1085,290),(1105,345),(1122,400),(1135,455),(1148,510),(1152,570),(1150,630),(1146,666)])], False, 1, 26, cv2.LINE_AA)
cut = np.maximum(cut, br.astype(np.float32))
cut = np.maximum(cut, poly([(968,0),(1110,0),(1110,150),(1050,150),(1020,120),(995,80),(975,40)]).astype(np.float32))   # horsehair tuft
for (cx, cy, r) in [(530, 652, 24)]:
    g = np.zeros((H, W), np.uint8); cv2.circle(g, (cx, cy), r, 1, -1, cv2.LINE_AA); cut = np.maximum(cut, g.astype(np.float32))
# the glossy rim where the head meets the sky reflects the sky: leave it (real enamel would too)
dist = cv2.distanceTransform((obj > .5).astype(np.uint8), cv2.DIST_L2, 5)
rim = ss(1.5, 5., dist)
m = en * obj * rim * (1 - cut)
m = cv2.ximgproc.guidedFilter(im.astype(np.float32) / 255, m.astype(np.float32), 2, 2e-3).clip(0, 1)
m[m < .04] = 0
Image.fromarray((m * 255).astype(np.uint8)).save(D + "horsehead-enamel-mask.png", optimize=True)
print("wrote", D + "horsehead-enamel-mask.png", float(m.mean()))

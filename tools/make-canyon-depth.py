"""Auxiliary map for the Nature stop (assets/canyon-2-04.webp, 2000x663).

Writes assets/canyon-aux.png:
  R = scene depth (0 = at the camera, 1 = sky / infinity), hand-modelled for this aerial shot
  G = sky mask (soft)
  B = foreground: the rock pillar + the warrior (things close to the camera)
The weather shader uses depth for aerial perspective, fog and rain/snow layering,
the sky mask for clouds / stars / sunset, and B to keep near rock crisp.

Run from the repo root:  python tools/make-canyon-depth.py
"""
import cv2
import numpy as np

im = cv2.imread("assets/canyon-2-04.webp")
H, W = im.shape[:2]
f = im.astype(np.float32) / 255.0
ss = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))

# ---------- sky ----------
hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV_FULL).astype(np.float32)
h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
region = np.zeros((H, W), np.uint8)
cv2.fillPoly(region, [np.array([[540, 0], [2000, 0], [2000, 70], [1700, 66], [1300, 104], [1000, 80], [800, 60], [640, 54]], np.int32)], 255)
region = cv2.GaussianBlur(region, (0, 0), 3).astype(np.float32) / 255
# the land is red-brown (R > B), the sky and its haze are blue-grey (B >= R)
blueness = f[..., 0] - f[..., 2]
sky = region * ss(-.07, -.01, blueness) * ss(.4, .55, v)
# fill: inside the polygon above y=40 it is all sky
sky[:40, 600:] = np.maximum(sky[:40, 600:], region[:40, 600:])
sky = cv2.ximgproc.guidedFilter(im, (sky * 255).astype(np.uint8), 4, 1e-2 * 255 * 255).astype(np.float32) / 255
sky = np.clip(sky, 0, 1)

# ---------- foreground: rock pillar + left-bottom rocks + warrior ----------
fg = np.zeros((H, W), np.uint8)
pillar = [(440, 470), (470, 432), (520, 410), (560, 392), (600, 366), (650, 350), (700, 330), (760, 318), (820, 304),
          (900, 298), (960, 296), (1000, 302), (1100, 300), (1140, 294), (1200, 297), (1260, 300), (1320, 316), (1342, 350),
          (1336, 400), (1346, 440), (1372, 480), (1392, 520), (1402, 580), (1406, 663), (0, 663), (0, 600), (60, 578),
          (120, 545), (200, 530), (300, 512), (380, 492)]
cv2.fillPoly(fg, [np.array(pillar, np.int32)], 255)
warrior = [(925, 228), (940, 222), (952, 228), (958, 250), (956, 272), (962, 296), (930, 298), (924, 270)]
cv2.fillPoly(fg, [np.array(warrior, np.int32)], 255)
fg = cv2.ximgproc.guidedFilter(im, fg, 3, 1e-2 * 255 * 255).astype(np.float32) / 255

# ---------- depth ----------
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
# open ground: the horizon (~y 100) is far, the bottom of the frame is near-ish (drone looks down)
t = np.clip((yy - 60) / (H - 60), 0, 1)
ground = .93 - .62 * t ** .75
# the big hillside on the left is much closer than the valley floor behind it
hill = ss(820, 520, xx + yy * .55) * ss(-10, 120, yy + 0 * xx)
ground = ground * (1 - .45 * hill) + .02 * hill
# far hills band just under the sky: a touch farther
farband = ss(150, 60, yy) * ss(600, 800, xx)
ground = np.maximum(ground, .9 * farband + ground * (1 - farband))
near = .12 + .1 * np.clip((663 - yy) / 360, 0, 1)            # pillar: close, its top a little farther
depth = ground * (1 - fg) + near * fg
wm = np.zeros((H, W), np.uint8); cv2.fillPoly(wm, [np.array(warrior, np.int32)], 255)
wm = cv2.GaussianBlur(wm, (0, 0), 1.2).astype(np.float32) / 255
depth = depth * (1 - wm) + .2 * wm                                  # warrior on the summit, just behind its edge
depth = depth * (1 - sky) + 1.0 * sky
depth = cv2.GaussianBlur(depth, (0, 0), 2)
depth = depth * (1 - fg) + (near * fg)                              # keep the pillar edge sharp
depth = depth * (1 - sky) + sky

out = np.dstack([fg, sky, depth])  # BGR order -> B=fg, G=sky, R=depth
cv2.imwrite("assets/canyon-aux.png", np.clip(out * 255 + .5, 0, 255).astype(np.uint8))
print("wrote assets/canyon-aux.png", out.shape)

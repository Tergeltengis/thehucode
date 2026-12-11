/* HU CODE · weather engine for the Nature stop (2:04, the red canyon)
   Three.js WebGPURenderer + TSL node shaders: WebGPU where the browser has it, WebGL2 otherwise.
   One full-frame shader re-lights the frozen frame with a hand-modelled depth map
   (assets/canyon-aux.png: R depth, G sky, B foreground rock):
   aerial perspective and volumetric fog, a procedural sky with perspective clouds that cast light,
   wet rock and sky sheen, snow that settles on lit ledges, depth-sorted rain streaks with refraction,
   splashes, falling snow with bokeh, lightning behind the far hills, stars / moon / milky way,
   sun glare and light shafts, film grain. Every weather is a set of numbers; changing weather
   glides all of them, so clouds roll in, the light drops and the rain starts as one move. */
import * as THREE from "three/webgpu";
import {
  Fn, uniform, texture, uv, vec2, vec3, vec4, float, mix, smoothstep, clamp, fract, floor, sin, cos, dot,
  exp, pow, max, min, abs, length, step, luminance, mx_fractal_noise_float, mx_noise_float,
} from "three/tsl";

const W = 2000, H = 663;

/* --------- weather presets: every value glides when the weather changes --------- */
const PRESETS = {
  clear:  { gust: 0.35, exp: 1.04, sat: 1.10, tint: [1.02, 1.00, .96], con: 1.05, wet: 0, snow: 0, fog: .05, fogCol: [.62, .70, .82],
            cloud: .30, cdark: .08, skyMix: .7, skyTop: [.10, .26, .62], skyHor: [.52, .63, .78], rain: 0, flakes: 0,
            night: 0, sun: 0, rays: .55, sunPos: [1.04, -.16], shade: .55, storm: 0, haze: .10 },
  sunset: { gust: 0.25, exp: .80, sat: 1.12, tint: [1.28, .80, .52], con: 1.14, wet: 0, snow: 0, fog: .10, fogCol: [.95, .46, .22],
            cloud: .42, cdark: .30, skyMix: 1, skyTop: [.05, .05, .17], skyHor: [1.0, .38, .12], rain: 0, flakes: 0,
            night: 0, sun: 1, rays: 1, sunPos: [.60, .13], shade: .25, storm: 0, haze: .25 },
  night:  { gust: 0.2, exp: .13, sat: .30, tint: [.55, .75, 1.25], con: 1.12, wet: 0, snow: 0, fog: .06, fogCol: [.02, .03, .07],
            cloud: .12, cdark: .9, skyMix: 1, skyTop: [.002, .004, .014], skyHor: [.016, .024, .06], rain: 0, flakes: 0,
            night: 1, sun: 0, rays: 0, sunPos: [.82, .066], shade: 0, storm: 0, haze: .05 },
  storm:  { gust: 1.9, exp: .34, sat: .52, tint: [.86, .93, 1.08], con: 1.16, wet: 1, snow: 0, fog: .30, fogCol: [.16, .18, .22],
            cloud: 1, cdark: .86, skyMix: 1, skyTop: [.035, .04, .05], skyHor: [.13, .145, .17], rain: 1.25, flakes: 0,
            night: 0, sun: 0, rays: 0, sunPos: [.5, -.3], shade: 0, storm: 1, haze: .4 },
  rain:   { gust: 1.0, exp: .58, sat: .70, tint: [.93, .97, 1.03], con: 1.02, wet: .85, snow: 0, fog: .12, fogCol: [.36, .39, .43],
            cloud: .96, cdark: .45, skyMix: 1, skyTop: [.20, .215, .24], skyHor: [.38, .40, .43], rain: .75, flakes: 0,
            night: 0, sun: 0, rays: 0, sunPos: [.5, -.3], shade: 0, storm: 0, haze: .18 },
  snow:   { gust: 0.8, exp: .92, sat: .55, tint: [.95, .99, 1.05], con: .96, wet: .1, snow: 1, fog: .16, fogCol: [.66, .69, .75],
            cloud: .97, cdark: .18, skyMix: 1, skyTop: [.48, .51, .57], skyHor: [.68, .71, .76], rain: 0, flakes: 1,
            night: 0, sun: 0, rays: 0, sunPos: [.5, -.3], shade: 0, storm: 0, haze: .15 },
  fog:    { gust: 0.3, exp: .90, sat: .62, tint: [.97, .99, 1.02], con: .92, wet: .25, snow: 0, fog: 1, fogCol: [.60, .62, .65],
            cloud: 1, cdark: .05, skyMix: 1, skyTop: [.55, .57, .60], skyHor: [.62, .64, .67], rain: 0, flakes: 0,
            night: 0, sun: 0, rays: 0, sunPos: [.5, -.3], shade: 0, storm: 0, haze: .2 },
};
export const WEATHERS = Object.keys(PRESETS);

export async function createWeather({ frameUrl, auxUrl, onThunder }) {
  const canvas = document.createElement("canvas");
  canvas.width = W; canvas.height = H;
  const renderer = new THREE.WebGPURenderer({ canvas, antialias: false, alpha: false, forceWebGL: /[?&]webgl\b/.test(location.search) });
  renderer.setPixelRatio(1); renderer.setSize(W, H, false);
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  await renderer.init();
  const backend = renderer.backend.isWebGPUBackend ? "WebGPU" : "WebGL2";

  const load = url => new Promise((res, rej) => new THREE.TextureLoader().load(url, res, undefined, rej));
  const [tFrame, tAux] = await Promise.all([load(frameUrl), load(auxUrl)]);
  tFrame.colorSpace = THREE.SRGBColorSpace; tAux.colorSpace = THREE.NoColorSpace;
  for (const t of [tFrame, tAux]) { t.minFilter = t.magFilter = THREE.LinearFilter; t.generateMipmaps = false; t.needsUpdate = true; }

  // lightning bolt: drawn on a 2D canvas when it strikes, composited in the shader behind the near rock
  const boltCv = document.createElement("canvas"); boltCv.width = W; boltCv.height = H;
  const tBolt = new THREE.CanvasTexture(boltCv); tBolt.colorSpace = THREE.NoColorSpace;

  /* ---------------- uniforms ---------------- */
  const U = {};
  const keys = Object.keys(PRESETS.clear);
  const cur = structuredClone(PRESETS.clear);       // what's on screen, gliding toward `target`
  let target = structuredClone(PRESETS.clear);
  for (const k of keys) U[k] = Array.isArray(cur[k]) ? uniform(cur[k].length === 3 ? new THREE.Vector3(...cur[k]) : new THREE.Vector2(...cur[k])) : uniform(cur[k]);
  const uDrift = uniform(0), uT = uniform(0), uWind = uniform(.25), uAmt = uniform(1), uFlash = uniform(0), uBolt = uniform(0), uBoltX = uniform(.6), uIn = uniform(0), uCF = uniform(new THREE.Vector3(1000, 40, 0)), uCool = uniform(0);

  /* ---------------- helpers ---------------- */
  const hash12 = p => { const a = fract(vec3(p.x, p.y, p.x).mul(.1031)); const b = a.add(dot(a, a.yzx.add(33.33))); return fract(b.x.add(b.y).mul(b.z)); };
  const fbm = (p, oct = 4) => mx_fractal_noise_float(p, oct, 2.0, .5, 1).mul(.5).add(.5);
  const ss = smoothstep;

  // rain streaks in one depth layer. px: frame pixels (y down). Returns streak strength 0..1
  const rainLayer = (px, cell, len, speed, thick, dens, seed) => {
    const slant = uWind.mul(U.gust).mul(.85);
    const q = vec2(px.x.add(px.y.mul(slant)).div(cell), px.y.sub(uT.mul(speed)).div(cell * len));
    const c = floor(q), f = fract(q);
    const h = hash12(c.add(seed)), x0 = hash12(c.add(seed + 17.7)).mul(.8).add(.1);
    const dx = abs(f.x.sub(x0)).mul(cell / thick);
    const cut = hash12(c.add(seed + 3.3)).mul(.45);                       // drops of different lengths
    const along = ss(cut, cut.add(.2), f.y).mul(ss(1, .6, f.y));
    const bright = hash12(c.add(seed + 9.9)).mul(.7).add(.3);
    return step(float(1).sub(dens.mul(.55)), h).mul(exp(dx.mul(dx).negate())).mul(along).mul(bright).mul(ss(.01, .08, dens));
  };
  // falling snow in one depth layer: soft discs that drift with the wind and flutter
  const snowLayer = (px, cell, speed, size, blur, dens, seed) => {
    const drift = uDrift.mul(speed).mul(.8);                  // wind travel so far (integrated on the CPU)
    const q = vec2(px.x.sub(drift).add(sin(px.y.mul(.013).add(uT.mul(.9)).add(seed)).mul(cell * .25)), px.y.sub(uT.mul(speed))).div(cell);
    const c = floor(q), f = fract(q);
    const h = hash12(c.add(seed));
    const pos = vec2(hash12(c.add(seed + 3.1)), hash12(c.add(seed + 7.9))).mul(.6).add(.2)
      .add(vec2(sin(uT.mul(1.7).add(h.mul(40))).mul(.12), cos(uT.mul(1.3).add(h.mul(23))).mul(.06)));
    const d = length(f.sub(pos)).mul(cell);
    const r = h.mul(.6).add(.7).mul(size);
    return step(float(1).sub(dens.mul(.45)), h).mul(ss(r.add(blur), r.sub(blur * .3), d)).mul(ss(.01, .08, dens));
  };

  /* ---------------- the frame shader ---------------- */
  const effect = Fn(() => {
    const st = uv();
    const px = vec2(st.x.mul(W), float(1).sub(st.y).mul(H));
    const aux = texture(tAux, st);
    const depth = aux.r, skyM = aux.g, fg = aux.b;
    const land = float(1).sub(skyM);
    const t = uT, A = uAmt;

    /* --- rain: three depth layers; the near one refracts the picture behind it --- */
    const rainK = U.rain.mul(A);
    const rNear = rainLayer(px, 26, 5.2, 2300, 2.2, rainK, 1.3);
    const rMid = rainLayer(px, 13, 4.5, 1500, 1.2, rainK, 7.1).mul(step(.18, depth));
    const rFar = rainLayer(px, 7, 4, 900, .8, rainK, 13.7).mul(step(.45, depth));
    const refr = vec2(rNear.mul(3.5), rNear.mul(-1.5)).div(vec2(W, H));
    const base = texture(tFrame, st.add(refr)).rgb;
    const L = luminance(base);

    /* --- land: grade, wet rock, settled snow --- */
    let col = base.toVar();
    // wet: darker, deeper colour, a cool sheen on the lit tops
    const wet = U.wet;
    const wetCol = pow(col, vec3(1.18)).mul(.62);
    const wetSat = mix(vec3(luminance(wetCol)), wetCol, 1.2);
    const sheen = pow(ss(.22, .7, L), 2.).mul(U.skyHor).mul(.35);
    col.assign(mix(col, wetSat.add(sheen), wet.mul(land)));
    // snow settles where the ground faces up and the light hits it; the shading of the terrain stays
    const Lb = luminance(texture(tFrame, st.add(vec2(0, 2.5 / H))).rgb);       // a little higher up
    const ledge = clamp(L.sub(Lb).mul(4), -1, 1);                               // top edge of a ledge
    const patchy = fbm(vec3(px.mul(.012), 3.7), 3);
    const cover = ss(.08, .32, L.add(ledge.mul(.25)).add(patchy.sub(.5).mul(.35)).add(fg.oneMinus().mul(.08)));
    const snowShade = pow(L.div(.32), .55).clamp(.18, 1.25);
    const snowCol = vec3(.80, .84, .92).mul(snowShade);
    col.assign(mix(col, snowCol, U.snow.mul(cover).mul(land)));
    // moving cloud shadows on a fair day
    const cs = ss(.48, .70, fbm(vec3(px.x.mul(.0011).sub(uDrift.mul(.02)), px.y.mul(.0024), t.mul(.01)), 3));
    col.assign(col.mul(float(1).sub(cs.mul(U.shade).mul(.42).mul(land))));
    // grade
    const lum = luminance(col);
    col.assign(mix(vec3(lum), col, U.sat).mul(U.tint).mul(U.exp));
    col.assign(pow(max(col, vec3(0)), vec3(U.con)));
    // moonlight: blue, low, with the old contrast of the rocks kept
    col.assign(mix(col, vec3(L).mul(vec3(.28, .38, .62)).mul(.30).add(col.mul(.3)), U.night.mul(land)));

    /* --- sky: gradient, perspective clouds, sun, stars, moon --- */
    const sy = ss(0, 115, px.y);                                    // 0 at the top, 1 at the horizon
    let sky = mix(U.skyTop, U.skyHor, pow(sy, 1.6)).toVar();
    // clouds on a plane above the land, seen in perspective: they shrink and crowd toward the horizon
    const hz = max(float(122).sub(px.y), 22);
    const cq = vec2(px.x.sub(W / 2), 700).div(hz).mul(.18).add(vec2(uDrift.mul(.06).add(t.mul(.004)), t.mul(.012)));
    const cn = fbm(vec3(cq, t.mul(.02)), 5);
    const cover2 = U.cloud.mul(min(A, 1.2));
    const dens = ss(float(1).sub(cover2), float(1.35).sub(cover2), cn.add(.12));
    const lit = fbm(vec3(cq.add(vec2(.12, -.18)), t.mul(.02)), 4);                 // toward the light
    const cshade = ss(.25, .85, lit.sub(cn).add(.55));
    const cLit = mix(U.skyHor.mul(1.25).add(.04), vec3(1.0, .93, .82).mul(.95), U.sun.mul(.5));
    const cDark = mix(U.skyTop.mul(1.4), vec3(.03, .035, .045), U.cdark);
    const cloudCol = mix(cDark, cLit, cshade.mul(float(1).sub(U.cdark.mul(.6))));
    sky.assign(mix(sky, cloudCol, dens.mul(float(1).sub(U.night.mul(.6)))));
    // sunset sun near the horizon, with a wide warm bloom
    const sp = U.sunPos.mul(vec2(W, H));
    const sd = length(px.sub(sp).mul(vec2(1, 1.6)));
    sky.assign(sky.add(vec3(1.0, .62, .3).mul(exp(sd.div(-180)).mul(1.4).add(exp(sd.div(-38)).mul(2.5))).mul(U.sun)));
    // night: stars, the milky way, the moon
    const sc = floor(px.div(5)), sh = hash12(sc);
    const spos = vec2(hash12(sc.add(4.2)), hash12(sc.add(9.1))).mul(5);
    const sdist = length(px.sub(sc.mul(5)).sub(spos));
    const tw = sin(t.mul(sh.mul(4).add(1.5)).add(sh.mul(60))).mul(.35).add(.65);
    const mw = pow(fbm(vec3(px.x.add(px.y.mul(2.2)).mul(.006), px.y.mul(.02), 1.3), 4), 3.).mul(ss(900, 300, abs(px.x.add(px.y.mul(2.2)).sub(1450))));
    const stars = step(.982, sh).mul(exp(sdist.mul(sdist).mul(-1.6))).mul(pow(hash12(sc.add(2.7)), 3).mul(2.2).add(.25)).mul(tw)
      .add(step(.9, sh).mul(exp(sdist.mul(sdist).mul(-3))).mul(.12).mul(mw.mul(6)));
    const moonP = vec2(1640, 40), md = length(px.sub(moonP));
    const crater = fbm(vec3(px.mul(.09), 5.5), 3);
    const moon = ss(14, 12.5, md).mul(mix(.75, 1.05, crater));
    const night = vec3(.9, .95, 1.0).mul(stars).add(vec3(.10, .12, .2).mul(mw).mul(.5))
      .add(vec3(1.0, .98, .9).mul(moon).mul(1.6)).add(vec3(.25, .32, .5).mul(exp(md.div(-70))).mul(.35));
    sky.assign(sky.add(night.mul(U.night).mul(float(1).sub(dens.mul(.9)))));
    // put the new sky in (clear keeps more of the real sky)
    const realSky = mix(vec3(luminance(base)), base, U.sat).mul(U.tint).mul(U.exp);
    col.assign(mix(col, mix(realSky, sky, U.skyMix), skyM));

    /* --- light from the low sun: glare + shafts over the land (clear, sunset) --- */
    const toSun = U.sunPos.sub(vec2(st.x, float(1).sub(st.y)));
    let shaft = float(0);
    for (let k = 1; k <= 14; k++) {
      const q = vec2(st.x, float(1).sub(st.y)).add(toSun.mul(k / 15));
      shaft = shaft.add(texture(tAux, vec2(q.x, float(1).sub(q.y))).g.mul(ss(.3, .9, fbm(vec3(q.mul(vec2(18, 6)), 2.2), 2))));
    }
    const glare = exp(length(toSun.mul(vec2(3, 1))).mul(-2.2));
    const sunCol = mix(vec3(1.0, .93, .78), vec3(1.0, .5, .2), U.sun);
    col.assign(col.add(sunCol.mul(shaft.div(14).mul(.35).add(glare.mul(.25))).mul(U.rays).mul(land.mul(.8).add(.2))));

    /* --- aerial perspective and fog: thicker with distance, drifting in banks --- */
    const bank = fbm(vec3(px.x.mul(.0022).sub(uDrift.mul(.04)), px.y.mul(.006), t.mul(.04)), 4);
    const fogK = U.fog.mul(A.mul(.7).add(.3));
    const fd = depth.mul(mix(.7, 1.35, bank));
    const fogAmt = float(1).sub(exp(fd.mul(fd).mul(fogK).mul(-4.2))).mul(ss(1.02, .9, depth).mul(.6).add(.4));
    const haze = float(1).sub(exp(depth.mul(depth).mul(U.haze).mul(-2.2)));
    const lowFog = ss(.35, .75, depth).mul(ss(.25, .55, bank)).mul(fogK).mul(.45);     // valley fog lying in the canyon
    col.assign(mix(col, U.fogCol, clamp(max(fogAmt, haze).add(lowFog), 0, .97).mul(land).add(skyM.mul(ss(.4, 1, U.fog)).mul(.85))));

    /* --- distant rain curtains, splashes on the ground --- */
    const curtain = ss(.45, .8, fbm(vec3(px.x.mul(.006).add(px.y.mul(uWind).mul(.004)), t.mul(.25), 2.0), 3)).mul(ss(.45, .9, depth)).mul(land);
    col.assign(mix(col, U.fogCol.mul(1.1), curtain.mul(rainK).mul(.3)));
    const gc = floor(px.div(vec2(22, 9))), gh = hash12(gc.add(5.5));
    const ph = fract(t.mul(1.8).add(gh.mul(9)));
    const gp = gc.add(vec2(hash12(gc.add(1.7)), hash12(gc.add(8.3)))).mul(vec2(22, 9));
    const rr = length(px.sub(gp).mul(vec2(1, 2.6)));
    const ring = exp(rr.sub(ph.mul(6)).pow(2).negate().mul(1.2)).mul(float(1).sub(ph)).mul(step(.55, gh));
    col.assign(col.add(U.skyHor.mul(ring).mul(rainK).mul(.35).mul(land).mul(ss(.7, .3, depth))));

    /* --- lightning ---
       R of the bolt texture: the white-hot channel, G: its glow in the wet air. Both sit behind the near rock.
       The flash lights the clouds around the bolt, then the land, in a cold blue-white; in-cloud flashes
       (uCF: x, y, strength) light the cloud deck from inside without a visible bolt. */
    const bt = texture(tBolt, st), occl = ss(.7, .78, depth).mul(uBolt);
    const bx = uBoltX.mul(W), dxb = abs(px.x.sub(bx));
    const boltAir = bt.g.mul(ss(.35, .7, depth)).mul(uBolt).mul(float(1).add(rainK.mul(.8)));   // the halo hangs in the air: only the near rock hides it                    // glow scattered by the rain
    col.assign(col.add(vec3(.48, .56, .95).mul(boltAir).mul(.38)));
    col.assign(mix(col, vec3(.97, .98, 1.0), clamp(pow(bt.r, 1.6).mul(occl).mul(1.15), 0, 1)));
    const cloudLit = uFlash.mul(exp(dxb.div(-420))).mul(dens.mul(.85).add(.15)).mul(skyM);
    const cf = uCF.z.mul(exp(length(px.sub(uCF.xy).mul(vec2(1, 2.4))).div(-240))).mul(dens.mul(.9).add(.1)).mul(skyM);
    col.assign(col.add(vec3(.62, .68, .95).mul(cloudLit.mul(1.6).add(cf.mul(1.3)))));
    const near = exp(dxb.div(-650)).mul(.65).add(.35);
    const flashLand = uFlash.mul(near).add(uCF.z.mul(.18)).mul(land);
    const flashTone = mix(vec3(luminance(col)).mul(vec3(.82, .9, 1.12)), col, .45);            // lightning has no colour of its own
    col.assign(col.add(flashTone.mul(flashLand).mul(mix(2.4, 3.6, depth))).add(vec3(.45, .5, .68).mul(flashLand).mul(.05)));
    // wet ground mirrors the flash
    col.assign(col.add(vec3(.5, .56, .8).mul(flashLand).mul(U.wet).mul(pow(ss(.2, .7, L), 2.)).mul(.25)));
    // the dark after the flash: eyes adjusting
    col.assign(col.mul(float(1).sub(uCool.mul(.18))));

    /* --- falling rain and snow in front of everything (near layers are not hidden by the rock) --- */
    const rainLight = mix(U.skyHor, vec3(1), .35).mul(float(.55).add(uFlash.mul(1.1)).add(uCF.z.mul(.35)));   // rain glitters in the flash
    col.assign(col.add(rainLight.mul(rNear.mul(.20).add(rMid.mul(.17)).add(rFar.mul(.12)))));
    const flK = U.flakes.mul(A);
    const fNear = snowLayer(px, 120, 70, 6.5, 4.5, flK, 2.1);
    const fMid = snowLayer(px, 46, 52, 2.4, .9, flK, 5.3).mul(step(.15, depth));
    const fFar = snowLayer(px, 20, 34, 1.1, .5, flK, 9.7).mul(step(.35, depth));
    const fTiny = snowLayer(px, 10, 22, .55, .4, flK, 3.3).mul(step(.55, depth));
    const flakeCol = vec3(.93, .95, 1.0).mul(U.exp.add(.25));
    col.assign(mix(col, flakeCol, clamp(fNear.mul(.55).add(fMid.mul(.85)).add(fFar.mul(.7)).add(fTiny.mul(.5)), 0, 1)));

    /* --- film: grain, a soft vignette, the fade-in --- */
    const grain = hash12(px.add(fract(t.mul(13.1)).mul(431))).sub(.5).mul(mix(.025, .06, U.night));
    col.assign(col.add(grain.mul(sqrtish(col))));
    const vig = ss(1.25, .35, length(st.sub(.5).mul(vec2(1.6, 1.25))));
    col.assign(col.mul(mix(.82, 1, vig)));
    return vec4(mix(texture(tFrame, st).rgb, col, uIn), 1);
  });
  const sqrtish = c => pow(max(c, vec3(1e-4)), vec3(.5));

  const material = new THREE.MeshBasicNodeMaterial();
  material.colorNode = effect();
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  scene.add(new THREE.Mesh(new THREE.PlaneGeometry(2, 2), material));

  /* ---------------- animation ---------------- */
  let drift = 0, raf = 0, last = performance.now(), clock = 0, running = false, nextStrike = 0, nextCloud = 0,
      boltLife = 0, boltHold = 0, flash = 0, cool = 0, strokes = [], cfx = 1000, cfy = 40, cfa = 0, cfq = [];
  const R = Math.random;
  // where the land meets the sky behind the far hills, per column: the bolt grounds there
  const groundAt = (() => {
    const c = document.createElement("canvas"); c.width = W; c.height = H;
    const g2 = c.getContext("2d"); g2.drawImage(tAux.image, 0, 0, W, H);
    const d = g2.getImageData(0, 0, W, H).data, out = new Float32Array(W);
    for (let xx = 0; xx < W; xx++) { let yy = 0; while (yy < H - 1 && d[(yy * W + xx) * 4] > 196) yy++; out[xx] = yy; }   // first land nearer than depth .77: the far valley floor
    return xx => out[Math.max(0, Math.min(W - 1, xx | 0))];
  })();
  // fractal bolt: midpoint displacement, branches that fork off and fade
  function zig(a, b, rough, n) {
    let pts = [a, b];
    for (let it = 0; it < n; it++) {
      const nx = [pts[0]];
      for (let i = 1; i < pts.length; i++) {
        const [x1, y1] = pts[i - 1], [x2, y2] = pts[i], len = Math.hypot(x2 - x1, y2 - y1);
        const nxv = -(y2 - y1) / len, nyv = (x2 - x1) / len, o = (R() - .5) * len * rough;
        nx.push([(x1 + x2) / 2 + nxv * o, (y1 + y2) / 2 + nyv * o], pts[i]);
      }
      pts = nx;
    }
    return pts;
  }
  function drawBolt() {
    const x = boltCv.getContext("2d"); x.clearRect(0, 0, W, H);
    const x0 = 700 + R() * 1250, gx = x0 + (R() - .5) * 160, gy = groundAt(gx);
    const main = zig([x0, -10], [gx, gy], .55, 6);
    const branches = [];
    for (let i = 6; i < main.length - 10; i += 3 + (R() * 6 | 0)) if (R() < .55) {
      const [sx, sy] = main[i], ang = (R() < .5 ? -1 : 1) * (.35 + R() * .7), L2 = 25 + R() * 70;
      branches.push({ pts: zig([sx, sy], [sx + Math.sin(ang) * L2, sy + Math.cos(ang) * L2 * .8], .7, 4), k: .35 + R() * .4 });
    }
    // G: glow in the air (wide, soft); R: the channel, thick at the cloud, thin at the ground
    x.globalCompositeOperation = "lighter"; x.lineCap = x.lineJoin = "round";
    const stroke = (pts, w, style, blur) => { x.shadowBlur = blur; x.shadowColor = style; x.strokeStyle = style; x.lineWidth = w;
      x.beginPath(); pts.forEach(([a1, b1], i) => i ? x.lineTo(a1, b1) : x.moveTo(a1, b1)); x.stroke(); };
    stroke(main, 9, "rgba(0,70,0,1)", 30); stroke(main, 4, "rgba(0,130,0,1)", 10);
    branches.forEach(b => stroke(b.pts, 6, `rgba(0,${90 * b.k | 0},0,1)`, 18));
    const n = main.length;
    for (let i = 1; i < n; i++) stroke([main[i - 1], main[i]], 2.6 - 1.6 * i / n, "rgba(255,0,0,1)", 3);
    branches.forEach(b => stroke(b.pts, .9, `rgba(${255 * b.k | 0},0,0,1)`, 2));
    stroke([[gx - 18, gy], [gx + 18, gy]], 3, "rgba(0,120,0,1)", 14);      // where it hits
    tBolt.needsUpdate = true;
    uBoltX.value = x0 / W;
    return { x0, gx };
  }
  function strike() {
    const { gx } = drawBolt();
    // a cloud-to-ground strike is several return strokes down the same channel
    const n = 2 + (R() * 3 | 0); strokes = []; let t0 = 0;
    for (let i = 0; i < n; i++) { strokes.push([t0, i ? .55 + R() * .4 : 1]); t0 += 45 + R() * 110; }
    boltHold = t0 + 60;
    const dist = .25 + R() * .75;                     // 0 near … 1 far
    onThunder?.({ delay: .35 + dist * 2.6, power: 1.1 - dist * .6, pan: (gx / W - .5) * 1.6 });
  }
  function cloudFlash() {                             // lightning inside the clouds: no bolt, the deck glows
    cfx = 300 + R() * 1600; cfy = 10 + R() * 70;
    cfq = []; let t0 = 0; const n = 1 + (R() * 4 | 0);
    for (let i = 0; i < n; i++) { cfq.push([t0, .35 + R() * .6]); t0 += 40 + R() * 160; }
    if (R() < .5) onThunder?.({ delay: 1.2 + R() * 2.5, power: .35 + R() * .3, pan: (cfx / W - .5) * 1.6, soft: true });
  }
  function frame(now) {
    if (!running) return;
    raf = requestAnimationFrame(frame);
    if (!canvas.isConnected) return stop();
    const dt = Math.min(.25, (now - last) / 1000); last = now; clock += dt;   // real time, so slow frames don't slow the weather
    // glide every number toward the chosen weather
    const g = 1 - Math.exp(-dt * 1.6);
    for (const k of keys) {
      const tv = target[k], cv = cur[k];
      if (Array.isArray(tv)) { for (let i = 0; i < tv.length; i++) cv[i] += (tv[i] - cv[i]) * g; U[k].value.fromArray(cv); }
      else { cur[k] += (tv - cur[k]) * g; U[k].value = cur[k]; }
    }
    uIn.value = Math.min(1, uIn.value + dt / 1.1);
    // storm: lightning on its own clock
    if (cur.storm > .5 && clock > nextStrike) { strike(); nextStrike = clock + 3 + R() * 6 * (R() < .25 ? .2 : 1); }
    if (cur.storm > .5 && clock > nextCloud) { cloudFlash(); nextCloud = clock + .7 + R() * 2.6; }
    const ms = dt * 1000;
    strokes = strokes.filter(st => (st[0] -= ms) > 0 || ((flash = Math.max(flash, st[1])), (boltLife = Math.max(boltLife, st[1])), false));
    cfq = cfq.filter(q => (q[0] -= ms) > 0 || ((cfa = Math.max(cfa, q[1])), false));
    boltHold -= ms;
    flash *= Math.exp(-dt * 11);
    boltLife = boltHold > 0 ? Math.max(boltLife * Math.exp(-dt * 16), .18) : boltLife * Math.exp(-dt * 9);   // the channel glows between strokes
    cfa *= Math.exp(-dt * 10);
    cool += (flash * .8 - cool) * (1 - Math.exp(-dt * (flash > cool ? 30 : 1.2)));
    uFlash.value = flash; uBolt.value = boltLife; uCF.value.set(cfx, cfy, cfa); uCool.value = Math.max(0, cool - flash);
    uT.value = clock % 900;
    drift += uWind.value * (cur.gust + .3) * dt; uDrift.value = drift % 5000;
    renderer.render(scene, camera);
  }
  function start() { if (running) return; running = true; last = performance.now(); raf = requestAnimationFrame(frame); }
  function stop() { running = false; cancelAnimationFrame(raf); }

  return {
    canvas, backend, weathers: WEATHERS,
    set(name, { instant = false } = {}) {
      if (!PRESETS[name]) return false;
      target = structuredClone(PRESETS[name]);
      if (instant) { Object.assign(cur, structuredClone(target)); uIn.value = 1; }
      if (name === "storm") { nextStrike = clock + 1.4; nextCloud = clock + .5; }
      start(); return true;
    },
    reset() { Object.assign(cur, structuredClone(PRESETS.clear)); target = structuredClone(PRESETS.clear); uIn.value = 0; flash = boltLife = cfa = cool = 0; strokes = []; cfq = []; },
    setWind(v) { uWind.value = v; },
    setAmount(v) { uAmt.value = v; },
    strike() { strike(); },
    start, stop,
    grab() {                                        // the picture as it is now (for transitions and the end card)
      renderer.render(scene, camera);
      const c = document.createElement("canvas"); c.width = W; c.height = H;
      c.getContext("2d").drawImage(canvas, 0, 0); return c;
    },
  };
}

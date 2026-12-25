(() => {
"use strict";
const $ = (id) => document.getElementById(id);
const room = JSON.parse($("room").textContent);
const FT = 3.280839895;
const [W, H, D] = room.size_m;                       // left-right, height, door-far
const half = { x: W / 2, z: D / 2 };
const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

const ftIn = (m) => {
  const inches = Math.round(m * FT * 12);
  return inches < 12 ? `${inches}″` : `${Math.floor(inches / 12)}′ ${inches % 12}″`;
};
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};

// ---- scene ------------------------------------------------------------------------------
let renderer;
try {
  renderer = new THREE.WebGLRenderer({ canvas: $("view"), antialias: true });
} catch {
  $("fail").hidden = false;
  $("fail").textContent = `This device can't show 3D. The room is ${ftIn(W)} by ${ftIn(D)}, ` +
    `with a ${ftIn(H)} ceiling.`;
  return;
}
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setClearColor(0xeceee7);
const scene = new THREE.Scene();
const persp = new THREE.PerspectiveCamera(75, 1, 0.04, 100);
const ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 100);
let camera = persp, dirty = true;
const redraw = () => { dirty = true; };

const FRAME = {                                       // plane of each surface, facing inwards
  left: { at: [-half.x, H / 2, 0], rot: [0, Math.PI / 2, 0], w: D, h: H },
  right: { at: [half.x, H / 2, 0], rot: [0, -Math.PI / 2, 0], w: D, h: H },
  far: { at: [0, H / 2, -half.z], rot: [0, 0, 0], w: W, h: H },
  door: { at: [0, H / 2, half.z], rot: [0, Math.PI, 0], w: W, h: H },
  floor: { at: [0, 0, 0], rot: [-Math.PI / 2, 0, 0], w: W, h: D },
  ceiling: { at: [0, H, 0], rot: [Math.PI / 2, 0, 0], w: W, h: D },
};

function hatch(rgb) {                                 // surfaces the video never showed
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d");
  const [r, gr, b] = rgb.map((v) => Math.round(v * 0.7 + 225 * 0.3));
  g.fillStyle = `rgb(${r},${gr},${b})`;
  g.fillRect(0, 0, 64, 64);
  g.strokeStyle = (r + gr + b) / 3 > 110 ? "rgba(0,0,0,.10)" : "rgba(255,255,255,.14)";
  g.lineWidth = 5;
  for (let k = -64; k <= 64; k += 32) { g.beginPath(); g.moveTo(k, 64); g.lineTo(k + 64, 0); g.stroke(); }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
const shell = new THREE.Group();
for (const [side, f] of Object.entries(FRAME)) {
  const t = hatch(room.colours[side] || [205, 205, 198]);
  t.repeat.set(f.w * 3, f.h * 3);
  const m = new THREE.Mesh(new THREE.PlaneGeometry(f.w + 0.06, f.h + 0.06), new THREE.MeshBasicMaterial({ map: t }));   // overlap at the corners
  m.position.set(...f.at);
  m.rotation.set(...f.rot);
  m.translateZ(-0.03);
  m.name = side;
  shell.add(m);
}
scene.add(shell);

const solid = new THREE.Group();
scene.add(solid);
function loadGlb() {
  const raw = atob($("glb").textContent.trim());
  const buf = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) buf[i] = raw.charCodeAt(i);
  $("glb").textContent = "";
  const dv = new DataView(buf.buffer);
  const jsonLen = dv.getUint32(12, true);
  const doc = JSON.parse(new TextDecoder().decode(buf.subarray(20, 20 + jsonLen)));
  const bin = 28 + jsonLen;
  const bytes = (view) => {
    const v = doc.bufferViews[view];
    return buf.slice(bin + v.byteOffset, bin + v.byteOffset + v.byteLength);
  };
  const arr = (i, T) => new T(bytes(doc.accessors[i].bufferView).buffer);
  for (const p of doc.meshes[0].primitives) {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(arr(p.attributes.POSITION, Float32Array), 3));
    g.setAttribute("uv", new THREE.BufferAttribute(arr(p.attributes.TEXCOORD_0, Float32Array), 2));
    g.setIndex(new THREE.BufferAttribute(arr(p.indices, Uint32Array), 1));
    const tex = doc.textures[doc.materials[p.material].pbrMetallicRoughness.baseColorTexture.index];
    const url = URL.createObjectURL(new Blob([bytes(doc.images[tex.source].bufferView)], { type: "image/jpeg" }));
    const shaded = p.attributes.COLOR_0 !== undefined;      // evens out brightness between photos
    if (shaded) g.setAttribute("color", new THREE.BufferAttribute(arr(p.attributes.COLOR_0, Float32Array), 3));
    const mat = new THREE.MeshBasicMaterial({ color: 0xd8d8d2, vertexColors: shaded });
    new THREE.TextureLoader().load(url, (t) => {
      t.flipY = false;
      t.colorSpace = THREE.SRGBColorSpace;
      t.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
      mat.map = t; mat.color.set(0xffffff); mat.needsUpdate = true;
      URL.revokeObjectURL(url);
      redraw();
    });
    solid.add(new THREE.Mesh(g, mat));
  }
  return buf;
}
const glbBytes = loadGlb();

// ---- labels -----------------------------------------------------------------------------
const tags = [];
function tag(text, cls, place) {
  const node = el("span", `tag ${cls || ""}`, text);
  $("labels").append(node);
  const t = { node, place, on: true };
  tags.push(t);
  return t;
}
const dropTag = (t) => { t.node.remove(); tags.splice(tags.indexOf(t), 1); };
const v3 = (x, y, z) => new THREE.Vector3(x, y, z);
const tmp = v3();
function project(p) {
  tmp.copy(p).applyMatrix4(camera.matrixWorldInverse);
  const front = camera === ortho || tmp.z < -0.05;
  tmp.applyMatrix4(camera.projectionMatrix);
  return { x: (tmp.x + 1) / 2 * innerWidth, y: (1 - tmp.y) / 2 * innerHeight, front };
}
/** The visible point of a segment closest to its middle, so long walls stay labelled. */
function along(a, b) {
  let best = null;
  const p = v3();
  for (let i = 1; i < 24; i++) {
    const s = project(p.lerpVectors(a, b, i / 24));
    if (!s.front || s.x < 50 || s.x > innerWidth - 50 || s.y < 30 || s.y > innerHeight - 150) continue;
    const cost = Math.abs(i / 24 - 0.5) + Math.abs(s.x / innerWidth - 0.5) * 0.4;
    if (!best || cost < best.cost) best = { ...s, cost };
  }
  return best;
}
function drawTags() {
  const boxes = [];                                   // labels never cover each other or the hint
  if ($("hint").textContent) { const r = $("hint").getBoundingClientRect(); boxes.push([r.x, r.y, r.width, r.height]); }
  for (const t of tags) {
    const s = t.on ? t.place() : null;
    if (!s || !s.front && s.front !== undefined) { t.node.style.visibility = "hidden"; continue; }
    const w = t.node.offsetWidth, h = t.node.offsetHeight;
    const x = s.x - w / 2, y = s.y - h / 2;
    const hit = boxes.some((b) => x < b[0] + b[2] && x + w > b[0] && y < b[1] + b[3] && y + h > b[1]);
    if (hit) { t.node.style.visibility = "hidden"; continue; }
    boxes.push([x, y, w, h]);
    t.node.style.visibility = "visible";
    t.node.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px)`;
  }
}

// ---- lines ------------------------------------------------------------------------------
const lineMat = (color, hidden) => new THREE.MeshBasicMaterial({
  color, transparent: true, opacity: hidden ? 0.35 : 1, depthWrite: false,
  depthFunc: hidden ? THREE.GreaterDepth : THREE.LessEqualDepth });
const MATS = {};
function bar(a, b, color = 0x354b32, thick = 0.014) {
  const g = new THREE.Group();
  const len = a.distanceTo(b);
  const geo = new THREE.BoxGeometry(thick, thick, len);
  for (const hidden of [false, true]) {
    const mat = MATS[color + hidden] ||= lineMat(color, hidden);
    const m = new THREE.Mesh(geo, mat);
    m.position.copy(a).lerp(b, 0.5);
    m.lookAt(b);
    m.renderOrder = 5;
    g.add(m);
  }
  return g;
}

// ---- wall sizes -------------------------------------------------------------------------
const sizes = new THREE.Group();
scene.add(sizes);
const guess = (side) => room.unseen.includes(side);
const sizeTags = [];
function drawSizes() {
  sizes.clear();
  sizeTags.splice(0).forEach(dropTag);
  if (!state.tools.sizes) return;
  const out = state.mode === "look" ? -0.05 : 0.28;   // inside when standing in, outside otherwise
  const y = state.mode === "look" ? 0.03 : 0.02;
  const X = half.x + out, Z = half.z + out;
  const rows = [
    [v3(-half.x, y, -Z), v3(half.x, y, -Z), W, guess("left") || guess("right")],
    [v3(-X, y, -half.z), v3(-X, y, half.z), D, guess("far") || guess("door")],
    [v3(X, y, -half.z), v3(X, y, half.z), D, guess("far") || guess("door")],
    [v3(-half.x, y, Z), v3(half.x, y, Z), W, guess("left") || guess("right")],
  ];
  if (state.mode !== "plan") {
    const c = half.x - (state.mode === "look" ? 0.05 : -0.05), d = half.z - (state.mode === "look" ? 0.05 : -0.05);
    for (const [sx, sz] of [[-1, -1], [1, 1]])
      rows.push([v3(sx * c, 0, sz * d), v3(sx * c, H, sz * d), H, guess("ceiling") || guess("floor"), " high"]);
  }
  for (const [a, b, len, unsure, suffix] of rows) {
    const mid = a.clone().lerp(b, 0.5).setY(0);
    // Seen from outside, the same size on both sides is clutter: label the near side only.
    const near = () => state.mode !== "doll" || mid.x * persp.position.x + mid.z * persp.position.z > 0;
    sizes.add(bar(a, b, unsure ? 0x8a5a00 : 0x354b32));
    const dir = b.clone().sub(a).normalize();
    const tick = Math.abs(dir.y) > 0.5 ? v3(0.06, 0, 0.06) : v3(dir.z, 0, dir.x).multiplyScalar(0.07);
    for (const p of [a, b]) sizes.add(bar(p.clone().sub(tick), p.clone().add(tick), unsure ? 0x8a5a00 : 0x354b32));
    sizeTags.push(tag((unsure ? "about " : "") + ftIn(len) + (suffix || ""), unsure ? "guess" : "", () => near() && along(a, b)));
  }
}

// ---- doors, windows, furniture ----------------------------------------------------------
const marks = new THREE.Group();
scene.add(marks);
const markTags = [];
for (const it of room.items) {
  const [x, y, z] = it.centre, [w, h, d] = it.size;
  if (it.wall) {
    const side = it.wall === "left" || it.wall === "right";
    const colour = it.kind === "window" ? 0x4f86b8 : 0x698766;
    const a = side ? v3(x, 0.03, z - d / 2) : v3(x - w / 2, 0.03, z);
    const b = side ? v3(x, 0.03, z + d / 2) : v3(x + w / 2, 0.03, z);
    marks.add(bar(a, b, colour, 0.09));
    const width = side ? d : w;
    markTags.push(tag(`${it.label} ${ftIn(width)} wide`, "thing", () => project(v3(x, Math.min(y, H), z))));
  } else {
    markTags.push(tag(`${it.label} ${ftIn(Math.max(w, d))} × ${ftIn(Math.min(w, d))}`, "thing",
      () => project(v3(x, y + h / 2, z))));
  }
}

// ---- spots to stand on ------------------------------------------------------------------
const spots = new THREE.Group();
scene.add(spots);
room.spots.forEach((s) => {
  const m = new THREE.Mesh(new THREE.RingGeometry(0.11, 0.16, 32),
    new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.9, depthWrite: false }));
  m.rotation.x = -Math.PI / 2;
  m.position.set(s[0], 0.02, s[1]);
  m.renderOrder = 4;
  spots.add(m);
});

// ---- obstacles (floor grid of what already stands in the room) --------------------------
const grid = room.grid;                               // {cell, nx, nz, tops: heights in metres}
function blockedAt(x, z, h) {
  const i = Math.floor((x + half.x) / grid.cell), k = Math.floor((z + half.z) / grid.cell);
  if (i < 0 || k < 0 || i >= grid.nx || k >= grid.nz) return true;
  const c = grid.tops[k * grid.nx + i];
  return c[0] < h && c[1] > 0.12;                     // lowest and highest surface in this cell
}
const overlap = (x, z, w, d, h) => {
  if (Math.abs(x) + w / 2 > half.x + 0.02 || Math.abs(z) + d / 2 > half.z + 0.02) return "wall";
  let hits = 0, all = 0;
  for (let a = -w / 2 + 0.05; a < w / 2; a += 0.1)
    for (let b = -d / 2 + 0.05; b < d / 2; b += 0.1) { all++; if (blockedAt(x + a, z + b, h)) hits++; }
  return hits > Math.max(1, all * 0.04) ? "thing" : null;
};

// ---- state and cameras ------------------------------------------------------------------
const state = { mode: "look", tools: { sizes: true, measure: false, fit: false, person: false, ask: false } };
const EYE = Math.min(1.6, H - 0.3);
const look = { x: room.start.x, z: room.start.z, yaw: room.start.yaw, pitch: -0.12, fov: 75, vy: 0, vp: 0 };
const doll = { yaw: 0.6, pitch: 0.85, dist: 1, vy: 0, vp: 0 };
const plan = { zoom: 1 };
const panel = () => [$("fit"), $("ask")].find((p) => !p.hidden);     // what covers the bottom of the screen
let walk = null, touched = false, turned = false;

function aim() {
  const a = innerWidth / innerHeight;
  if (state.mode === "look") {
    camera = persp;
    // Keep a sensible horizontal view on tall phones.
    persp.fov = a < 1 ? clamp(look.fov * 1.12, 30, 95) : look.fov;
    persp.position.set(look.x, EYE, look.z);
    persp.rotation.set(look.pitch, look.yaw, 0, "YXZ");
  } else if (state.mode === "doll") {
    camera = persp;
    persp.fov = 40;
    const r = Math.hypot(W, D, H) / 2;
    const base = r / Math.sin(THREE.MathUtils.degToRad(20)) / Math.min(1, a) * (panel() ? 1.3 : 1.16);
    const dist = base * doll.dist;
    const c = v3(0, H * 0.32, 0);
    persp.position.set(c.x + dist * Math.cos(doll.pitch) * Math.sin(doll.yaw),
      c.y + dist * Math.sin(doll.pitch), c.z + dist * Math.cos(doll.pitch) * Math.cos(doll.yaw));
    persp.lookAt(c);
  } else {
    camera = ortho;
    const padX = 170 / innerWidth, padY = (panel() ? 400 : 330) / innerHeight;
    const s = Math.max(W / (a * Math.max(0.3, 1 - padX)), D / Math.max(0.3, 1 - padY)) / plan.zoom / 2;
    ortho.left = -s * a; ortho.right = s * a; ortho.top = s; ortho.bottom = -s;
    ortho.position.set(0, H + 5, 0);
    ortho.up.set(0, 0, -1);
    ortho.lookAt(0, 0, 0);
  }
  // Lift the outside views clear of whatever covers the bottom of the screen.
  const lift = panel() ? panel().offsetHeight * 0.4 : 0;
  if (state.mode === "look") persp.clearViewOffset();
  else camera.setViewOffset(innerWidth, innerHeight, 0, (state.mode === "doll" ? 40 : 0) + lift, innerWidth, innerHeight);
  camera.aspect = a;
  camera.updateProjectionMatrix();
  camera.updateMatrixWorld();
}

function applyMode(mode) {
  state.mode = mode;
  document.querySelectorAll("[data-mode]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.mode === mode));
  spots.visible = mode === "look";
  marks.visible = mode !== "look";
  markTags.forEach((t) => { t.on = mode !== "look"; });
  look.vy = look.vp = doll.vy = doll.vp = 0;
  drawSizes();
  hint();
  redraw();
}

function hint(text) {
  if (text !== undefined) { $("hint").textContent = text; return; }
  if (state.tools.fit) return hint("");
  if (state.tools.ask) return hint(ask.point ? "" : "Tap the spot you mean");
  if (state.tools.measure) return hint(tape.points.length === 1 ? "Now tap the other end" : "Tap two points to measure between them");
  if (state.mode === "doll" && !turned) return hint("Swipe to turn the room. Pinch to zoom.");
  hint(state.mode === "look" && !touched ? "Swipe to look around. Tap a white ring to walk there." : "");
}

// ---- pointer input ----------------------------------------------------------------------
const pointers = new Map();
const cv = $("view");
let moved = 0, pinch = 0, dragBox = false;
const ray = new THREE.Raycaster();
function rayAt(e) {
  aim();
  ray.setFromCamera(new THREE.Vector2(e.clientX / innerWidth * 2 - 1, 1 - e.clientY / innerHeight * 2), camera);
  return ray;
}
const hitAt = (e) => rayAt(e).intersectObjects([solid, shell], true)[0];
const surfaceAt = (e) => hitAt(e)?.point;
function floorAt(e) {
  const p = v3();
  return rayAt(e).ray.intersectPlane(new THREE.Plane(v3(0, 1, 0), 0), p) ? p : null;
}
cv.addEventListener("pointerdown", (e) => {
  cv.setPointerCapture(e.pointerId);
  pointers.set(e.pointerId, [e.clientX, e.clientY]);
  if (pointers.size === 1) {
    moved = 0;
    look.vy = look.vp = doll.vy = doll.vp = 0;
    dragBox = !!(piece && rayAt(e).intersectObject(piece.mesh, false).length);
    if (dragBox) { const p = floorAt(e); piece.grab = p ? [piece.x - p.x, piece.z - p.z] : [0, 0]; }
  }
  pinch = 0;
});
cv.addEventListener("pointermove", (e) => {
  const last = pointers.get(e.pointerId);
  if (!last) return;
  const dx = e.clientX - last[0], dy = e.clientY - last[1];
  pointers.set(e.pointerId, [e.clientX, e.clientY]);
  moved += Math.abs(dx) + Math.abs(dy);
  if (pointers.size === 2) {
    const [a, b] = [...pointers.values()];
    const gap = Math.hypot(a[0] - b[0], a[1] - b[1]);
    if (pinch) zoom(pinch / gap);
    pinch = gap;
    return redraw();
  }
  if (moved < 6) return;
  if (!touched || state.mode === "doll" && !turned) { touched = true; turned ||= state.mode === "doll"; hint(); }
  if (dragBox) {
    const p = floorAt(e);
    if (p) movePiece(p.x + piece.grab[0], p.z + piece.grab[1]);
  } else if (state.mode === "look") {
    const k = THREE.MathUtils.degToRad(persp.fov) / innerHeight;    // the picture follows the finger
    look.yaw += dx * k; look.pitch = clamp(look.pitch + dy * k, -1.35, 1.35);
    look.vy = dx * k; look.vp = dy * k;
  } else if (state.mode === "doll") {
    doll.yaw -= dx * 0.007; doll.pitch = clamp(doll.pitch + dy * 0.006, 0.15, 1.5);
    doll.vy = -dx * 0.007;
  }
  redraw();
});
function up(e) {
  if (!pointers.delete(e.pointerId) || pointers.size) return;
  if (moved < 6 && e.type === "pointerup") tap(e);
  dragBox = false;
}
cv.addEventListener("pointerup", up);
cv.addEventListener("pointercancel", up);
cv.addEventListener("wheel", (e) => { e.preventDefault(); zoom(Math.exp(e.deltaY * 0.001)); redraw(); }, { passive: false });
function zoom(f) {
  if (state.mode === "look") look.fov = clamp(look.fov * f, 30, 85);
  else if (state.mode === "doll") doll.dist = clamp(doll.dist * f, 0.4, 1.6);
  else plan.zoom = clamp(plan.zoom / f, 0.7, 3);
}
cv.addEventListener("keydown", (e) => {
  const turn = { ArrowLeft: [1, 0], ArrowRight: [-1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
  if (!turn) return;
  e.preventDefault();
  if (state.mode === "look") { look.yaw += turn[0] * 0.12; look.pitch = clamp(look.pitch + turn[1] * 0.1, -1.35, 1.35); }
  else if (state.mode === "doll") { doll.yaw -= turn[0] * 0.12; doll.pitch = clamp(doll.pitch + turn[1] * 0.1, 0.15, 1.5); }
  redraw();
});

function tap(e) {
  if (state.tools.measure) return tape.tap(surfaceAt(e));
  if (state.tools.ask) return ask.tap(hitAt(e));
  if (state.mode !== "look" || dragBox) return;
  const p = floorAt(e);
  const hit = surfaceAt(e);
  if (!p || !hit) return;
  let near = null;
  for (const s of room.spots) {
    const q = project(v3(s[0], 0, s[1]));
    const gap = Math.hypot(q.x - e.clientX, q.y - e.clientY);
    if (q.front && gap < 46 && (!near || gap < near.gap)) near = { gap, x: s[0], z: s[1] };
  }
  if (!near && hit.y < 0.15) near = { x: p.x, z: p.z };             // tapped open floor
  if (!near) return;
  const x = clamp(near.x, -half.x + 0.35, half.x - 0.35), z = clamp(near.z, -half.z + 0.35, half.z - 0.35);
  walk = { from: [look.x, look.z], to: [x, z], t: reduce ? 1 : 0 };
  touched = true; hint(); redraw();
}

// ---- measure tool -----------------------------------------------------------------------
const tape = {
  points: [], group: new THREE.Group(), tag: null,
  clear() { this.points = []; this.group.clear(); if (this.tag) dropTag(this.tag); this.tag = null; redraw(); },
  tap(p) {
    if (!p) return;
    if (this.points.length === 2) this.clear();
    this.points.push(p.clone());
    const dot = new THREE.Mesh(new THREE.SphereGeometry(0.03, 16, 12), new THREE.MeshBasicMaterial({ color: 0x212721, depthTest: false }));
    dot.position.copy(p); dot.renderOrder = 7;
    this.group.add(dot);
    if (this.points.length === 2) {
      const [a, b] = this.points;
      this.group.add(bar(a, b, 0x212721, 0.012));
      this.tag = tag(ftIn(a.distanceTo(b)), "tape", () => along(a, b) || project(a.clone().lerp(b, 0.5)));
    }
    hint(); redraw();
  },
};
scene.add(tape.group);

// ---- ask the owner ----------------------------------------------------------------------
/** Where a point is, in words an owner standing in the room can follow. */
function whereIs(p, unseen) {
  const about = (m) => { const n = Math.round(m * FT); return n < 1 ? "less than 1 ft" : `about ${n} ft`; };
  const near = 0.15;
  const item = room.items
    .filter((it) => [p.x, p.y, p.z].every((v, i) => Math.abs(v - it.centre[i]) <= it.size[i] / 2 + near))
    .sort((a, b) => a.size.reduce((s, v) => s * (v + 0.1), 1) - b.size.reduce((s, v) => s * (v + 0.1), 1))[0];
  if (item && unseen && !item.wall) {                 // striped: the surface that the furniture hides
    const [kind, word] = p.y < near ? ["floor", "under"] : H - p.y < near ? ["ceiling", "above"] : ["wall", "behind"];
    return { kind, name: `the ${kind} ${word} the ${item.label.toLowerCase()}` };
  }
  if (item) return { kind: item.kind, name: `the ${item.label.toLowerCase()}` };
  const left = p.x + half.x, right = half.x - p.x, far = p.z + half.z, door = half.z - p.z;
  const walls = { left: [left, "left wall", `${about(door)} from the door wall`],
    right: [right, "right wall", `${about(door)} from the door wall`],
    far: [far, "wall facing the door", left < right ? `${about(left)} from the left corner` : `${about(right)} from the right corner`],
    door: [door, "door wall", left < right ? `${about(left)} from the left wall` : `${about(right)} from the right wall`] };
  const spot = `${about(door)} in from the door wall, ${left < right ? `${about(left)} from the left wall` : `${about(right)} from the right wall`}`;
  if (p.y < 0.12) return { kind: "floor", name: `the floor, ${spot}` };
  if (H - p.y < 0.12) return { kind: "ceiling", name: `the ceiling, ${spot}` };
  const [gap, name, along] = Object.values(walls).sort((a, b) => a[0] - b[0])[0];
  if (gap < 0.2) return { kind: "wall", name: `the ${name}, ${about(p.y)} up and ${along}` };
  return { kind: "thing", name: `the thing standing ${spot}` };
}
const IDEAS = {
  room: ["Is this room still available?", "What are the rent and deposit?", "Can we do a short video call from the room?"],
  object: ["Does this stay in the room?", "Can you send a close-up photo?", "Is anything damaged here?"],
  thing: ["What is this?", "Does this stay in the room?", "Can you send a close-up photo?"],
  window: ["What is outside this window?", "Does it open fully?", "Is there a mosquito net?"],
  door: ["Where does this door lead?", "Does it lock from inside?"],
  wall: ["Is there any damp here?", "Is there a plug point here?", "Can you send a close-up photo?"],
  floor: ["Is anything damaged here?", "Can you send a close-up photo?"],
  ceiling: ["Is there any leak here?", "Can you send a close-up photo?"],
};
IDEAS.opening = IDEAS.door;
const NOT_FILMED = "This part was not filmed. Can you send a photo?";
const ask = {
  point: null, about: null, pin: new THREE.Group(),
  tap(hit) {
    if (!hit) return;
    // A ready-made question was about the last spot; one the renter typed is kept.
    if (Object.values(IDEAS).flat().concat(NOT_FILMED).includes($("ask-text").value)) $("ask-text").value = "";
    this.point = hit.point.clone();
    const unseen = hit.object.parent === shell;        // striped: the video never showed it
    this.about = { ...whereIs(this.point, unseen), unseen };
    this.pin.position.copy(this.point);
    this.pin.visible = true;
    this.show();
  },
  clear() { this.point = this.about = null; this.pin.visible = false; $("ask-text").value = ""; this.show(); },
  show() {
    const a = this.about;
    $("ask-about").textContent = a ? `About ${a.name}` : "About the whole room";
    const ideas = a?.unseen ? [NOT_FILMED, ...IDEAS[a.kind]] : IDEAS[a?.kind || "room"];
    $("ask-ideas").replaceChildren(...ideas.map((q) => {
      const b = el("button", "", q);
      b.onclick = () => { $("ask-text").value = q; this.link(); };
      return b;
    }));
    $("ask-ideas").scrollLeft = 0;
    this.link(); hint(); redraw();
  },
  message() {
    // A link on this computer or this Wi-Fi would not open for the owner.
    const online = /^https?:$/.test(location.protocol) && !/^(localhost|[\d.]+|\[.*\]|.*\.local)$/.test(location.hostname);
    return [`Hi, I'm looking at the 3D view of your room (${room.room_type}, ${ftIn(W)} × ${ftIn(D)}).`,
      `${this.about ? `About ${this.about.name}: ` : ""}${$("ask-text").value.trim()}`,
      ...(this.about && /left|right/.test(this.about.name) ? ["(Left and right are as you walk in.)"] : []),
      ...(online ? [location.href] : [])].join("\n");
  },
  link() {
    const ready = !!$("ask-text").value.trim(), a = $("ask-send");
    a.setAttribute("aria-disabled", !ready);
    if (ready) a.href = `https://wa.me/${contact}?text=${encodeURIComponent(this.message())}`;
    else a.removeAttribute("href");
  },
};
const contact = String(room.contact || "").replace(/\D/g, "");
$("ask-note").textContent = contact ? "You can read it once more before you send it."
  : "Pick the owner's chat in WhatsApp, then send it.";
for (const [r, colour, order] of [[0.055, 0xffffff, 8], [0.038, 0xc0492f, 9]]) {
  const m = new THREE.Mesh(new THREE.SphereGeometry(r, 20, 14), new THREE.MeshBasicMaterial({ color: colour, depthTest: false, transparent: true }));
  m.renderOrder = order;
  ask.pin.add(m);
}
ask.pin.visible = false;
scene.add(ask.pin);
$("ask-text").oninput = () => ask.link();
$("ask-close").onclick = () => { setTool("ask", false); $("ask-open").focus(); };

// ---- will it fit? -----------------------------------------------------------------------
const f = (ft) => ft / FT;
const PIECES = [                                      // common Indian furniture sizes, feet
  ["Single bed", 3, 6.25, 1.5], ["Queen bed", 5, 6.5, 1.5], ["King bed", 6, 6.5, 1.5],
  ["Study table", 4, 2, 2.5], ["Wardrobe", 3, 2, 6.5], ["3-seat sofa", 6.5, 3, 2.75],
  ["Washing machine", 2, 2, 2.9], ["Your own size", 0, 0, 0]];
let piece = null;
const gaps = new THREE.Group();
scene.add(gaps);
const gapTags = [];
PIECES.forEach(([name, w, d], i) => {
  const b = el("button", "", name);
  b.append(el("small", "", w ? `${w} × ${d} ft` : "Type it in"));
  b.setAttribute("aria-pressed", "false");
  b.onclick = () => {
    [...$("fit-items").children].forEach((c, k) => c.setAttribute("aria-pressed", k === i));
    $("fit-custom").hidden = !!w;
    if (w) place(...PIECES[i]);
  };
  $("fit-items").append(b);
});
$("fit-custom").onsubmit = (e) => {
  e.preventDefault();
  const v = ["w", "d", "h"].map((k) => parseFloat(e.target.elements[k].value));
  if (v.every((n) => n > 0 && n < 30)) place("Your item", ...v);
  else { $("fit-state").hidden = false; say("Enter sizes in feet, like 3.5", true); }
};
const say = (text, bad) => { $("fit-msg").textContent = text; $("fit-msg").className = bad ? "no" : ""; };

function place(name, w, d, h) {
  removePiece();
  piece = { name, w: f(w), d: f(d), h: f(h), x: 0, z: 0 };
  const geo = new THREE.BoxGeometry(1, 1, 1);
  piece.mesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: 0x698766, transparent: true, opacity: 0.62 }));
  piece.mesh.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({ color: 0x212721 })));
  scene.add(piece.mesh);
  piece.tag = tag(name, "thing", () => project(v3(piece.x, piece.h + 0.08, piece.z)));
  $("fit-state").hidden = false;
  const spot = freeSpot();
  piece.anywhere = !!spot;
  if (spot) { if (spot.turn) [piece.w, piece.d] = [piece.d, piece.w]; piece.x = spot.x; piece.z = spot.z; }
  movePiece(piece.x, piece.z);
  if (spot && state.mode === "look") {                // turn towards it
    look.yaw = Math.atan2(look.x - piece.x, look.z - piece.z);
    look.pitch = -0.3;
  }
}
/** First free position, preferring against a wall and in front of the viewer. */
function freeSpot() {
  let best = null;
  const dirX = -Math.sin(look.yaw), dirZ = -Math.cos(look.yaw);
  for (const turn of [false, true]) {
    const w = turn ? piece.d : piece.w, d = turn ? piece.w : piece.d;
    if (w > W || d > D) continue;
    for (let x = -half.x + w / 2; x <= half.x - w / 2 + 1e-6; x += 0.1)
      for (let z = -half.z + d / 2; z <= half.z - d / 2 + 1e-6; z += 0.1) {
        if (overlap(x, z, w, d, piece.h)) continue;
        const wall = Math.min(half.x - Math.abs(x) - w / 2, half.z - Math.abs(z) - d / 2);
        const dx = x - look.x, dz = z - look.z, r = Math.hypot(dx, dz) || 1;
        const cost = wall * 2 - (dx * dirX + dz * dirZ) / r * 0.8 + Math.abs(r - 2.4) * 0.3;
        if (!best || cost < best.cost) best = { x, z, turn, cost };
      }
  }
  return best;
}
function movePiece(x, z) {
  piece.x = clamp(x, -half.x + piece.w / 2, half.x - piece.w / 2);
  piece.z = clamp(z, -half.z + piece.d / 2, half.z - piece.d / 2);
  if (piece.w > W) piece.x = 0;
  if (piece.d > D) piece.z = 0;
  piece.mesh.scale.set(piece.w, piece.h, piece.d);
  piece.mesh.position.set(piece.x, piece.h / 2 + 0.005, piece.z);
  let hit = overlap(piece.x, piece.z, piece.w, piece.d, piece.h);
  if (piece.h > H) hit = "ceiling";
  piece.mesh.material.color.set(hit ? 0xc0492f : 0x698766);
  say(hit === "ceiling" ? "Too tall for this room" : hit === "wall" ? "Too long for this wall. Try turning it."
    : hit ? (piece.anywhere ? "Overlaps something here. Drag it." : "No free spot unless something moves out")
    : "Fits here", !!hit);
  // A fit closer than our own error is not a promise we can make.
  const spare = drawGaps(!!hit), err = room.error_pct / 100;
  if (spare && (spare.x < err * (piece.w + spare.x) || spare.z < err * (piece.d + spare.z)))
    say("Just fits here, too close to be sure from a video. Try another spot, or measure it on the visit.");
  redraw();
}
function drawGaps(off) {
  gaps.clear();
  gapTags.splice(0).forEach(dropTag);
  if (off) return null;
  const spare = { x: 0, z: 0 };
  for (const [ax, sign] of [["x", 1], ["x", -1], ["z", 1], ["z", -1]]) {
    const side = ax === "x" ? piece.w / 2 : piece.d / 2;
    const cross = (ax === "x" ? piece.d : piece.w) / 2 - 0.05;
    let free = 0;
    for (; free < 12; free += 0.05) {
      const at = piece[ax] + sign * (side + free);
      if (Math.abs(at) >= half[ax]) { free = half[ax] - Math.abs(piece[ax] + sign * side); break; }
      let stop = false;
      for (let c = -cross; c <= cross && !stop; c += 0.1)
        stop = ax === "x" ? blockedAt(at, piece.z + c, 1.9) : blockedAt(piece.x + c, at, 1.9);
      if (stop) break;
    }
    spare[ax] += free;
    if (free < 0.08) continue;
    const a = v3(piece.x, 0.04, piece.z), b = a.clone();
    a[ax] += sign * side; b[ax] += sign * (side + free);
    gaps.add(bar(a, b, 0x698766, 0.012));
    gapTags.push(tag(ftIn(free), "gap", () => project(a.clone().lerp(b, 0.5))));
  }
  return spare;
}
function removePiece() {
  if (!piece) return;
  scene.remove(piece.mesh);
  dropTag(piece.tag);
  drawGaps(true);
  piece = null;
  $("fit-state").hidden = true;
  redraw();
}
$("fit-turn").onclick = () => { if (piece) { [piece.w, piece.d] = [piece.d, piece.w]; movePiece(piece.x, piece.z); } };
$("fit-remove").onclick = removePiece;
$("fit-close").onclick = () => setTool("fit", false);

// ---- person for scale -------------------------------------------------------------------
const person = (() => {
  const c = document.createElement("canvas");
  c.width = 128; c.height = 384;
  const g = c.getContext("2d");
  g.fillStyle = "#354b32";
  const round = (x, y, w, h, r) => { g.beginPath(); g.roundRect ? g.roundRect(x, y, w, h, r) : g.rect(x, y, w, h); g.fill(); };
  g.beginPath(); g.arc(64, 28, 25, 0, 7); g.fill();
  round(30, 60, 68, 150, 26); round(12, 66, 20, 138, 10); round(96, 66, 20, 138, 10);
  round(35, 180, 26, 202, 11); round(67, 180, 26, 202, 11);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  const tall = f(5.5);
  const s = new THREE.Mesh(new THREE.PlaneGeometry(tall / 3, tall),
    new THREE.MeshBasicMaterial({ map: t, transparent: true, side: THREE.DoubleSide, alphaTest: 0.4 }));
  s.visible = false;
  s.position.y = tall / 2;
  let best = [0, 0], cost = 1e9;
  for (let x = -half.x + 0.4; x < half.x - 0.4; x += 0.15)
    for (let z = -half.z + 0.4; z < half.z - 0.4; z += 0.15) {
      if (overlap(x, z, 0.5, 0.4, 1.7)) continue;
      const v = Math.abs(Math.hypot(x - look.x, z - look.z) - 2.3) + Math.abs(x) * 0.2;
      if (v < cost) { cost = v; best = [x, z]; }
    }
  s.position.x = best[0]; s.position.z = best[1];
  scene.add(s);
  const t2 = tag("5′ 6″ person", "thing", () => project(v3(best[0], tall + 0.12, best[1])));
  t2.on = false;
  return { mesh: s, tag: t2 };
})();

// ---- buttons ----------------------------------------------------------------------------
function setTool(name, on) {
  state.tools[name] = on;
  const solo = ["measure", "fit", "ask"];               // these use the next tap, so one at a time
  if (on && solo.includes(name)) solo.forEach((t) => { if (t !== name && state.tools[t]) setTool(t, false); });
  document.querySelector(`[data-tool=${name}]`).setAttribute("aria-pressed", on);
  if (name === "sizes") drawSizes();
  if (name === "measure" && !on) tape.clear();
  if (name === "fit") { $("fit").hidden = !on; document.body.classList.toggle("fitting", on); if (!on) removePiece(); }
  if (name === "ask") { $("ask").hidden = !on; document.body.classList.toggle("asking", on); ask.clear(); }
  if (name === "person") {
    person.mesh.visible = person.tag.on = on;
    if (on && state.mode === "look") {
      const p = person.mesh.position;
      look.yaw = Math.atan2(look.x - p.x, look.z - p.z);
      look.pitch = -0.18;
    }
  }
  hint(); redraw();
}
document.querySelectorAll("[data-tool]").forEach((b) => { b.onclick = () => { touched = true; setTool(b.dataset.tool, !state.tools[b.dataset.tool]); }; });
document.querySelectorAll("[data-mode]").forEach((b) => { b.onclick = () => { touched = true; applyMode(b.dataset.mode); }; });

// ---- text -------------------------------------------------------------------------------
$("kind").textContent = room.room_type;
$("size").textContent = `${ftIn(W)} × ${ftIn(D)}`;
$("sub").textContent = `${room.area_sqft} sq ft, ${guess("ceiling") ? "ceiling not filmed" : `${ftIn(H)} high`}`;
document.title = `${room.room_type}, ${ftIn(W)} × ${ftIn(D)}`;

function details() {
  const b = $("sheet-body");
  const add = (tag, cls, text) => { const e = el(tag, cls, text); b.append(e); return e; };
  const table = (rows) => {
    const t = add("table");
    for (const [k, v] of rows) { const r = t.insertRow(); r.insertCell().textContent = k; r.insertCell().textContent = v; }
  };
  add("h2", "", room.room_type);
  if (room.summary) add("p", "", room.summary);
  room.notes.forEach((n) => add("p", "flag", n));
  add("h3", "", "Sizes");
  const names = { left: "Left wall", right: "Right wall", far: "Wall facing the door", door: "Door wall" };
  table([...Object.entries(names).map(([k, n]) => [n, ftIn(k === "left" || k === "right" ? D : W)]),
    ["Floor to ceiling", guess("ceiling") ? "Not filmed" : ftIn(H)], ["Floor area", `${room.area_sqft} sq ft`]]);
  add("p", "quiet", "Left and right are as you walk in through the door.");
  if (room.items.length) {
    add("h3", "", "In the room");
    table(room.items.map((it) => {
      const [w, h, d] = it.size;
      return [it.label, it.wall ? `${ftIn(it.wall === "left" || it.wall === "right" ? d : w)} × ${ftIn(h)} high`
        : `${ftIn(Math.max(w, d))} × ${ftIn(Math.min(w, d))} × ${ftIn(h)} high`];
    }));
  }
  add("h3", "", "How sure are these sizes?");
  add("p", "", `Within about ${room.error_pct}%, so a 10 ft wall could be off by about ${Math.max(1, Math.round(room.error_pct * 1.2))} inches.`);
  if (room.references.length) {
    add("p", "quiet", "Checked against things of known size in the video:");
    const ul = add("ul", "quiet");
    const taped = room.references.some((r) => r.tape);
    const why = taped ? " (only a check, the tape decides)" : " (not used, it disagreed with the others)";
    room.references.forEach((r) => ul.append(el("li", "", r.tape
      ? `${r.object}: ${ftIn(r.known_ft / FT)}, set from the tape`
      : r.set && r.used ? `${r.object}: ${ftIn(r.known_ft / FT)}`
      : `${r.object}: should be ${ftIn(r.known_ft / FT)}, came out as ${ftIn(r.got_ft / FT)}${r.used ? "" : why}`)));
  } else add("p", "quiet", "No object of known size was used to check the scale, so treat these as estimates.");
  add("p", "quiet", `The video showed ${room.seen_pct}% of the room's surfaces. Striped areas were not filmed.`);
  if (room.visit_checks.length) {
    add("h3", "", "Confirm on your visit");
    const ol = add("ol");
    room.visit_checks.forEach((c) => ol.append(el("li", "", c)));
  }
  const row = add("div", "row");
  const glb = el("button", "", "Download 3D file (.glb)");
  glb.onclick = () => {
    const a = el("a");
    a.href = URL.createObjectURL(new Blob([glbBytes], { type: "model/gltf-binary" }));
    a.download = "room.glb"; a.click();
  };
  row.append(glb);
  if (navigator.share && location.protocol.startsWith("http")) {
    const s = el("button", "", "Share");
    s.onclick = () => navigator.share({ title: document.title, url: location.href }).catch(() => {});
    row.append(s);
  }
}
details();
function sheet(open) {
  $("sheet").hidden = !open;
  $("info").setAttribute("aria-expanded", open);
  (open ? $("sheet-close") : $("info")).focus();
}
$("info").onclick = () => sheet(true);
$("sheet-close").onclick = () => sheet(false);
addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if (!$("sheet").hidden) sheet(false);
  else if (state.tools.ask) $("ask-close").click();
});

// ---- loop -------------------------------------------------------------------------------
function resize() { renderer.setSize(innerWidth, innerHeight, false); redraw(); }
addEventListener("resize", resize);
let then = 0;
function step(now) {
  const dt = Math.min(0.05, (now - then) / 1000);
  then = now;
  if (walk) {
    walk.t = Math.min(1, walk.t + dt / 0.9);
    const s = walk.t * walk.t * (3 - 2 * walk.t);
    look.x = walk.from[0] + (walk.to[0] - walk.from[0]) * s;
    look.z = walk.from[1] + (walk.to[1] - walk.from[1]) * s;
    if (walk.t === 1) walk = null;
    dirty = true;
  }
  if (!pointers.size && !reduce) {                    // let a swipe glide to a stop
    const v = state.mode === "look" ? look : state.mode === "doll" ? doll : null;
    if (v && Math.abs(v.vy) + Math.abs(v.vp) > 0.0004) {
      const k = Math.exp(-dt * 5);
      v.yaw += v.vy *= k;
      if (state.mode === "look") v.pitch = clamp(v.pitch + (v.vp *= k), -1.35, 1.35);
      dirty = true;
    }
    if (!touched && state.mode === "look" && !walk) { look.yaw = room.start.yaw + Math.sin(now / 2600) * 0.16; dirty = true; }
  }
  if (dirty) {
    dirty = false;
    aim();
    if (person.mesh.visible) person.mesh.rotation.y = state.mode === "plan" ? 0 : Math.atan2(camera.position.x - person.mesh.position.x, camera.position.z - person.mesh.position.z);
    spots.children.forEach((s) => { s.visible = Math.hypot(s.position.x - look.x, s.position.z - look.z) > 0.5; });
    renderer.render(scene, camera);
    drawTags();
  }
}
function frame(now) { step(now); requestAnimationFrame(frame); }
resize();
applyMode("look");
requestAnimationFrame(frame);
window.roomView = { state, look, doll, applyMode, setTool, tape, ask, whereIs, get piece() { return piece; },
  redraw, draw() { dirty = true; step(performance.now()); } };   // for tests
})();

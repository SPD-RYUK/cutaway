// The demo at the top of cutaway's README: a path-traced architectural cutaway of ResNet-18.
// A translucent blank tensor (3, 224, 224) enters the sealed anodized housing, triggering an
// ISO Section A-A cutaway sweep that uncovers all 26 ResNet-18 prisms and 7 residual shortcut
// conduits in real 3D, before an orbital crane aligns and crystallizes them into the exact
// publication diagram cutaway saves. data.ts, figure.png, and shell-front.png come from export.py.
import { createMemo, easeInOut, easeOut, film, For, mix, ramp, Show, spring, useFrame } from "raea";
import * as THREE from "three/webgpu";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { CUT_END, CUT_START, cutPageX, FPS, S, score, SECONDS, timeWhenCutReaches } from "./audio";
import data from "./data";
import figure from "./figure.png";
import fonts from "./fonts";
import {
  makeAnodizedTexture,
  makeDraftingFloorTexture,
  makeEndCapTexture,
  makeHatchTexture,
  makeShellFrontTexture,
} from "./textures";

const W = 1280;
const H = 720;

const INK = "#181a1f";
const MUTED = "#4d5461";
const HAIRLINE = "#cfd5de";
const VERMILION = "#c4432b"; // ISO section plane & highlight accent
const SANS = "Geist, Helvetica, Arial, sans-serif";
const MONO = "'Source Code Pro', monospace";

// 3D world space mapping (1 world unit = 100 cutaway page units)
const SC = 0.01;
const MX = (S.x0 + S.x1) / 2;
const Y_AXIS = 1.04; // Coaxial optical centerline shared by all 26 blocks
const wx = (px: number) => (px - MX) * SC;

// Machined outer shell envelope in 3D meters
const SX0 = wx(S.x0);
const SX1 = wx(S.x1);
const SHELL_LEN = SX1 - SX0;
const SY0 = 0.05;
const SY1 = 2.05;
const SHELL_H = SY1 - SY0;
const SHELL_CY = (SY0 + SY1) / 2;
const SZ = 0.88;
const WALL = 0.135;

// Exact figure placement when shown at full width (Beat 3 landing & Beat 5 end card)
const FIG_SCALE = (W * 0.945) / data.width;
const FIG_W = data.width * FIG_SCALE;
const FIG_H = data.height * FIG_SCALE;
const FIG_LEFT = (W - FIG_W) / 2;
const FIG_TOP_CENTER = (H - FIG_H) / 2 - 12;
const FIG_TOP_END = 62;

// Precomputed reveal times & bevel geometries for every ResNet-18 block
const blockMeta = data.blocks.map((b, idx) => {
  const revealAt = timeWhenCutReaches(b.x + b.w * 0.45);
  const w = b.w * SC;
  const h = b.h * SC;
  const d = Math.max(b.d * SC, 0.06);
  const cx = wx(b.x + b.w / 2);
  const hasAct = b.parts.length === 2;
  const bandW = hasAct ? b.parts[1].w * SC : 0;
  const mainW = hasAct ? w - bandW : w;
  const mainCx = wx(b.x + (hasAct ? (b.w - b.parts[1].w) / 2 : b.w / 2));
  const bandCx = hasAct ? wx(b.x + b.w - b.parts[1].w / 2) : cx;
  const bevel = Math.min(w, h, d) * 0.09;
  const mainGeo =
    b.kind === "add"
      ? null
      : new RoundedBoxGeometry(
          Math.max(mainW - (hasAct ? 0.002 : 0), 0.02),
          h,
          d,
          3,
          Math.min(bevel, 0.022),
        );
  const bandGeo = hasAct
    ? new RoundedBoxGeometry(
        Math.max(bandW - 0.002, 0.015),
        h * 0.996,
        d * 0.996,
        3,
        Math.min(bevel * 0.7, 0.016),
      )
    : null;
  return {
    ...b,
    idx,
    revealAt,
    w,
    h,
    d,
    cx,
    hasAct,
    mainCx,
    bandCx,
    mainGeo,
    bandGeo,
    baseColor: b.parts[0].front,
    actColor: hasAct ? b.parts[1].front : "#f0a04b",
  };
});

// Build smooth 3D rounded-elbow TubeGeometry for each of ResNet-18's 7 residual shortcut conduits
const arcMeta = data.arcs.map((a, idx) => {
  const src = blockMeta[a.source];
  const tgt = blockMeta[a.target];
  const yTopSrc = src.kind === "add" ? Y_AXIS + 0.08 : Y_AXIS + src.h / 2;
  const yTopTgt = Y_AXIS + 0.085;
  const levelPage = a.points[1][1];
  const archY = Y_AXIS + 0.56 + ((60 - levelPage) / 34) * 0.22;
  const x0 = src.kind === "add" ? src.cx + 0.04 : src.cx;
  const x1 = tgt.cx - 0.04;
  const r = 0.055;

  const path = new THREE.CurvePath<THREE.Vector3>();
  const p0 = new THREE.Vector3(x0, yTopSrc, 0);
  const p1 = new THREE.Vector3(x0, archY - r, 0);
  const p2 = new THREE.Vector3(x0 + r, archY, 0);
  const p3 = new THREE.Vector3(x1 - r, archY, 0);
  const p4 = new THREE.Vector3(x1, archY - r, 0);
  const p5 = new THREE.Vector3(x1, yTopTgt + 0.045, 0);

  path.add(new THREE.LineCurve3(p0, p1));
  path.add(new THREE.QuadraticBezierCurve3(p1, new THREE.Vector3(x0, archY, 0), p2));
  path.add(new THREE.LineCurve3(p2, p3));
  path.add(new THREE.QuadraticBezierCurve3(p3, new THREE.Vector3(x1, archY, 0), p4));
  path.add(new THREE.LineCurve3(p4, p5));

  const tubeGeo = new THREE.TubeGeometry(path, 44, 0.015, 10, false);
  const startT = src.revealAt + 0.05;
  const endT = Math.max(tgt.revealAt, startT + 0.42);
  return { ...a, idx, path, tubeGeo, x0, x1, yTopSrc, yTopTgt, archY, startT, endT };
});

// Inter-block centerline steel connectors between consecutive blocks
const connectors = blockMeta.slice(0, -1).map((a, i) => {
  const b = blockMeta[i + 1];
  const xStart = a.kind === "add" ? a.cx + 0.08 : a.cx + a.w / 2;
  const xEnd = b.kind === "add" ? b.cx - 0.08 : b.cx - b.w / 2;
  const len = Math.max(xEnd - xStart, 0.02);
  return { cx: (xStart + xEnd) / 2, len, xEnd, revealAt: b.revealAt };
});

// Shared static geometries
const addDiscGeo = new THREE.CylinderGeometry(0.084, 0.084, 0.05, 28);
addDiscGeo.rotateX(Math.PI / 2);
const addOuterRingGeo = new THREE.TorusGeometry(0.084, 0.012, 10, 28);
const addReluRingGeo = new THREE.TorusGeometry(0.061, 0.014, 10, 28);
const plusHGeo = new THREE.BoxGeometry(0.084, 0.016, 0.062);
const plusVGeo = new THREE.BoxGeometry(0.016, 0.084, 0.062);
const arrowDownGeo = new THREE.ConeGeometry(0.029, 0.068, 12);
arrowDownGeo.rotateX(Math.PI);
const pulseBeadGeo = new THREE.SphereGeometry(0.038, 14, 14);
const waferGeo = new RoundedBoxGeometry(0.115, 1.155, 1.155, 3, 0.014);
const footGeo = new RoundedBoxGeometry(0.55, 0.05, 1.6, 2, 0.008);

// Seamless wide curved photography studio cyclorama
function makeCycloramaGeo() {
  const width = 220;
  const profile: [number, number][] = [];
  profile.push([0, 95], [0, -9.5]);
  const R = 7.5;
  const segs = 20;
  for (let i = 1; i <= segs; i++) {
    const a = (i / segs) * (Math.PI / 2);
    profile.push([R - Math.cos(a) * R, -9.5 - Math.sin(a) * R]);
  }
  profile.push([28, -9.5 - R]);

  const positions: number[] = [];
  const uvs: number[] = [];
  const indices: number[] = [];
  let vDist = 0;
  for (let i = 0; i < profile.length; i++) {
    const [y, z] = profile[i];
    if (i > 0) vDist += Math.hypot(y - profile[i - 1][0], z - profile[i - 1][1]);
    positions.push(-width / 2, y, z, width / 2, y, z);
    uvs.push(0, vDist / 16, width / 16, vDist / 16);
    if (i < profile.length - 1) {
      const k = i * 2;
      indices.push(k, k + 1, k + 2, k + 1, k + 3, k + 2);
    }
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute("uv", new THREE.Float32BufferAttribute(uvs, 2));
  geo.setIndex(indices);
  geo.computeVertexNormals();
  return geo;
}

const cycloramaGeo = makeCycloramaGeo();

// Reusable dynamic quad for the silk-screened anodized front plate so UVs slice cleanly at cutX
const frontPlateGeo = new THREE.BufferGeometry();
const fpPos = new Float32Array(12);
const fpUv = new Float32Array(8);
const fpNorm = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]);
frontPlateGeo.setAttribute("position", new THREE.BufferAttribute(fpPos, 3));
frontPlateGeo.setAttribute("normal", new THREE.BufferAttribute(fpNorm, 3));
frontPlateGeo.setAttribute("uv", new THREE.BufferAttribute(fpUv, 2));
frontPlateGeo.setIndex([0, 1, 2, 1, 3, 2]);

function updateFrontPlate(cutX: number) {
  const x0 = Math.max(cutX, SX0);
  const x1 = SX1;
  const u0 = Math.min(Math.max((x0 - SX0) / SHELL_LEN, 0), 1);
  const z = SZ + 0.002;
  fpPos.set([x0, SY0, z, x1, SY0, z, x0, SY1, z, x1, SY1, z]);
  fpUv.set([u0, 0, 1, 0, u0, 1, 1, 1]);
  frontPlateGeo.attributes.position.needsUpdate = true;
  frontPlateGeo.attributes.uv.needsUpdate = true;
  frontPlateGeo.computeBoundingSphere();
}

// Create textures once (aspect-matched hatch repeats so all 4 cut walls show uniform crisp 45° ISO stripes)
const shellFrontTex = makeShellFrontTexture();
const hatchHorizTex = makeHatchTexture(7.5, 0.58);
const hatchVertTex = makeHatchTexture(0.58, 7.5);
const floorTex = makeDraftingFloorTexture();
const anodizedTex = makeAnodizedTexture();
const endCapTex = makeEndCapTexture();

type CamState = {
  pos: [number, number, number];
  look: [number, number, number];
  fov: number;
};

function cameraAt(t: number): CamState {
  const pIntro = easeInOut(ramp(t, 0.35, 2.35));
  const pClose = easeInOut(ramp(t, 2.15, 3.15)) * (1 - easeInOut(ramp(t, 7.1, 8.2)));
  const pCrane = easeInOut(ramp(t, 7.25, 9.05));

  const cutWorldX = wx(cutPageX(t));
  const trackX = Math.min(Math.max(cutWorldX - 0.85, SX0 + 1.85), SX1 - 1.45);

  const introPos: [number, number, number] = [
    mix(-13.4, -12.1, pIntro),
    mix(2.92, 2.22, pIntro),
    mix(18.6, 11.8, pIntro),
  ];
  const introLook: [number, number, number] = [
    mix(-1.55, SX0 + 1.85, pIntro),
    mix(0.92, 0.98, pIntro),
    0,
  ];

  const sweepPos: [number, number, number] = [
    trackX - 3.45,
    1.98 + Math.sin(ramp(t, CUT_START, CUT_END) * Math.PI) * 0.22,
    8.15,
  ];
  const sweepLook: [number, number, number] = [trackX + 0.65, 0.88, 0];

  const preCranePos: [number, number, number] = [
    mix(introPos[0], sweepPos[0], pClose),
    mix(introPos[1], sweepPos[1], pClose),
    mix(introPos[2], sweepPos[2], pClose),
  ];
  const preCraneLook: [number, number, number] = [
    mix(introLook[0], sweepLook[0], pClose),
    mix(introLook[1], sweepLook[1], pClose),
    0,
  ];

  const endFov = 11.2;
  const endPos: [number, number, number] = [6.4, 6.2, 48.8];
  const endLook: [number, number, number] = [0.02, 0.72, 0];

  const arcSwing = Math.sin(pCrane * Math.PI);
  const pos: [number, number, number] = [
    mix(preCranePos[0], endPos[0], pCrane),
    mix(preCranePos[1], endPos[1], pCrane) + arcSwing * 1.4,
    mix(preCranePos[2], endPos[2], pCrane) + arcSwing * 4.5,
  ];
  const look: [number, number, number] = [
    mix(preCraneLook[0], endLook[0], pCrane),
    mix(preCraneLook[1], endLook[1], pCrane),
    0,
  ];
  const fov = mix(mix(28, 25, pClose), endFov, pCrane);
  return { pos, look, fov };
}

const _cam = new THREE.PerspectiveCamera(26, W / H, 0.1, 250);
const _projV = new THREE.Vector3();
function makeProjector(cam: CamState) {
  _cam.fov = cam.fov;
  _cam.aspect = W / H;
  _cam.position.set(...cam.pos);
  _cam.lookAt(...cam.look);
  _cam.updateProjectionMatrix();
  _cam.updateMatrixWorld();
  const mat = _cam.projectionMatrix.clone().multiply(_cam.matrixWorldInverse);
  return (x: number, y: number, z: number): [number, number] => {
    _projV.set(x, y, z).applyMatrix4(mat);
    return [((_projV.x + 1) / 2) * W, ((1 - _projV.y) / 2) * H];
  };
}

function activeStageAt(cutPx: number) {
  let current = blockMeta[0];
  for (const b of blockMeta) {
    if (cutPx >= b.x + b.w * 0.2) current = b;
  }
  const sz =
    current.size.length === 2
      ? `${current.size[0]}×${current.size[1]}`
      : current.size.length === 1
        ? `${current.size[0]}`
        : "1×1";
  return {
    stage: current.stage,
    channels: current.channels,
    spatial: sz,
    kind: current.kind,
    color: current.baseColor,
  };
}

// ======================== 3D ARCHITECTURAL STUDIO SCENE ========================
function Studio3D() {
  const f = useFrame();
  const t = () => f() / FPS;
  const cam = createMemo(() => cameraAt(t()));
  const cutPx = () => cutPageX(t());
  const cutX = () => wx(cutPx());
  const opened = () => cutX() > SX0 + 0.015;
  const shellLeft = () => Math.max(cutX(), SX0);
  const shellRem = () => Math.max(SX1 - shellLeft(), 0);
  const shellMidX = () => (shellLeft() + SX1) / 2;
  const cuttingNow = () => t() >= CUT_START - 0.1 && t() <= CUT_END + 0.08;

  const flood = () => easeInOut(ramp(t(), 7.85, 8.9));
  const showModels = () => t() < 9.28;

  const waferIn = () => easeInOut(ramp(t(), 0.45, 1.98));
  const waferX = () => mix(SX0 - 1.55, blockMeta[0].cx, waferIn());
  const showStandaloneWafer = () => t() < CUT_START + 0.08;

  const railY = () => mix(0.028, -0.35, easeInOut(ramp(t(), 7.65, 8.55)));

  const floorHex = () => {
    const p = flood();
    const r = Math.round(mix(222, 248, p));
    const g = Math.round(mix(226, 250, p));
    const b = Math.round(mix(232, 252, p));
    return `rgb(${r}, ${g}, ${b})`;
  };

  const hasShell = () => shellRem() > 0.03;
  createMemo(() => {
    if (showModels() && hasShell()) updateFrontPlate(shellLeft());
  });

  const laserGlow = () => {
    if (!cuttingNow()) return 0;
    return (
      ramp(t(), CUT_START - 0.05, CUT_START + 0.15) *
      (1 - ramp(t(), CUT_END - 0.2, CUT_END + 0.05))
    );
  };

  return (
    <>
      <perspectiveCamera args={[cam().fov, W / H, 0.1, 250]} position={cam().pos} lookAt={cam().look} />

      <hemisphereLight args={["#f7f9fc", "#c0c7d3", mix(0.84, 1.15, flood())]} />
      <rectAreaLight
        args={["#fffcf7", mix(2.05, 2.55, flood()), 16, 6]}
        position={[mix(-2.5, 1.5, flood()), 7.2, 6.8]}
        lookAt={[0, 0.95, 0]}
      />
      <rectAreaLight
        args={["#d8e8ff", mix(1.9, 1.4, flood()), 18, 4.5]}
        position={[5.0, 4.6, -6.2]}
        lookAt={[0, 1.0, 0]}
      />
      <directionalLight position={[-5.0, 10.5, 8.0]} intensity={mix(0.95, 0.8, flood())} color="#fffdf9" />

      <mesh geometry={cycloramaGeo} position={[0, 0, 0]}>
        <meshStandardMaterial
          map={showModels() && flood() < 0.72 ? floorTex : null}
          color={floorHex()}
          roughness={0.86}
          metalness={0.01}
        />
      </mesh>

      <Show when={showModels()}>
        <Show when={railY() > -0.25}>
          <mesh position={[-0.6, railY(), 0]}>
            <boxGeometry args={[SHELL_LEN + 5.2, 0.044, 0.24]} />
            <meshStandardMaterial color="#2e333e" roughness={0.4} metalness={0.58} />
          </mesh>
          <mesh position={[-0.6, railY() + 0.024, 0.095]}>
            <boxGeometry args={[SHELL_LEN + 5.2, 0.008, 0.018]} />
            <meshStandardMaterial color="#7e8796" roughness={0.34} metalness={0.72} />
          </mesh>
        </Show>

        <Show when={showStandaloneWafer()}>
          <group position={[waferX(), Y_AXIS, 0]}>
            <mesh geometry={waferGeo}>
              <meshPhysicalMaterial
                color="#eef4ff"
                transmission={0.78}
                ior={1.48}
                roughness={0.14}
                metalness={0.0}
              />
            </mesh>
            <mesh position={[0, 1.155 / 2 + 0.014, 0]}>
              <boxGeometry args={[0.132, 0.028, 1.185]} />
              <meshStandardMaterial color="#6e7786" roughness={0.28} metalness={0.78} />
            </mesh>
            <mesh position={[0, -1.155 / 2 - 0.014, 0]}>
              <boxGeometry args={[0.132, 0.028, 1.185]} />
              <meshStandardMaterial color="#6e7786" roughness={0.28} metalness={0.78} />
            </mesh>
            <mesh position={[0, 0, 1.155 / 2 + 0.014]}>
              <boxGeometry args={[0.132, 1.185, 0.028]} />
              <meshStandardMaterial color="#6e7786" roughness={0.28} metalness={0.78} />
            </mesh>
            <mesh position={[0, 0, -1.155 / 2 - 0.014]}>
              <boxGeometry args={[0.132, 1.185, 0.028]} />
              <meshStandardMaterial color="#6e7786" roughness={0.28} metalness={0.78} />
            </mesh>
            <mesh position={[0.068, 0, 1.155 / 2 + 0.016]}>
              <boxGeometry args={[0.014, 0.36, 0.016]} />
              <meshStandardMaterial color={VERMILION} roughness={0.35} />
            </mesh>
            <mesh position={[0, (railY() - Y_AXIS - 1.155 / 2) / 2 + (railY() - Y_AXIS) / 2, 0]}>
              <boxGeometry args={[0.14, 0.44, 0.16]} />
              <meshStandardMaterial color="#3c424f" roughness={0.36} metalness={0.65} />
            </mesh>
          </group>
        </Show>

        <Show when={opened()}>
          <For each={blockMeta}>
            {(b) => {
              const age = () => t() - b.revealAt;
              const revealed = () => age() > -0.18;
              const pop = () =>
                age() <= 0
                  ? 1
                  : 1 + 0.055 * (1 - spring(age(), { stiffness: 260, damping: 22, mass: 1 }));
              const lift = () =>
                age() <= 0
                  ? 0
                  : -0.06 * (1 - spring(age(), { stiffness: 260, damping: 22, mass: 1 }));
              const actGlow = () =>
                age() > 0 && age() < 0.72 ? Math.sin(ramp(age(), 0, 0.72) * Math.PI) * 0.55 : 0;

              return (
                <Show
                  when={b.kind !== "add"}
                  fallback={
                    <group position={[b.cx, Y_AXIS + lift(), 0]}>
                      <mesh geometry={addDiscGeo}>
                        <meshStandardMaterial color="#fafbfc" roughness={0.32} metalness={0.04} />
                      </mesh>
                      <mesh geometry={addOuterRingGeo}>
                        <meshStandardMaterial color="#24272f" roughness={0.36} metalness={0.55} />
                      </mesh>
                      <Show when={b.activated}>
                        <mesh geometry={addReluRingGeo}>
                          <meshStandardMaterial
                            color="#f0a04b"
                            roughness={0.28}
                            metalness={0.08}
                            emissive="#ff9330"
                            emissiveIntensity={actGlow() * 1.5}
                          />
                        </mesh>
                      </Show>
                      <mesh geometry={plusHGeo}>
                        <meshStandardMaterial color="#181a1f" roughness={0.35} metalness={0.4} />
                      </mesh>
                      <mesh geometry={plusVGeo}>
                        <meshStandardMaterial color="#181a1f" roughness={0.35} metalness={0.4} />
                      </mesh>
                    </group>
                  }
                >
                  <group position={[0, lift(), 0]}>
                    <mesh
                      geometry={b.mainGeo!}
                      position={[b.mainCx, Y_AXIS, 0]}
                      scale={[1, pop(), pop()]}
                    >
                      <Show
                        when={b.kind === "input"}
                        fallback={
                          <meshPhysicalMaterial
                            color={b.baseColor}
                            roughness={0.42}
                            metalness={0.04}
                          />
                        }
                      >
                        <meshPhysicalMaterial
                          color="#e9edf2"
                          roughness={0.28}
                          metalness={0.02}
                          transmission={mix(0.32, 0.0, flood())}
                          ior={1.45}
                        />
                      </Show>
                    </mesh>
                    <Show when={b.hasAct && b.bandGeo}>
                      <mesh
                        geometry={b.bandGeo!}
                        position={[b.bandCx, Y_AXIS, 0]}
                        scale={[1, pop(), pop()]}
                      >
                        <meshPhysicalMaterial
                          color={b.actColor}
                          roughness={0.28}
                          metalness={0.06}
                          emissive="#ff8b28"
                          emissiveIntensity={actGlow()}
                        />
                      </mesh>
                    </Show>
                    <Show when={revealed() && railY() > -0.2}>
                      <mesh position={[b.cx, (railY() + (Y_AXIS - b.h / 2)) / 2, 0]}>
                        <cylinderGeometry
                          args={[0.013, 0.017, Math.max(Y_AXIS - b.h / 2 - railY(), 0.02), 10]}
                        />
                        <meshStandardMaterial color="#4a505d" roughness={0.35} metalness={0.68} />
                      </mesh>
                    </Show>
                  </group>
                </Show>
              );
            }}
          </For>

          <For each={connectors}>
            {(c) => (
              <Show when={cutX() > c.cx - 0.5}>
                <mesh position={[c.cx, Y_AXIS, 0]} rotation={[0, 0, Math.PI / 2]}>
                  <cylinderGeometry args={[0.013, 0.013, c.len, 10]} />
                  <meshStandardMaterial color="#525866" roughness={0.34} metalness={0.62} />
                </mesh>
              </Show>
            )}
          </For>

          <For each={arcMeta}>
            {(arc) => {
              const pPulse = () => ramp(t(), arc.startT, arc.endT);
              const showPulse = () => pPulse() > 0.01 && pPulse() < 0.99;
              const pulsePt = () => arc.path.getPoint(Math.min(Math.max(pPulse(), 0), 1));
              return (
                <Show when={cutX() > arc.x0 - 0.2}>
                  <mesh geometry={arc.tubeGeo}>
                    <meshStandardMaterial color="#484e5b" roughness={0.32} metalness={0.66} />
                  </mesh>
                  <Show when={cutX() > arc.x1 - 0.2}>
                    <mesh geometry={arrowDownGeo} position={[arc.x1, arc.yTopTgt + 0.032, 0]}>
                      <meshStandardMaterial color="#484e5b" roughness={0.32} metalness={0.66} />
                    </mesh>
                  </Show>
                  <Show when={showPulse()}>
                    <mesh
                      geometry={pulseBeadGeo}
                      position={[pulsePt().x, pulsePt().y, pulsePt().z]}
                    >
                      <meshStandardMaterial
                        color="#ffaa55"
                        emissive="#ff7b29"
                        emissiveIntensity={3.6}
                        roughness={0.2}
                      />
                    </mesh>
                  </Show>
                </Show>
              );
            }}
          </For>
        </Show>

        <Show when={hasShell()}>
          <mesh position={[shellMidX(), SY1 - WALL / 2, 0]} scale={[shellRem(), 1, 1]}>
            <boxGeometry args={[1, WALL, SZ * 2]} />
            <meshStandardMaterial map={anodizedTex} color="#e5e8f0" roughness={0.4} metalness={0.38} />
          </mesh>
          <mesh position={[shellMidX(), SY0 + WALL / 2, 0]} scale={[shellRem(), 1, 1]}>
            <boxGeometry args={[1, WALL, SZ * 2]} />
            <meshStandardMaterial color="#181b22" roughness={0.48} metalness={0.34} />
          </mesh>
          <mesh position={[shellMidX(), SHELL_CY, -SZ + WALL / 2]} scale={[shellRem(), 1, 1]}>
            <boxGeometry args={[1, SHELL_H - 2 * WALL, WALL]} />
            <meshStandardMaterial color="#15181e" roughness={0.5} metalness={0.3} />
          </mesh>
          <mesh position={[shellMidX(), SHELL_CY, SZ - WALL / 2]} scale={[shellRem(), 1, 1]}>
            <boxGeometry args={[1, SHELL_H - 2 * WALL, WALL]} />
            <meshStandardMaterial color="#1a1d24" roughness={0.44} metalness={0.32} />
          </mesh>
          <mesh geometry={frontPlateGeo}>
            <meshStandardMaterial map={shellFrontTex} roughness={0.38} metalness={0.28} />
          </mesh>
          <mesh position={[SX1 - WALL / 2, SHELL_CY, 0]}>
            <boxGeometry args={[WALL, SHELL_H, SZ * 2]} />
            <meshStandardMaterial color="#1c2028" roughness={0.44} metalness={0.34} />
          </mesh>
          <Show when={shellLeft() < SX0 + 1.2}>
            <mesh geometry={footGeo} position={[SX0 + 1.2, 0.025, 0]}>
              <meshStandardMaterial color="#13151a" roughness={0.6} metalness={0.2} />
            </mesh>
          </Show>
          <Show when={shellLeft() < SX1 - 1.2}>
            <mesh geometry={footGeo} position={[SX1 - 1.2, 0.025, 0]}>
              <meshStandardMaterial color="#13151a" roughness={0.6} metalness={0.2} />
            </mesh>
          </Show>

          <Show
            when={opened()}
            fallback={
              <mesh position={[SX0 - 0.003, SHELL_CY, 0]} rotation={[0, -Math.PI / 2, 0]}>
                <planeGeometry args={[SZ * 2, SHELL_H]} />
                <meshStandardMaterial map={endCapTex} roughness={0.42} metalness={0.36} />
              </mesh>
            }
          >
            <mesh position={[shellLeft() - 0.004, SY1 - WALL / 2, 0]} rotation={[0, -Math.PI / 2, 0]}>
              <planeGeometry args={[SZ * 2, WALL]} />
              <meshStandardMaterial map={hatchHorizTex} roughness={0.45} metalness={0.02} />
            </mesh>
            <mesh position={[shellLeft() - 0.004, SY0 + WALL / 2, 0]} rotation={[0, -Math.PI / 2, 0]}>
              <planeGeometry args={[SZ * 2, WALL]} />
              <meshStandardMaterial map={hatchHorizTex} roughness={0.45} metalness={0.02} />
            </mesh>
            <mesh position={[shellLeft() - 0.004, SHELL_CY, SZ - WALL / 2]} rotation={[0, -Math.PI / 2, 0]}>
              <planeGeometry args={[WALL, SHELL_H - 2 * WALL]} />
              <meshStandardMaterial map={hatchVertTex} roughness={0.45} metalness={0.02} />
            </mesh>
            <mesh position={[shellLeft() - 0.004, SHELL_CY, -SZ + WALL / 2]} rotation={[0, -Math.PI / 2, 0]}>
              <planeGeometry args={[WALL, SHELL_H - 2 * WALL]} />
              <meshStandardMaterial map={hatchVertTex} roughness={0.45} metalness={0.02} />
            </mesh>

            <Show when={laserGlow() > 0.01}>
              <mesh position={[shellLeft() - 0.008, SY1 + 0.005, SZ + 0.005]}>
                <boxGeometry args={[0.008, 0.01, 0.01]} />
                <meshStandardMaterial color={VERMILION} emissive="#ff5232" emissiveIntensity={2.8 * laserGlow()} />
              </mesh>
              <mesh position={[shellLeft() - 0.008, SY1 + 0.004, 0]}>
                <boxGeometry args={[0.008, 0.009, SZ * 2 + 0.02]} />
                <meshStandardMaterial color={VERMILION} emissive="#ff5232" emissiveIntensity={2.4 * laserGlow()} />
              </mesh>
              <mesh position={[shellLeft() - 0.008, SHELL_CY, SZ + 0.005]}>
                <boxGeometry args={[0.008, SHELL_H + 0.01, 0.009]} />
                <meshStandardMaterial color={VERMILION} emissive="#ff5232" emissiveIntensity={2.4 * laserGlow()} />
              </mesh>
            </Show>
          </Show>
        </Show>
      </Show>
    </>
  );
}

// ======================== PIXEL-LOCKED 3D->2D ARCHITECTURAL DRAFTING OVERLAY ========================
function DraftingHUD() {
  const f = useFrame();
  const t = () => f() / FPS;
  const hudOpacity = () => 1 - easeInOut(ramp(t(), 8.15, 8.75));
  const cam = createMemo(() => cameraAt(t()));
  const proj = createMemo(() => makeProjector(cam()));
  const cutPx = () => cutPageX(t());
  const cutX = () => wx(cutPx());
  const active = createMemo(() => activeStageAt(cutPx()));

  const planeOpacity = () =>
    easeOut(ramp(t(), 2.1, 2.55)) * (1 - easeInOut(ramp(t(), 7.1, 7.48)));
  const planeTop = () => proj()(Math.max(cutX(), SX0), SY1 + 0.25, SZ + 0.02);
  const planeBot = () => proj()(Math.max(cutX(), SX0), SY0 - 0.14, SZ + 0.02);

  const waferCalloutOp = () =>
    easeOut(ramp(t(), 0.2, 0.6)) * (1 - easeInOut(ramp(t(), 1.85, 2.2)));
  const waferScreen = () => {
    const wxNow = mix(SX0 - 1.55, blockMeta[0].cx, easeInOut(ramp(t(), 0.45, 1.98)));
    return proj()(wxNow, Y_AXIS + 0.72, 0);
  };

  const countsOpacity = () => 1 - easeInOut(ramp(t(), 7.25, 7.75));
  const solidBlocks = blockMeta.filter((b) => b.kind !== "add");

  return (
    <Show when={t() < 8.85}>
      <div style={{ position: "absolute", inset: 0, opacity: hudOpacity() }}>
        <div
          style={{
            position: "absolute",
            left: "52px",
            top: "36px",
            display: "flex",
            "flex-direction": "column",
            gap: "10px",
            opacity: easeOut(ramp(t(), 0.0, 0.4)),
          }}
        >
          <div style={{ display: "flex", "align-items": "center", gap: "14px" }}>
            <div style={{ width: "12px", height: "12px", background: VERMILION }} />
            <span
              style={{
                "font-family": MONO,
                "font-size": "24px",
                "font-weight": 700,
                color: INK,
              }}
            >
              resnet18()
            </span>
            <span
              style={{
                "font-family": SANS,
                "font-size": "22px",
                "font-weight": 600,
                color: MUTED,
                "letter-spacing": "0.05em",
              }}
            >
              SECTION A–A
            </span>
          </div>

          <Show when={t() >= 2.6}>
            <div
              style={{
                display: "flex",
                "align-items": "center",
                gap: "14px",
                padding: "9px 16px",
                background: "rgba(255, 255, 255, 0.9)",
                border: `1.5px solid ${HAIRLINE}`,
                opacity: easeOut(ramp(t(), 2.6, 3.0)),
              }}
            >
              <div
                style={{
                  width: "13px",
                  height: "13px",
                  background: active().color,
                  border: "1px solid #3a3a3a",
                }}
              />
              <span
                style={{
                  "font-family": MONO,
                  "font-size": "22px",
                  "font-weight": 700,
                  color: INK,
                }}
              >
                {active().stage}
              </span>
              <span style={{ "font-family": SANS, "font-size": "22px", color: "#9aa2b0" }}>|</span>
              <span
                style={{
                  "font-family": MONO,
                  "font-size": "22px",
                  "font-weight": 700,
                  color: VERMILION,
                }}
              >
                {String(active().channels)} ch
              </span>
              <span
                style={{
                  "font-family": MONO,
                  "font-size": "22px",
                  "font-weight": 700,
                  color: MUTED,
                }}
              >
                {active().spatial}
              </span>
            </div>
          </Show>
        </div>

        <Show when={waferCalloutOp() > 0.01}>
          {(() => {
            const bx = () => Math.max(52, Math.min(waferScreen()[0] - 28, 320));
            const by = () => Math.max(108, waferScreen()[1] - 122);
            return (
              <>
                <svg
                  viewBox={`0 0 ${W} ${H}`}
                  style={{ position: "absolute", inset: 0, opacity: waferCalloutOp() }}
                >
                  <line
                    x1={waferScreen()[0]}
                    y1={by() + 72}
                    x2={waferScreen()[0]}
                    y2={waferScreen()[1] + 6}
                    stroke={VERMILION}
                    stroke-width={2}
                  />
                  <circle cx={waferScreen()[0]} cy={waferScreen()[1] + 6} r={4} fill={VERMILION} />
                </svg>
                <div
                  style={{
                    position: "absolute",
                    left: `${bx()}px`,
                    top: `${by()}px`,
                    opacity: waferCalloutOp(),
                    display: "flex",
                    "flex-direction": "column",
                    gap: "2px",
                    padding: "8px 14px",
                    background: "rgba(255, 255, 255, 0.9)",
                    "border-left": `3.5px solid ${VERMILION}`,
                  }}
                >
                  <div
                    style={{
                      "font-family": SANS,
                      "font-size": "21px",
                      "font-weight": 600,
                      color: MUTED,
                    }}
                  >
                    Blank input
                  </div>
                  <div
                    style={{
                      "font-family": MONO,
                      "font-size": "24px",
                      "font-weight": 700,
                      color: INK,
                    }}
                  >
                    (3, 224, 224)
                  </div>
                </div>
              </>
            );
          })()}
        </Show>

        <Show when={planeOpacity() > 0.01}>
          <svg
            viewBox={`0 0 ${W} ${H}`}
            style={{ position: "absolute", inset: 0, opacity: planeOpacity() }}
          >
            <line
              x1={planeTop()[0]}
              y1={planeTop()[1]}
              x2={planeBot()[0]}
              y2={planeBot()[1]}
              stroke={VERMILION}
              stroke-width={2.8}
              stroke-dasharray="18 6 4 6"
            />
            <polygon
              points={`${planeTop()[0]},${planeTop()[1]} ${planeTop()[0] + 24},${planeTop()[1]} ${planeTop()[0] + 24},${planeTop()[1] - 6} ${planeTop()[0] + 38},${planeTop()[1] + 1} ${planeTop()[0] + 24},${planeTop()[1] + 8} ${planeTop()[0] + 24},${planeTop()[1] + 2} ${planeTop()[0]},${planeTop()[1] + 2}`}
              fill={VERMILION}
            />
            <polygon
              points={`${planeBot()[0]},${planeBot()[1]} ${planeBot()[0] + 24},${planeBot()[1]} ${planeBot()[0] + 24},${planeBot()[1] - 6} ${planeBot()[0] + 38},${planeBot()[1] + 1} ${planeBot()[0] + 24},${planeBot()[1] + 8} ${planeBot()[0] + 24},${planeBot()[1] + 2} ${planeBot()[0]},${planeBot()[1] + 2}`}
              fill={VERMILION}
            />
          </svg>
          <div
            style={{
              position: "absolute",
              left: `${planeTop()[0] + 44}px`,
              top: `${planeTop()[1] - 15}px`,
              "font-family": SANS,
              "font-size": "24px",
              "font-weight": 700,
              color: VERMILION,
              opacity: planeOpacity(),
            }}
          >
            A
          </div>
          <div
            style={{
              position: "absolute",
              left: `${planeBot()[0] + 44}px`,
              top: `${planeBot()[1] - 15}px`,
              "font-family": SANS,
              "font-size": "24px",
              "font-weight": 700,
              color: VERMILION,
              opacity: planeOpacity(),
            }}
          >
            A
          </div>
        </Show>

        <Show when={t() > CUT_START && countsOpacity() > 0.01}>
          <For each={solidBlocks}>
            {(b) => {
              const p = () => proj()(b.cx, -0.08, 0.22);
              const popOp = () =>
                easeOut(ramp(t(), b.revealAt + 0.08, b.revealAt + 0.32)) * countsOpacity();
              const onScreen = () => p()[0] > 56 && p()[0] < W - 56 && p()[1] > 90 && p()[1] < H - 124;
              return (
                <Show when={popOp() > 0.02 && onScreen()}>
                  <div
                    style={{
                      position: "absolute",
                      left: `${p()[0] - 42}px`,
                      top: `${p()[1]}px`,
                      width: "84px",
                      "text-align": "center",
                      "font-family": MONO,
                      "font-size": "22px",
                      "font-weight": 700,
                      color: INK,
                      opacity: popOp(),
                    }}
                  >
                    {String(b.channels)}
                  </div>
                </Show>
              );
            }}
          </For>
        </Show>

        <Show when={t() >= 2.95 && t() <= 7.3}>
          <div
            style={{
              position: "absolute",
              left: "52px",
              bottom: "24px",
              display: "flex",
              "align-items": "center",
              gap: "14px",
              padding: "8px 18px",
              background: "rgba(248, 250, 252, 0.9)",
              "border-left": `4px solid ${VERMILION}`,
              opacity:
                easeOut(ramp(t(), 2.95, 3.35)) * (1 - easeInOut(ramp(t(), 6.85, 7.25))),
            }}
          >
            <div
              style={{
                "font-family": SANS,
                "font-size": "26px",
                "font-weight": 600,
                color: INK,
                "letter-spacing": "-0.01em",
              }}
            >
              One forward pass traces every layer and shortcut
            </div>
          </div>
        </Show>
      </div>
    </Show>
  );
}

// ======================== BEAT 3-5: PUBLICATION PLATE, LIVING INSPECTION & END CARD ========================
function PublicationPlate() {
  const f = useFrame();
  const t = () => f() / FPS;

  const plateOp = () => easeInOut(ramp(t(), 8.78, 9.22));
  const zoomIn = () => easeInOut(ramp(t(), 9.42, 10.05));
  const zoomOut = () => easeInOut(ramp(t(), 12.05, 12.75));
  const near = () => zoomIn() * (1 - zoomOut());
  const pan = () => easeInOut(ramp(t(), 10.75, 12.1));
  const liftToEnd = () => easeInOut(ramp(t(), 12.65, 13.35));

  const scale = () => mix(FIG_SCALE, 1.56, near());
  const zoomLeft = () => mix(-225, -1380, pan());
  const left = () => mix(FIG_LEFT, zoomLeft(), near());
  const baseTop = () => mix(FIG_TOP_CENTER, FIG_TOP_END, liftToEnd());
  const zoomTop = (H - data.height * 1.56) / 2 + 12;
  const top = () => mix(baseTop(), zoomTop, near());

  const fx = (px: number) => left() + px * scale();
  const fy = (py: number) => top() + py * scale();

  const cal1 = () => easeOut(ramp(t(), 9.7, 10.05)) * (1 - easeInOut(ramp(t(), 11.15, 11.45)));
  const cal2 = () => easeOut(ramp(t(), 11.0, 11.35)) * (1 - easeInOut(ramp(t(), 12.35, 12.65)));
  const inspectHeaderOp = () =>
    easeOut(ramp(t(), 9.5, 9.85)) * (1 - easeInOut(ramp(t(), 12.2, 12.55)));

  const endBar = () => easeOut(ramp(t(), 13.2, 13.6));
  const codeReveal = () => easeOut(ramp(t(), 13.3, 13.8));
  const subReveal = () => easeOut(ramp(t(), 13.6, 13.95));
  const tag1 = () => easeOut(ramp(t(), 13.7, 13.95));
  const tag2 = () => easeOut(ramp(t(), 13.8, 14.05));
  const tag3 = () => easeOut(ramp(t(), 13.9, 14.15));
  const footReveal = () => easeOut(ramp(t(), 13.9, 14.25));

  return (
    <Show when={t() >= 8.72}>
      <div
        style={{
          position: "absolute",
          inset: 0,
          background: "#ffffff",
          opacity: plateOp(),
        }}
      >
        <Show when={liftToEnd() > 0.05}>
          <svg
            viewBox={`0 0 ${W} ${H}`}
            style={{ position: "absolute", inset: 0, opacity: liftToEnd() * 0.8 }}
          >
            <rect
              x={FIG_LEFT - 12}
              y={FIG_TOP_END - 14}
              width={FIG_W + 24}
              height={FIG_H + 28}
              fill="none"
              stroke="#e3e7ee"
              stroke-width={1.2}
            />
            <path
              d={`M${FIG_LEFT - 12},${FIG_TOP_END - 2} v-12 h12 M${FIG_LEFT + FIG_W + 12},${FIG_TOP_END - 2} v-12 h-12 M${FIG_LEFT - 12},${FIG_TOP_END + FIG_H + 2} v12 h12 M${FIG_LEFT + FIG_W + 12},${FIG_TOP_END + FIG_H + 2} v12 h-12`}
              fill="none"
              stroke={VERMILION}
              stroke-width={2.2}
            />
          </svg>
        </Show>

        <img
          src={figure}
          style={{
            position: "absolute",
            left: `${left()}px`,
            top: `${top()}px`,
            width: `${data.width * scale()}px`,
            height: `${data.height * scale()}px`,
          }}
        />

        <Show when={inspectHeaderOp() > 0.01}>
          <div
            style={{
              position: "absolute",
              left: "52px",
              top: "36px",
              display: "flex",
              "align-items": "center",
              gap: "14px",
              opacity: inspectHeaderOp(),
            }}
          >
            <div style={{ width: "12px", height: "12px", background: VERMILION }} />
            <span
              style={{
                "font-family": SANS,
                "font-size": "26px",
                "font-weight": 600,
                color: INK,
                "letter-spacing": "-0.01em",
              }}
            >
              Exact channel counts, image sizes, and shortcuts
            </span>
          </div>
        </Show>

        <Show when={cal1() > 0.01}>
          <svg viewBox={`0 0 ${W} ${H}`} style={{ position: "absolute", inset: 0, opacity: cal1() }}>
            <rect
              x={fx(464)}
              y={fy(18)}
              width={126 * scale()}
              height={26 * scale()}
              rx={4}
              fill="rgba(196, 67, 43, 0.09)"
              stroke={VERMILION}
              stroke-width={2}
            />
            <rect
              x={fx(270)}
              y={fy(193)}
              width={178 * scale()}
              height={32 * scale()}
              rx={4}
              fill="rgba(196, 67, 43, 0.09)"
              stroke={VERMILION}
              stroke-width={2}
            />
          </svg>
          <div
            style={{
              position: "absolute",
              left: `${fx(270)}px`,
              top: `${fy(256)}px`,
              "font-family": MONO,
              "font-size": "22px",
              "font-weight": 700,
              color: VERMILION,
              opacity: cal1(),
            }}
          >
            ×2 collapsed
          </div>
          <div
            style={{
              position: "absolute",
              left: `${fx(464)}px`,
              top: `${fy(18) - 34}px`,
              "font-family": MONO,
              "font-size": "22px",
              "font-weight": 700,
              color: VERMILION,
              opacity: cal1(),
            }}
          >
            Traced skip
          </div>
        </Show>

        <Show when={cal2() > 0.01}>
          <svg viewBox={`0 0 ${W} ${H}`} style={{ position: "absolute", inset: 0, opacity: cal2() }}>
            <rect
              x={fx(1184)}
              y={fy(38)}
              width={122 * scale()}
              height={24 * scale()}
              rx={4}
              fill="rgba(196, 67, 43, 0.09)"
              stroke={VERMILION}
              stroke-width={2}
            />
            <rect
              x={fx(1468)}
              y={fy(125)}
              width={31 * scale()}
              height={26 * scale()}
              rx={4}
              fill="rgba(196, 67, 43, 0.09)"
              stroke={VERMILION}
              stroke-width={2}
            />
          </svg>
          <div
            style={{
              position: "absolute",
              left: `${fx(1184)}px`,
              top: `${fy(38) - 34}px`,
              "font-family": MONO,
              "font-size": "22px",
              "font-weight": 700,
              color: VERMILION,
              opacity: cal2(),
            }}
          >
            512 ch · 7×7
          </div>
        </Show>

        <Show when={t() >= 13.15}>
          <div
            style={{
              position: "absolute",
              left: `${FIG_LEFT}px`,
              right: `${FIG_LEFT}px`,
              top: "344px",
              display: "flex",
              "justify-content": "space-between",
              "align-items": "flex-start",
            }}
          >
            <div style={{ display: "flex", "align-items": "stretch", gap: "20px" }}>
              <div
                style={{
                  width: "4px",
                  height: `${114 * endBar()}px`,
                  background: VERMILION,
                  "margin-top": "4px",
                }}
              />
              <div style={{ display: "flex", "flex-direction": "column", gap: "14px" }}>
                <div
                  style={{
                    "font-family": MONO,
                    "font-size": "42px",
                    "font-weight": 700,
                    color: INK,
                    "letter-spacing": "-0.02em",
                    opacity: codeReveal(),
                    translate: `${mix(-16, 0, codeReveal())}px 0px`,
                  }}
                >
                  <span>draw(model, </span>
                  <span style={{ color: VERMILION }}>(3, 224, 224)</span>
                  <span>)</span>
                </div>
                <div
                  style={{
                    "font-family": SANS,
                    "font-size": "25px",
                    "font-weight": 500,
                    color: MUTED,
                    opacity: subReveal(),
                  }}
                >
                  Saves your PyTorch CNN as SVG, PNG, or LaTeX
                </div>
              </div>
            </div>

            <div
              style={{
                display: "flex",
                "flex-direction": "column",
                "align-items": "flex-end",
                gap: "12px",
                "margin-top": "6px",
              }}
            >
              <div style={{ display: "flex", gap: "10px" }}>
                {[
                  { label: "SVG", swatch: "#fcd990", op: tag1 },
                  { label: "PNG", swatch: "#b23a26", op: tag2 },
                  { label: "LaTeX", swatch: "#8a6fb8", op: tag3 },
                ].map((item) => (
                  <div
                    style={{
                      display: "flex",
                      "align-items": "center",
                      gap: "9px",
                      padding: "8px 15px",
                      border: "1.5px solid #262a33",
                      background: "#fafbfc",
                      "font-family": MONO,
                      "font-size": "20px",
                      "font-weight": 700,
                      color: INK,
                      opacity: item.op(),
                      translate: `0px ${mix(8, 0, item.op())}px`,
                    }}
                  >
                    <div
                      style={{
                        width: "11px",
                        height: "11px",
                        background: item.swatch,
                        border: "1px solid #3a3a3a",
                      }}
                    />
                    {item.label}
                  </div>
                ))}
              </div>
              <div
                style={{
                  "font-family": SANS,
                  "font-size": "20px",
                  "font-weight": 500,
                  color: "#6b7280",
                  opacity: tag3(),
                }}
              >
                No GPU needed for SVG or PNG
              </div>
            </div>
          </div>

          <div
            style={{
              position: "absolute",
              left: `${FIG_LEFT}px`,
              right: `${FIG_LEFT}px`,
              bottom: "48px",
              "border-top": `1.5px solid ${HAIRLINE}`,
              "padding-top": "20px",
              display: "flex",
              "justify-content": "space-between",
              "align-items": "center",
              opacity: footReveal(),
            }}
          >
            <div style={{ display: "flex", "align-items": "center", gap: "12px" }}>
              <svg width="28" height="28" viewBox="0 0 26 26">
                <polygon points="3,8 13,3 23,8 23,18 13,23 3,18" fill="#181a1f" />
                <polygon points="3,8 13,3 13,13 3,18" fill="#fcd990" />
                <line x1="13" y1="2" x2="13" y2="24" stroke={VERMILION} stroke-width="2.4" />
              </svg>
              <span
                style={{
                  "font-family": SANS,
                  "font-size": "26px",
                  "font-weight": 700,
                  color: INK,
                  "letter-spacing": "-0.02em",
                }}
              >
                cutaway
              </span>
            </div>
            <div
              style={{
                "font-family": MONO,
                "font-size": "26px",
                "font-weight": 700,
                color: INK,
              }}
            >
              github.com/SPD-RYUK/cutaway
            </div>
          </div>
        </Show>
      </div>
    </Show>
  );
}

function Demo() {
  const f = useFrame();
  const t = () => f() / FPS;
  const flood = () => easeInOut(ramp(t(), 7.85, 8.9));
  const bgVal = () => {
    const p = flood();
    const r = Math.round(mix(222, 255, p));
    const g = Math.round(mix(226, 255, p));
    const b = Math.round(mix(232, 255, p));
    return `rgb(${r}, ${g}, ${b})`;
  };

  return (
    <>
      <div style={{ position: "absolute", inset: 0, background: bgVal() }} />
      <Studio3D />
      <DraftingHUD />
      <PublicationPlate />
      <music src={score} />
    </>
  );
}

export default film({
  width: W,
  height: H,
  fps: FPS,
  frames: SECONDS * FPS,
  rays: 10,
  fonts,
  view: Demo,
});

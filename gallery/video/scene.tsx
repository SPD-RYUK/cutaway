// The demo at the top of cutaway's README. A closed box marked resnet18() is cut open, and the
// blocks inside turn into the figure cutaway saves. data.ts and figure.png come from export.py.
import { easeInOut, film, mix, ramp, useFrame } from "raea";
import { createMemo, For, Show } from "solid-js";
import data from "./data";
import figure from "./figure.png";
import fonts from "./fonts";

const FPS = 30;
const W = 1280;
const H = 720;
const SECONDS = 16;
const INK = "#222222";
const OUTLINE = "#3a3a3a";
const LINE = "#555555";
const MONO = "'Source Code Pro', monospace";
const SHELL = { front: "#1c1d21", top: "#3b3d45", end: "#2b2d33", inside: "#101114" };
const SECTION = "#c4432b"; // the cut surface, hatched as in an engineering section drawing
const WALL = 11;

const S = data.shell;
const FIG = (W * 0.965) / data.width; // page units to pixels when the whole figure shows
const FIG_LEFT = (W - data.width * FIG) / 2;
const FIG_TOP = (H - data.height * FIG) / 2 - 24;
const CLOSE = 1.6;
const SANS = "Geist, Helvetica, Arial, sans-serif";

type Point = [number, number];
type Corner = [number, number, number];

const cutAt = (t: number) => mix(S.x0, S.x1 + 8, easeInOut(ramp(t, 2.8, 6.8)));
const flatAt = (t: number) => easeInOut(ramp(t, 7.0, 8.6));

// A camera above and to the left of the middle of the box, turned by `yaw` and `pitch`.
function view(tx: number, yaw: number, pitch: number) {
  const ty = (S.y0 + S.y1) / 2;
  const tz = (S.z0 + S.z1) / 2;
  const [cy, sy, cp, sp] = [Math.cos(yaw), Math.sin(yaw), Math.cos(pitch), Math.sin(pitch)];
  const distance = 2600;
  return (x: number, y: number, z: number): Point => {
    const X = x - tx;
    const Y = ty - y;
    const Z = tz - z;
    const X1 = X * cy + Z * sy;
    const Z1 = -X * sy + Z * cy;
    const Y2 = Y * cp - Z1 * sp;
    const Z2 = Y * sp + Z1 * cp;
    const k = distance / (distance - Z2);
    return [X1 * k, -Y2 * k];
  };
}

// The zoom and screen position that put the whole closed box in the middle of the frame.
function fitted(look: (x: number, y: number, z: number) => Point) {
  const corners = [S.x0, S.x1].flatMap((x) =>
    [S.y0, S.y1].flatMap((y) => [S.z0, S.z1].map((z) => look(x, y, z))),
  );
  const xs = corners.map(([x]) => x);
  const ys = corners.map(([, y]) => y);
  const [left, right] = [Math.min(...xs), Math.max(...xs)];
  const [top, bottom] = [Math.min(...ys), Math.max(...ys)];
  const zoom = Math.min(1180 / (right - left), 470 / (bottom - top));
  return { zoom, x: W / 2 - (zoom * (left + right)) / 2, y: H / 2 - (zoom * (top + bottom)) / 2 };
}

// Page coordinates are cutaway's: x right, y down, and z into the page. Until `flat` the camera
// looks from above and to the left, so it can see the cut face. At `flat` = 1 every point lands
// exactly where cutaway draws it.
function projector(t: number) {
  const close = easeInOut(ramp(t, 2.2, 3.4)) * (1 - easeInOut(ramp(t, 6.7, 8.2)));
  const flat = flatAt(t);
  const middle = (S.x0 + S.x1) / 2;
  const follow = Math.min(Math.max(cutAt(t) - 110, S.x0 + 350), S.x1 - 350);
  const yaw = ((mix(33, 24, ramp(t, 0, 7)) * Math.PI) / 180) * (1 - flat);
  const pitch = ((18 * Math.PI) / 180) * (1 - flat);
  const whole = fitted(view(middle, yaw, pitch));
  const look = view(mix(middle, follow, close), yaw, pitch);
  const zoom = mix(whole.zoom, CLOSE, close);
  const atX = mix(whole.x, W / 2, close);
  const atY = mix(whole.y, H / 2 - 46, close);
  return (x: number, y: number, z: number): Point => {
    const [a, b] = look(x, y, z);
    const drawnX = FIG_LEFT + FIG * (x + data.skew * z);
    const drawnY = FIG_TOP + FIG * (y - data.skew * z);
    return [mix(atX + zoom * a, drawnX, flat), mix(atY + zoom * b, drawnY, flat)];
  };
}
type Project = ReturnType<typeof projector>;

const points = (list: Point[]) => list.map(([x, y]) => `${x.toFixed(2)},${y.toFixed(2)}`).join(" ");
const path = (list: Point[]) => `M${points(list).split(" ").join("L")}Z`;

// A face is seen when its corners, listed clockwise from outside, still run clockwise.
function seen(list: Point[]) {
  let twice = 0;
  list.forEach(([x, y], i) => {
    const [a, b] = list[(i + 1) % list.length];
    twice += x * b - a * y;
  });
  return twice > 0.5;
}

function faces(p: Project, x: number, y: number, w: number, h: number, z0: number, z1: number) {
  const at = (corners: Corner[]) => corners.map(([a, b, c]) => p(a, b, c));
  const [R, B] = [x + w, y + h];
  return {
    left: at([[x, y, z1], [x, y, z0], [x, B, z0], [x, B, z1]]),
    right: at([[R, y, z0], [R, y, z1], [R, B, z1], [R, B, z0]]),
    top: at([[x, y, z1], [R, y, z1], [R, y, z0], [x, y, z0]]),
    front: at([[x, y, z0], [R, y, z0], [R, B, z0], [x, B, z0]]),
  };
}

type Face = { points: Point[]; fill: string };
type Block = (typeof data.blocks)[number];

function blockFaces(p: Project, b: Block): Face[] {
  return b.parts.flatMap((part, index) => {
    const f = faces(p, part.x, b.y, part.w, b.h, 0, b.d);
    const list: Face[] = [
      // The activation band sits inside the block, so its left face never shows.
      ...(index === 0 ? [{ points: f.left, fill: part.side }] : []),
      { points: f.right, fill: part.side },
      { points: f.top, fill: part.top },
      { points: f.front, fill: part.front },
    ];
    return list.filter((face) => seen(face.points));
  });
}

// An add block: a disc in the plane of the page, with a ring if an activation follows.
function disc(p: Project, b: Block) {
  const [cx, cy, r] = [b.x + b.w / 2, b.y + b.h / 2, b.w / 2];
  const ring = (radius: number) =>
    Array.from({ length: 28 }, (_, i) => {
      const a = (i / 28) * Math.PI * 2;
      return p(cx + radius * Math.cos(a), cy + radius * Math.sin(a), 0);
    });
  const s = r * 0.55;
  return {
    outer: ring(r),
    inner: ring(r - 2.2),
    plus: [
      [p(cx - s, cy, 0), p(cx + s, cy, 0)],
      [p(cx, cy - s, 0), p(cx, cy + s, 0)],
    ] as Point[][],
  };
}

function Blocks(props: { p: Project; unit: number }) {
  // Far to near: the camera is on the left, so the rightmost block is drawn first.
  const order = [...data.blocks].reverse();
  return (
    <For each={order}>
      {(b) => (
        <Show
          when={b.kind === "add"}
          fallback={
            <For each={blockFaces(props.p, b)} keyed={false}>
              {(face) => (
                <polygon
                  points={points(face().points)}
                  fill={face().fill}
                  stroke={OUTLINE}
                  stroke-width={0.8 * props.unit}
                  stroke-linejoin="round"
                />
              )}
            </For>
          }
        >
          <polygon
            points={points(disc(props.p, b).outer)}
            fill="#ffffff"
            stroke="#000000"
            stroke-width={1.3 * props.unit}
          />
          <Show when={b.activated}>
            <polygon
              points={points(disc(props.p, b).inner)}
              fill="#ffffff"
              stroke="#f0a04b"
              stroke-width={2.2 * props.unit}
            />
          </Show>
          <For each={disc(props.p, b).plus} keyed={false}>
            {(line) => (
              <polyline points={points(line())} stroke="#000000" stroke-width={1.3 * props.unit} />
            )}
          </For>
        </Show>
      )}
    </For>
  );
}

function shortcut(p: Project, arc: (typeof data.arcs)[number]) {
  const from = data.blocks[arc.source].d / 2;
  const to = data.blocks[arc.target].d / 2;
  // Each point of cutaway's flat route, put at a depth from which it projects back onto it.
  return arc.points.map(([x, y], i) => {
    const z = i < 2 ? from : to;
    return p(x - data.skew * z, y + data.skew * z, z);
  });
}

function Shortcuts(props: { p: Project; unit: number }) {
  return (
    <For each={data.arcs}>
      {(arc) => {
        const route = () => shortcut(props.p, arc);
        const tip = () => route()[3];
        const u = () => props.unit;
        return (
          <>
            <polyline
              points={points(route())}
              fill="none"
              stroke={LINE}
              stroke-width={1.2 * u()}
              stroke-linejoin="round"
            />
            <circle cx={route()[0][0]} cy={route()[0][1]} r={2.4 * u()} fill={LINE} />
            <polygon
              points={points([
                tip(),
                [tip()[0] - 3.5 * u(), tip()[1] - 6 * u()],
                [tip()[0] + 3.5 * u(), tip()[1] - 6 * u()],
              ])}
              fill={LINE}
            />
          </>
        );
      }}
    </For>
  );
}

// What's left of the shell: from the cutting plane to the far end.
function shellAt(p: Project, cut: number) {
  const x = Math.max(cut, S.x0);
  const outer = faces(p, x, S.y0, S.x1 - x, S.y1 - S.y0, S.z0, S.z1);
  const inner = faces(
    p, x, S.y0 + WALL, S.x1 - x, S.y1 - S.y0 - 2 * WALL, S.z0 + WALL, S.z1 - WALL,
  );
  return { ...outer, hole: inner.left };
}

function hatching(face: Point[]) {
  const xs = face.map(([x]) => x);
  const ys = face.map(([, y]) => y);
  const [left, right, top, bottom] = [
    Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys),
  ];
  const lines: Point[][] = [];
  for (let x = left - (bottom - top); x < right; x += 9) {
    lines.push([[x, bottom], [x + (bottom - top), top]]);
  }
  return lines;
}

function Shell(props: { p: Project; cut: number; unit: number }) {
  const shell = () => shellAt(props.p, props.cut);
  const opened = () => props.cut > S.x0 + 0.5;
  const edge = () => Math.max(1, 0.8 * props.unit);
  return (
    <Show when={props.cut < S.x1}>
      <Show
        when={opened()}
        fallback={
          <polygon points={points(shell().left)} fill={SHELL.end} stroke="#000000" stroke-width={1} />
        }
      >
        <clipPath id="hole">
          <polygon points={points(shell().hole)} />
        </clipPath>
        <clipPath id="ring">
          <path d={path(shell().left) + path(shell().hole)} clip-rule="evenodd" />
        </clipPath>
        <polygon points={points(shell().hole)} fill={SHELL.inside} />
        <g clip-path="url(#hole)">
          <Blocks p={props.p} unit={props.unit} />
        </g>
        <path d={path(shell().left) + path(shell().hole)} fill="#f4d9d2" fill-rule="evenodd" />
        <g clip-path="url(#ring)">
          <For each={hatching(shell().left)} keyed={false}>
            {(line) => <polyline points={points(line())} stroke={SECTION} stroke-width={2.4} />}
          </For>
        </g>
        <path
          d={path(shell().left) + path(shell().hole)}
          fill="none"
          stroke={SECTION}
          stroke-width={edge() * 2}
        />
      </Show>
      <polygon points={points(shell().top)} fill={SHELL.top} stroke="#000000" stroke-width={1} />
      <polygon points={points(shell().front)} fill={SHELL.front} stroke="#000000" stroke-width={1} />
    </Show>
  );
}

// "resnet18()" painted on the front of the shell. The plane slices the letters off with it.
function Name(props: { p: Project; cut: number }) {
  const size = 118;
  const advance = size * 0.6;
  const letters = "resnet18()".split("");
  const cx = S.x0 + 70 + (letters.length * advance) / 2;
  const cy = (S.y0 + S.y1) / 2;
  const matrix = () => {
    const o = props.p(cx, cy, S.z0);
    const u = props.p(cx + 1, cy, S.z0);
    const v = props.p(cx, cy + 1, S.z0);
    return `matrix(${u[0] - o[0]}, ${u[1] - o[1]}, ${v[0] - o[0]}, ${v[1] - o[1]}, ${o[0]}, ${o[1]})`;
  };
  return (
    <div
      style={{
        position: "absolute",
        left: "0px",
        top: "0px",
        width: "0px",
        height: "0px",
        "transform-origin": "0 0",
        transform: matrix(),
      }}
    >
      <For each={letters}>
        {(letter, i) => {
          const x = (i() - letters.length / 2) * advance;
          return (
            <Show when={props.cut < cx + x + advance / 2}>
              <div
                style={{
                  position: "absolute",
                  left: `${x}px`,
                  top: `${-size * 0.62}px`,
                  width: `${advance}px`,
                  "font-family": MONO,
                  "font-size": `${size}px`,
                  "line-height": `${size * 1.2}px`,
                  "font-weight": 700,
                  color: "#ffffff",
                  "text-align": "center",
                }}
              >
                {letter}
              </div>
            </Show>
          );
        }}
      </For>
    </div>
  );
}

// The cutting plane, marked the way a section drawing marks it: a dash-dot line with arrows.
function Plane(props: { p: Project; cut: number; shown: number }) {
  const top = () => props.p(props.cut, S.y0 - 30, S.z0);
  const bottom = () => props.p(props.cut, S.y1 + 14, S.z0);
  const arrow = (at: Point) =>
    points([at, [at[0] + 26, at[1]], [at[0] + 26, at[1] - 7], [at[0] + 42, at[1] + 1], [at[0] + 26, at[1] + 9], [at[0] + 26, at[1] + 2], [at[0], at[1] + 2]]);
  return (
    <>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ position: "absolute", inset: 0, opacity: props.shown }}>
        <polyline
          points={points([top(), bottom()])}
          stroke={SECTION}
          stroke-width={4}
          stroke-dasharray="22 7 4 7"
        />
        <polygon points={arrow(top())} fill={SECTION} />
        <polygon points={arrow(bottom())} fill={SECTION} />
      </svg>
      <For each={[0, 1]}>
        {(end) => (
          <div
            style={{
              position: "absolute",
              left: `${(end ? bottom() : top())[0] + 50}px`,
              top: `${(end ? bottom() : top())[1] - 19}px`,
              "font-family": SANS,
              "font-size": "30px",
              "font-weight": 700,
              color: SECTION,
              opacity: props.shown,
            }}
          >
            A
          </div>
        )}
      </For>
    </>
  );
}

// The channel count under each block, as the plane uncovers it.
function Numbers(props: { p: Project; cut: number; shown: number }) {
  const counted = data.blocks.filter((b) => b.kind !== "add");
  return (
    <For each={counted}>
      {(b) => {
        const at = () => props.p(b.x + b.w / 2, b.y + b.h, 0);
        return (
          <Show when={props.cut > b.x + b.w + 55}>
            <div
              style={{
                position: "absolute",
                left: `${at()[0] - 60}px`,
                top: `${at()[1] + 6}px`,
                width: "120px",
                "text-align": "center",
                "font-family": SANS,
                "font-size": "22px",
                color: INK,
                opacity: props.shown,
              }}
            >
              {String(b.channels)}
            </div>
          </Show>
        );
      }}
    </For>
  );
}

function Model() {
  const f = useFrame();
  const t = () => f() / FPS;
  const p = createMemo(() => projector(t()));
  const cut = () => cutAt(t());
  // Pixels per page unit at the middle of the view, for line widths.
  const unit = () => {
    const at = (S.x0 + S.x1) / 2;
    const a = p()(at, S.y0, 0);
    const b = p()(at, S.y0 + 100, 0);
    return Math.hypot(b[0] - a[0], b[1] - a[1]) / 100;
  };
  const gone = () => 1 - ramp(t(), 8.7, 9.0); // by now the saved figure is underneath
  return (
    <div style={{ position: "absolute", inset: 0, opacity: gone() }}>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ position: "absolute", inset: 0 }}>
        <Blocks p={p()} unit={unit()} />
        <Shortcuts p={p()} unit={unit()} />
        <Shell p={p()} cut={cut()} unit={unit()} />
      </svg>
      <Name p={p()} cut={cut()} />
      <Numbers p={p()} cut={cut()} shown={1 - ramp(t(), 7.0, 7.5)} />
      <Show when={t() > 1.5 && t() < 7.2}>
        <Plane p={p()} cut={cut()} shown={ramp(t(), 1.5, 2.0) * (1 - ramp(t(), 6.7, 7.1))} />
      </Show>
    </div>
  );
}

// The PNG cutaway saves. It takes over from the drawn blocks, is looked at closely, then lifts.
function Figure() {
  const f = useFrame();
  const t = () => f() / FPS;
  const near = () => easeInOut(ramp(t(), 9.2, 10.1)) * (1 - easeInOut(ramp(t(), 11.9, 12.8)));
  const pan = () => easeInOut(ramp(t(), 10.0, 12.0));
  const scale = () => mix(FIG, 1.75, near());
  const left = () => mix(FIG_LEFT, mix(-300, -1100, pan()), near());
  const top = () =>
    mix(FIG_TOP, (H - data.height * 1.75) / 2 - 30, near()) - 150 * easeInOut(ramp(t(), 12.7, 13.5));
  return (
    <img
      src={figure}
      style={{
        position: "absolute",
        left: `${left()}px`,
        top: `${top()}px`,
        width: `${data.width * scale()}px`,
        height: `${data.height * scale()}px`,
        opacity: ramp(t(), 8.4, 8.7),
      }}
    />
  );
}

function Words(props: {
  from: number;
  to: number;
  y: number;
  size: number;
  mono?: boolean;
  weight?: number;
  color?: string;
  children: string;
}) {
  const f = useFrame();
  const t = () => f() / FPS;
  const shown = () => ramp(t(), props.from, props.from + 0.35) * (1 - ramp(t(), props.to - 0.3, props.to));
  return (
    <div
      style={{
        position: "absolute",
        left: "0px",
        width: `${W}px`,
        top: `${props.y + 14 * (1 - easeInOut(ramp(t(), props.from, props.from + 0.45)))}px`,
        "text-align": "center",
        "font-family": props.mono ? MONO : SANS,
        "font-size": `${props.size}px`,
        "font-weight": props.weight ?? 600,
        color: props.color ?? INK,
        opacity: shown(),
      }}
    >
      {props.children}
    </div>
  );
}

function Demo() {
  return (
    <div style={{ position: "absolute", inset: 0, background: "#ffffff" }}>
      <Figure />
      <Model />
      <Words from={3.2} to={6.9} y={652} size={36}>
        cutaway runs the model once on a blank image
      </Words>
      <Words from={9.6} to={12.3} y={652} size={36}>
        Channel counts and image sizes come from that run
      </Words>
      <Words from={13.1} to={20} y={396} size={50} mono weight={700}>
        draw(model, (3, 224, 224))
      </Words>
      <Words from={13.5} to={20} y={488} size={32} weight={500}>
        saves your PyTorch CNN as SVG, PNG or LaTeX
      </Words>
      <Words from={13.9} to={20} y={590} size={36}>
        github.com/SPD-RYUK/cutaway
      </Words>
    </div>
  );
}

export default film({ width: W, height: H, fps: FPS, fonts, frames: SECONDS * FPS, view: Demo });

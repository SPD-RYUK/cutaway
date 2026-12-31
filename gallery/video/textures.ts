import { readFileSync } from "node:fs";
import { inflateSync } from "node:zlib";
import * as THREE from "three/webgpu";
import shellFrontPng from "./shell-front.png";

function decodePngRgba(filePath: string): { width: number; height: number; data: Uint8Array } {
  const buf = readFileSync(filePath);
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let pos = 8;
  let width = 0;
  let height = 0;
  const idatParts: Uint8Array[] = [];
  while (pos < buf.length) {
    const len = view.getUint32(pos);
    const type = String.fromCharCode(buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]);
    const chunk = buf.subarray(pos + 8, pos + 8 + len);
    pos += 12 + len;
    if (type === "IHDR") {
      const cv = new DataView(chunk.buffer, chunk.byteOffset, chunk.byteLength);
      width = cv.getUint32(0);
      height = cv.getUint32(4);
    } else if (type === "IDAT") {
      idatParts.push(chunk);
    } else if (type === "IEND") {
      break;
    }
  }
  const totalIdat = idatParts.reduce((s, p) => s + p.length, 0);
  const joined = new Uint8Array(totalIdat);
  let off = 0;
  for (const p of idatParts) {
    joined.set(p, off);
    off += p.length;
  }
  const raw = inflateSync(joined);
  const stride = width * 4;
  const out = new Uint8Array(width * height * 4);
  const prev = new Uint8Array(stride);
  let idx = 0;
  for (let y = 0; y < height; y++) {
    const ftype = raw[idx++];
    const row = new Uint8Array(raw.subarray(idx, idx + stride));
    idx += stride;
    if (ftype === 1) {
      for (let i = 4; i < stride; i++) row[i] = (row[i] + row[i - 4]) & 0xff;
    } else if (ftype === 2) {
      for (let i = 0; i < stride; i++) row[i] = (row[i] + prev[i]) & 0xff;
    } else if (ftype === 3) {
      for (let i = 0; i < stride; i++) {
        const a = i >= 4 ? row[i - 4] : 0;
        row[i] = (row[i] + ((a + prev[i]) >> 1)) & 0xff;
      }
    } else if (ftype === 4) {
      for (let i = 0; i < stride; i++) {
        const a = i >= 4 ? row[i - 4] : 0;
        const b = prev[i];
        const c = i >= 4 ? prev[i - 4] : 0;
        const p = a + b - c;
        const pa = Math.abs(p - a);
        const pb = Math.abs(p - b);
        const pc = Math.abs(p - c);
        const pr = pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
        row[i] = (row[i] + pr) & 0xff;
      }
    }
    out.set(row, y * stride);
    prev.set(row);
  }
  return { width, height, data: out };
}

// Load the pre-rendered 2048x256 silk-screened anodized monolith front plate
export function makeShellFrontTexture(): THREE.DataTexture {
  const { width, height, data } = decodePngRgba(shellFrontPng);
  const tex = new THREE.DataTexture(data, width, height, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.flipY = true;
  tex.needsUpdate = true;
  return tex;
}

// Crisp ISO 45-degree engineering section hatch (vermilion #c4432b on light chamfered core #f4dcd4)
// Parameterized repeat so both horizontal and vertical hollow wall bars render uniform true-45° stripes!
export function makeHatchTexture(repeatX = 3, repeatY = 3): THREE.DataTexture {
  const S = 256;
  const data = new Uint8Array(S * S * 4);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const i = (y * S + x) * 4;
      const m = (x + y) % 44;
      const stripe = m < 16;
      const edge = m === 16 || m === 43;
      if (stripe) {
        data[i] = 196;
        data[i + 1] = 67;
        data[i + 2] = 43;
      } else if (edge) {
        data[i] = 222;
        data[i + 1] = 148;
        data[i + 2] = 132;
      } else {
        data[i] = 247;
        data[i + 1] = 228;
        data[i + 2] = 222;
      }
      data[i + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, S, S, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeatX, repeatY);
  tex.needsUpdate = true;
  return tex;
}

// Calibrated architectural drafting bed texture (matte cool stone-aluminum + hairline mm grid + crosshairs)
export function makeDraftingFloorTexture(): THREE.DataTexture {
  const S = 512;
  const data = new Uint8Array(S * S * 4);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const i = (y * S + x) * 4;
      const hash = (((x * 374761393 + y * 668265263) ^ 0x5bf03635) >>> 0) % 7 - 3;
      const major = x === 0 || y === 0;
      const minor = !major && (x % 128 === 0 || y % 128 === 0);
      const nearCross =
        ((x < 10 || x > S - 10) && (y < 2 || y > S - 2)) ||
        ((y < 10 || y > S - 10) && (x < 2 || x > S - 2));
      let r = 219 + hash * 0.5;
      let g = 222 + hash * 0.5;
      let b = 228 + hash * 0.5;
      if (nearCross) {
        r = 165;
        g = 171;
        b = 181;
      } else if (major) {
        r = 196;
        g = 201;
        b = 209;
      } else if (minor) {
        r = 209;
        g = 213;
        b = 220;
      }
      data[i] = Math.max(0, Math.min(255, Math.round(r)));
      data[i + 1] = Math.max(0, Math.min(255, Math.round(g)));
      data[i + 2] = Math.max(0, Math.min(255, Math.round(b)));
      data[i + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, S, S, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(18, 18);
  tex.needsUpdate = true;
  return tex;
}

// Brushed matte dark anodized aluminum texture for the top & back casing walls
export function makeAnodizedTexture(): THREE.DataTexture {
  const W = 512;
  const H = 128;
  const data = new Uint8Array(W * H * 4);
  for (let y = 0; y < H; y++) {
    const streak = (((y * 2654435761) >>> 0) % 9) - 4;
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      const micro = (((x * 1103515245 + y * 12345) >>> 0) % 5) - 2;
      const edge = y < 3 || y > H - 4 ? 14 : 0;
      const base = 31 + streak * 0.6 + micro * 0.5 + edge;
      data[i] = Math.max(0, Math.min(255, Math.round(base)));
      data[i + 1] = Math.max(0, Math.min(255, Math.round(base + 3)));
      data[i + 2] = Math.max(0, Math.min(255, Math.round(base + 9)));
      data[i + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, W, H, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 1);
  tex.needsUpdate = true;
  return tex;
}

// Recessed machined left intake cap texture (dark anodized face + recessed glass-slot bevel)
export function makeEndCapTexture(): THREE.DataTexture {
  const S = 256;
  const data = new Uint8Array(S * S * 4);
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const i = (y * S + x) * 4;
      const inSlot = x >= 114 && x <= 142 && y >= 48 && y <= 208;
      const onBevel = !inSlot && x >= 109 && x <= 147 && y >= 43 && y <= 213;
      const border = x < 6 || x > S - 7 || y < 6 || y > S - 7;
      let r = 34,
        g = 38,
        b = 46;
      if (inSlot) {
        r = 14;
        g = 16;
        b = 20;
      } else if (onBevel) {
        r = 74;
        g = 80;
        b = 94;
      } else if (border) {
        r = 52;
        g = 57;
        b = 68;
      }
      data[i] = r;
      data[i + 1] = g;
      data[i + 2] = b;
      data[i + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, S, S, THREE.RGBAFormat);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// The self-hosted, uncompressed single-mesh GLB has embedded JPEG textures.
// Decode Blob objects directly, avoiding blob URLs, external requests and WASM.
type Asset = {
  bufferViews: { byteOffset: number; byteLength: number }[];
  accessors: { bufferView: number; byteOffset: number; count: number; componentType: number; type: string }[];
  images: { bufferView: number; mimeType: string }[];
};
export type HeartControls = { motion: (active: boolean, value?: number) => void; zoom: (factor: number) => void; reset: () => void; rotate: (active: boolean) => void; dispose: () => void };

export async function createHeartRenderer(canvas: HTMLCanvasElement, signal: AbortSignal): Promise<HeartControls> {
  const response = await fetch("/heart.glb", { signal });
  if (!response.ok) throw new Error("Heart asset unavailable");
  const bytes = await response.arrayBuffer();
  const view = new DataView(bytes);
  if (view.getUint32(0, true) !== 0x46546c67 || view.getUint32(4, true) !== 2) throw new Error("Invalid GLB");
  const length = view.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 20, length))) as Asset;
  const binary = 20 + length + 8;
  const access = (i: number, size: number, indices = false) => {
    const a = json.accessors[i]!;
    const data = json.bufferViews[a.bufferView]!;
    const at = binary + data.byteOffset + a.byteOffset;
    return new THREE.BufferAttribute(indices ? new Uint32Array(bytes, at, a.count * size) : new Float32Array(bytes, at, a.count * size), size);
  };
  const images = await Promise.all(json.images.map(async image => {
    const data = json.bufferViews[image.bufferView]!;
    return createImageBitmap(new Blob([bytes.slice(binary + data.byteOffset, binary + data.byteOffset + data.byteLength)], { type: image.mimeType }));
  }));
  if (signal.aborted) { images.forEach(image => image.close()); throw signal.reason; }
  let renderer: THREE.WebGLRenderer;
  try { renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true }); }
  catch (error) { images.forEach(image => image.close()); throw error; }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  const textures = images.map((image, i) => {
    const texture = new THREE.Texture(image);
    texture.colorSpace = i === 0 ? THREE.SRGBColorSpace : THREE.NoColorSpace;
    texture.flipY = false; texture.needsUpdate = true;
    texture.anisotropy = Math.min(renderer.capabilities.getMaxAnisotropy(), 8);
    return texture;
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", access(0, 3)); geometry.setAttribute("normal", access(1, 3));
  geometry.setAttribute("uv", access(2, 2)); geometry.setIndex(access(3, 1, true));
  geometry.computeBoundingBox();
  const material = new THREE.MeshStandardMaterial({ map: textures[0], roughnessMap: textures[1], metalnessMap: textures[1], aoMap: textures[1], normalMap: textures[2], metalness: .3, roughness: .9 });
  const scene = new THREE.Scene();
  const heart = new THREE.Mesh(geometry, material); scene.add(heart);
  scene.add(new THREE.HemisphereLight(0xffeef3, 0x4c466c, 1.55));
  const key = new THREE.DirectionalLight(0xffd3b9, 4); key.position.set(-3, 4, 5); scene.add(key);
  const fill = new THREE.DirectionalLight(0x779eff, 5.4); fill.position.set(3, 1, -3); scene.add(fill);
  const camera = new THREE.PerspectiveCamera(35, 1, .1, 30);
  camera.position.set(-.25, .55, 3.62);
  const controls = new OrbitControls(camera, canvas);
  controls.enableZoom = false; controls.enablePan = false; controls.enableDamping = true; controls.minDistance = 2.2; controls.maxDistance = 7;
  controls.autoRotateSpeed = .68; controls.target.set(0, 0, 0); controls.update(); controls.saveState();
  let resized = true;
  const resize = () => {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height, false); camera.aspect = width / height; camera.updateProjectionMatrix();
  };

  const keys = (e: KeyboardEvent) => {
    if (!["ArrowLeft","ArrowRight","ArrowUp","ArrowDown","+","-","="].includes(e.key)) return;
    e.preventDefault();
    const sphere = new THREE.Spherical().setFromVector3(camera.position);
    if (e.key === "ArrowLeft") sphere.theta -= .15;
    else if (e.key === "ArrowRight") sphere.theta += .15;
    else if (e.key === "ArrowUp") sphere.phi -= .15;
    else if (e.key === "ArrowDown") sphere.phi += .15;
    else sphere.radius = Math.max(2.2, Math.min(7, sphere.radius * (e.key === "-" ? 1.15 : .87)));
    sphere.makeSafe(); camera.position.setFromSpherical(sphere); controls.update();
  };
  canvas.addEventListener("keydown", keys);
  const rim = new THREE.DirectionalLight(0xff6040, 4.5);
  rim.position.set(-2, 1, -3); scene.add(rim);
  // Stylized contraction of the lower mesh. No motion is inferred from the subject.
  const position = geometry.getAttribute("position") as THREE.BufferAttribute;
  const rest = new Float32Array(position.array);
  position.setUsage(THREE.DynamicDrawUsage);
  function contract(t: number) {
    const amount = Math.sin(Math.PI * Math.min(1, t / .57)) ** 2;
    for (let i = 0; i < position.count; i++) {
      const x = rest[3*i]!, y = rest[3*i+1]!, z = rest[3*i+2]!;
      const w = amount * THREE.MathUtils.smoothstep(.48 - y, 0, 1.35);
      const r = 1 - .093 * w, twist = .072 * w;
      position.setXYZ(i, x*r + z*twist, y + .064*w, z*r - x*twist);
    }
    position.needsUpdate = true;
  }
  let frame = 0, visible = false, moving = false, phase: number | undefined;
  let last = 0, dirty = true, idle = false;
  const draw = (now: number) => {
    frame = 0;
    if (!visible || document.hidden) return;
    const continuous = (moving && phase === undefined) || controls.autoRotate;
    if (dirty || now - last >= 1000/30) {
      const elapsed = last ? Math.min((now-last)/1000,.1) : 0;
      last = now;
      dirty = false;
      idle = !controls.update(elapsed);
      contract(moving ? phase ?? ((now % 1030) / 1030) : 0);
      if (resized) { resize(); resized = false; }
      renderer.render(scene, camera);
    }
    if (continuous || dirty || !idle) schedule();
  };
  function schedule() {
    if (!frame && visible && !document.hidden) frame = requestAnimationFrame(draw);
  }
  const refresh = () => { dirty = true; schedule(); };
  const observer = new ResizeObserver(() => { resized = true; refresh(); });
  const visibility = new IntersectionObserver(([entry]) => {
    visible = !!entry?.isIntersecting;
    if (!visible) { cancelAnimationFrame(frame); frame = 0; }
    else refresh();
  });
  observer.observe(canvas); visibility.observe(canvas);
  controls.addEventListener("change", refresh);
  document.addEventListener("visibilitychange", refresh);
  return {
    zoom(factor) { camera.position.setLength(Math.max(2.2, Math.min(7, camera.position.length() * factor))); controls.update(); refresh(); },
    reset() { controls.autoRotate = false; controls.reset(); refresh(); },
    rotate(active) { controls.autoRotate = active; refresh(); },
    motion(active, value) { if (!active && !moving) return; moving = active; phase = value; refresh(); },
    dispose() {
      visible = false; cancelAnimationFrame(frame);
      visibility.disconnect(); observer.disconnect();
      document.removeEventListener("visibilitychange", refresh);
      controls.removeEventListener("change", refresh);
      canvas.removeEventListener("keydown", keys); controls.dispose();
      geometry.dispose(); material.dispose(); textures.forEach(texture => texture.dispose());
      images.forEach(image => image.close()); renderer.dispose();
    },
  };
}

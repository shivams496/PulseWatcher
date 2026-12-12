import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// The self-hosted, uncompressed single-mesh GLB has embedded JPEG textures.
// Decode Blob objects directly, avoiding blob URLs, external requests and WASM.
type Asset = {
  bufferViews: { byteOffset: number; byteLength: number }[];
  accessors: { bufferView: number; byteOffset: number; count: number; componentType: number; type: string }[];
  images: { bufferView: number; mimeType: string }[];
};
export type HeartControls = { zoom: (factor: number) => void; reset: () => void; rotate: (active: boolean) => void; dispose: () => void };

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
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.25;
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
  scene.add(new THREE.HemisphereLight(0xf3e7ff, 0x695879, 2.7));
  const key = new THREE.DirectionalLight(0xffe9de, 3); key.position.set(-3, 4, 5); scene.add(key);
  const fill = new THREE.DirectionalLight(0xb0c6ff, 1.3); fill.position.set(3, 1, -3); scene.add(fill);
  const camera = new THREE.PerspectiveCamera(35, 1, .1, 30);
  camera.position.set(.25, .7, 4.2);
  const controls = new OrbitControls(camera, canvas);
  controls.enablePan = false; controls.enableDamping = true; controls.minDistance = 2.2; controls.maxDistance = 7;
  controls.autoRotateSpeed = 1.4; controls.target.set(0, 0, 0); controls.update(); controls.saveState();
  const resize = () => {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height, false); camera.aspect = width / height; camera.updateProjectionMatrix();
  };
  const observer = new ResizeObserver(resize); observer.observe(canvas); resize();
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
  renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera); });
  return {
    zoom(factor) { camera.position.setLength(Math.max(2.2, Math.min(7, camera.position.length() * factor))); controls.update(); },
    reset() { controls.autoRotate = false; controls.reset(); },
    rotate(active) { controls.autoRotate = active; },
    dispose() { renderer.setAnimationLoop(null); observer.disconnect(); canvas.removeEventListener("keydown", keys); controls.dispose(); geometry.dispose(); material.dispose(); textures.forEach(texture => texture.dispose()); images.forEach(image => image.close()); renderer.dispose(); },
  };
}

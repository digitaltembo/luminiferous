import { MathUtils, Vector3, type PerspectiveCamera } from 'three/webgpu';
import type { LookLimits } from '../types.ts';

const MIN_FOV = 15, DEFAULT_MAX_FOV = 95, KEY_SPEED = 1.2;

/** Turn-on-the-spot controls for panoramas: drag or arrow keys to look, wheel or pinch to zoom, with inertia. */
export class LookControls {
  enabled = false;
  limits: LookLimits = {};
  /** Where the camera stands. */
  readonly origin = new Vector3();
  yaw = 0;
  pitch = 0;
  private camera: PerspectiveCamera;
  private element: HTMLElement;
  private velocityYaw = 0;
  private velocityPitch = 0;
  private pointers = new Map<number, { x: number; y: number }>();
  private keys = new Set<string>();
  private changed = true;
  private abort = new AbortController();

  constructor(camera: PerspectiveCamera, element: HTMLElement) {
    this.camera = camera;
    this.element = element;
    const on = <K extends keyof HTMLElementEventMap>(type: K, handler: (event: HTMLElementEventMap[K]) => void, always = false) =>
      element.addEventListener(type, (event) => { if (this.enabled || always) handler(event as HTMLElementEventMap[K]); }, { signal: this.abort.signal, passive: false });
    on('pointerdown', (event) => {
      this.pointers.set(event.pointerId, { x: event.clientX, y: event.clientY });
      element.setPointerCapture(event.pointerId);
      this.velocityYaw = this.velocityPitch = 0;
    });
    on('pointermove', (event) => this.move(event));
    // Releases count even when disabled, as a click may start a flight. Otherwise the view would keep turning with the pointer afterwards.
    for (const type of ['pointerup', 'pointercancel'] as const) on(type, (event) => { this.pointers.delete(event.pointerId); }, true);
    on('wheel', (event) => { event.preventDefault(); this.zoom(Math.exp(event.deltaY * 0.001)); });
    on('keydown', (event) => { if (event.key.startsWith('Arrow')) { this.keys.add(event.key); event.preventDefault(); } });
    on('keyup', (event) => { this.keys.delete(event.key); }, true);
    on('blur', () => this.keys.clear(), true);
  }

  lookAt(yaw: number, pitch: number): void {
    this.yaw = yaw;
    this.pitch = pitch;
    this.velocityYaw = this.velocityPitch = 0;
    this.changed = true;
  }

  private radiansPerPixel(): number {
    return (this.camera.fov * MathUtils.DEG2RAD) / Math.max(1, this.element.clientHeight);
  }

  private move(event: PointerEvent) {
    const last = this.pointers.get(event.pointerId);
    if (!last) return;
    const spread = () => { const [a, b] = [...this.pointers.values()]; return Math.hypot(a.x - b.x, a.y - b.y); };
    const before = this.pointers.size === 2 ? spread() : 0;
    const dx = event.clientX - last.x, dy = event.clientY - last.y;
    last.x = event.clientX;
    last.y = event.clientY;
    if (this.pointers.size === 2) { this.zoom(before / Math.max(1, spread())); return; }
    const scale = this.radiansPerPixel();
    this.yaw += dx * scale;
    this.pitch += dy * scale;
    this.velocityYaw = 0.6 * this.velocityYaw + 0.4 * dx * scale * 60;
    this.velocityPitch = 0.6 * this.velocityPitch + 0.4 * dy * scale * 60;
    this.changed = true;
  }

  private zoom(factor: number) {
    this.camera.fov = MathUtils.clamp(this.camera.fov * factor, MIN_FOV, this.limits.maxFov ?? DEFAULT_MAX_FOV);
    this.camera.updateProjectionMatrix();
    this.changed = true;
  }

  /** Returns whether the camera moved. */
  update(seconds: number): boolean {
    if (!this.enabled) return false;
    const speed = KEY_SPEED * (this.camera.fov / 60) * seconds;
    if (this.keys.size) {
      this.yaw += speed * (Number(this.keys.has('ArrowLeft')) - Number(this.keys.has('ArrowRight')));
      this.pitch += speed * (Number(this.keys.has('ArrowUp')) - Number(this.keys.has('ArrowDown')));
      this.changed = true;
    }
    if (this.pointers.size === 0 && Math.abs(this.velocityYaw) + Math.abs(this.velocityPitch) > 1e-3) {
      this.yaw += this.velocityYaw * seconds;
      this.pitch += this.velocityPitch * seconds;
      const decay = Math.exp(-4 * seconds);
      this.velocityYaw *= decay;
      this.velocityPitch *= decay;
      this.changed = true;
    }
    if (!this.changed) return false;
    this.changed = false;
    const { yaw, minPitch = -Math.PI / 2, maxPitch = Math.PI / 2 } = this.limits;
    // Keep the edges of a partial picture at the edges of the view.
    const halfHeight = (this.camera.fov * MathUtils.DEG2RAD) / 2;
    const halfWidth = Math.atan(Math.tan(halfHeight) * this.camera.aspect);
    const keep = (value: number, min: number, max: number) => (min > max ? (min + max) / 2 : MathUtils.clamp(value, min, max));
    if (yaw !== undefined) this.yaw = keep(this.yaw, -yaw + halfWidth, yaw - halfWidth);
    const partial = minPitch > -1.55 || maxPitch < 1.55;
    this.pitch = keep(this.pitch, partial ? minPitch + halfHeight : minPitch, partial ? maxPitch - halfHeight : maxPitch);
    this.camera.position.copy(this.origin);
    this.camera.rotation.set(this.pitch, this.yaw, 0, 'YXZ');
    return true;
  }

  dispose(): void {
    this.abort.abort();
  }
}

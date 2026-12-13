"""
backgrounds.py - fonai.

moderngl - gyvas "ūkas", skaičiuojamas grafikos plokštėje
pillow   - tavo nuotraukos atidarymas
opencv   - suliejimas ir priartėjimas su smūgiu
"""
import cv2
import numpy as np
from PIL import Image, ImageOps

BACKGROUNDS = {"nebula": "Gyvas ūkas (GPU)", "solid": "Ramus tamsus", "image": "Mano nuotrauka"}

SHADER = """
#version 330
uniform vec2 size;
uniform float time;
uniform float energy;
uniform vec3 base;
uniform vec3 accent;
out vec4 color;

float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x),
               mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
float fbm(vec2 p) {
    float v = 0.0, a = 0.5;
    for (int i = 0; i < 5; i++) { v += a * noise(p); p = p * 2.03 + 11.7; a *= 0.5; }
    return v;
}
void main() {
    vec2 uv = (gl_FragCoord.xy - 0.5 * size) / min(size.x, size.y);
    float t = time * 0.06;
    vec2 warp = vec2(fbm(uv * 1.6 + t), fbm(uv * 1.6 - t + 5.2));
    float cloud = fbm(uv * 2.0 + warp * 1.8 + vec2(0.0, t));
    cloud = smoothstep(0.35, 0.85, cloud);
    float glow = exp(-dot(uv, uv) * 2.2);
    vec3 c = base + accent * cloud * (0.10 + 0.16 * energy) + accent * glow * (0.03 + 0.07 * energy);
    color = vec4(c, 1.0);
}
"""


class Solid:
    def __init__(self, W, H, base, accent):
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        spot = 22 * np.exp(-((x - W / 2) ** 2 + (y - H * 0.45) ** 2) / (2 * 520 ** 2))
        rgb = np.array(base, dtype=np.float32) * 255
        self.picture = np.clip(rgb[None, None, :] + spot[..., None], 0, 255).astype(np.uint8)

    def frame(self, t, energy, kick):
        return self.picture

    def close(self):
        pass


class Nebula:
    def __init__(self, W, H, base, accent):
        import moderngl
        self.W, self.H = W, H
        self.small = (W // 3, H // 3)
        self.ctx = moderngl.create_standalone_context(require=330)
        self.program = self.ctx.program(
            vertex_shader="#version 330\nin vec2 p;\nvoid main() { gl_Position = vec4(p, 0.0, 1.0); }",
            fragment_shader=SHADER)
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4")
        self.vbo = self.ctx.buffer(quad.tobytes())
        self.vao = self.ctx.vertex_array(self.program, [(self.vbo, "2f", "p")])
        self.fbo = self.ctx.simple_framebuffer(self.small)
        self.program["size"].value = self.small
        self.program["base"].value = tuple(base)
        self.program["accent"].value = tuple(accent)

    def frame(self, t, energy, kick):
        import moderngl
        self.fbo.use()
        self.program["time"].value = float(t)
        self.program["energy"].value = float(0.6 * energy + 0.4 * kick)
        self.vao.render(moderngl.TRIANGLE_STRIP)
        data = np.frombuffer(self.fbo.read(components=3), dtype=np.uint8)
        picture = data.reshape(self.small[1], self.small[0], 3)
        return cv2.resize(picture, (self.W, self.H), interpolation=cv2.INTER_LINEAR)

    def close(self):
        for thing in (self.vao, self.vbo, self.fbo, self.program, self.ctx):
            thing.release()


def load_picture(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


class Photo:
    def __init__(self, W, H, path):
        picture = ImageOps.fit(load_picture(path), (W, H), Image.LANCZOS)
        blurred = cv2.GaussianBlur(np.asarray(picture), (0, 0), 6)
        self.picture = (blurred * 0.42).astype(np.uint8)  # patamsinam, kad vizualas išsiskirtų
        self.W, self.H = W, H

    def frame(self, t, energy, kick):
        zoom = 1.04 + 0.004 * np.sin(t * 0.4) + 0.025 * kick
        matrix = cv2.getRotationMatrix2D((self.W / 2, self.H / 2), 0, zoom)
        return cv2.warpAffine(self.picture, matrix, (self.W, self.H), borderMode=cv2.BORDER_REFLECT)

    def close(self):
        pass


class Flat:
    def __init__(self, W, H, base):
        self.picture = np.empty((H, W, 3), dtype=np.uint8)
        self.picture[:] = [int(round(c * 255)) for c in base]

    def frame(self, t, energy, kick):
        return self.picture

    def close(self):
        pass


def make_background(kind, W, H, base, accent, image=None):
    if kind == "flat":
        return Flat(W, H, base)
    if kind == "image" and image:
        return Photo(W, H, image)
    if kind == "nebula":
        try:
            return Nebula(W, H, base, accent)
        except Exception as e:  # jei grafikos plokštė neprieinama
            print(f"Ūko fonas neveikia ({e}), naudoju ramų foną.")
    return Solid(W, H, base, accent)

import React, { useEffect, useRef } from "react";

const VERTEX_SHADER_SRC = `
attribute vec2 position;
varying vec2 vUv;
void main() {
  vUv = position * 0.5 + 0.5;
  gl_Position = vec4(position, 0.0, 1.0);
}
`;

const FRAGMENT_SHADER_SRC = `
precision mediump float;
uniform float uTime;
uniform vec2 uResolution;
uniform vec2 uMouse;
uniform float uIntensity;
varying vec2 vUv;

// Simplex-style noise helper
vec3 mod289(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec2 mod289(vec2 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec3 permute(vec3 x) { return mod289(((x*34.0)+1.0)*x); }

float snoise(vec2 v) {
  const vec4 C = vec4(0.211324865405187, 0.366025403784439, -0.577350269189626, 0.024390243902439);
  vec2 i  = floor(v + dot(v, C.yy));
  vec2 x0 = v - i + dot(i, C.xx);
  vec2 i1 = (x0.x > x0.y) ? vec2(1.0, 0.0) : vec2(0.0, 1.0);
  vec4 x12 = x0.xyxy + C.xxzz;
  x12.xy -= i1;
  i = mod289(i);
  vec3 p = permute(permute(i.y + vec3(0.0, i1.y, 1.0)) + i.x + vec3(0.0, i1.x, 1.0));
  vec3 m = max(0.5 - vec3(dot(x0,x0), dot(x12.xy,x12.xy), dot(x12.zw,x12.zw)), 0.0);
  m = m*m;
  m = m*m;
  vec3 x = 2.0 * fract(p * C.www) - 1.0;
  vec3 h = abs(x) - 0.5;
  vec3 ox = floor(x + 0.5);
  vec3 a0 = x - ox;
  m *= 1.79284291400159 - 0.85373472095314 * (a0*a0 + h*h);
  vec3 g;
  g.x  = a0.x  * x0.x  + h.x  * x0.y;
  g.yz = a0.yz * x12.xz + h.yz * x12.yw;
  return 130.0 * dot(m, g);
}

void main() {
  vec2 st = gl_FragCoord.xy / uResolution.xy;
  float aspect = uResolution.x / uResolution.y;
  st.x *= aspect;

  // Gentle acoustic time flow
  float t = uTime * 0.06;

  // Mouse cursor gravitational displacement
  vec2 m = uMouse;
  m.x *= aspect;
  float distToMouse = length(st - m);
  float mouseEffect = smoothstep(0.8, 0.0, distToMouse) * 0.12;
  st += (uMouse - 0.5) * mouseEffect;

  // Multi-stage domain warping
  vec2 q = vec2(
    snoise(st + vec2(0.0, t * 0.2)), 
    snoise(st + vec2(5.2, 1.3 - t * 0.15))
  );

  vec2 r = vec2(
    snoise(st + 3.5 * q + vec2(1.7, 9.2 + t * 0.12)), 
    snoise(st + 3.5 * q + vec2(8.3, 2.8 - t * 0.08))
  );

  float f = 0.5 + 0.5 * snoise(st + 2.0 * r);

  // Bohemian Identity Palette:
  // Base Earth: #0D0A08 (0.051, 0.039, 0.031)
  // Deep Earth: #5A3A2E (0.353, 0.227, 0.180)
  // Terracotta: #C8633F (0.784, 0.388, 0.247)
  // Mustard:    #E0A84E (0.878, 0.659, 0.306)
  // Olive:      #8A9A5B (0.541, 0.604, 0.357)
  // Warm Sand:  #F3E5D0 (0.953, 0.898, 0.816)

  vec3 cDeepEarth = vec3(0.051, 0.039, 0.031);
  vec3 cSoil = vec3(0.353, 0.227, 0.180);
  vec3 cTerracotta = vec3(0.784, 0.388, 0.247);
  vec3 cMustard = vec3(0.878, 0.659, 0.306);
  vec3 cOlive = vec3(0.541, 0.604, 0.357);
  vec3 cWarmSand = vec3(0.953, 0.898, 0.816);

  // Layered gradient mixing
  vec3 color = mix(cDeepEarth, cSoil * 0.7, clamp(f * 1.5, 0.0, 1.0));
  color = mix(color, cTerracotta * 0.65, clamp(pow(f, 2.2) * 1.8, 0.0, 1.0));
  color = mix(color, cOlive * 0.45, clamp(length(q) * 0.7, 0.0, 1.0));
  color = mix(color, cMustard * 0.35, clamp(r.x * 0.5, 0.0, 1.0));
  color = mix(color, cWarmSand * 0.18, clamp(r.y * 0.4, 0.0, 1.0));

  // Subtle film grain
  float grain = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) * 0.03 - 0.015;
  color += grain;

  // Soft atmospheric vignette
  vec2 uv = gl_FragCoord.xy / uResolution.xy;
  float vig = 16.0 * uv.x * uv.y * (1.0 - uv.x) * (1.0 - uv.y);
  color *= clamp(pow(vig, 0.25), 0.0, 1.0);

  gl_FragColor = vec4(color, uIntensity);
}
`;

export interface BohemianShaderCanvasProps {
  className?: string;
  mode?: "landing" | "workspace";
}

export const BohemianShaderCanvas: React.FC<BohemianShaderCanvasProps> = ({ 
  className, 
  mode = "workspace" 
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    // Respect user's accessibility reduced-motion preference
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      return;
    }

    const canvas = canvasRef.current;
    if (!canvas) return;

    const gl = canvas.getContext("webgl", { 
      alpha: true, 
      antialias: false, 
      powerPreference: "low-power" 
    });
    if (!gl) return;

    function compileShader(src: string, type: number) {
      const shader = gl!.createShader(type)!;
      gl!.shaderSource(shader, src);
      gl!.compileShader(shader);
      return shader;
    }

    const vs = compileShader(VERTEX_SHADER_SRC, gl.VERTEX_SHADER);
    const fs = compileShader(FRAGMENT_SHADER_SRC, gl.FRAGMENT_SHADER);
    const program = gl.createProgram()!;
    gl.attachShader(program, vs);
    gl.attachShader(program, fs);
    gl.linkProgram(program);
    gl.useProgram(program);

    // Quad geometry covering full screen
    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]),
      gl.STATIC_DRAW
    );

    const posLoc = gl.getAttribLocation(program, "position");
    gl.enableVertexAttribArray(posLoc);
    gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);

    const uTimeLoc = gl.getUniformLocation(program, "uTime");
    const uResLoc = gl.getUniformLocation(program, "uResolution");
    const uMouseLoc = gl.getUniformLocation(program, "uMouse");
    const uIntensityLoc = gl.getUniformLocation(program, "uIntensity");

    let isVisible = true;
    let animId: number;
    const startTime = performance.now();
    let targetMouse = { x: 0.5, y: 0.5 };
    let currentMouse = { x: 0.5, y: 0.5 };

    const handleMouseMove = (e: MouseEvent) => {
      targetMouse = {
        x: e.clientX / window.innerWidth,
        y: 1.0 - e.clientY / window.innerHeight,
      };
    };
    window.addEventListener("mousemove", handleMouseMove, { passive: true });

    function resize() {
      if (!canvas) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
      const width = Math.floor(canvas.clientWidth * dpr);
      const height = Math.floor(canvas.clientHeight * dpr);
      if (canvas.width !== width || canvas.height !== height) {
        canvas.width = width;
        canvas.height = height;
        gl!.viewport(0, 0, width, height);
      }
    }

    const resizeObserver = new ResizeObserver(() => resize());
    resizeObserver.observe(canvas);

    const intersectionObserver = new IntersectionObserver(([entry]) => {
      isVisible = entry.isIntersecting;
    });
    intersectionObserver.observe(canvas);

    const intensity = mode === "landing" ? 0.85 : 0.40;

    function render() {
      if (isVisible && gl && !document.hidden) {
        const time = (performance.now() - startTime) / 1000;
        // Damped mouse position interpolation
        currentMouse.x += (targetMouse.x - currentMouse.x) * 0.05;
        currentMouse.y += (targetMouse.y - currentMouse.y) * 0.05;

        gl.uniform1f(uTimeLoc, time);
        gl.uniform2f(uResLoc, canvas!.width, canvas!.height);
        gl.uniform2f(uMouseLoc, currentMouse.x, currentMouse.y);
        gl.uniform1f(uIntensityLoc, intensity);

        try {
          gl.drawArrays(gl.TRIANGLES, 0, 6);
        } catch {
          // Graceful fallback on headless or context loss
        }
      }
      animId = requestAnimationFrame(render);
    }

    resize();
    render();

    return () => {
      window.removeEventListener("mousemove", handleMouseMove);
      cancelAnimationFrame(animId);
      resizeObserver.disconnect();
      intersectionObserver.disconnect();
      if (gl) {
        gl.deleteBuffer(buffer);
        gl.deleteProgram(program);
        gl.deleteShader(vs);
        gl.deleteShader(fs);
      }
    };
  }, [mode]);

  return (
    <canvas
      ref={canvasRef}
      className={`absolute inset-0 w-full h-full pointer-events-none transition-opacity duration-700 ${
        mode === "landing" ? "opacity-95" : "opacity-35 mix-blend-screen"
      } ${className || ""}`}
    />
  );
};

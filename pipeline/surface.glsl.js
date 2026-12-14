const files = ['global_albedo.jpg', 'global_normal.jpg', 'global_aux.png', 'region_albedo.jpg', 'region_normal.jpg', 'region_aux.png', 'south_albedo.jpg', 'south_normal.jpg', 'south_aux.png', 'clouds.jpg', 'detail.png', 'region_sdf.png', 'south_sdf.png', 'canopy.png', 'east_albedo.jpg'];
const common = /* glsl */`
  uniform float uMorph; uniform vec3 uC; uniform vec3 uE; uniform vec3 uN;
  vec3 morphPos(vec3 p, vec2 fl, float lift) {
    vec3 sph = p * (1.0 + lift);
    vec3 fpos = uC * (1.0 + lift) + uE * fl.x + uN * fl.y;
    return mix(sph, fpos, uMorph);
  }
`;

const vert = /* glsl */`
  ${common}
  attribute vec2 aFlat;
  uniform float uLift;
  varying vec3 vP; varying vec3 vW; varying float vC;
  void main() {
    vP = normalize(position);
    vC = length(aFlat);
    vec3 w = morphPos(vP, aFlat, uLift);
    vW = w;
    gl_Position = projectionMatrix * viewMatrix * vec4(w, 1.0);
  }
`;

const frag = /* glsl */`
  precision highp float;
  ${common}
  uniform sampler2D tGA, tGN, tGX, tRA, tRN, tRX, tSA, tSN, tSX, tCl, tDet, tRS, tSS, tCan, tEA;
  uniform vec4 uERect;
  uniform float uDetail;
  uniform vec4 uSRect;
  uniform vec3 uL; uniform vec3 uCam; uniform float uR, uMapW, uMapH;
  uniform float uVeil, uBorders, uClouds, uTime, uCloudRot;
  uniform vec3 uMaw, uVolc; uniform float uDebug;
  varying vec3 vP; varying vec3 vW; varying float vC;

  vec2 eqUV(vec3 p) { return vec2(atan(p.x, p.z) / 6.2831853 + 0.5, 0.5 - asin(clamp(p.y, -1.0, 1.0)) / 3.14159265); }
  vec4 texEq(sampler2D t, vec3 p) {
    vec2 uv = eqUV(p); vec2 uv2 = vec2(fract(uv.x + 0.5), uv.y);
    vec2 dx = dFdx(uv), dy = dFdy(uv), dx2 = dFdx(uv2), dy2 = dFdy(uv2);
    if (abs(dx.x) + abs(dy.x) > abs(dx2.x) + abs(dy2.x)) { dx = dx2; dy = dy2; }
    return textureGrad(t, uv, dx, dy);
  }
  vec3 rotY(vec3 p, float a) { float c = cos(a), s = sin(a); return vec3(c*p.x + s*p.z, p.y, -s*p.x + c*p.z); }
  vec3 toLin(vec3 c) { return pow(c, vec3(2.2)); }
  vec3 tri(sampler2D t, vec3 q, vec3 w) { return texture(t, q.yz).rgb * w.x + texture(t, q.xz).rgb * w.y + texture(t, q.xy).rgb * w.z; }
  vec3 bumpN(vec3 N, vec3 pos, float h) {
    vec3 dpdx = dFdx(pos), dpdy = dFdy(pos);
    float dhx = dFdx(h), dhy = dFdy(h);
    vec3 r1 = cross(dpdy, N), r2 = cross(N, dpdx);
    float det = dot(dpdx, r1);
    vec3 g = sign(det) * (dhx * r1 + dhy * r2);
    return normalize(abs(det) * N - g);
  }

  void main() {
    vec3 p = normalize(vP);
    // map-space coordinates (azimuthal equidistant around the continent centre)
    float c = acos(clamp(dot(p, uC), -1.0, 1.0));
    vec2 t = vec2(dot(p, uE), dot(p, uN));
    vec2 km = t / max(length(t), 1e-6) * c * uR;
    vec2 ruv = vec2(0.5 + km.x / uMapW, 0.5 - km.y / uMapH);
    float wr = 0.0, wsr = 0.0;
    vec2 suv = vec2(0.0);
    if (c < 1.8) {
      vec2 mpx = ruv * vec2(${META.W0.toFixed(1)}, ${META.H0.toFixed(1)});
      suv = (mpx - uSRect.xy) / uSRect.zw;
      wsr = smoothstep(0.0, 0.015, suv.x) * (1.0 - smoothstep(0.985, 1.0, suv.x)) * smoothstep(0.0, 0.015, suv.y) * (1.0 - smoothstep(0.985, 1.0, suv.y));
    }
    float wer = 0.0; vec2 euv = vec2(0.0);
    if (c < 1.4) {
      vec2 mpe = ruv * vec2(${META.W0.toFixed(1)}, ${META.H0.toFixed(1)});
      euv = (mpe - uERect.xy) / uERect.zw;
      wer = smoothstep(0.0, 0.02, euv.x) * (1.0 - smoothstep(0.98, 1.0, euv.x)) * smoothstep(0.0, 0.015, euv.y) * (1.0 - smoothstep(0.985, 1.0, euv.y));
    }
    if (c < 1.2) wr = smoothstep(0.0, 0.035, ruv.x) * (1.0 - smoothstep(0.965, 1.0, ruv.x)) * smoothstep(0.0, 0.06, ruv.y) * (1.0 - smoothstep(0.94, 1.0, ruv.y));

    vec3 alb = texEq(tGA, p).rgb;
    vec3 nrm = texEq(tGN, p).rgb;
    vec3 aux = texEq(tGX, p).rgb;
    float water = aux.r, explored = aux.g, fden = aux.b, border = 0.0;
    if (wer > 0.0) {
      alb = mix(alb, texture(tEA, euv).rgb, wer);
    }
    if (wsr > 0.0) {
      vec3 sa = texture(tSA, suv).rgb, sn = texture(tSN, suv).rgb, sx = texture(tSX, suv).rgb;
      alb = mix(alb, sa, wsr); nrm = mix(nrm, sn, wsr); water = mix(water, sx.r, wsr); fden = mix(fden, sx.b, wsr);
      border = sx.g * wsr;
    }
    if (wr > 0.0) {
      vec3 ra = texture(tRA, ruv).rgb, rn = texture(tRN, ruv).rgb, rx = texture(tRX, ruv).rgb;
      alb = mix(alb, ra, wr); nrm = mix(nrm, rn, wr);
      water = mix(water, rx.r, wr); fden = mix(fden, rx.b, wr); border = mix(border, rx.g, wr);
    }
    // ---- crisp shores from distance fields (known lands and the south)
    float shoreS = 99.0, shoreAA = 1.0, rivD = 99.0, rivAA = 1.0, hasSdf = 0.0, rivW = 0.4;
    if (max(wr, wsr) > 0.5) {
      bool useR = wr >= wsr;
      vec2 uv = useR ? ruv : suv;
      vec2 tsz = useR ? vec2(3072.0, 1677.0) : vec2(2048.0, 2175.0);
      vec3 tw0 = pow(abs(p), vec3(6.0)); tw0 /= (tw0.x + tw0.y + tw0.z);
      vec2 warp = (tri(tDet, p * (uR / 60.0) + 0.21, tw0).gb - 0.5) * 1.8 / tsz;
      vec2 uvw = uv + warp;
      vec3 sd = useR ? texture(tRS, uvw).rgb : texture(tSS, uvw).rgb;
      shoreS = (sd.r - 0.5) * 32.0;
      shoreAA = max(fwidth(shoreS), 0.03);
      rivD = sd.b * 16.0; rivW = sd.g;
      // Smooth the pixel staircase along a bank without moving the channel network.
      float scale = length(fwidth(uvw)*tsz);
      if (rivD < 4.5 && scale < 1.25 && shoreS > 2.0) {
        vec2 off = vec2(0.85,0.0)/tsz;
        vec2 offY = vec2(0.0,0.85)/tsz;
        float around = useR ?
          textureLod(tRS,uvw+off,0.0).b + textureLod(tRS,uvw-off,0.0).b +
          textureLod(tRS,uvw+offY,0.0).b + textureLod(tRS,uvw-offY,0.0).b :
          textureLod(tSS,uvw+off,0.0).b + textureLod(tSS,uvw-off,0.0).b +
          textureLod(tSS,uvw+offY,0.0).b + textureLod(tSS,uvw-offY,0.0).b;
        float blend = (1.0-smoothstep(0.45,1.25,scale))*smoothstep(0.45,1.0,rivD)
                    * smoothstep(2.0,4.0,shoreS)*(1.0-smoothstep(3.5,4.5,rivD));
        rivD += clamp(around*4.0-rivD,-0.24,0.24)*blend*0.8;
      }
      rivAA = max(fwidth(rivD), 0.03);
      hasSdf = 1.0;
      if (abs(shoreS) < 4.5 && shoreAA < 1.6) {
        vec2 e = vec2(1.5 / tsz.x, 0.0), f = vec2(0.0, 1.5 / tsz.y);
        float gx = useR ? texture(tRS, uvw + e).r - texture(tRS, uvw - e).r : texture(tSS, uvw + e).r - texture(tSS, uvw - e).r;
        float gy = useR ? texture(tRS, uvw + f).r - texture(tRS, uvw - f).r : texture(tSS, uvw + f).r - texture(tSS, uvw - f).r;
        vec2 g = vec2(gx, gy); g = g / max(length(g), 1e-5);
        vec2 toL = g * (3.5 - shoreS) / tsz, toW = -g * (3.5 + shoreS) / tsz;
        vec3 aL = useR ? texture(tRA, uv + toL).rgb : texture(tSA, uv + toL).rgb;
        vec3 aW = useR ? texture(tRA, uv + toW).rgb : texture(tSA, uv + toW).rgb;
        float lc = smoothstep(-shoreAA, shoreAA, shoreS);
        float k = (1.0 - smoothstep(0.7, 1.6, shoreAA)) * uDetail;
        alb = mix(alb, mix(aW, aL, lc), k);
        water = mix(water, 1.0 - lc, k);
      }
    }
    alb = toLin(alb);
    vec3 n = nrm * 2.0 - 1.0;

    // frames
    vec3 up = normalize(mix(p, uC, uMorph));
    vec3 east = normalize(cross(vec3(0.0, 1.0, 0.0), p));
    vec3 north = cross(p, east);
    east = normalize(mix(east, uE, uMorph)); north = normalize(mix(north, uN, uMorph));
    vec3 nw = normalize(east * n.x + north * n.y + up * n.z);

    // ---- surface detail: crisp forests, meadow colour, dunes, rock grain (triplanar, three scales)
    if (uDetail > 0.001) {
      vec3 tw = pow(abs(p), vec3(6.0)); tw /= (tw.x + tw.y + tw.z);
      vec3 dL = tri(tDet, p * (uR / 700.0) + 0.11, tw);
      vec3 dM = tri(tDet, p * (uR / 170.0), tw);
      vec3 dS = tri(tDet, p * (uR / 38.0) + 0.37, tw);
      float lum = dot(alb, vec3(0.2126, 0.7152, 0.0722));
      float mxc = max(alb.r, max(alb.g, alb.b)), mnc = min(alb.r, min(alb.g, alb.b));
      float sat = (mxc - mnc) / max(mxc, 1e-4);
      float land = clamp(1.0 - water, 0.0, 1.0);
      float snow = smoothstep(0.40, 0.60, lum) * (1.0 - smoothstep(0.12, 0.30, sat));
      float rock = (1.0 - smoothstep(0.10, 0.24, sat)) * (1.0 - snow) * smoothstep(0.02, 0.07, lum);
      float sand = smoothstep(0.04, 0.12, alb.r - alb.b) * smoothstep(0.98, 1.06, alb.r / max(alb.g, 1e-4)) * smoothstep(0.12, 0.28, lum) * (1.0 - snow) * (1.0 - smoothstep(0.12, 0.3, fden));
      float veg = clamp((1.0 - snow) * (1.0 - rock) * (1.0 - sand), 0.0, 1.0);
      // forests: blurred density -> crisp organic stands
      float edge = dM.r * 0.65 + dS.r * 0.35;
      float fm = smoothstep(0.47, 0.53, fden * 1.35 + (edge - 0.5) * 0.75) * veg * smoothstep(0.03, 0.12, fden);
      float crowns = dS.r * 0.6 + dM.r * 0.4;
      vec3 a2 = alb;
      float kmpp = max(length(fwidth(p)) * uR, 0.05);
      float lodc = log2(kmpp * 380.0);              // keep crowns about 10 px across at any zoom
      float t0 = exp2(floor(lodc)), fc = fract(lodc);
      vec3 cn = mix(tri(tCan, p * (uR / t0), tw), tri(tCan, p * (uR / (2.0 * t0)) + 0.5, tw), smoothstep(0.0, 1.0, fc));
      vec3 ttint = mix(vec3(1.08, 1.04, 0.80), vec3(0.84, 1.0, 0.98), cn.b);
      vec3 fb = max(alb, vec3(0.025, 0.035, 0.018)) * 1.25;
      vec3 tree = fb * (0.30 + 1.45 * cn.r) * mix(vec3(1.0), ttint, 0.8);
      a2 = mix(a2, mix(fb * 0.22, tree, smoothstep(0.3, 0.7, cn.g)), fm);
      a2 *= mix(1.0, 1.10, veg * (1.0 - fm) * smoothstep(0.05, 0.4, fden));
      // meadows and fields: broad hue drift + patchwork
      float grass = veg * (1.0 - fm);
      a2 = mix(a2, a2 * mix(vec3(1.10, 1.05, 0.80), vec3(0.88, 1.02, 0.96), dL.g), grass * 0.9);
      a2 *= mix(1.0, 0.84 + 0.32 * (dM.g * 0.6 + dS.g * 0.4), grass);
      // dunes, rock grain, wind-packed snow
      float rip = dS.b * 0.6 + dM.b * 0.4;
      a2 *= mix(1.0, 0.80 + 0.40 * rip, sand);
      a2 *= mix(1.0, 0.70 + 0.60 * rip, rock);
      a2 *= mix(1.0, 0.92 + 0.12 * dM.b, snow);
      // Shape the material already present. Work in world coordinates so the
      // formations stay anchored while the globe turns and unfolds.
      float closeK = 1.0 - smoothstep(2.4, 10.0, kmpp);
      float slope = smoothstep(0.10, 0.60, length(n.xy));
      float ridge = 1.0 - abs(2.0*dM.g - 1.0);
      float crag = slope * (1.0 - fm) * (1.0 - sand);
      float cleft = smoothstep(0.72, 0.97, ridge + 0.24*(dS.b-0.5));
      a2 *= 1.0 + closeK * crag * (0.15 - 0.32*cleft + 0.26*(dS.r-0.5));
      a2 *= mix(vec3(1.0), vec3(0.82,0.91,1.04), snow * slope * closeK);
      float dune = dot(p,vec3(0.47,0.71,-0.22))*uR*0.34 + 6.0*dM.g + 0.75*dS.g;
      float duneFade = 1.0 - smoothstep(0.5, 2.6, fwidth(dune));
      float wind = sin(dune) + 0.32*sin(2.0*dune+0.8);
      float sandK = sand * (1.0-slope) * duneFade;
      a2 *= 1.0 + sandK * (0.145*wind + 0.21*(dL.g-0.5));
      // Distinct regional lithology, restricted by the existing terrain.
      vec2 atlas = ruv * vec2(2576.0,1406.0);
      float northIce = snow * (1.0-smoothstep(110.0,420.0,atlas.y));
      float frost = sin(km.x*0.52 + km.y*0.19 + dM.r*11.0 + dS.g*1.6);
      float cracks = northIce*closeK*smoothstep(0.80,0.99,frost)*
                     (1.0-smoothstep(0.35,1.85,kmpp));
      a2 *= mix(vec3(1.0),vec3(0.47,0.71,0.87),cracks);
      float eastWall = smoothstep(2020.0,2470.0,atlas.x)*crag*(1.0-snow)*closeK;
      float beds = sin(0.36*km.y + 0.06*km.x + 6.0*dM.b + 0.8*dS.r);
      float band = eastWall * beds * (1.0-smoothstep(0.55,2.2,fwidth(beds)));
      a2 *= vec3(1.0) + vec3(0.20,0.14,0.08)*band;
      float sarnath = 1.0-smoothstep(0.55,1.0,length((atlas-vec2(300.,1405.))/vec2(450.,225.)));
      float pan = sarnath * sand * closeK * (1.0-slope) *
                  smoothstep(0.51,0.66,dL.b*0.76+dM.g*0.24);
      a2 = mix(a2, vec3(0.62,0.51,0.34)*(0.86+0.28*dS.b), pan*0.42);
      // Groves vary in hue at a coarser scale than individual crowns.
      a2 *= mix(vec3(1.0),mix(vec3(0.79,1.01,1.09),vec3(1.19,1.05,0.75),
                smoothstep(0.28,0.72,dM.b)),fm*closeK);
      alb = mix(alb, a2, land * uDetail);
      if (uDebug > 4.5 && uDebug < 5.5) alb = vec3(fm, fden, veg);
      if (uDebug > 5.5) alb = cn;
      // shores, shallows and rivers
      if (hasSdf > 0.5) {
        float lc = smoothstep(-shoreAA, shoreAA, shoreS);
        float near = (1.0 - smoothstep(0.5, 1.5, shoreAA)) * uDetail;
        float beach = (1.0 - smoothstep(0.0, 0.9, shoreS)) * lc * (1.0 - snow) * near;
        alb = mix(alb, vec3(0.50, 0.43, 0.30), beach * 0.5);
        float shl = smoothstep(-6.0, 0.0, shoreS) * (1.0 - lc);
        alb = mix(alb, alb * vec3(0.85, 1.25, 1.2) + vec3(0.01, 0.035, 0.035), shl * 0.6 * near);
        float foam = smoothstep(-1.1, -0.15, shoreS) * (1.0 - lc) * near * (0.55 + 0.45 * sin(uTime * 1.2 + shoreS * 5.0 + dS.g * 6.0));
        alb = mix(alb, vec3(0.60, 0.66, 0.68), foam * 0.32);
      }
      float hb = (cn.r * cn.g * fm * 2.0 + crowns * fm * 0.4 + dM.g * grass * 0.5 + rip * (sand * 1.2 + rock * 1.8 + snow * 0.7)) * land;
      float wv = (texture(tDet, p.xz * (uR / 9.0) + vec2(uTime * 0.004, 0.0)).g + texture(tDet, p.zy * (uR / 6.0) - vec2(0.0, uTime * 0.003)).g) * water * 0.3;
      float relief = (0.33*wind*sandK - 0.55*cleft*crag*closeK - 0.37*cracks + 0.29*band) * land;
      nw = normalize(mix(nw, bumpN(nw, vW, (hb + wv + relief) * 0.00022), uDetail));
    }
    float streamCover = 0.0;
    // rivers: crisp and winding, drawn from the distance field (with or without Detail)
    if (hasSdf > 0.5) {
      float lc = smoothstep(-shoreAA, shoreAA, shoreS);
      float near = (1.0 - smoothstep(0.5, 1.5, shoreAA));
      float wn = texture(tDet, p.xz * (uR / 170.0)).g;
      float w = (0.45 + 1.9 * rivW) * (0.85 + 0.3 * wn);
      // Bound derivatives at atlas seams and estuaries.
      rivAA = min(rivAA, 3.5);
      float wE = max(w, rivAA * 1.1);
      float rv = (1.0 - smoothstep(wE - rivAA * 0.5, wE + rivAA * 0.5, rivD)) * clamp(w / max(rivAA * 1.1, 1e-3), 0.65, 1.0) * lc;
      float bank = (1.0 - smoothstep(wE, wE + 2.4, rivD)) * lc * (1.0 - rv) * near * uDetail;
      float lumr = dot(alb, vec3(0.2126, 0.7152, 0.0722));
      alb = mix(alb, alb * vec3(0.72, 0.84, 0.70), bank * 0.5 * (1.0 - smoothstep(0.3, 0.5, lumr)) * smoothstep(0.05, 0.1, lumr));
      alb = mix(alb, vec3(0.055, 0.075, 0.035), bank * 0.55 * (1.0 - smoothstep(0.035, 0.07, lumr)));   // riverside clearings in forest
      vec3 rcol = mix(vec3(0.040, 0.125, 0.190), vec3(0.085, 0.210, 0.250), smoothstep(0.0, wE, rivD));
      // Keep channel coverage tied to the original distance and width maps.
      // Distinguish deeper pools, sediment shelves and broken whitewater.
      float channel = clamp(rivD / wE, 0.0, 1.0);
      float rapid = smoothstep(0.08, 0.43, length(n.xy));
      float eddy = dot(p, vec3(0.81,0.55,-0.18)) * uR * 1.24 + 13.0*wn;
      float sparkle = (1.0 - smoothstep(0.6,2.4,fwidth(eddy))) *
          smoothstep(0.56,0.98, sin(eddy+uTime*1.45)*sin(eddy*0.58-uTime*0.75+channel*4.0));
      vec3 pool = mix(vec3(0.021,0.088,0.135),vec3(0.069,0.192,0.205),
                      smoothstep(0.03,0.95,channel));
      pool *= 0.86 + 0.30*wn;
      pool += vec3(0.40,0.48,0.47)*sparkle*(0.075+0.63*rapid);
      float shelf = bank * (1.0-rapid) * (1.0-smoothstep(0.1,0.95,fden));
      alb = mix(alb,alb*vec3(1.12,1.03,0.84)+vec3(0.02,0.014,0.007),shelf*0.58);
      rcol = mix(rcol,pool,near*uDetail);
      nw = normalize(mix(nw,up,rv*near*uDetail*0.72));
      alb = mix(alb, rcol, rv);
      streamCover = rv;
      water = max(water, rv * 0.85);
    }
    vec3 L = normalize(-0.68*uE + 0.66*uN + 0.62*uC);
    float diffuse = dot(nw,L);
    vec3 light = mix(vec3(0.38,0.51,0.70), vec3(1.42,1.32,1.13), smoothstep(-0.25,0.95,diffuse));
    vec3 land = alb * light;
    float forest = smoothstep(0.10,0.42,fden);
    float temp = smoothstep(0.04,0.23,alb.r-alb.b);
    land *= mix(vec3(1.04,1.11,0.96), vec3(1.16,1.02,0.82),temp);
    land *= mix(vec3(1.),vec3(0.72,1.09,1.06),forest);
    float coast = (1.0-smoothstep(0.0,11.0,abs(shoreS)))*hasSdf;
    float river = (1.0-smoothstep(1.0,3.5,rivD))*hasSdf;
    vec3 sea = alb * vec3(0.47,0.80,1.10);
    sea += vec3(0.002,0.17,0.14)*coast*coast;
    sea = mix(sea,vec3(0.04,0.265,0.32),river*0.66);
    vec3 rgb = mix(land,sea,water);
    float veil = 1.0-smoothstep(0.0,0.88,explored);
    vec3 fog = vec3(0.115,0.157,0.203)*(0.45+texEq(tCl,p).r*0.46+0.32*texEq(tCl,p.yzx).r);
    gl_FragColor = vec4(pow(mix(rgb,fog,veil),vec3(1.0/2.2)),1.0);
    if(uDebug==2.0) gl_FragColor = vec4(forest,water,streamCover,1.0-veil);
    if(uDebug==1.0) gl_FragColor = vec4(nrm.xy,border,water)*(1.0-veil)+vec4(.5,.5,0.,0.)*veil;
  }
`;

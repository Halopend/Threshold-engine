import Foundation
import simd

/// The Mandelbulb as it is seen at the size of a pixel, for a camera that may be as near to it as it likes.
///
/// A point is inside when it has not escaped by the time the formula has stretched a pixel to size 1. So the shape has the
/// detail a pixel can show, at every zoom, and its distance has a sign: a ray may step too far and go back. Near the surface
/// the first passes are followed as differences to the orbit of the camera's own position, which is worked out in double
/// precision here, once a frame. Otherwise single precision runs out at about a thousand times closer.
public extension Formula {
    /// - Parameter values: by the index of the parameters in `Mandelbulb.threshfx`. One left out takes its default there.
    static func mandelbulb(_ values: [Int: Float] = [:], iterations: Int = 11, turn: simd_quatf? = nil, container: Float = 4) -> Formula {
        var slots = [Float](repeating: 0, count: 16); slots[0] = 8; slots[1] = 4; slots[2] = 1; slots[9] = 0.2; slots[10] = -0.15; slots[11] = 0.35
        for (i, v) in values where slots.indices.contains(i) { slots[i] = v }
        let m = simd_float3x3(turn ?? simd_quatf(angle: 0, axis: SIMD3(0, 1, 0)))
        let shape = [Float(iterations)] + slots + (0..<3).flatMap { [m[$0].x, m[$0].y, m[$0].z] } + [turn == nil ? 0 : 1]
        // The usual settings are written into a program of their own, which is an eighth to a fifth faster.
        let usual = slots[0] == 8 && slots[8] <= 0.5 && turn == nil, cosine = slots[5] > 0.5, name = usual ? cosine ? "mandelbulb_cosine" : "mandelbulb_sine" : "mandelbulb"
        var made = Formula(function: name, source: MandelbulbOrbit.source(name, cosine: usual ? cosine : nil), values: shape + [Float](repeating: 0, count: 3 + 3 * MandelbulbOrbit.length), container: container, orbit: name + "_orbit")
        made.eyeValues = shape.count; made.facing = name + "_facing"; made.follows = MandelbulbOrbit.words
        return made
    }
}

enum MandelbulbOrbit {
    /// How many points of the camera's orbit the shader gets.
    static let length = 5

    /// The size of a pixel one unit away, how many passes are differences, how many passes there are, and the orbit.
    @Sendable static func words(_ v: [Float], eye: SIMD3<Double>, pixel: Float) -> [Float] {
        let power = Double(v[1]), julia = v[9] > 0.5, c = julia ? SIMD3(Double(v[10]), Double(v[11]), Double(v[12])) : eye
        let turn = v[26] > 0 ? simd_double3x3((0..<3).map { k in SIMD3((0..<3).map { Double(v[17 + 3 * k + $0]) }) }) : matrix_identity_double3x3
        func next(_ z: SIMD3<Double>) -> SIMD3<Double> {
            let across = (z.x * z.x + z.y * z.y).squareRoot(), size = pow(simd_length(z), power), high = power * atan2(z.z, across), round = power * atan2(z.y, z.x) + Double(v[5])
            // Cosine form: the angle from the axis instead of from the plane.
            let from = v[6] > 0.5 ? power * atan2(across, z.z) : high, out = v[6] > 0.5 ? sin(from) : cos(from), up = v[6] > 0.5 ? cos(from) : sin(from)
            return turn * (size * SIMD3(out * cos(round), out * sin(round), up) + c)
        }
        let bound = max(4, julia ? simd_length_squared(c) : 0); var orbit = [eye], z = eye, stretch = 1.0
        for _ in 0..<40 where simd_length_squared(z) < bound { stretch = power * pow(simd_length(z), power - 1) * stretch + 1; z = next(z); if orbit.count < length { orbit.append(z) } }
        while orbit.count < length { orbit.append(.zero) }
        // About how near the surface is. Every pass enlarges by about the power, so that says how many more a nearer view needs.
        let r = simd_length(z), near = max(0.5 * r * log(max(r, 1)) / stretch, 1e-12)
        let passes = Int(v[0]) + min(max(Int((log(1 / near) / log(max(power, 2))).rounded()), 0), 12)
        let known = power == 8 && near < 0.02 ? (near < 1e-4 ? length - 1 : 2) : 0
        return [pixel, Float(known), Float(passes)] + orbit.flatMap { [Float($0.x), Float($0.y), Float($0.z)] }
    }

    // v: passes, 16 parameters, 3 columns of a turn and whether it turns. From 27 on what `words` gives.
    /// With `cosine`, for the power 8 in that form, without a Julia set or a turn.
    static func source(_ name: String, cosine: Bool?) -> String {
        let general = "return { v[1], v[6] > 0.5f, v[9] > 0.5f, v[26] > 0,", own = cosine.map { source.replacingOccurrences(of: general, with: "return { 8.0f, \($0), false, false,") } ?? source
        return own.replacingOccurrences(of: "mandelbulb", with: name)
    }
    private static let source = """
    namespace mandelbulb_file {
    struct Settings { float power; bool cosine, julia, turned; float2 polar; float3x3 turn; float3 c; };
    static Settings read(constant float* v) {
        float c; const float s = sincos(v[5], c);
        return { v[1], v[6] > 0.5f, v[9] > 0.5f, v[26] > 0, float2(c, s), float3x3(float3(v[17], v[18], v[19]), float3(v[20], v[21], v[22]), float3(v[23], v[24], v[25])), float3(v[10], v[11], v[12]) };
    }
    static float2 square(float2 a) { return float2(a.x * a.x - a.y * a.y, 2.0f * a.x * a.y); }
    static float2 times(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
    static float3 finish(float3 z, float3 c, thread const Settings& s) { z = float3(times(z.xy, s.polar), z.z) + c; return s.turned ? s.turn * z : z; }
    // One pass: z to its power, plus c.
    static float3 pass(float3 z, float3 c, thread const Settings& s) {
        const float q = dot(z.xy, z.xy) + 1e-24f, i = rsqrt(q), across = q * i;
        if (s.power == 8.0f) {
            // (z + i across)^8 and the turn around the axis, by squaring three times each.
            const float2 w = square(square(square(float2(z.z, across)))), u = square(square(square(z.xy * i)));
            return finish(s.cosine ? float3(w.y * u, w.x) : float3(w.x * u, -w.y), c, s);
        }
        const float size = powr(q + z.z * z.z, 0.5f * s.power), high = s.power * (s.cosine ? atan2(across, z.z) : atan2(z.z, across)), round = s.power * atan2(z.y, z.x);
        const float out = s.cosine ? sin(high) : cos(high), up = s.cosine ? cos(high) : sin(high);
        return finish(size * float3(out * cos(round), out * sin(round), up), c, s);
    }
    // How a pass for the power 8 changes when z moves by d, without c. Every term has d as a factor, so a small one loses nothing to rounding.
    static float3 change(float3 z, float3 d, thread const Settings& s) {
        const float q = dot(z.xy, z.xy) + 1e-24f, dq = d.x * (2.0f * z.x + d.x) + d.y * (2.0f * z.y + d.y), q1 = q + dq;
        const float i = rsqrt(q), i1 = rsqrt(max(q1, 1e-24f)), r = q * i, r1 = q1 * i1, dr = dq / (r + r1), di = -dr * i * i1;
        const float a = z.z * z.z - q, da = d.z * (2.0f * z.z + d.z) - dq, h = 2.0f * z.z, dh = 2.0f * d.z;
        const float a2 = a * a - h * h * q, da2 = da * (2.0f * a + da) - (dh * (2.0f * h + dh) * q1 + h * h * dq);
        const float h2 = 2.0f * a * h, dh2 = 2.0f * (a * dh + da * (h + dh));
        const float a3 = a2 * a2 - h2 * h2 * q, da3 = da2 * (2.0f * a2 + da2) - (dh2 * (2.0f * h2 + dh2) * q1 + h2 * h2 * dq);
        const float h3 = 2.0f * a2 * h2, dh3 = 2.0f * (a2 * dh2 + da2 * (h2 + dh2)), b = h3 * r, db = h3 * dr + dh3 * r1;
        float2 u = z.xy * i, e = d.xy * i1 + z.xy * di;
        for (int k = 0; k < 3; ++k) { e = float2(e.x * (2.0f * u.x + e.x) - e.y * (2.0f * u.y + e.y), 2.0f * (u.x * e.y + e.x * (u.y + e.y))); u = square(u); }
        return s.cosine ? float3(u * db + e * (b + db), da3) : float3(u * da3 + e * (a3 + da3), -db);
    }
    // The path of a point, pass by pass. `p` is measured from the camera's place in the shape, which is the first point of its orbit, or 0.
    struct Path {
        Settings s; constant float* v; float3 z, c, off, own; float r2, stretch, aside, foot, far2; int i, known, passes;
        Path(float3 p, constant float* v) : s(read(v)), v(v) {
            z = float3(v[30], v[31], v[32]) + p; c = s.julia ? s.c : z; off = p; own = s.julia ? float3(0) : p; r2 = dot(z, z); stretch = aside = 1.0f;
            foot = v[27] * length(p); far2 = s.julia ? max(4.0f, dot(c, c)) : 4.0f; i = 0; known = int(v[28]); passes = v[29] > 0 ? int(v[29]) : int(v[0]);
        }
        float3 at(int k) { return float3(v[30 + 3 * k], v[31 + 3 * k], v[32 + 3 * k]); }
        void next() {
            // Near the axis a pass widens sideways without limit, and a distance that leaves that out steps over folds.
            // From 4 times the usual on it counts, and for a share of 1 / 1.6: both were measured, not proven.
            const float q = dot(z.xy, z.xy) + 1e-24f, across = q * rsqrt(q); float size, wide;
            if (s.power == 8.0f) { const float2 w = square(square(square(float2(z.z, across)))); size = 8.0f * r2 * r2 * r2 * sqrt(r2); wide = 8.0f * abs(s.cosine ? w.y : w.x) / across; }
            else { size = s.power * powr(max(r2, 1e-20f), 0.5f * s.power - 0.5f); wide = 0; if (q < 0.0625f * r2) { const float high = s.power * (s.cosine ? atan2(across, z.z) : atan2(z.z, across)); wide = size * abs(s.cosine ? sin(high) : cos(high)) * sqrt(r2) / across; } }
            stretch = size * stretch + 1.0f; aside = min((q < 0.0625f * r2 && wide > 4.0f * size ? wide : size) * aside + 1.0f, 1e30f);
            if (i < known) { off = finish(change(at(i), off, s), own, s); z = at(i + 1) + off; } else z = pass(z, c, s);
            r2 = dot(z, z); ++i;
        }
        bool isFine() { return stretch * foot <= 1.0f; }
    };
    }
    static float mandelbulb(float3 p, constant float* v) {
        mandelbulb_file::Path m(p, v);
        while (m.i < m.passes && m.r2 < m.far2) { if (!m.isFine()) return -4.0f * m.foot; m.next(); }
        const float r = sqrt(max(m.r2, 1e-20f)), e = max(v[3], 0.01f) * 0.5f * r * log(r) / max(m.stretch, m.aside / 1.6f);
        return r > 4.0f ? min(e, r - 2.0f) : e;
    }
    // The slope of the last radius that still changes smoothly across a pixel, from the path's own derivative.
    static float3 mandelbulb_facing(float3 p, constant float* v, float t) {
        mandelbulb_file::Path m(p, v); float3x3 J = float3x3(1.0f); const float own = m.s.julia ? 0.0f : 1.0f; (void)t;
        while (m.i < m.passes && m.r2 < m.far2 && max(length_squared(J[0]), max(length_squared(J[1]), length_squared(J[2]))) * m.foot * m.foot < 0.02f) {
            const float3 z = m.z; const float q = dot(z.xy, z.xy) + 1e-24f, across = sqrt(q), r = sqrt(m.r2), power = m.s.power;
            const float size = powr(max(r, 1e-10f), power - 1.0f) * power, high = power * (m.s.cosine ? 0.5f * M_PI_F - atan2(z.z, across) : atan2(z.z, across));
            // The image in the directions out, towards the axis and around it.
            const float2 tn = m.s.cosine ? float2(sin(high), cos(high)) : float2(cos(high), sin(high)), flat = z.xy / across;
            const float round = power * atan2(z.y, z.x); const float2 pn = mandelbulb_file::times(float2(cos(round), sin(round)), m.s.polar);
            const float3 out = float3(tn.x * pn, tn.y), up = float3(-tn.y * pn, tn.x), around = float3(-pn.y, pn.x, 0) * (tn.x * r / max(across, 1e-4f * r));
            const float3 a = float3(across * flat, z.z) / r * J, b = float3(-z.z * flat, across) / r * J, c = float3(-flat.y, flat.x, 0) * J;
            for (int k = 0; k < 3; ++k) { float3 e = 0; e[k] = own; J[k] = size * (out * a[k] + up * b[k] + around * c[k]) + e; }
            if (m.s.turned) J = m.s.turn * J;
            m.next();
        }
        const float3 n = normalize(m.z * J); return dot(n, p) > 0 ? -n : n;
    }
    // What a palette colours by, as in the formula's own file.
    static float3 mandelbulb_orbit(float3 p, constant float* v, int passes) {
        mandelbulb_file::Path m(p, v); float trap = 1e20f; int first = 0; float3 at = m.z; const float end = v[2] * v[2];
        while (m.i < m.passes && m.r2 < end && m.r2 > 1e-12f) { const bool fine = m.isFine(); m.next(); if (fine && m.i <= passes && m.r2 < trap) { trap = m.r2; first = m.i - 1; at = m.z; } }
        return float3(sqrt(saturate(trap)), float(first) / float(max(m.i, 1)), atan2(at.y, at.x) * 0.15915494f + 0.5f);
    }
    """
}

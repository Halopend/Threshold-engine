/// Metal source the compiler assembles. The laws in the comments are theorems in Proofs/ThresholdProofs.
enum ShaderLibrary {
    static func numbers(_ v: [Double]) -> String { v.map { "\(Float($0))f" }.joined(separator: ", ") }

    static let common = """
    #include <metal_stdlib>
    using namespace metal;
    struct Frame { float4 eye, viewer, right, up, forward, light, lightRight, lightUp, marched, clearing; float reach, far; uint2 size; uint lightCells; float step; uint shadows; float hitSize; uint steps, passes; float corners, unit; float4 spot, grid, bounds, edge, mirrorsAt, mirrorA, mirrorB; float countedSteps, nearnessFade, nearnessClear, agreesWithin; float4 stepping; };
    // How far `p` is outside a solid of this radius around the middle: a ball at 0, a cube at 1 and what lies between, then a
    // tetrahedron, an octahedron at 4, an icosahedron and a dodecahedron. Flat faces are the furthest of their planes, so no
    // step of it goes too far. (Clear.to_face)
    static float solidEdge(float3 p, float radius, float shape) {
        const float3 q = abs(p);
        if (shape <= 1.0f) { const float3 c = q - radius; return mix(length(p) - radius, length(max(c, 0.0f)) + min(max(c.x, max(c.y, c.z)), 0.0f), saturate(shape)); }
        const float third = 0.57735027f;
        if (shape < 2.5f) return third * (max(max(p.x + p.y + p.z, p.x - p.y - p.z), max(p.y - p.x - p.z, p.z - p.x - p.y)) - radius);
        if (shape < 4.5f) return third * (q.x + q.y + q.z - radius);
        const float3 s = q.yzx, l = q.zxy;
        const float3 faces = shape < 5.5f ? 0.35682209f * s + 0.93417236f * l : 0.52573111f * (1.61803399f * q + s);
        const float most = max(faces.x, max(faces.y, faces.z)); return (shape < 5.5f ? max(most, third * (q.x + q.y + q.z)) : most) - 0.85065081f * radius;
    }
    // A point as the scene behind the mirrors sees it. They all meet on one line, and two of them, `mirrorA` and `mirrorB`, are the
    // walls of the slice that is kept. Every reflection leaves the point behind fewer mirrors. (foldAll_iterate_chamber)
    static float3 mirrored(float3 p, constant Frame& f) {
        const float3 from = p - f.mirrorsAt.xyz; float3 q = from;
        for (int i = int(f.mirrorsAt.w); i > 0; --i) {
            const float a = dot(q, f.mirrorA.xyz), b = dot(q, f.mirrorB.xyz);
            if (a < 0) q -= 2.0f * a * f.mirrorA.xyz; else if (b < 0) q -= 2.0f * b * f.mirrorB.xyz; else break;
        }
        return p + f.mirrorA.w * (q - from);
    }
    struct Record { float t; uint normal, owner; float light; };   // owner: the node, and from bit 24 its level.   // the hit record: all the look pass knows
    struct Paint { half4 orbit; half2 shade, unused; };   // what a palette colours by
    // Which pixel a thread draws. With `ADAPTIVE` only some are drawn: first one in each 2 by 2, then those on a list, which
    // starts with the size of its own dispatch and its length.
    #ifndef EVERY
    #define EVERY 2
    #endif
    #if ADAPTIVE
    #define PIXEL device const uint* list [[buffer(10)]], constant uint& listed [[buffer(11)]], uint2 at [[thread_position_in_grid]]
    #define PICK if (listed == 1 && at.x >= list[3]) return; const uint2 id = listed == 1 ? uint2(list[4 + at.x] & 0xffff, list[4 + at.x] >> 16) : (listed ? 4 : EVERY) * at;
    #else
    #define PIXEL uint2 id [[thread_position_in_grid]]
    #define PICK
    #endif
    struct SolvedHit { float t; float3 normal; int level; };   // level: of a repeat, 0 for its first shape
    constant uint kNothing = 0xffffffff;
    // The middle ray of a block of pixels, and how far from it the block's other rays are. `edges` is where the edges
    // of all columns look, then those of all rows, so pixels may have any widths and heights. (uneven_block)
    struct Aim { float3 rd; float spread, pixel; };
    static Aim aim(uint2 id, uint block, constant Frame& f, constant float* edges) {
        constant float* rows = edges + f.size.x + 1; const uint2 a = id * block, b = min(a + block, f.size);
        const float2 p = float2(edges[a.x], rows[a.y]), q = float2(edges[b.x], rows[b.y]), size = abs(q - p), m = 0.5f * (p + q);
        return { normalize(f.forward.xyz + m.x * f.right.xyz + m.y * f.up.xyz), 0.5001f * length(size), min(size.x, size.y) };
    }
    static float2 foldOct(float2 v) { return (1.0f - abs(v.yx)) * select(float2(-1), float2(1), v >= 0.0f); }
    static uint packNormal(float3 n) { n /= abs(n.x) + abs(n.y) + abs(n.z); return pack_float_to_snorm2x16(n.z >= 0 ? n.xy : foldOct(n.xy)); }
    static float3 unpackNormal(uint u) { float2 e = unpack_snorm2x16_to_float(u); float3 n = float3(e, 1.0f - abs(e.x) - abs(e.y)); if (n.z < 0) n.xy = foldOct(n.xy); return normalize(n); }
    """

    /// Words: scale, site, ratio, D rows of 4, then L + 1 containers.
    static let cubeRepeat = """
    template<int D> struct Vec { float v[D]; };
    template<int D> static float dotv(Vec<D> a, Vec<D> b) { float s = 0; for (int i = 0; i < D; ++i) s += a.v[i] * b.v[i]; return s; }
    template<int D> static Vec<D> lift(float3 p, float w, float m, constant float* rows) {
        Vec<D> r; for (int i = 0; i < D; ++i) r.v[i] = m * dot(float4(rows[4*i], rows[4*i+1], rows[4*i+2], rows[4*i+3]), float4(p, w)); return r;
    }
    // Where a ray of unit direction is inside a ball; x > y when it misses. (quadric_hit, quadric_miss)
    template<int D> static float2 inBall(Vec<D> p, Vec<D> d, float radius) {
        float b = dotv(p, d), h = radius * radius; for (int i = 0; i < D; ++i) { float n = p.v[i] - b * d.v[i]; h -= n * n; }
        if (h < 0) return float2(1e9f, -1e9f);
        h = sqrt(h); return float2(-b - h, -b + h);
    }
    // The face of the shape that `x` is most outside of: its direction (any length) and its height for
    // size 1. KIND is RepeatShape: 1 cube, 2 octahedron, 3 rhombic. For the ball, the direction outwards.
    template<int D, int KIND> static Vec<D> worstFace(Vec<D> x, thread float& height) {
        Vec<D> n; height = 1;
        if (KIND == 0) return x;
        if (KIND == 2) { for (int i = 0; i < D; ++i) n.v[i] = x.v[i] < 0 ? -1.0f : 1.0f; return n; }
        int a = 0, b = -1; for (int i = 1; i < D; ++i) if (abs(x.v[i]) > abs(x.v[a])) a = i;
        for (int i = 0; i < D; ++i) n.v[i] = 0;
        n.v[a] = x.v[a] < 0 ? -1.0f : 1.0f; height = rsqrt(float(D));
        if (KIND == 3) {
            for (int i = 0; i < D; ++i) if (i != a && (b < 0 || abs(x.v[i]) > abs(x.v[b]))) b = i;
            n.v[b] = x.v[b] < 0 ? -1.0f : 1.0f; height = min(1.0f, 2.0f * rsqrt(float(D)));   // its corners are at 1 or at sqrt(D)/2
        }
        return n;
    }
    // Where a ray enters the shape of size `s`, or 1e9. Starts at the ball around it and jumps to the plane of
    // the face it is most outside of (Clear.to_face), until it is outside none. A face is jumped to at
    // most once (face_once), and one it is not heading into means a miss (Clear.of_face_away).
    template<int D, int KIND> static float enterShape(Vec<D> p, Vec<D> d, float s) {
        if (KIND == 1) {   // few faces, in pairs: all of them at once (ray_mem_faces)
            const float h = s * rsqrt(float(D)); float enter = -1e9f, leave = 1e9f;
            for (int i = 0; i < D; ++i) {
                if (abs(d.v[i]) < 1e-9f) { if (abs(p.v[i]) > h) return 1e9f; continue; }
                const float a = (-h - p.v[i]) / d.v[i], b = (h - p.v[i]) / d.v[i];
                enter = max(enter, min(a, b)); leave = min(leave, max(a, b));
            }
            return enter <= leave ? enter : 1e9f;
        }
        const float2 round = inBall(p, d, s);
        if (KIND == 0 || round.x > round.y) return round.x;
        float t = round.x;
        for (int i = 0; i < 2 * D + 2; ++i) {
            Vec<D> x; for (int j = 0; j < D; ++j) x.v[j] = p.v[j] + t * d.v[j];
            float height; const Vec<D> n = worstFace<D, KIND>(x, height);
            const float outside = dotv(n, x) - height * s;
            if (outside <= 1e-6f * (s + abs(t))) return t;
            const float slope = dotv(n, d);
            if (slope >= -1e-9f) return 1e9f;
            t -= outside / slope;
            if (t > round.y) return 1e9f;
        }
        return t;
    }
    template<int D, int KIND> static float shapeDistance(Vec<D> q, float s) {
        if (KIND == 0) return sqrt(dotv(q, q)) - s;
        for (int i = 0; i < D; ++i) q.v[i] = abs(q.v[i]);
        if (KIND == 1) { float out = 0, in = -1e9f; for (int i = 0; i < D; ++i) { float a = q.v[i] - s * rsqrt(float(D)); out += a > 0 ? a * a : 0; in = max(in, a); } return sqrt(out) + min(in, 0.0f); }
        if (KIND == 2) { float a = 0; for (int i = 0; i < D; ++i) a += q.v[i]; return (a - s) * rsqrt(float(D)); }
        float a = 0, b = 0; for (int i = 0; i < D; ++i) { float x = q.v[i]; if (x > a) { b = a; a = x; } else b = max(b, x); }
        return (a + b - s * min(1.0f, 2.0f * rsqrt(float(D)))) * 0.70710678f;
    }
    // A solid by its faces, already cut and placed: between the latest entry and the earliest exit over
    // all of them (ray_mem_faces). Words: a ball around it, then 4 a face, a unit normal and a height.
    template<int N> static SolvedHit solidHit(float3 o, float3 d, constant float* v) {
        const float3 q = o - float3(v[0], v[1], v[2]); const float along = dot(q, d), h = v[3] - length_squared(q - along * d);
        if (h < 0 || -along + sqrt(h) < 0) return { 1e9f, float3(0) };
        v += 4;
        float enter = 0, leave = 1e9f; int face = -1;
        for (int i = 0; i < N; ++i) {
            const float3 n = float3(v[4*i], v[4*i+1], v[4*i+2]); const float slope = dot(n, d), gap = v[4*i+3] - dot(n, o);
            if (slope < -1e-9f) { float t = gap / slope; if (t > enter) { enter = t; face = i; } }
            else if (slope > 1e-9f) leave = min(leave, gap / slope);
            else if (gap < 0) return { 1e9f, float3(0) };
            if (enter > leave) return { 1e9f, float3(0) };
        }
        if (face < 0) return { 1e9f, float3(0) };
        return { enter, float3(v[4*face], v[4*face+1], v[4*face+2]) };
    }
    template<int N> static float solidDistance(float3 p, constant float* v) {
        v += 4; float e = -1e9f; for (int i = 0; i < N; ++i) e = max(e, dot(float4(p, -1), float4(v[4*i], v[4*i+1], v[4*i+2], v[4*i+3]))); return e;
    }
    // The first hit of a repeat, without folding the ray: copies are moved, not turned
    // (image_copy_unturned), and a missed container clears all it holds (Clear.mono).
    // Proofs/ThresholdProofs/Loop.lean models this loop: it misses nothing, returns the first hit
    // and ends, for an eye outside the shape. Copies too large to fit are cut at the mirrors
    // between them, which Cut.lean covers for every size (cube_cut_piece).
    // Keep the two in step.
    template<int D, int L, int KIND> static SolvedHit walk(float3 eye, float3 rd, float limit, constant float* v) {
        const SolvedHit nothing = { 1e9f, float3(0) };
        const float size = v[0], site = v[1], ratio = v[2]; constant float* rows = v + 3; constant float* around = rows + 4 * D;
        Vec<D> p = lift<D>(eye, 1, 1, rows); const Vec<D> d = lift<D>(rd, 0, size, rows);
        const float2 whole = inBall(p, d, around[0]);
        if (whole.x > whole.y || whole.y <= 0 || whole.x * size >= limit) return nothing;
        float t = max(whole.x, 0.0f), best = 1e9f, x = enterShape<D, KIND>(p, d, 1.0f); Vec<D> centre = p;
        // Without levels the ball is its own container, so allow for rounding between the two.
        if (x > 0 && x < 1e9f && x >= t - 1e-5f * max(t, 1.0f)) best = x;
        float until[L + 1], leaves[L + 1], shift[L + 1]; int axis[L + 1];
        until[0] = leaves[0] = whole.y;
        int k = 0, level = 0; float scale = 1.0f; bool found = false;
        for (int i = 0; i < 512; ++i) {
            float end = until[k];
            if (k < L && t < leaves[k]) {
                const float ahead = t + 2e-5f * max(t, 1.0f);
                int top = 0; float most = -1.0f;
                for (int j = 0; j < D; ++j) { float a = abs(p.v[j] + ahead * d.v[j]); if (a > most) { most = a; top = j; } }
                const float side = p.v[top] + ahead * d.v[top] < 0 ? -1.0f : 1.0f, po = side * p.v[top], pd = side * d.v[top];
                // Mirrors where another child takes over; each is met at most once. (mirror_crossed_once)
                for (int j = 0; j < D; ++j) if (j != top) {
                    float a = d.v[j] - pd, b = -d.v[j] - pd;
                    if (a > 0) { float y = (po - p.v[j]) / a; if (y > ahead) end = min(end, y); }
                    if (b > 0) { float y = (po + p.v[j]) / b; if (y > ahead) end = min(end, y); }
                }
                const float move = side * site * scale;
                p.v[top] -= move;
                // The container: a ball, or for the octahedron and the rhombic solids their own shape, which
                // fits much more closely (level_subset_seminorm).
                const float room = around[k + 1] * scale * ratio;
                float2 inside = inBall(p, d, room);
                if (KIND >= 2 && inside.x <= inside.y && inside.y > ahead && inside.x < end)
                    inside.x = enterShape<D, KIND>(p, d, KIND == 3 ? room * max(1.0f, 0.5f * sqrt(float(D))) : room);
                if (inside.x <= inside.y && inside.y > ahead && inside.x < end) {
                    t = max(t, inside.x);
                    if (best <= t) { found = true; break; }
                    ++k; scale *= ratio; axis[k] = top; shift[k] = move; until[k] = end; leaves[k] = inside.y;
                    x = enterShape<D, KIND>(p, d, scale);
                    if (x >= t - 1e-5f && x <= end && x < best) { best = x; centre = p; level = k; }
                    continue;
                }
                p.v[top] += move;
            }
            if (best <= end) { found = true; break; }
            t = end;
            if (t * size >= limit) break;
            while (k > 0 && until[k] <= t) { p.v[axis[k]] += shift[k]; scale /= ratio; --k; }
            if (k == 0 && t >= whole.y) break;
        }
        if (!found || best <= 0) return nothing;
        for (int i = 0; i < D; ++i) centre.v[i] += best * d.v[i];
        float height; const Vec<D> up = worstFace<D, KIND>(centre, height);
        float3 n = 0; for (int i = 0; i < D; ++i) n += up.v[i] * float3(rows[4*i], rows[4*i+1], rows[4*i+2]);
        return { best * size, normalize(n), level };
    }
    // The same shape as a distance, and the level it is of. A slice keeps only a lower bound. (slice_safe)
    template<int D, int L, int KIND> static float cubeDistance(float3 at, constant float* v, thread int& level) {
        level = 0;
        const float size = v[0], site = v[1], ratio = v[2]; constant float* rows = v + 3; constant float* around = rows + 4 * D;
        Vec<D> q = lift<D>(at, 1, 1, rows);
        float scale = 1.0f, best = shapeDistance<D, KIND>(q, 1.0f);
        for (int k = 0; k < L; ++k) {
            if (sqrt(dotv(q, q)) - around[k] * scale >= best) break;
            for (int i = 0; i < D; ++i) q.v[i] = abs(q.v[i]);
            for (int i = 1; i < D; ++i) { float a = max(q.v[0], q.v[i]), b = min(q.v[0], q.v[i]); q.v[0] = a; q.v[i] = b; }
            q.v[0] -= site * scale; scale *= ratio;
            const float x = shapeDistance<D, KIND>(q, scale); if (x < best) { best = x; level = k + 1; }
        }
        return best * size;
    }
    // From the world to a node's own space, turned, moved and scaled.
    static float3 placed(float4 p, constant float* w) { return float3(dot(float4(w[0], w[1], w[2], w[3]), p), dot(float4(w[4], w[5], w[6], w[7]), p), dot(float4(w[8], w[9], w[10], w[11]), p)); }
    // Room cleared around the viewer, `v` away along the node's axes. (clearing_safe, clearing_adds)
    // Further from the viewer than the room and twice its soft edge reach, it changes nothing, so it is only asked for
    // nearer than that: `f.reach`, squared. A formula's loop is most of a step, but this was up to a tenth of a frame.
    static float cleared(float d, float3 v, constant Frame& f) {
        const float fade = f.clearing.z, inside = -solidEdge(v, f.clearing.x, f.clearing.y);
        const float soft = max(fade - abs(d - inside), 0.0f);
        return mix(d, max(d, inside) + soft * soft / (4.0f * fade), f.clearing.w);
    }
    // A placed formula. Words: 3 rows of 4, scale, container, step, then its own. Well outside the
    // container the distance to that is enough, and the formula is not run. (Clear.mono) A cut
    // formula ends at its container. (Clear.inter)
    #define FORMULA(name, words, cut) \\
        constant float* w = words; const float3 q = placed(float4(p, 1), w); \\
        float e = length(q) - w[13]; if (e < 0.05f * w[13]) { float inner = name(q, w + 15); e = cut ? max(e, inner) : inner; } e *= w[12]; \\
        if (clearing && distance_squared(p, f.viewer.xyz) < f.reach) e = cleared(e, w[12] * placed(float4(p - f.viewer.xyz, 0), w), f); \\
        e *= w[14];
    """

    /// Words: scale, D rows of 4, then L + 1 frames (D walls, a plane, its height, a container) and
    /// L links (a site, a turn undone by rows, a ratio).
    static let polytopeRepeat = """
    \(MirrorGroup.allCases.map { "constant float kWalls_\($0.rawValue)[] = { \($0.walls.flatMap { $0 }.map { "\(Float($0))f" }.joined(separator: ", ")) };" }.joined(separator: "\n"))
    template<int G> static constant float* wallsOf(constant float* live) {
        return \(MirrorGroup.allCases.enumerated().map { "G == \($0.offset + 1) ? kWalls_\($0.element.rawValue) : " }.joined())live;
    }
    template<int D> static float dotc(Vec<D> a, constant float* b) { float s = 0; for (int i = 0; i < D; ++i) s += a.v[i] * b[i]; return s; }
    template<int D> struct Chamber { constant float* walls; constant float* plane; float height, around; };
    template<int D, int G> static Chamber<D> frameAt(constant float* v, int k) {
        constant float* f = v + 1 + 4 * D + k * (D * D + D + 2); return { wallsOf<G>(f), f + D * D, f[D * D + D], f[D * D + D + 1] };
    }
    template<int D, int L> static constant float* linkAt(constant float* v, int k) { return v + 1 + 4 * D + (L + 1) * (D * D + D + 2) + k * (D + D * D + 1); }
    template<int D> static void reflect(thread Vec<D>& x, constant float* n, float k) { for (int i = 0; i < D; ++i) x.v[i] -= 2.0f * k * n[i]; }
    // Folds the whole ray into the chamber its point at `t` belongs to. One rigid motion (foldAll_eq_motion),
    // found within as many passes as the group has mirrors (foldAll_iterate_chamber).
    template<int D> static void foldRay(thread Vec<D>& p, thread Vec<D>& d, float t, constant float* walls) {
        for (int pass = 0; pass < 60; ++pass) {
            bool moved = false;
            for (int j = 0; j < D; ++j) {
                constant float* n = walls + j * D; const float a = dotc(p, n), b = dotc(d, n);
                if (a + t * b < 0) { reflect(p, n, a); reflect(d, n, b); moved = true; }
            }
            if (!moved) break;
        }
    }
    template<int D> static Vec<D> turnedBack(Vec<D> x, constant float* rows) { Vec<D> r; for (int i = 0; i < D; ++i) r.v[i] = dotc(x, rows + i * D); return r; }

    // The first hit. In one chamber there is one copy, and a solid is one plane, so each stretch asks for
    // one plane or ball, one container and the next wall. Loop.lean covers the loop and Turn.lean the
    // stretches (fold_piece, fold_skip, turned_ray_mem), for any turn and any polytope on each level.
    // It looks at the ray from `from` to `limit` only.
    template<int D, int L, int G, bool NORMAL = true> static SolvedHit chamberWalk(float3 eye, float3 rd, float limit, constant float* v, float from = 0) {
        const SolvedHit nothing = { 1e9f, float3(0) };
        const float size = v[0]; constant float* rows = v + 1;
        // The current level lives in registers; the levels above it wait on a stack.
        Vec<D> P[L + 1], E[L + 1]; float S[L + 1], U[L + 1], V[L + 1];
        Vec<D> p = lift<D>(eye, 1, 1, rows), d = lift<D>(rd, 0, size, rows); float scale = 1, until, leaves;
        float2 whole = inBall(p, d, frameAt<D, G>(v, 0).around);
        from /= size; if (whole.x > whole.y || whole.y <= from || whole.x * size >= limit) return nothing;
        whole.y = min(whole.y, limit / size);
        float t = max(whole.x, from), best = 1e9f; int k = 0, owner = 0; bool found = false;
        until = leaves = whole.y;
        bool missed = false;   // the copy of this chamber was missed, and the ray only crossed mirrors through it
        for (int i = 0; i < 1024; ++i) {
            float end = until; int through = -1;
            if (t < leaves) {
                const Chamber<D> c = frameAt<D, G>(v, k); const float ahead = t + 2e-5f * max(t, 1.0f);
                foldRay(p, d, ahead, c.walls);
                for (int j = 0; j < D; ++j) {
                    const float b = dotc(d, c.walls + j * D); if (b >= 0) continue;
                    const float y = -dotc(p, c.walls + j * D) / b; if (y > ahead && y < end) { end = y; through = j; }
                }
                // The shape of this frame.
                float x = 1e9f;
                if (c.height > 0) {
                    const float gap = c.height * scale - dotc(p, c.plane), slope = dotc(d, c.plane);
                    if (gap - t * slope >= 0) x = t; else if (slope < 0) x = gap / slope;
                } else if (c.height == 0) {
                    const float2 b = inBall(p, d, scale); if (b.x <= b.y && b.y > t) x = max(b.x, t);
                }
                if (x <= end && x < best && x > 0) { best = x; owner = k; if (!NORMAL) return { best * size, float3(0), owner }; }   // a shadow needs any hit
                if (k < L && !missed) {
                    constant float* link = linkAt<D, L>(v, k);
                    Vec<D> q = p; for (int j = 0; j < D; ++j) q.v[j] -= scale * link[j];
                    q = turnedBack(q, link + D);
                    const Vec<D> e = turnedBack(d, link + D);
                    const float s = scale * link[D + D * D];
                    const float2 inside = inBall(q, e, frameAt<D, G>(v, k + 1).around * s);
                    if (inside.x <= inside.y && inside.y > ahead && inside.x < end) {
                        t = max(t, inside.x);
                        if (best <= t) { found = true; break; }
                        P[k] = p; E[k] = d; S[k] = scale; U[k] = until; V[k] = leaves; ++k;
                        p = q; d = e; scale = s; until = end; leaves = inside.y;
                        continue;
                    }
                    // Missed for good, not only in this chamber: past a mirror through the site the copy's ball is
                    // the same ball (image_closedBall, swap), so it need not be asked for again.
                    missed = inside.x > inside.y || inside.y <= ahead;
                }
            }
            if (best <= end) { found = true; break; }
            if (through >= 0 && k < L && missed) {
                constant float* link = linkAt<D, L>(v, k); constant float* n = wallsOf<G>(v + 1 + 4 * D + k * (D * D + D + 2)) + through * D;
                float on = 0; for (int j = 0; j < D; ++j) on += link[j] * n[j];
                missed = abs(on) < 1e-5f;
            } else missed = false;
            t = end;
            if (t * size >= limit) break;
            if (k > 0 && until <= t) {
                do { --k; } while (k > 0 && U[k] <= t);
                p = P[k]; d = E[k]; scale = S[k]; until = U[k]; leaves = V[k]; missed = false;
            }
            if (k == 0 && t >= whole.y) break;
        }
        if (!found || best <= 0) return nothing;
        if (!NORMAL) return { best * size, float3(0), owner };
        // The normal: carry the three directions of the picture down to the frame that was hit.
        Vec<D> at = lift<D>(eye, 1, 1, rows), along = lift<D>(rd, 0, size, rows); float s = 1;
        const float before = best - 2e-5f * max(best, 1.0f);
        for (int i = 0; i < D; ++i) at.v[i] += before * along.v[i];
        Vec<D> axes[3]; for (int a = 0; a < 3; ++a) for (int i = 0; i < D; ++i) axes[a].v[i] = rows[4 * i + a];
        for (int f = 0; f <= owner; ++f) {
            const Chamber<D> c = frameAt<D, G>(v, f);
            for (int pass = 0; pass < 60; ++pass) {
                bool moved = false;
                for (int j = 0; j < D; ++j) {
                    constant float* n = c.walls + j * D; const float a = dotc(at, n);
                    if (a < 0) { reflect(at, n, a); for (int m = 0; m < 3; ++m) reflect(axes[m], n, dotc(axes[m], n)); moved = true; }
                }
                if (!moved) break;
            }
            if (f == owner) {
                float3 n; for (int m = 0; m < 3; ++m) n[m] = c.height > 0 ? dotc(axes[m], c.plane) : dotv(axes[m], at);
                return { best * size, normalize(n), owner };
            }
            constant float* link = linkAt<D, L>(v, f);
            for (int j = 0; j < D; ++j) at.v[j] -= s * link[j];
            at = turnedBack(at, link + D); for (int m = 0; m < 3; ++m) axes[m] = turnedBack(axes[m], link + D);
            s *= link[D + D * D];
        }
        return nothing;
    }
    // Largest first and all positive, but for a sign the last may keep: every way of doing it with the group's own
    // mirrors ends at the same distance. (any_route)
    template<int D> static void sortSizes(thread Vec<D>& q, bool keepsSign) {
        if (D == 3) {
            const float3 a = abs(float3(q.v[0], q.v[1], q.v[2])); const float low = min(a.x, a.y), high = max(a.x, a.y), least = min(low, a.z);
            const bool odd = keepsSign && ((q.v[0] < 0) != (q.v[1] < 0)) != (q.v[2] < 0);
            q.v[0] = max(high, a.z); q.v[1] = max(low, min(high, a.z)); q.v[2] = odd ? -least : least; return;
        }
        const float4 a = abs(float4(q.v[0], q.v[1], q.v[2], q.v[D - 1]));
        const float2 high = max(a.xz, a.yw), low = min(a.xz, a.yw); const float x = min(high.x, high.y), y = max(low.x, low.y), least = min(low.x, low.y);
        const bool odd = keepsSign && ((q.v[0] < 0) != (q.v[1] < 0)) != ((q.v[2] < 0) != (q.v[D - 1] < 0));
        q.v[0] = max(high.x, high.y); q.v[1] = max(x, y); q.v[2] = min(x, y); q.v[D - 1] = odd ? -least : least;
    }
    // Folds a point into its group's chamber by the shortest way known for it. The rounds are enough for every
    // chamber: one point of each was tried (shortFolds).
    template<int D> static void foldPoint(thread Vec<D>& q, int group) {
        if (group == \(MirrorGroup.cube.number) || group == \(MirrorGroup.tesseract.number)) { sortSizes(q, false); return; }
        if (group == \(MirrorGroup.tetrahedron.number) || group == \(MirrorGroup.demitesseract.number)) { sortSizes(q, true); return; }
        if (group == \(MirrorGroup.icosahedron.number)) {
            // Two of its walls stand on axes, where dropping signs is folding.
            const float3 n = float3(\(numbers(MirrorGroup.icosahedron.walls[1]))); float3 a = abs(float3(q.v[0], q.v[1], q.v[2]));
            for (int round = 0; round < 3; ++round) a = abs(a - 2.0f * min(dot(a, n), 0.0f) * n);
            q.v[0] = a.x; q.v[1] = a.y; q.v[2] = a.z; return;
        }
        if (group == \(MirrorGroup.cell24.number)) {   // its other wall is (1, -1, -1, -1) / 2
            sortSizes(q, false); const float k = 0.5f * min(q.v[0] - q.v[1] - q.v[2] - q.v[D - 1], 0.0f);
            q.v[0] -= k; for (int i = 1; i < D; ++i) q.v[i] += k;
            sortSizes(q, false); return;
        }
        if (group == \(MirrorGroup.cell120.number)) {
            const float4 n = float4(\(numbers(MirrorGroup.cell120.uprightWalls![0]))), m = float4(\(numbers(MirrorGroup.cell120.uprightWalls![3])));
            float4 a = abs(float4(q.v[0], q.v[1], q.v[2], q.v[D - 1]));
            for (int round = 0; round < 7; ++round) { a -= 2.0f * min(dot(a, n), 0.0f) * n; a = abs(a - 2.0f * min(dot(a, m), 0.0f) * m); }
            \(MirrorGroup.cell120.fromUpright!.enumerated().map { "q.v[\($0.offset == 3 ? "D - 1" : "\($0.offset)")] = dot(a, float4(\(numbers($0.element))));" }.joined(separator: " "))
        }
    }
    // The same shape as a distance, for comparison.
    // For a palette: how far a point is from the middle of the repeat, up to 1, no passes, and its angle. In the units of the form
    // in the first frame, whose ball is the last of its numbers.
    static float3 fromMiddle(float3 p) { return float3(min(length(p), 1.0f), 0.0f, atan2(p.y, p.x) * 0.15915494f + 0.5f); }
    static float3 formOrbit(float3 p, constant float* v, int) { const Vec<3> q = lift<3>(p, 1, 1, v + 1); return fromMiddle(v[1 + 12 + 9 + 2] * float3(q.v[0], q.v[1], q.v[2])); }
    struct NoForms { static float at(int, float3, float, constant float*) { return 1e9f; } };
    template<int D, int L, ulong GROUPS, ulong TURNS, ulong KINDS, class FORMS = NoForms> static float chamberDistance(float3 world, constant float* v, thread int& level) {
        level = 0;   // every level is measured: looking for a reason to stop costs more
        Vec<D> q = lift<D>(world, 1, 1, v + 1); float s = 1, best = 1e9f;
        #pragma unroll
        for (int k = 0; k <= L; ++k) {
            // Which polytope a level has is compiled in, so only its own folds are left.
            const Chamber<D> c = frameAt<D, 0>(v, k); const int group = int(GROUPS >> (3 * k)) & 7;
            // What a level draws is compiled in as well, three bits each: nothing, a ball, a cube, any other solid, a form. Asked of
            // the values, every level measured all of them and kept one: a quarter of the work where few levels draw.
            const int kind = int(KINDS >> (3 * k)) & 7; float x = 1e9f;
            if (kind == 4) x = FORMS::at(k, float3(q.v[0], q.v[1], q.v[2]), s, c.plane);   // before the fold: it need not have the mirrors
            foldPoint(q, group);
            if (kind == 2) {
                // A cube, edges and corners included, not only its nearest face: longer steps.
                float out = 0; for (int i = 0; i < D; ++i) { const float a = max(q.v[i] - c.height * s, 0.0f); out += a * a; }
                x = sqrt(out) + min(q.v[0] - c.height * s, 0.0f);
            } else if (kind == 3) x = dotc(q, c.plane) - c.height * s; else if (kind == 1) x = sqrt(dotv(q, q)) - s;
            if (x < best) { best = x; level = k; }
            if (k == L) break;
            constant float* link = linkAt<D, L>(v, k);
            for (int j = 0; j < D; ++j) q.v[j] -= s * link[j];
            // Which levels turn their copies is compiled in too: undoing a turn that is none was a fifth of the work.
            if ((TURNS >> k) & 1) q = turnedBack(q, link + D);
            s *= link[D + D * D];
        }
        return best * v[0];
    }
    """

    /// Cubes on the corners of cubes, in any dimension. Nothing turns, so the ray keeps one direction at every
    /// level (image_copy_unturned), a site's region is the side of each axis (cutLevel_inter_region), and the
    /// containers are cubes too (level_subset_seminorm). Every question is one of slabs.
    /// Words: scale, D rows of 4, then for each level half its cube's edge, or -1, half its container's, and
    /// how far along each axis its copies sit.
    static let cornerCubes = """
    // Where the ray is inside a cube around the origin; x > y when it misses. (ray_mem_faces)
    template<int D> static float2 inCube(Vec<D> p, Vec<D> inv, float h) {
        float enter = -1e9f, leave = 1e9f;
        for (int i = 0; i < D; ++i) { const float m = -p.v[i] * inv.v[i], w = h * abs(inv.v[i]); enter = max(enter, m - w); leave = min(leave, m + w); }
        return float2(enter, leave);
    }
    // The same loop as `walk`. (Loop.lean, Cut.lean)
    template<int D, int L, bool NORMAL = true> static SolvedHit cornerWalk(float3 eye, float3 rd, float limit, constant float* v, float from = 0) {
        const SolvedHit nothing = { 1e9f, float3(0) };
        const float size = v[0]; constant float* rows = v + 1; constant float* at = rows + 4 * D;
        Vec<D> p = lift<D>(eye, 1, 1, rows), inv; const Vec<D> d = lift<D>(rd, 0, size, rows);
        for (int i = 0; i < D; ++i) inv.v[i] = 1.0f / (abs(d.v[i]) < 1e-9f ? (d.v[i] < 0 ? -1e-9f : 1e-9f) : d.v[i]);
        const float2 whole = inCube(p, inv, at[1]); limit = min(limit / size, whole.y); float t = max(whole.x, from / size);
        if (t >= limit) return nothing;
        float best = 1e9f; Vec<D> centre = p; int k = 0, level = 0;
        if (at[0] > 0) { const float2 x = inCube(p, inv, at[0]); if (x.x <= x.y && x.y > t) { best = max(x.x, t); if (!NORMAL) return { best * size, float3(0), 0 }; } }
        float until[L + 1], leaves[L + 1]; uint sides[L + 1]; until[0] = leaves[0] = limit;
        for (int i = 0; i < 1024; ++i) {
            float end = until[k];
            if (k < L && t < leaves[k]) {
                const float ahead = t + 2e-5f * max(t, 1.0f), site = at[3 * k + 2]; Vec<D> q; uint side = 0;
                for (int j = 0; j < D; ++j) {
                    const float y = -p.v[j] * inv.v[j]; if (y > ahead) end = min(end, y);   // the mirror of this axis (mirror_crossed_once)
                    const bool below = p.v[j] + ahead * d.v[j] < 0; side |= uint(below) << j; q.v[j] = p.v[j] + (below ? site : -site);
                }
                const float2 inside = inCube(q, inv, at[3 * k + 4]);
                if (inside.x <= inside.y && inside.y > t && inside.x < end) {   // each region is asked once, so a hair's breadth of it counts
                    t = max(t, inside.x);
                    if (best <= t) break;
                    ++k; p = q; sides[k] = side; until[k] = end; leaves[k] = inside.y;
                    const float h = at[3 * k];
                    if (h > 0) { const float2 x = inCube(p, inv, h); const float y = max(x.x, t); if (x.x <= x.y && x.y >= t && y <= end && y < best) { best = y; centre = p; level = k; if (!NORMAL) break; } }   // a shadow needs any hit
                    continue;
                }
            }
            if (best <= end) break;
            t = end;
            if (t >= limit) return nothing;
            while (k > 0 && until[k] <= t) { const float site = at[3 * k - 1]; for (int j = 0; j < D; ++j) p.v[j] += (sides[k] >> j) & 1 ? -site : site; --k; }
        }
        if (best >= 1e9f || best <= 0) return nothing;
        if (!NORMAL) return { best * size, float3(0), level };
        int top = 0; float most = -1; for (int i = 0; i < D; ++i) { const float x = abs(centre.v[i] + best * d.v[i]); if (x > most) { most = x; top = i; } }
        const float3 n = float3(rows[4 * top], rows[4 * top + 1], rows[4 * top + 2]);
        return { best * size, normalize(centre.v[top] + best * d.v[top] < 0 ? -n : n), level };
    }
    template<int D, int L, ulong DRAWN> static float cornerDistance(float3 world, constant float* v, thread int& level) {
        level = 0; Vec<D> q = lift<D>(world, 1, 1, v + 1); constant float* at = v + 1 + 4 * D; float best = 1e9f;
        for (int k = 0; k <= L; ++k) {
            const float h = at[3 * k], site = at[3 * k + 2];
            // Which levels draw is compiled in, a bit each: one that does not only folds.
            if ((DRAWN >> k) & 1) {
                float most = 0, out = 0;
                for (int i = 0; i < D; ++i) { const float x = abs(q.v[i]), a = max(x - h, 0.0f); most = max(most, x); out += a * a; q.v[i] = x - site; }
                const float x = h > 0 ? sqrt(out) + min(most - h, 0.0f) : 1e9f; if (x < best) { best = x; level = k; }
            } else for (int i = 0; i < D; ++i) q.v[i] = abs(q.v[i]) - site;
        }
        return best * v[0];
    }
    """

    /// Changes of space. Each takes a point with what its chain has done to lengths, and gives both on.
    /// `s` and `c`: a step of d / (s + c d) is safe for a distance d (carried_step). `free`: up to here `c`
    /// is not needed (radial_free). `cut`: how far the nearest tear is, in the node's space (carried_to_cut).
    static let transforms = """
    struct Warp { float3 p; float s, c, free, cut; };
    static float stepFor(float d, Warp m) { const float plain = d / m.s; return plain <= m.free ? plain : max(m.free, d / (m.s + m.c * d)); }
    static void tearAt(thread Warp& m, float gap) { m.cut = min(m.cut, stepFor(max(gap, 0.0f), m)); }
    // The first tear of a chain, looked across: where the chain stood, the point of the nearest edge as the
    // other side maps it, how far that edge is, and how far anything beyond the next piece must be.
    struct Across { Warp at, next; float gap, far; };
    static float acrossStep(float beyond, Across x) { return stepFor(max(x.gap, min(beyond - x.gap, x.far)), x.at); }   // (look_across)
    #define WARPED(words, maps, ...) \\
        constant float* w = words; Warp m = { placed(float4(p, 1), w), 1.0f, 0.0f, 1e9f, 1e9f }; \\
        float e = length(m.p) - w[13]; \\
        if (e < 0.05f * w[13]) { const float3 from = m.p; (void)from; maps e = max(e, stepFor(__VA_ARGS__, m)); tear = min(tear, m.cut * w[12]); } \\
        e *= w[12]; if (clearing && distance_squared(p, f.viewer.xyz) < f.reach) e = cleared(e, w[12] * placed(float4(p - f.viewer.xyz, 0), w), f); \\
        e *= w[14];
    // The same for a chain that tears: `rest` are the maps after the tear. The other side is only looked
    // at when the step would cross.
    #define TORN(words, maps, rest, ...) \\
        constant float* w = words; Warp m = { placed(float4(p, 1), w), 1.0f, 0.0f, 1e9f, 1e9f }; \\
        float e = length(m.p) - w[13]; \\
        if (e < 0.05f * w[13]) { \\
            const float3 from = m.p; (void)from; Across x; x.gap = 1e9f; maps rest \\
            const float own = stepFor(__VA_ARGS__, m); e = max(e, own); \\
            if (x.gap < 1e9f && min(own, m.cut) > stepFor(x.gap, x.at)) { \\
                const float later = m.cut; const int hit = level; m = x.next; rest \\
                m.cut = min(later, acrossStep(min(stepFor(__VA_ARGS__, m), m.cut), x)); level = hit; \\
            } \\
            tear = min(tear, m.cut * w[12]); \\
        } \\
        e *= w[12]; if (clearing && distance_squared(p, f.viewer.xyz) < f.reach) e = cleared(e, w[12] * placed(float4(p - f.viewer.xyz, 0), w), f); \\
        e *= w[14];

    // Multiplies by `k` what lies `rel` from a centre: its factor now, whether the factor still grows
    // inwards, and how far away it starts to differ from a constant. (fold_bend, free_reach)
    static void radial(thread Warp& m, float3 centre, float3 rel, float r, float k, bool grows, float away) {
        m.p = centre + rel * k;
        if (grows) { m.c += m.s / max(r, 1e-6f); m.free = away > 0 ? min(m.free, away / m.s) : 0.0f; }
        m.s *= max(k, 1e-6f);
    }
    // What moves only inside a ball and stretches by at most `most`. Seen from outside, `gap` before it, nothing does. (falloff_carried)
    static void falloff(thread Warp& m, float gap, float size, float most) {
        if (most <= 1.0f) return;
        if (gap > 0.25f * size) radial(m, float3(0), m.p, most * gap / (most - 1.0f), 1.0f, true, gap); else m.s *= most;
    }
    // Words: centre, radius squared, amount, the most it stretches.
    static Warp mapInversion(Warp m, constant float* v) {
        const float3 centre = float3(v[0], v[1], v[2]), rel = m.p - centre; const float r2 = max(length_squared(rel), 1e-6f), r = sqrt(r2);
        const float k = clamp(v[3] / r2, 1.0f / v[5], v[5]);
        radial(m, centre, rel, r, mix(1.0f, k, v[4]), k < v[5] && v[4] > 0, r - sqrt(v[3] * v[5])); return m;
    }
    // Words: inner and outer radius squared, amount. `WHOLE`: the amount is 1, so nothing is mixed. An amount is
    // nearly always 1, and mixing by a value that is only known when drawing was a seventh of this chain's time.
    template<bool WHOLE = false> static Warp mapSphereFold(Warp m, constant float* v) {
        const float r2 = length_squared(m.p), r = sqrt(r2), k = r2 < v[1] ? v[1] / max(r2, v[0]) : 1.0f;
        radial(m, float3(0), m.p, r, WHOLE ? k : mix(1.0f, k, v[2]), r2 > v[0] && (WHOLE || v[2] > 0), r - sqrt(v[1])); return m;
    }
    static Warp mapSphereFoldWhole(Warp m, constant float* v) { return mapSphereFold<true>(m, v); }
    // Words: the same, axis. (across_dist_le)
    static Warp mapTube(Warp m, constant float* v) {
        const float3 n = float3(v[3], v[4], v[5]), along = dot(m.p, n) * n; m.p -= along; m = mapSphereFold(m, v); m.p += along; return m;
    }
    // Words: the ball's radius, amount. (projection_isRadial)
    static Warp mapProjection(Warp m, constant float* v) {
        const float r = length(m.p); radial(m, float3(0), m.p, r, mix(1.0f, v[0] / max(r, 1e-5f), v[1]), v[1] > 0, 0.0f); return m;
    }
    // Words: limit on each axis, amount.
    template<bool REPEATS, bool WHOLE = false> static Warp mapBox(Warp m, constant float* v) {
        const float3 l = float3(v[0], v[1], v[2]);
        float3 q; if (REPEATS) { const float3 u = m.p + l; q = l - abs(u - 4.0f * l * floor(u / (4.0f * l)) - 2.0f * l); } else q = 2.0f * clamp(m.p, -l, l) - m.p;
        m.p = WHOLE ? q : mix(m.p, q, v[3]); return m;
    }
    template<bool REPEATS> static Warp mapBoxWhole(Warp m, constant float* v) { return mapBox<REPEATS, true>(m, v); }
    static Warp mapMenger(Warp m, constant float* v) {
        float3 a = abs(m.p); a.xy = float2(max(a.x, a.y), min(a.x, a.y)); a.xz = float2(max(a.x, a.z), min(a.x, a.z)); a.yz = float2(max(a.y, a.z), min(a.y, a.z));
        m.p = mix(m.p, a, v[0]); return m;
    }
    static Warp mapOffset(Warp m, constant float* v) { m.p = mix(m.p, abs(m.p + float3(v[0], v[1], v[2])), v[3]); return m; }
    static float3 toUpright(float3 p, float3 n, bool back) { float3 v = float3(-n.z, 0, n.x); if (back) v = -v; const float3 w = cross(v, p); return p + w + cross(v, w) / (1.0f + n.y); }
    // Words: half a wedge, turn, axis, amount.
    static Warp mapKaleido(Warp m, constant float* v) {
        const float wedge = v[0]; const float3 n = float3(v[2], v[3], v[4]); const bool tilted = n.y < 0.999999f;
        const float3 q = tilted ? toUpright(m.p, n, false) : m.p;
        const float r = length(q.xz); float a = r > 0 ? atan2(q.z, q.x) - v[1] : 0.0f; a -= 2.0f * M_PI_F * round(a / (2.0f * M_PI_F));
        a = wedge - abs(fmod(abs(a) + wedge, 4.0f * wedge) - 2.0f * wedge) + v[1];
        float ca; const float sa = sincos(a, ca); float3 g = float3(ca * r, q.y, sa * r); if (tilted) g = toUpright(g, n, true);
        m.p = mix(m.p, g, v[5]); return m;
    }
    // Words: spacing, amount.
    static Warp mapShells(Warp m, constant float* v) {
        const float r = length(m.p); if (r > 1e-5f) m.p *= mix(1.0f, abs(r - v[0] * round(r / v[0])) / r, v[1]); return m;
    }
    // Which ring the point is in, and the tear at its nearer edge. (same_ring)
    static float ring(thread Warp& m, float r, float size, float phase) {
        const float k = floor(log(r) / size - phase) + phase, inner = exp(k * size); tearAt(m, min(r - inner, inner * exp(size) - r)); return k;
    }
    // The same, recorded to be looked across. `k` is this ring, and the answer is the next one's.
    static float ringAcross(thread Warp& m, float r, float size, float phase, thread Across& x, thread float& k) {
        k = floor(log(r) / size - phase) + phase; const float inner = exp(k * size), outer = inner * exp(size), in = r - inner, out = outer - r; const bool inward = in < out;
        x.at = m; x.gap = max(min(in, out), 0.0f); const float across = inward ? inner * (1.0f - exp(-size)) : outer * (exp(size) - 1.0f);
        x.far = min(max(in, out), x.gap + across); x.next = m; x.next.p = m.p * ((inward ? inner : outer) / r);
        x.next.s = 1.0f; x.next.c = 0.0f; x.next.free = 1e9f; x.next.cut = 1e9f; return inward ? k - 1.0f : k + 1.0f;
    }
    // Words: log of the ratio, phase, amount.
    static Warp mapScaleRepeat(Warp m, constant float* v, thread Across& x) {
        const float r = length(m.p); if (r < 1e-10f || v[2] <= 0) return m;
        float o; const float n = ringAcross(m, r, v[0], v[1], x, o), k = mix(1.0f, exp(-o * v[0]), v[2]), k2 = mix(1.0f, exp(-n * v[0]), v[2]);
        x.next.p *= k2; x.next.s = max(k2, 1e-6f); m.p *= k; m.s *= max(k, 1e-6f); return m;
    }
    static Warp mapScaleRepeat(Warp m, constant float* v) {
        const float r = length(m.p); if (r < 1e-10f || v[2] <= 0) return m;
        const float k = mix(1.0f, exp(-ring(m, r, v[0], v[1]) * v[0]), v[2]); m.p *= k; m.s *= max(k, 1e-6f); return m;
    }
    static float3 turned(float3 p, float3 n, float a) { float c; const float s = sincos(a, c); return p * c + cross(n, p) * s + n * dot(n, p) * (1.0f - c); }
    // Words: axis, turn for each unit along it.
    static Warp mapTwist(Warp m, constant float* v) {
        const float3 n = float3(v[0], v[1], v[2]); const float a = dot(m.p, n), x = abs(v[3]) * length(m.p - a * n);
        m.p = turned(m.p, n, v[3] * a); m.s *= 0.5f * (x + sqrt(x * x + 4.0f)); return m;
    }
    // Words: axis, turn for each unit away from it.
    static Warp mapBend(Warp m, constant float* v) {
        if (v[3] <= 0) return m;
        const float3 n = float3(v[0], v[1], v[2]); const float a = dot(m.p, n); const float3 q = m.p - a * n;
        const float r = length(q), x = 1.0f + v[3] * abs(a); float c; const float s = sincos(v[3] * r, c);
        m.p = q * (1.0f + (r > 1e-6f ? a * s / r : 0.0f)) + n * (a * c); m.s *= sqrt(1.0f + x * x); return m;
    }
    // Words: axis, height, frequency, phase.
    static Warp mapRipple(Warp m, constant float* v) {
        const float3 n = float3(v[0], v[1], v[2]); m.p += n * (v[3] * sin(dot(m.p, n) * v[4] + v[5])); m.s *= 1.0f + abs(v[3] * v[4]); return m;
    }
    // Words: axis, turn in the middle, radius.
    static Warp mapVortex(Warp m, constant float* v) {
        const float3 n = float3(v[0], v[1], v[2]); const float r = length(m.p), slope = 1.5f * abs(v[3]) / v[4];
        if (r >= v[4]) { falloff(m, r - v[4], v[4], 1.0f + slope * v[4]); return m; }
        m.s *= 1.0f + slope * length(cross(m.p, n)); m.p = turned(m.p, n, v[3] * (1.0f - smoothstep(0.0f, 1.0f, r / v[4]))); return m;
    }
    // Words: centre, radius, amount.
    static Warp mapPinch(Warp m, constant float* v) {
        const float3 q = m.p - float3(v[0], v[1], v[2]); const float r = length(q), t = max(1.0f - r / v[3], 0.0f);
        falloff(m, r - v[3], v[3], 1.0f + abs(v[4])); m.p -= q * (v[4] * t * t); return m;
    }
    // Words: radius, width of a shell for its size, its flat part, amount.
    static Warp mapCompression(Warp m, constant float* v) {
        const float r = max(length(m.p), 1e-5f); const float4 at = v[0] * float4(0.29289321881f, 0.38196601125f, 0.61803398875f, 1.0f), wide = v[1] * at;
        falloff(m, r - v[0] * (1.0f + v[1]), v[0], 1.0f + v[3]);
        const float moved = v[3] * dot(float4(1, -1, 1, -1), wide * (1.0f - smoothstep(float4(v[2]), float4(1.0f), abs(r - at) / wide))) * (1.0f - v[2]) / 1.5f;
        m.p *= max(r + moved, 1e-5f) / r; return m;
    }
    // Words: rise of a layer, how far off the axis it is, turn of a layer.
    static Warp mapHelix(Warp m, constant float* v) {
        const float layer = round(m.p.y / v[0]); m.p.y -= layer * v[0]; tearAt(m, 0.5f * v[0] - abs(m.p.y));
        m.p = turned(m.p, float3(0, 1, 0), -layer * v[2]); m.p.x -= v[1]; return m;
    }
    // Words: axis, radius, half a cell's angle, the least a chord of one is for its arc.
    static Warp mapRing(Warp m, constant float* v) {
        const float3 n = float3(v[0], v[1], v[2]); const bool tilted = n.y < 0.999999f; const float3 q = tilted ? toUpright(m.p, n, false) : m.p;
        const float r = max(length(q.xz), 1e-6f); float a = any(q.xz != 0.0f) ? atan2(q.z, q.x) : 0.0f; a -= 2.0f * v[4] * round(a / (2.0f * v[4]));
        tearAt(m, r * sin(clamp(v[4] - abs(a), 0.0f, 0.5f * M_PI_F)));
        // Closer to the axis than this the law would stop every ray. Only a shape that reaches the axis can be there.
        const float near = v[3] / v[5], at = max(r, 0.125f * near); radial(m, float3(0), m.p, at, max(near / at, 1.0f), true, r - near);
        m.p = float3(r - v[3], q.y, v[3] * a); if (tilted) m.p = toUpright(m.p, n, true); return m;
    }
    // Words: what is added, passes.
    static Warp mapSquares(Warp m, constant float* v) {
        float2 z = m.p.xy; Warp flat = m;
        for (int i = 0; i < int(v[2]); ++i) {
            const float r = length(z), k = max(2.0f * r, 0.5f); tearAt(flat, abs(4.0f - r)); if (r > 4.0f) break;
            flat.c += flat.s / k; flat.s *= k; flat.free = 0.0f; z = float2(z.x * z.x - z.y * z.y, 2.0f * z.x * z.y) + float2(v[0], v[1]);
        }
        flat.p = float3(z, m.p.z); flat.s = max(flat.s, m.s); return flat;
    }
    // Words: power, where it stops. Adds `add`, which moves with the point when `starts`.
    static Warp bulb(Warp m, float n, float limit, float3 add, bool starts) {
        const float r = length(m.p), k = max(r, 0.5f); tearAt(m, abs(limit - r)); if (r > limit) return m;
        const float up = n * asin(clamp(m.p.z / max(r, 1e-12f), -1.0f, 1.0f)), about = any(m.p.xy != 0.0f) ? n * atan2(m.p.y, m.p.x) : 0.0f;
        float cu, ca; const float su = sincos(up, cu), sa = sincos(about, ca), grown = pow(k, n - 1.0f);
        m.p = pow(r, n) * float3(cu * ca, cu * sa, su) + add;
        m.c += m.s * n / k; m.free = 0.0f; m.s = m.s * n * grown + (starts ? 1.0f : 0.0f); return m;   // (feedback_bend)
    }
    static Warp mapBulbStep(Warp m, constant float* v, float3 from) { return bulb(m, v[0], v[1], from, true); }
    // Words: what is added, power, where it stops.
    static Warp mapBulb(Warp m, constant float* v) { return bulb(m, v[3], v[4], float3(v[0], v[1], v[2]), false); }
    // Words: log of the ratio, phase, axis, turn for each ring.
    static Warp mapSpiral(Warp m, constant float* v, thread Across& x) {
        const float r = length(m.p); if (r < 1e-10f) return m;
        const float3 axis = float3(v[2], v[3], v[4]); float o; const float n = ringAcross(m, r, v[0], v[1], x, o), k = exp(-o * v[0]), k2 = exp(-n * v[0]);
        x.next.p = k2 * turned(x.next.p, axis, n * v[5]); x.next.s = max(k2, 1e-6f); m.p = k * turned(m.p, axis, o * v[5]); m.s *= max(k, 1e-6f); return m;
    }
    static Warp mapSpiral(Warp m, constant float* v) {
        const float r = length(m.p); if (r < 1e-10f) return m;
        const float o = ring(m, r, v[0], v[1]), k = exp(-o * v[0]); m.p = k * turned(m.p, float3(v[2], v[3], v[4]), o * v[5]); m.s *= max(k, 1e-6f); return m;
    }
    // Words: cos and sin of the turn, two walls, the sphere's height and radius, passes, amount, the first wall upright.
    // The flat mirrors are folded by in few rounds, in axes where two or three of them are signs. (any_route)
    template<int KIND> static Warp mapMirrors(Warp m, constant float* v) {   // one number: macros split at commas
        const bool SPHERE = KIND & 1, THIRD = KIND & 2; const int ROUNDS = KIND / 4;
        const float3 from = m.p; const float stretch = m.s, t = v[9]; if (t <= 0) return m;
        const float a = v[4], b = v[5]; const float3 n = float3(v[10], v[11], v[12]), centre = float3(0, b * v[6], -a * v[6]);
        float3 q = float3(v[0] * from.x - v[1] * from.z, from.y, v[1] * from.x + v[0] * from.z); q = float3(q.x, a * q.y + b * q.z, b * q.y - a * q.z);
        for (int left = SPHERE ? int(v[8]) : 1; left > 0; --left) {
            q = float3(abs(q.xy), THIRD ? abs(q.z) : q.z);
            for (int round = 0; round < ROUNDS; ++round) { q -= 2.0f * min(dot(q, n), 0.0f) * n; q = float3(abs(q.xy), THIRD ? abs(q.z) : q.z); }
            if (!SPHERE) break;
            // Then inside out through the sphere, when inside it (sphereFold_isRadial). Each visit adds a
            // bend, so it is asked only once the flat ones are done.
            const float3 rel = q - centre; const float r2 = max(length_squared(rel), 1e-12f), r = sqrt(r2), k = max(1.0f, v[7] * v[7] / r2);
            m.p = q; radial(m, centre, rel, r, k, true, r - v[7]); q = m.p;
            if (k <= 1.0f) break;
        }
        q = float3(q.x, a * q.y + b * q.z, b * q.y - a * q.z); q = float3(v[0] * q.x + v[1] * q.z, q.y, -v[1] * q.x + v[0] * q.z);
        m.p = mix(from, q, t); m.s = mix(stretch, m.s, t); return m;   // (amount_slider)
    }
    // Words: direction, distance, amount. What lies behind the plane is mirrored in front of it. (planeFold_dist_le)
    static Warp mapPlane(Warp m, constant float* v) { const float3 n = float3(v[0], v[1], v[2]); m.p -= 2.0f * v[4] * min(dot(m.p, n) - v[3], 0.0f) * n; return m; }
    // Words: 3 rows of 4, and how much they stretch. (similarity_exact)
    static Warp mapSimilarity(Warp m, constant float* v) { m.p = placed(float4(m.p, 1), v); m.s *= v[12]; return m; }
    // Words: cell on each axis, amount. This one is recorded to be looked across.
    static Warp mapTiling(Warp m, constant float* v, thread Across& x) {
        const float3 size = float3(v[0], v[1], v[2]), cell = round(m.p / max(size, 1e-6f)), q = m.p - size * cell; if (v[3] <= 0) return m;
        const float3 gap = select(float3(1e9f), 0.5f * size - abs(q), size > 0.0f);
        const int a = gap.x <= gap.y && gap.x <= gap.z ? 0 : gap.y <= gap.z ? 1 : 2;
        if (gap[a] < 1e9f) {
            float3 others = gap; others[a] = size[a] - gap[a]; float3 e = m.p, there = cell; const float side = q[a] < 0 ? -1.0f : 1.0f;
            e[a] += side * gap[a]; there[a] += side; x.at = m; x.gap = max(gap[a], 0.0f); x.far = min(others.x, min(others.y, others.z));
            x.next = m; x.next.p = e - v[3] * size * there; x.next.s = 1.0f; x.next.c = 0.0f; x.next.free = 1e9f; x.next.cut = 1e9f;
        }
        m.p -= v[3] * size * cell; return m;
    }
    template<bool MIRRORED> static Warp mapTiling(Warp m, constant float* v) {
        const float3 size = float3(v[0], v[1], v[2]), cell = round(m.p / max(size, 1e-6f)); float3 q = m.p - size * cell;
        if (MIRRORED) q = select(q, -q, fmod(abs(cell), 2.0f) > 0.5f && size > 0.0f);
        else if (v[3] > 0) { const float3 gap = select(float3(1e9f), 0.5f * size - abs(q), size > 0.0f); tearAt(m, min(gap.x, min(gap.y, gap.z))); }   // (same_cell)
        m.p = mix(m.p, q, v[3]); return m;
    }
    static Warp mapMove(Warp m, constant float* v) { m.p += float3(v[0], v[1], v[2]); return m; }
    static Warp mapScale(Warp m, constant float* v) { m.p *= v[0]; m.s *= max(abs(v[0]), 1e-6f); return m; }
    // Words: limit, inner and outer radius squared, scale. `from` is where the transforms started.
    static Warp mapStep(Warp m, constant float* v, float3 from) {
        const float3 q = 2.0f * clamp(m.p, -v[0], v[0]) - m.p; const float r2 = length_squared(q), r = sqrt(r2);
        radial(m, float3(0), q, r, r2 < v[2] ? v[2] / max(r2, v[1]) : 1.0f, r2 > v[1], r - sqrt(v[2]));
        m.p = m.p * v[3] + from; m.s = m.s * abs(v[3]) + 1.0f; return m;   // (feedback_bend)
    }
    """

    /// The same changes of space for a whole ray, for those that are made of mirrors and similarities. Up to
    /// `end`, where the ray next crosses a mirror, each is one affine map, whatever its amount. (folded_piece)
    /// They read the same words as the maps above, and must do the same to a point.
    static let folds = """
    struct Bent { float3 p, d; float t, s, end; };   // sides are chosen at `t`; `s`: the stretch so far
    // Where p + y d = 0, if that is still ahead. (side_kept)
    static void crossAt(thread Bent& m, float p, float d) { const float y = -p / (abs(d) > 1e-12f ? d : 1e-12f); m.end = min(m.end, y > m.t ? y : 1e9f); }
    static void bendMirror(thread Bent& m, float3 n, float c, float amount) {
        const float a = dot(m.p, n) - c, b = dot(m.d, n); crossAt(m, a, b);
        const float k = a + m.t * b < 0 ? 2.0f * amount : 0.0f; m.p -= k * a * n; m.d -= k * b * n;
    }
    static void bendAxes(thread Bent& m) {
        for (int i = 0; i < 3; ++i) crossAt(m, m.p[i], m.d[i]);
        const float3 side = select(float3(1), float3(-1), m.p + m.t * m.d < 0.0f); m.p *= side; m.d *= side;
    }
    static void bendBack(thread Bent& m, float3 p, float3 d, float amount) { m.p = mix(p, m.p, amount); m.d = mix(d, m.d, amount); }
    static Bent bendMenger(Bent m, constant float* v) {
        const float3 p = m.p, d = m.d; bendAxes(m);
        for (int k = 0; k < 3; ++k) {
            const int i = k == 2 ? 1 : 0, j = k == 0 ? 1 : 2; const float a = m.p[i] - m.p[j], b = m.d[i] - m.d[j]; crossAt(m, a, b);
            const float s = a + m.t * b < 0 ? 1.0f : 0.0f; m.p[i] -= s * a; m.p[j] += s * a; m.d[i] -= s * b; m.d[j] += s * b;
        }
        bendBack(m, p, d, v[0]); return m;
    }
    static Bent bendOffset(Bent m, constant float* v) { const float3 p = m.p, d = m.d; m.p += float3(v[0], v[1], v[2]); bendAxes(m); bendBack(m, p, d, v[3]); return m; }
    static Bent bendPlane(Bent m, constant float* v) { bendMirror(m, float3(v[0], v[1], v[2]), v[3], v[4]); return m; }
    static Bent bendMove(Bent m, constant float* v) { m.p += float3(v[0], v[1], v[2]); return m; }
    static Bent bendScale(Bent m, constant float* v) { m.p *= v[0]; m.d *= v[0]; m.s *= max(abs(v[0]), 1e-6f); return m; }
    static Bent bendSimilarity(Bent m, constant float* v) { m.p = placed(float4(m.p, 1), v); m.d = placed(float4(m.d, 0), v); m.s *= v[12]; return m; }
    // Mirrors at l, 3l, 5l and so on, and the same behind. (mirror_wave)
    static void bendWave(thread Bent& m, int i, float l) {
        const float k = round((m.p[i] + m.t * m.d[i]) / (2.0f * l)), at = 2.0f * l * k; crossAt(m, m.p[i] - at - l, m.d[i]); crossAt(m, m.p[i] - at + l, m.d[i]);
        m.p[i] -= at; if (fmod(abs(k), 2.0f) > 0.5f) { m.p[i] = -m.p[i]; m.d[i] = -m.d[i]; }
    }
    template<bool REPEATS> static Bent bendBox(Bent m, constant float* v) {
        const float3 p = m.p, d = m.d;
        for (int i = 0; i < 3; ++i) {
            const float l = v[i]; if (REPEATS) { bendWave(m, i, l); continue; }
            const float x = p[i] + m.t * d[i]; crossAt(m, p[i] - l, d[i]); crossAt(m, p[i] + l, d[i]);
            if (abs(x) > l) { m.p[i] = (x > 0 ? 2.0f : -2.0f) * l - p[i]; m.d[i] = -d[i]; }
        }
        bendBack(m, p, d, v[3]); return m;
    }
    template<bool MIRRORED> static Bent bendTiling(Bent m, constant float* v) {
        const float3 p = m.p, d = m.d; for (int i = 0; i < 3; ++i) if (v[i] > 0) bendWave(m, i, 0.5f * v[i]);
        bendBack(m, p, d, v[3]); return m;
    }
    static Bent bendKaleido(Bent m, constant float* v) {
        const float wedge = v[0]; const float3 n = float3(v[2], v[3], v[4]), p = m.p, d = m.d; const bool tilted = n.y < 0.999999f;
        if (tilted) { m.p = toUpright(p, n, false); m.d = toUpright(d, n, false); }
        const float3 x = m.p + m.t * m.d; float a = atan2(x.z, x.x) - v[1]; a -= 2.0f * M_PI_F * round(a / (2.0f * M_PI_F));
        // Mirrors at the start, and at one, three, five wedges either side of it.
        const float side = a < 0 ? -1.0f : 1.0f, k = round(abs(a) / (2.0f * wedge));
        const float angles[3] = { v[1], v[1] + side * (2.0f * k + 1.0f) * wedge, v[1] + side * (2.0f * k - 1.0f) * wedge };
        for (int i = 0; i < 3; ++i) { float c; const float s = sincos(angles[i], c); crossAt(m, m.p.z * c - m.p.x * s, m.d.z * c - m.d.x * s); }
        // Then a turn, or a mirror image of one.
        const float way = fmod(k, 2.0f) > 0.5f ? -1.0f : 1.0f; const bool odd = way * side < 0; float cb; const float sb = sincos(v[1] * (1.0f - way * side) - 2.0f * way * wedge * k, cb);
        if (odd) { m.p = float3(cb * m.p.x + sb * m.p.z, m.p.y, sb * m.p.x - cb * m.p.z); m.d = float3(cb * m.d.x + sb * m.d.z, m.d.y, sb * m.d.x - cb * m.d.z); }
        else { m.p = float3(cb * m.p.x - sb * m.p.z, m.p.y, sb * m.p.x + cb * m.p.z); m.d = float3(cb * m.d.x - sb * m.d.z, m.d.y, sb * m.d.x + cb * m.d.z); }
        if (tilted) { m.p = toUpright(m.p, n, true); m.d = toUpright(m.d, n, true); }
        bendBack(m, p, d, v[5]); return m;
    }
    template<int KIND> static Bent bendMirrors(Bent m, constant float* v) {
        const float3 p = m.p, d = m.d; const float c = v[0], s = v[1];
        m.p = float3(c * p.x - s * p.z, p.y, s * p.x + c * p.z); m.d = float3(c * d.x - s * d.z, d.y, s * d.x + c * d.z);
        const float3 walls[3] = { float3(1, 0, 0), float3(v[2], v[3], 0), float3(0, v[4], v[5]) };
        for (int left = int(v[8]); left > 0; --left) {
            bool moved = false; for (int i = 0; i < 3; ++i) { moved = moved || dot(m.p + m.t * m.d, walls[i]) < 0; bendMirror(m, walls[i], 0, 1); }
            if (!moved) break;
        }
        m.p = float3(c * m.p.x + s * m.p.z, m.p.y, -s * m.p.x + c * m.p.z); m.d = float3(c * m.d.x + s * m.d.z, m.d.y, -s * m.d.x + c * m.d.z);
        bendBack(m, p, d, v[9]); return m;
    }
    // A solid repeat behind a chain of them, solved one straight piece at a time. (folded_solve) Pieces that
    // stay further from the shape than its container are passed together. (folded_skip)
    // `BEND` runs the chain; words as for a formula, and `shape` are the repeat's own.
    #define FOLDED(NAME, BEND, OUTSIDE, words, shape, ...) \\
    static SolvedHit NAME(float3 o, float3 rd, float from, float limit, constant Arena& a) { \\
        constant float* w = words; constant float* v = shape; const SolvedHit nothing = { 1e9f, float3(0) }; \\
        const float3 p = placed(float4(o, 1), w), d = placed(float4(rd, 0), w); \\
        const float3 e = d * w[12]; const float2 whole = inBall(Vec<3>{{ p.x, p.y, p.z }}, Vec<3>{{ e.x, e.y, e.z }}, w[13]) * w[12]; \\
        if (whole.x > whole.y) return nothing; \\
        limit = min(limit, whole.y); float t = max(from, whole.x); \\
        for (int i = 0; i < 400 && t < limit; ++i) { \\
            Bent m = { p, d, t + 1e-5f * max(t, 1.0f), 1.0f, limit }; BEND \\
            const float3 q = m.p + t * m.d; const float skip = t + max((OUTSIDE) / m.s * w[12], 0.0f), end = m.end; \\
            if (skip < end) { \\
                const float size = length(m.d); \\
                SolvedHit h = __VA_ARGS__(m.p, m.d / size, end * size, v, t * size); \\
                if (h.t < 1e9f) { \\
                    h.t /= size; \\
                    /* The three directions of the picture, through the same piece. Where the ray came in inside the shape, the cut shows. */ \\
                    const bool cut = i == 0 && whole.x > from && h.t <= t; const float3 at = p + min(h.t, max(t, h.t - 1e-5f * max(h.t, 1.0f))) * d, n = h.normal; \\
                    for (int k = 0; k < 3; ++k) { float3 e = 0; e[k] = 1; m = { at, placed(float4(e, 0), w), 0.0f, 1.0f, 1e9f }; if (cut) { h.normal[k] = dot(m.d, at); continue; } BEND h.normal[k] = dot(m.d, n); } \\
                    h.normal = normalize(h.normal); return h; \\
                } \\
            } \\
            t = max(end, skip); \\
        } \\
        return nothing; \\
    }
    """

    static let geometryPasses = """
    // Behind mirrors a ray is straight up to the next one it meets. It is reflected there, not at every step, and crosses each
    // mirror at most once. (folded_piece, side_kept, crossings_le) A step may pass mirrors: none of them brings two points
    // further apart. (mirrored_step)
    #if BEHIND_MIRRORS
    struct Piece { float3 at, way; float end; };
    static float3 along(thread Piece& m, float3 o, float3 d, float t, constant Frame& f) {
        if (t >= m.end) {
            const float3 from = o - f.mirrorsAt.xyz, a = f.mirrorA.xyz, b = f.mirrorB.xyz; float3 p = from, w = d;
            for (int i = int(f.mirrorsAt.w); i > 0; --i) {
                const float2 side = float2(dot(p, a) + t * dot(w, a), dot(p, b) + t * dot(w, b));
                if (side.x >= 0 && side.y >= 0) break;
                const float3 n = side.x < 0 ? a : b; p -= 2.0f * dot(p, n) * n; w -= 2.0f * dot(w, n) * n;
            }
            const float2 at = float2(dot(p, a), dot(p, b)), way = float2(dot(w, a), dot(w, b));
            m.end = min(way.x < 0 ? -at.x / way.x : 1e9f, way.y < 0 ? -at.y / way.y : 1e9f);
            m.at = o + f.mirrorA.w * (p - from); m.way = d + f.mirrorA.w * (w - d);
        }
        return m.at + t * m.way;
    }
    #define ALONG(M, O, D, T) along(M, O, D, T, f)
    #define PIECE(M) Piece M; M.end = -1.0f;
    #define SEEN(P) mirrored(P, f)
    #define WAY(M, D) M.way
    #else
    #define ALONG(M, O, D, T) ((O) + (T) * (D))
    #define PIECE(M)
    #define SEEN(P) (P)
    #define WAY(M, D) (D)
    #endif
    struct Pass { uint block, parent; };
    // How much further than its distance a ray steps where it can tell that it went too far.
    constant float kLonger = 1.2f;
    // For an atmosphere that asks how close a ray passed to surfaces: each step nearer than this, in the shape's own size,
    // counts for as much as it is nearer. A step is as long as the shape is near, so this adds up the way itself, however it was
    // cut into steps. Steps that all but touch count by their length too, but no more of them for finer pixels. A ray that
    // grazes something and escapes keeps all it counted, or the halo would come loose from the edge. One that lands keeps only
    // what it counted before it first touched anything: the app ends such a ray there, and thin shapes would drown otherwise.
    // Touching fades in, and so does the last step before a landing, by how much of it the ray needed. Where one more step
    // begins to be taken it then adds nothing yet. Counted whole, it drew that line on the surface as a band.
    // A block of rays must stop before any of its rays could begin to count.
    // `SHARED`: a block counts along its own middle ray instead, and hands the count down with its depth, so it can go as far
    // as in a scene that counts nothing. The count of a ray then differs by what the gap to that middle ray is worth: a look,
    // never a hit. `SHARED` is 2 where only steps are counted: a block then stops early as well, and hands down how many steps its
    // rays would have taken so far. 3 goes on and counts both. Steps count in parts, so neither blocks nor the last step before a landing show.
    // `WORDS` is how many numbers a block hands down: its depth, and then the counts.
    #if PASSING
    constant float kNear = 0.04f, kPixels = 3.0f;
    #endif
    #if PASSING
    // How much of what is this far off still counts, as if seen through a fog that begins a little way out.
    static float seen(float t, constant Frame& f) { return min(exp(f.nearnessClear - 2.0f * t * f.nearnessFade), 1.0f); }
    #endif
    #if PASSING && !(SHARED & 1)
    #define NEARNESS(USUAL, GAP) max(USUAL, kNear * f.unit + (GAP))
    #else
    #define NEARNESS(USUAL, GAP) (USUAL)
    #endif
    #if PASSING && SHARED == 3
    #define WORDS 3
    #elif PASSING && SHARED
    #define WORDS 2
    #else
    #define WORDS 1
    #endif
    #if PASSING && (SHARED & 1)
    // The counts of the block that `id` lies in, mixed smoothly with those of its neighbours that are clear about as far, or blocks would show in them.
    // `owed` is how much further this one is clear than they are together: the next step counts it too.
    static float2 handed(device const float* in, uint2 id, uint block, constant Pass& pass, constant Frame& f, float t, thread float& owed) {
        const int2 size = int2((f.size + pass.parent - 1) / pass.parent); const float2 at = (float2(id) + 0.5f) * float(block) / float(pass.parent) - 0.5f, w = fract(at); const int2 first = int2(floor(at));
        float3 sum = 0; float all = 0;
        for (int i = 0; i < 4; ++i) {
            const int2 to = int2(i & 1, i >> 1), q = clamp(first + to, int2(0), size - 1); device const float* there = in + WORDS * (q.y * size.x + q.x); const float2 s = select(1.0f - w, w, to == 1);
            const float share = s.x * s.y * max(1.0f - abs(there[0] - t) / (0.1f * t + 1e-6f), 0.0f); sum += share * float3(there[1], there[WORDS - 1], there[0]); all += share;
        }
        sum /= max(all, 1e-6f); owed = t - sum.z; return sum.xy;
    }
    #endif
    // Shared rays: how far a whole block of pixels is clear. (Clear.of_neighbour)
    kernel void blocks(constant Frame& f [[buffer(0)]], constant Arena& a [[buffer(1)]], constant Pass& pass [[buffer(2)]],
                       device const float* in [[buffer(3)]], device float* out [[buffer(4)]], constant float* edges [[buffer(6)]], uint2 id [[thread_position_in_grid]]) {
        float t = 0;
    #if PASSING && (SHARED & 1)
        float2 passing = 0; float owed = 0;
    #elif PASSING && SHARED
        float passing = 0;
    #endif
        if (pass.parent) {
            uint2 q = id * pass.block / pass.parent; const uint k = WORDS * (q.y * ((f.size.x + pass.parent - 1) / pass.parent) + q.x); t = in[k];
    #if PASSING && (SHARED & 1)
            passing = handed(in, id, pass.block, pass, f, t, owed);
    #elif PASSING && SHARED
            passing = in[k + 1];
    #endif
        }
        const Aim look = aim(id, pass.block, f, edges); const float3 rd = look.rd; const float spread = look.spread;
        PIECE(piece)
        for (int i = 0; i < 300 && t < f.far; ++i) {
            float e = marchBlocks(ALONG(piece, f.eye.xyz, rd, t), f, a, kClears), gap = spread * t;
            if (e < NEARNESS(3.0f * gap, gap)) break;
    #if PASSING && SHARED
            // As a single ray counts, for the share of its step that this shorter one is.
    #if SHARED == 2
            passing += min(e - gap, f.far - t) / e;
    #else
            const float touch = max(0.0008f * t + 0.0005f * f.unit, kPixels * look.pixel / float(pass.block) * t);
            passing += (min(e - gap, f.far - t) + clamp(owed, -e, e)) / e * min(e / touch, 1.0f) * float2(max(kNear - e / f.unit, 0.0f) * seen(t, f), 1.0f); owed = 0;
    #endif
    #endif
            t += e - gap;
        }
        const uint k = WORDS * (id.y * ((f.size.x + pass.block - 1) / pass.block) + id.x); out[k] = t;
    #if PASSING && (SHARED & 1)
        out[k + WORDS - 1] = passing.y; out[k + 1] = passing.x;
    #elif PASSING && SHARED
        out[k + 1] = passing;
    #endif
    }
    // Shared shadow rays: the same from the light. Its rays run side by side, so a block keeps one
    // width at every depth (light_block). `out` is how deep each cell is clear, from the light's side
    // of the ball that holds every marched node. The camera plays no part, but where a formula takes more iterations nearer the eye, so it is reused:
    // room cleared around the viewer is left out, which only makes it more careful. (clearing_adds)
    kernel void lightBlocks(constant Frame& f [[buffer(0)]], constant Arena& a [[buffer(1)]], constant Pass& pass [[buffer(2)]],
                            device const float* in [[buffer(3)]], device float* out [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
        const uint wide = f.lightCells / pass.block; const float radius = f.marched.w, cell = 2.0f * radius / float(wide), spread = 0.7072f * cell;
        float t = 0;
        if (pass.parent) { uint2 q = id * pass.block / pass.parent; t = in[q.y * (f.lightCells / pass.parent) + q.x]; }
        const float2 at = (float2(id) + 0.5f) * cell - radius;
        const float3 o = f.marched.xyz + at.x * f.lightRight.xyz + at.y * f.lightUp.xyz + radius * f.light.xyz;
        for (int i = 0; i < 300 && t < 2.0f * radius; ++i) {
            float e = marchBlocks(o - t * f.light.xyz, f, a, false);
            if (e < 3.0f * spread) break;
            t += e - spread;
        }
        out[id.y * wide + id.x] = t;
    }
    // How far a shadow ray from `p` has to go before the light has cleared the rest. (Clear.meets_light)
    static float shadowLength(float3 p, constant Frame& f, device const float* cleared) {
        const float3 q = p - f.marched.xyz; const float radius = f.marched.w, height = dot(q, f.light.xyz);
        const float2 at = float2(dot(q, f.lightRight.xyz), dot(q, f.lightUp.xyz));
        if (length_squared(at) > radius * radius) return 0;   // passes beside everything marched
        float t = 0;
        if (f.lightCells) {
            uint2 c = min(uint2((at + radius) * (float(f.lightCells) / (2.0f * radius))), f.lightCells - 1);
            t = cleared[c.y * f.lightCells + c.x];
        }
        return radius - t - height;
    }
    static float3 slope(float3 p, float e, constant Frame& f, constant Arena& a) {
        int o; float tear; const float2 k = float2(1, -1);
        float3 g = k.xyy * marchAll(SEEN(p + k.xyy * e), f, a, o, tear) + k.yyx * marchAll(SEEN(p + k.yyx * e), f, a, o, tear)
                 + k.yxy * marchAll(SEEN(p + k.yxy * e), f, a, o, tear) + k.xxx * marchAll(SEEN(p + k.xxx * e), f, a, o, tear);
        // The wall of the cleared room, cut through solid shape, is where the soft edge only just reaches zero: the distance
        // hardly changes there, so what slope it has is noise. What is missing of it comes from the wall, which faces the viewer.
        if (kClears && f.clearing.w > 0.001f) {
            const float3 v = SEEN(p) - f.viewer.xyz; const float fade = f.clearing.z, r = f.clearing.x, shape = f.clearing.y, wall = solidEdge(v, r, shape);
            const float on = saturate((fade - wall) / max(0.2f * fade, 4.0f * e)); g /= 4.0f * e * f.step;
            if (on > 0) g -= on * (1.0f - saturate(length(g))) * normalize(float3(solidEdge(SEEN(p + float3(e, 0, 0)) - f.viewer.xyz, r, shape), solidEdge(SEEN(p + float3(0, e, 0)) - f.viewer.xyz, r, shape), solidEdge(SEEN(p + float3(0, 0, e)) - f.viewer.xyz, r, shape)) - wall + 1e-12f);
        }
        return normalize(g);
    }
    // How far from the eye the clearing changes anything. `viewer.w` is how far the eye is from the viewer's own middle.
    static float clearedReach(constant Frame& f) { return f.clearing.x * (f.clearing.y > 0 ? 1.7320509f : 1.0f) + 2.0f * f.clearing.z + f.viewer.w; }
    // Room cleared around the viewer has a soft edge, which only a distance can draw. Past it the shape is as
    // it was. So where shapes lie behind folds, everything is marched up to there first, and solved from there
    // on. A pass of its own: few rays need it, and inside the geometry pass it slows them all.
    kernel void nearby(constant Frame& f [[buffer(0)]], constant Arena& a [[buffer(1)]], constant Pass& pass [[buffer(2)]],
                       device const float* in [[buffer(3)]], device Record* out [[buffer(4)]], constant float* edges [[buffer(6)]], PIXEL) {
        PICK float t = 0; if (pass.parent) { uint2 q = id / pass.parent; t = in[WORDS * (q.y * ((f.size.x + pass.parent - 1) / pass.parent) + q.x)]; }
        const Aim look = aim(id, 1, f, edges); const float3 eye = f.eye.xyz, rd = look.rd; const float pixel = look.pixel, stop = min(f.far, clearedReach(f)); Record r = { -1.0f, 0, kNothing, 0 }; int who = -1;
        for (int i = 0; i < int(f.steps) && t < stop; ++i) {
            float tear = 1e9f, e = marchAll(eye + t * rd, f, a, who, tear);
            if (e < f.hitSize * pixel * t * f.step) { r = { t, packNormal(slope(eye + t * rd, 0.5f * pixel * t, f, a)), uint(who), 0 }; break; }
            t += kTears ? min(e, tear + 0.25f * pixel * t + 1e-5f) : e;
        }
        out[id.y * f.size.x + id.x] = r;
    }
    #if SIGNED
    // Where each ray lands on a shape whose distance has a sign: steps go further than the distance, and back when one ends
    // inside. 64 threads share 32 by 32 pixels, and one that is done takes the next pixel, so none waits for the longest ray.
    kernel void landings(constant Frame& f [[buffer(0)]], constant Arena& a [[buffer(1)]], constant Pass& pass [[buffer(2)]], device const float* in [[buffer(3)]], device Record* out [[buffer(4)]], constant float* edges [[buffer(6)]],
    #if PASSING
                         device half2* passed [[buffer(7)]],
    #endif
                         threadgroup atomic_uint& next [[threadgroup(0)]], uint2 tile [[threadgroup_position_in_grid]], uint thread_id [[thread_index_in_threadgroup]]) {
        if (thread_id == 0) atomic_store_explicit(&next, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float3 eye = f.eye.xyz; float3 rd = 0; float t = 0, outside = 0, inside = 0, pixel = 0; uint at = 0; int left = 0;   // `left`: steps, 0 for no ray
    #if PASSING
        float passing = 0, before = 0, last = 0, over = 1, taken = 0, step = 0, owed = 0;
    #endif
        for (;;) {
            if (left == 0) {
                const uint i = atomic_fetch_add_explicit(&next, 1u, memory_order_relaxed); if (i >= 1024) break;
                const uint b = i >> 6; const uint2 id = 32 * tile + 8 * uint2(b & 3, b >> 2) + uint2(i & 7, (i >> 3) & 7); if (any(id >= f.size)) continue;
                const Aim look = aim(id, 1, f, edges); rd = look.rd; pixel = look.pixel; at = id.y * f.size.x + id.x; t = 0; outside = inside = -1; left = int(f.steps);
    #if PASSING
                passing = before = last = taken = step = owed = 0; over = 1;
    #endif
                if (pass.parent) {
                    const uint2 q = id / pass.parent; const uint k = WORDS * (q.y * ((f.size.x + pass.parent - 1) / pass.parent) + q.x); t = in[k];
    #if PASSING && SHARED == 2
                    taken = in[k + 1];
    #elif PASSING && SHARED
                    const float2 counts = handed(in, id, 1, pass, f, t, owed); passing = before = counts.x; taken = counts.y;
    #endif
                }
            }
            int who; float tear = 1e9f; const float e = marchRest(eye + t * rd, f, a, who, tear);
            bool landed = false, missed = false;
            if (e < 0) {
    #if PASSING
                if (inside < 0) { const float spare = -e / (over - e); before -= last * spare; taken -= step * spare; }
    #endif
                inside = t; landed = outside < 0;
            } else {
                outside = t;
                if (inside < 0) {
    #if PASSING
                    const float near = 0.0008f * t, touch = max(near + 0.0005f * f.unit, kPixels * pixel * t), counted = kLonger * max(kNear - e / f.unit, 0.0f) * seen(t, f);
                    last = counted * clamp(1.5f * e / max(near, 1e-9f) - 1.0f, 0.0f, 1.0f); over = e;
                    passing += counted * min(e / touch, 1.0f); before += last; step = kLonger * min(e / touch, 1.0f); taken += step * min((f.far - t) / e, 1.0f);
    #if SHARED & 1
                    { const float more = clamp(owed / e, -1.0f, 1.0f); passing += more * counted * min(e / touch, 1.0f); before += more * last; taken += more * step; owed = 0; }
    #endif
    #endif
                    t += max(kLonger * e, 0.1f * pixel * t); missed = t >= f.far || --left == 0;
                }
            }
            if (inside >= 0 && !landed) { landed = inside - outside <= 0.5f * pixel * inside; t = 0.5f * (inside + outside); }
            if (!landed && !missed) continue;
            out[at].t = landed ? inside : -1.0f; left = 0;
    #if PASSING
            passed[at] = half2(half(0.25f * (landed ? before : passing)), half(min(taken / f.countedSteps, 1.0f)));
    #endif
        }
    }
    #endif
    """

    /// One step of a ray, written out in the loops that take it: as a function it made every marched shape a third to a half slower.
    static let step = """
                    float tear = 1e9f, e = marchRest(ALONG(piece, eye, rd, t), f, a, who, tear);
    #if RELAXED
                    // The last step was longer than the way that was known to be clear. Where the clear ways before and after it do not meet, something
                    // may lie between: the ray goes back to where a plain step ends, and takes back what it counted beyond. (Clear.union)
                    if (moved > bound + e) {
                        t += bound - moved;
                        moved = bound; slant = -1.0f; continue;
                    }
    #endif
    #if STEPPED
                    const float cone = f.stepping.w * t, near_e = f.stepping.y + f.stepping.z * t, touching = max(near_e, cone);
    #else
                    const float touching = f.hitSize * pixel * t * f.step;
    #endif
    #if RELAXED && PASSING
                    if (moved > 0) { COUNT_WAY(e, touching) }
    #endif
                    if (e < touching) {
    #if PASSING && !RELAXED
                        const float spare = (touching - e) / (over + touching - e); before -= last * spare; taken -= step * spare;
    #endif
    #if !STEPPED
                        // A ray stops anywhere within the hit distance, depending on where its block let it start, and colours that
                        // change with depth showed that as squares. So it goes back to where it came within it.
                        if (moved > 0) t -= moved * (touching - e) / (outside + touching - e);
    #endif
                        landed = true; break;
                    }
    #if RELAXED
                    // As far as a plane in the direction the distance has changed so far would allow.
                    if (moved > 0) slant = mix(slant, clamp((e - bound) / moved, -1.0f, 0.8f), 0.6f);
                    const float longer = e < RELAXED_NEAR * touching ? 1.0f : min(2.0f / (1.0f - slant), RELAXED_MOST);
    #endif
    #if PASSING && !RELAXED
                    const float near = 0.0008f * t, touch = max(near + 0.0005f * f.unit, kPixels * pixel * t), counted = max(kNear - e / f.unit, 0.0f) * seen(t, f);
                    last = counted * clamp(1.5f * e / max(near, 1e-9f) - 1.0f, 0.0f, 1.0f); over = e - touching; step = min(e / touch, 1.0f);
                    passing += counted * step; before += last; taken += step * min((f.far - t) / e, 1.0f);
    #if SHARED & 1
                    { const float more = clamp(owed / e, -1.0f, 1.0f); passing += more * counted * step; before += more * last; taken += more * step; owed = 0; }
    #endif
    #endif
    #if STEPPED
                    // On the way to a wide hit the steps shorten, so that none passes through it. Then to the next jump, and just across.
                    const float move = cone < near_e || (came > 0 && e >= before_e) ? e : min(e, 2.0f * e - 1.8f * touching);
                    const float jump = nextJump(ALONG(piece, eye, rd, t), WAY(piece, rd), a); before_e = e;
                    if (move >= jump) { t += jump; t += 2e-6f * max(t, length(eye)); came = 0; } else { t += move; came = move; }
    #elif RELAXED
                    outside = e - touching; bound = e; moved = longer * e; t += moved;
    #else
                    const float on = kTears ? min(e, tear + 0.25f * pixel * t + 1e-5f) : e;   // to the tear, and just across (step_to_cut)
                    outside = e - touching; moved = on < e ? 0.0f : on; t += on;   // what lies across a tear says nothing of this side
    #endif

    """

    /// The ray pass. With `waits` a ray takes no more steps than its round allows; what is not there yet is packed with others like it, and
    /// `resumes` goes on with those. A group of threads takes as long as its longest ray, so this keeps short and long ones apart.
    static func geometry(_ name: String = "geometry", waits: Bool = false, resumes: Bool = false) -> String { """
    kernel void \(name)(constant Frame& f [[buffer(0)]], constant Arena& a [[buffer(1)]], constant Pass& pass [[buffer(2)]],
                         device const float* in [[buffer(3)]], device Record* out [[buffer(4)]],
                         device const float* cleared [[buffer(5)]], constant float* edges [[buffer(6)]],
    #if PASSING
                         device half2* passed [[buffer(7)]],
    #endif
                         \(waits ? "ROUND, " : "")\(resumes ? "uint2 at [[thread_position_in_grid]]" : "PIXEL")) {
        \(resumes ? "if (at.x >= atomic_load_explicit(heads + 4 * round.x + 3, memory_order_relaxed)) return; const Waiting left = from[at.x]; const uint2 id = uint2(left.id & 0xffff, left.id >> 16);" : "PICK")
    #if PASSING
        float passing = 0, before = 0, last = 0, over = 1, taken = 0, step = 0;
    #if SHARED & 1
        float owed = 0;
    #endif
    #endif
        const Aim look = aim(id, 1, f, edges); const float3 eye = f.eye.xyz, rd = look.rd, light = f.light.xyz; const float pixel = look.pixel;
        int owner; SolvedHit hit = solveAll(eye, rd, a, owner);
    \(waits ? "        bool waits = false; float left_t = 0, left_outside = 0, left_moved = 0;\n" : "")        if (kFolds || kMarches) {
            float t = 0; bool landed = false;
    \(resumes ? "            t = left.t;\n    #if PASSING\n            passing = left.passing; before = left.before; last = left.last; over = left.over; taken = left.taken; step = left.step;\n    #endif\n" : "")            if (\(resumes ? "false" : "pass.parent")) {
                uint2 q = id / pass.parent; const uint k = WORDS * (q.y * ((f.size.x + pass.parent - 1) / pass.parent) + q.x); t = in[k];
    #if PASSING && SHARED == 2
                taken = in[k + 1];
    #elif PASSING && SHARED
                const float2 counts = handed(in, id, 1, pass, f, t, owed); passing = before = counts.x; taken = counts.y;
    #endif
            }
            if (kFolds && kClears) {   // what `nearby` found
                const Record near = out[id.y * f.size.x + id.x]; t = max(t, clearedReach(f));
                if (near.owner != kNothing && near.t < hit.t) { landed = true; hit.t = near.t; hit.normal = unpackNormal(near.normal); owner = int(near.owner); }
            }
            if (kFolds && !landed) solveFolded(eye, rd, t, min(hit.t, f.far), a, hit, owner);
            // A solved hit caps the march. (Clear.union) This loop stays written out here: as a function shared with
            // `nearby` it made every marched shape a third to a half slower.
            if (kMarches && !landed) {
                const float stop = min(hit.t, f.far); int who = -1; PIECE(piece)
    #if SIGNED
                // `landings` marched already.
                who = 0; t = out[id.y * f.size.x + id.x].t; landed = t >= 0; (void)stop;
    #else
    #if STEPPED
                t = max(t, f.stepping.x); float before_e = \(resumes ? "left.outside" : "0"), came = \(resumes ? "left.moved" : "0");
    #else
                // How far outside the hit distance the ray was one step ago, and how long that step was.
                float outside = \(resumes ? "left.outside" : "0"), moved = \(resumes ? "left.moved" : "0");
    #endif
                for (int i = \(waits ? "int(round.y); i < min(int(round.z), int(f.steps))" : "0; i < int(f.steps)") && t < stop; ++i) {
    \(step)                }
    \(waits ? """
                if (!landed && t < stop && round.z < f.steps) {
                    waits = true; left_t = t;
    #if STEPPED
                    left_outside = before_e; left_moved = came;
    #else
                    left_outside = outside; left_moved = moved;
    #endif
                }

    """ : "")    #endif
                if (landed) {
                    hit.t = t; owner = who; const float3 at = eye + t * rd;
    #if FACES && !BEHIND_MIRRORS
                    // Not at the wall of the cleared room, which the formula knows nothing of.
                    if (!kClears || f.clearing.w < 0.001f || solidEdge(at - f.viewer.xyz, f.clearing.x, f.clearing.y) > f.clearing.z + 0.15f) hit.normal = facing(at, t, a); else
    #endif
                    hit.normal = slope(at, 0.5f * pixel * t, f, a);
                }
            }
        }
    \(waits ? """
        // Those that are not there yet are packed into full groups for the next round.
        const uint many = simd_sum(uint(waits)), mine = simd_prefix_exclusive_sum(uint(waits));
        if (many > 0) {
            uint start = 0; if (simd_is_first()) { start = atomic_fetch_add_explicit(heads + 4 * round.x + 7, many, memory_order_relaxed); atomic_fetch_max_explicit(heads + 4 * round.x + 4, (start + many + 63) / 64, memory_order_relaxed); }
            start = simd_broadcast_first(start);
    #if PASSING
            if (waits) { next[start + mine] = { id.x | id.y << 16, left_t, left_outside, left_moved, passing, before, last, over, taken, step }; return; }
    #else
            if (waits) { next[start + mine] = { id.x | id.y << 16, left_t, left_outside, left_moved }; return; }
    #endif
        }

    """ : "")        Record r = { -1.0f, 0, kNothing, 0 };
        if (owner >= 0) {
            r.t = hit.t; r.owner = uint(owner); r.normal = packNormal(hit.normal);
            r.light = max(dot(hit.normal, light), 0.0f);
            if (r.light > 0 && f.shadows) {
                const float lift = 1.5f * pixel * hit.t; const float3 p = eye + hit.t * rd + lift * hit.normal;
                if (occludedBySolved(p, light, a)) r.light = 0;
                else if (kFolds || kMarches) {
                    // Shapes behind folds too: a shadow ray only asks whether, not where, and marching answers that sooner.
                    const float stop = shadowLength(p, f, cleared);
                    float t = lift; int who; PIECE(way)
                    for (int i = 0; i < 160 && t < stop; ++i) { float tear = 1e9f, e = marchAll(ALONG(way, p, light, t), f, a, who, tear); if (e < 0.25f * lift * f.step) { r.light = 0; break; } t += kTears ? min(e, tear + 0.25f * lift) : e; }
                }
            }
        }
        out[id.y * f.size.x + id.x] = r;
    #if PASSING && !SIGNED
        passed[id.y * f.size.x + id.x] = half2(half(0.25f * (owner < 0 ? passing : before)), half(min(taken / f.countedSteps, 1.0f)));
    #endif
    }
    """ }
    /// The ray pass for a SIMD group that never waits. It is given `kRays` rays, and a lane whose ray is done takes the next of them at once, so
    /// lanes idle only while the last few finish. What follows a hit is a pass of its own, over full groups of neighbours.
    static let refilling = """
    constant uint kRays = RAYS;
    // What plain steps would have counted on the way that a longer one went, `moved` from where `bound` was clear to where `E` is. The clear way
    // changes evenly along it, so plain steps shrink or grow by one ratio, and there are as many as that takes. Up to where the ray touches.
    #define COUNT_WAY(E, TOUCHING) const float m = clamp(((E) - bound) / moved, -0.98f, 4.0f), gone = ((E) < (TOUCHING) ? moved * (bound - (TOUCHING)) / max(bound - (E), 1e-12f) : moved) + clamp(owed, -bound, bound); \\
        const float many = abs(m) < 1e-3f ? gone / bound : log(max(1.0f + m * gone / bound, 1e-6f)) / log(1.0f + m), at = t - moved, near = 0.0008f * at, part = min(bound / max(near + 0.0005f * f.unit, kPixels * pixel * at), 1.0f), amount = max(kNear * many - gone / f.unit, 0.0f) * seen(at, f); \\
        passing += amount * part; before += amount * clamp(1.5f * bound / max(near, 1e-9f) - 1.0f, 0.0f, 1.0f); taken += many * part; owed = 0;
    kernel void blanked(device uint* list [[buffer(0)]]) { list[0] = 0; list[1] = 1; list[2] = 1; list[3] = 0; }
    static void put(device atomic_uint* list, device uint* ids, bool wants, uint2 id) {
        const uint all = simd_sum(uint(wants)), mine = simd_prefix_exclusive_sum(uint(wants)); if (all == 0) return; uint start = 0;
        if (simd_is_first()) { start = atomic_fetch_add_explicit(list + 3, all, memory_order_relaxed); atomic_fetch_max_explicit(list, (start + all + 63) / 64, memory_order_relaxed); }
        start = simd_broadcast_first(start); if (wants) ids[4 + start + mine] = id.x | id.y << 16;
    }
    kernel void chunks(device const uint* list [[buffer(0)]], device uint* groups [[buffer(1)]]) { groups[0] = (list[3] + kRays - 1) / kRays; groups[1] = 1; groups[2] = 1; }
    kernel void trace(constant Frame& f [[buffer(0)]], constant Arena& a [[buffer(1)]], constant Pass& pass [[buffer(2)]],
                      device const float* in [[buffer(3)]], device Record* out [[buffer(4)]], constant float* edges [[buffer(6)]],
    #if PASSING
                      device half2* passed [[buffer(7)]],
    #endif
    #if ADAPTIVE
                      device const uint* list [[buffer(10)]], constant uint& listed [[buffer(11)]],
    #endif
    #if QUEUED
                      device uint* hits [[buffer(8)]], device atomic_uint* hitHead [[buffer(9)]],
    #endif
    #if SHAREDQUEUE
                      device atomic_uint* line [[buffer(13)]],
    #endif
                      constant uint2& every [[buffer(12)]], uint2 chunk [[threadgroup_position_in_grid]]) {
        const float3 eye = f.eye.xyz; uint taken_rays = 0; bool on = false, more = true;
        uint2 id = 0; float3 rd = 0; float pixel = 0, t = 0, stop = 0; int i = 0, who = -1, solved = -1; float solvedAt = 0; PIECE(piece)
    #if PASSING
        float passing = 0, before = 0, last = 0, over = 1, taken = 0, step = 0, owed = 0;
    #endif
    #if RELAXED
        float bound = 0, slant = 0;
    #endif
    #if STEPPED
        float before_e = 0, came = 0;
    #else
        float outside = 0, moved = 0;
    #endif
        while (true) {
    #if SHAREDQUEUE
            // Every SIMD group takes from one line, a good part of its lanes at a time, so none is left with a few long rays while there is work.
            const uint idle = uint(!on), many = simd_sum(idle);
            if (more && many >= IDLE) {
                uint place = 0; if (simd_is_first()) place = atomic_fetch_add_explicit(line, many, memory_order_relaxed);
                place = simd_broadcast_first(place); const uint mine = place + simd_prefix_exclusive_sum(idle); const uint2 tiles = (f.size + 32 * every.x - 1) / (32 * every.x); uint count = tiles.x * tiles.y * 1024;
    #if ADAPTIVE
                if (listed == 1) count = list[3];
    #endif
                more = place + many < count;
                if (!on && mine < count) {
    #if ADAPTIVE
                    if (listed == 1) { on = true; id = uint2(list[4 + mine] & 0xffff, list[4 + mine] >> 16); } else
    #endif
                    { const uint tile = mine >> 10; id = (32 * uint2(tile % tiles.x, tile / tiles.x) + uint2(mine & 7, mine >> 3 & 3) + uint2(mine >> 5 & 3, mine >> 7 & 7) * uint2(8, 4)) * every.x; on = all(id < f.size); }
    #else
            if (more) {
                const uint idle = uint(!on), mine = taken_rays + simd_prefix_exclusive_sum(idle); taken_rays += simd_sum(idle); more = taken_rays < kRays;
                if (!on && mine < kRays) {
    #if ADAPTIVE
                    if (listed == 1) { const uint at = chunk.x * kRays + mine; on = at < list[3]; if (on) id = uint2(list[4 + at] & 0xffff, list[4 + at] >> 16); } else
    #endif
                    { id = (chunk * uint2(16, every.y) + uint2(mine & 7, mine >> 3 & 3) + uint2(mine >> 5 & 1, mine >> 6 & 3) * uint2(8, 4) + uint2(0, 16 * (mine >> 8))) * every.x; on = all(id < f.size); }
    #endif
                    if (on) {
                        const Aim look = aim(id, 1, f, edges); rd = look.rd; pixel = look.pixel; SolvedHit hit = solveAll(eye, rd, a, solved); solvedAt = hit.t; stop = min(hit.t, f.far); t = 0; i = 0; who = -1;
    #if BEHIND_MIRRORS
                        piece.end = -1.0f;
    #endif
    #if PASSING
                        passing = 0; before = 0; last = 0; over = 1; taken = 0; step = 0; owed = 0;
    #endif
                        if (pass.parent) {
                            uint2 q = id / pass.parent; const uint k = WORDS * (q.y * ((f.size.x + pass.parent - 1) / pass.parent) + q.x); t = in[k];
    #if PASSING && SHARED == 2
                            taken = in[k + 1];
    #elif PASSING && SHARED
                            const float2 counts = handed(in, id, 1, pass, f, t, owed); passing = before = counts.x; taken = counts.y;
    #endif
                        }
    #if STEPPED
                        t = max(t, f.stepping.x); before_e = 0; came = 0;
    #else
                        outside = 0; moved = 0;
    #endif
    #if RELAXED
                        bound = 0; slant = 0;
    #endif
                    }
                }
            }
            if (!simd_any(on)) { if (more) continue; break; }
            if (on) {
                bool landed = false;
                for (int k = 0; k < TURN && i < int(f.steps) && t < stop; ++k, ++i) {
    \(step)
                }
                if (landed || t >= stop || i >= int(f.steps)) {
    #if RELAXED && PASSING
                    if (!landed && moved > 0) { moved = min(moved, max(f.far - t + moved, 0.0f)); if (moved > 0) { COUNT_WAY(bound, 0.0f) } }
    #endif
                    on = false; const int owner = landed ? who : solved;
                    out[id.y * f.size.x + id.x] = { owner < 0 ? -1.0f : landed ? t : solvedAt, landed ? 1u : 0u, uint(owner), 0 };
    #if QUEUED
                    put(hitHead, hits, owner >= 0, id);
    #endif
    #if PASSING
                    passed[id.y * f.size.x + id.x] = half2(half(0.25f * (owner < 0 ? passing : before)), half(min(taken / f.countedSteps, 1.0f)));
    #endif
                }
            }
        }
    }
    // The normal and the shadow of what `trace` found.
    kernel void finish(constant Frame& f [[buffer(0)]], constant Arena& a [[buffer(1)]], device Record* out [[buffer(4)]], device const float* cleared [[buffer(5)]], constant float* edges [[buffer(6)]], PIXEL) {
        PICK Record r = out[id.y * f.size.x + id.x]; if (r.owner == kNothing) return;
        const Aim look = aim(id, 1, f, edges); const float3 eye = f.eye.xyz, rd = look.rd, light = f.light.xyz; const float pixel = look.pixel, t = r.t; const float3 place = eye + t * rd; float3 normal;
        if (r.normal == 0) { int owner; normal = solveAll(eye, rd, a, owner).normal; } else {
    #if FACES && !BEHIND_MIRRORS
            if (!kClears || f.clearing.w < 0.001f || solidEdge(place - f.viewer.xyz, f.clearing.x, f.clearing.y) > f.clearing.z + 0.15f) normal = facing(place, t, a); else
    #endif
            normal = slope(place, 0.5f * pixel * t, f, a);
        }
        r.normal = packNormal(normal); r.light = max(dot(normal, light), 0.0f);
        if (r.light > 0 && f.shadows) {
            const float lift = 1.5f * pixel * t; const float3 p = place + lift * normal;
            if (occludedBySolved(p, light, a)) r.light = 0;
            else {
                const float stop = shadowLength(p, f, cleared); float t = lift; int who; PIECE(way)
                for (int i = 0; i < 160 && t < stop; ++i) { float tear = 1e9f, e = marchAll(ALONG(way, p, light, t), f, a, who, tear); if (e < 0.25f * lift * f.step) { r.light = 0; break; } t += kTears ? min(e, tear + 0.25f * lift) : e; }
            }
        }
        out[id.y * f.size.x + id.x] = r;
    }
    """
    /// The second eye sees nearly what the first one saw. For each of its pixels this looks up the first eye's surface where the ray meets it.
    /// It is only taken where the shared rays of this eye are clear nearly up to there, so nothing can stand in front that the other eye
    /// did not see, and where the pixels around it lie on one plane. What agrees in colour too is mixed from those pixels. The others keep the depth
    /// and get their own normal and shade; what fails goes on the list to be traced.
    static let borrowing = """
    static uint2 lookUp(float2 to, constant Frame& g, constant float* edges, constant float* inverse, thread float2& part) {
        constant float* rows = edges + g.size.x + 1; const float2 first = float2(edges[0], rows[0]), last = float2(edges[g.size.x], rows[g.size.y]), share = (to - first) / (last - first);
        if (any(share <= 0.0f) || any(share >= 1.0f)) return uint2(0xffffffff);
        const uint2 at = uint2(share * float(INVERSE)); int x = int(inverse[at.x]), y = int(inverse[INVERSE + at.y]);
        for (int k = 0; k < 3; ++k) { x += share.x * (last.x - first.x) + first.x >= edges[x + 1] ? 1 : 0; y += (rows[y + 1] - to.y) * (last.y - first.y) <= 0 ? 1 : 0; x = min(x, int(g.size.x) - 1); y = min(y, int(g.size.y) - 1); }
        part = float2((to.x - edges[x]) / (edges[x + 1] - edges[x]), (to.y - rows[y]) / (rows[y + 1] - rows[y])); return uint2(x, y);
    }
    kernel void borrow(constant Frame& f [[buffer(0)]], constant Pass& pass [[buffer(2)]], device const float* in [[buffer(3)]], device Record* out [[buffer(4)]], constant float* edges [[buffer(6)]],
    #if PASSING
                       device half2* passed [[buffer(7)]], device const half2* theirPassed [[buffer(8)]], device const float* theirBlocks [[buffer(9)]],
    #endif
                       constant Frame& g [[buffer(12)]], constant float* theirEdges [[buffer(13)]], constant float* inverse [[buffer(14)]], device const Record* theirs [[buffer(15)]], device const uchar4* picture [[buffer(16)]],
                       device const Paint* theirPaint [[buffer(17)]], device Paint* paint [[buffer(18)]], device uint* shadeList [[buffer(19)]], device atomic_uint* shadeHead [[buffer(20)]], device uint* traceList [[buffer(21)]], device atomic_uint* traceHead [[buffer(22)]], PIXEL) {
    #if ADAPTIVE
        const bool there = !listed || at.x < list[3]; const uint2 id = listed ? (there ? uint2(list[4 + at.x] & 0xffff, list[4 + at.x] >> 16) : uint2(0)) : EVERY * at;
    #else
        const bool there = true;
    #endif
        const Aim look = aim(id, 1, f, edges); const float3 rd = look.rd, eye = f.eye.xyz; const uint2 block = id / pass.parent; const uint k = WORDS * (block.y * ((f.size.x + pass.parent - 1) / pass.parent) + block.x); const float clear = in[k];
        bool found = false, agrees = false; Record r = { -1.0f, 0, kNothing, 0 }; float2 more = 0; uint2 theirPlace = 0;
        if (there && clear >= f.far) { found = agrees = true; } else if (there) {
            float t = clear; uint2 q = 0; float2 part = 0; bool good = true; float3 n = 0; Record s = r; float3 Q = 0; float slant = 0;
            for (int i = 0; i < 3 && good; ++i) {
                const float3 d = eye + t * rd - g.eye.xyz; const float z = dot(d, g.forward.xyz); if (z <= 0) { good = false; break; }
                q = lookUp(float2(dot(d, g.right.xyz), dot(d, g.up.xyz)) / z, g, theirEdges, inverse, part); if (q.x == 0xffffffff) { good = false; break; }
                s = theirs[q.y * g.size.x + q.x]; if (s.owner == kNothing) { good = false; break; }
                Q = g.eye.xyz + s.t * aim(q, 1, g, theirEdges).rd; n = unpackNormal(s.normal); slant = -dot(rd, n); if (slant < 0.08f) { good = false; break; }
                t = -dot(Q - eye, n) / slant;
            }
            const float wide = look.pixel * t;
            if (good && t > 0 && (t - clear) * slant < 12.0f * wide && t > clear - wide) {
                const float3 at = eye + t * rd; if (length_squared(at - Q) * slant * slant < 4.0f * wide * wide) {
                    // The four pixels around the place, on the same shape and on one plane.
                    const float3 d = at - g.eye.xyz; q = lookUp(float2(dot(d, g.right.xyz), dot(d, g.up.xyz)) / dot(d, g.forward.xyz), g, theirEdges, inverse, part);
                    if (q.x != 0xffffffff) {
                        const int2 a = int2(q) + int2(part.x < 0.5f ? -1 : 0, part.y < 0.5f ? -1 : 0); const float2 w = fract(part + 0.5f);
                        if (all(a >= 0) && a.x + 1 < int(g.size.x) && a.y + 1 < int(g.size.y)) {
                            found = true; int4 low = 255, high = 0; float3 normal = 0; half4 orbit = 0; half2 shade = 0; float lit = 0; more = 0;
                            for (int c = 0; c < 4; ++c) {
                                const uint2 to = uint2(a + int2(c & 1, c >> 1)); const uint j = to.y * g.size.x + to.x; const Record o = theirs[j]; if (o.owner != s.owner) { found = false; break; }
                                const float3 away = g.eye.xyz + o.t * aim(to, 1, g, theirEdges).rd - at; if (abs(dot(away, n)) > 0.75f * wide) { found = false; break; }
                                const int4 colour = int4(picture[j]); low = min(low, colour); high = max(high, colour);
                                const float share = (c & 1 ? w.x : 1.0f - w.x) * (c >> 1 ? w.y : 1.0f - w.y); normal += share * unpackNormal(o.normal); lit += share * o.light;
    #if PASSING
                                more += share * float2(theirPassed[j]);
                                // What it counted only says something about this place where its own block came as near.
                                { const uint2 b = to / pass.parent; if ((o.t - theirBlocks[WORDS * (b.y * ((g.size.x + pass.parent - 1) / pass.parent) + b.x)]) * slant > 12.0f * wide) { found = false; break; } }
    #endif
                                if (PALETTE) { const Paint p = theirPaint[j]; orbit += half(share) * p.orbit; shade += half(share) * p.shade; }
                            }
                            if (found) {
                                theirPlace = q; agrees = all(high - low < int(f.agreesWithin)); r = { t, agrees ? packNormal(normal) : 1u, s.owner, lit };
                                if (agrees && PALETTE) paint[id.y * f.size.x + id.x] = { orbit, shade, half2(0) };
                            }
                        }
                    }
                }
            }
        }
        if (found) {
            out[id.y * f.size.x + id.x] = r;
    #if PASSING
            // What the block counted, and what the first eye counted from its own block to the same place.
            float2 counts = 0; float owed = 0, theirsOwed = 0;
    #if SHARED == 2
            counts.y = in[k + 1];
    #elif SHARED
            counts = handed(in, id, 1, pass, f, clear, owed);
    #endif
            if (r.owner != kNothing) {
                const uint2 b = theirPlace / pass.parent; const uint j = WORDS * (b.y * ((g.size.x + pass.parent - 1) / pass.parent) + b.x); more *= float2(4.0f, f.countedSteps);
    #if SHARED == 2
                more.y -= theirBlocks[j + 1];
    #elif SHARED
                more -= handed(theirBlocks, theirPlace, 1, pass, g, theirBlocks[j], theirsOwed);
    #endif
                counts += max(more, 0.0f);
            }
            passed[id.y * f.size.x + id.x] = half2(half(0.25f * counts.x), half(min(counts.y / f.countedSteps, 1.0f)));
    #endif
        }
        put(shadeHead, shadeList, there && !agrees, id); put(traceHead, traceList, there && !found, id);
    }
    """
    static let regrouping = """
    // What a ray needs to go on.
    struct Waiting { uint id; float t, outside, moved;
    #if PASSING
        float passing, before, last, over, taken, step;
    #endif
    };
    // `round`: which one, and its first step and the one after its last. `heads`: for each round the size of its dispatch, and how many rays wait for it.
    #define ROUND constant uint3& round [[buffer(12)]], device const Waiting* from [[buffer(13)]], device Waiting* next [[buffer(14)]], device atomic_uint* heads [[buffer(15)]]
    kernel void noneWait(device uint4* heads [[buffer(15)]], uint i [[thread_position_in_grid]]) { heads[i] = uint4(0, 1, 1, 0); }
    """


    /// A pass of its own, only for scenes with a palette: what the surface under each pixel is coloured by. Three numbers of
    /// the formula's, or of the level of a repeat, and how open the place is.
    static func orbits(_ cases: String, _ solved: String) -> String { """
    // The distance to everything, solved shapes too.
    static float anyDistance(float3 p, constant Frame& f, constant Arena& a) {
        int level = 0, who; float tear; float best = marchAll(SEEN(p), f, a, who, tear); (void)level;
    \(solved)    return best;
    }
    // The distance on a coarse grid, made once a frame for all eyes, in shares of the grid's half width. Good enough for
    // how open a place is and for soft shadows, which are looks. Never for a step of a ray.
    kernel void bake(constant Frame& f [[buffer(0)]], constant Arena& a [[buffer(1)]], texture3d<float, access::write> grid [[texture(0)]], uint3 id [[thread_position_in_grid]]) {
        const float3 p = f.grid.xyz + ((float3(id) + 0.5f) * (2.0f / float(grid.get_width())) - 1.0f) * f.grid.w;
        grid.write(float4(min(anyDistance(p, f, a) / f.grid.w, 100.0f)), id);
    }
    static float softDistance(float3 p, constant Frame& f, constant Arena& a, texture3d<float> grid) {
        if (f.grid.w <= 0) return anyDistance(p, f, a);
        const float3 q = (p - f.grid.xyz) / f.grid.w; if (any(abs(q) > 0.98f)) return anyDistance(p, f, a);
        constexpr sampler smoothly(filter::linear, address::clamp_to_edge); return grid.sample(smoothly, 0.5f * q + 0.5f).x * f.grid.w;
    }
    #if FEWER
    #define SHADE(P) fewerPasses(SEEN(P), f, a)
    #else
    #define SHADE(P) softDistance(P, f, a, grid)
    #endif
    static float3 orbitAt(float3 p, uint node, int passes, constant Frame& f, constant Arena& a) {
        switch (node) {
    \(cases)    default: return float3(1, 0.5f, 0.5f);
        }
    }
    kernel void orbits(constant Frame& f [[buffer(0)]], constant Arena& a [[buffer(1)]], device const Record* records [[buffer(4)]], constant float* edges [[buffer(6)]],
                       device Paint* out [[buffer(7)]], constant uint* levels [[buffer(8)]], texture3d<float> grid [[texture(0)]], PIXEL) {
        PICK const uint i = id.y * f.size.x + id.x; const Record r = records[i]; if (r.owner == kNothing) return;
        const Aim look = aim(id, 1, f, edges); const float3 p = f.eye.xyz + r.t * look.rd, n = unpackNormal(r.normal); const uint node = r.owner & 0xffffff;
        float3 o = float3(1, 0.5f, 0.5f); if (f.passes > 0) o = orbitAt(SEEN(p), node, int(f.passes), f, a);
        // Each level of a repeat has an even share of the gradient, and is coloured by its middle.
        if (levels[node] > 0) o.y = (float(r.owner >> 24) + 0.5f) / float(levels[node]);
        float open = 1;
        if (f.corners > 0) {
            float share = 1;
            for (int k = 0; k < 5; ++k) { const float h = (0.01f + 0.02f * float(k * k)) * f.unit; open -= (h - (k < 2 ? anyDistance(p + h * n, f, a) : softDistance(p + h * n, f, a, grid))) / f.unit * share; share *= 0.7f; }
        }
        // The app's shadow: how near the way to the light comes to anything, from three distances along it. Never quite black.
        float2 shade = 1;
        if (f.spot.w > 0) for (int l = 0; l < 2; ++l) {
            const float3 way = l == 0 ? f.light.xyz : normalize(f.spot.xyz - p); if (dot(way, n) <= 0) continue;
            float t = 0.08f, last = 1e9f, s = f.spot.w > 1.5f ? 0.35f : 1.0f;
            if (s == 1.0f) { for (int k = 0; k < 3 && t <= 4.0f && s > 0.2f; ++k) { const float h = SHADE(p + t * f.unit * way) / f.unit; s = min(s, 10.0f * h / t); t += max(h >= 0.8f * last ? 1.5f * h : h, 0.15f); last = h; } s = max(saturate(s), 0.2f); }
            shade[l] = s;
        }
        out[i] = { half4(half3(o), half(saturate(open))), half2(shade), half2(0) };
    }
    """ }

    /// Between four drawn pixels lie three that are not. Where the four agree those are interpolated, depth too, and elsewhere they
    /// go on the list. A look, not a law: what is thinner than two pixels can lie between four that agree.
    static let interpolation = """
    kernel void emptied(device uint* list [[buffer(0)]]) { list[0] = 0; list[1] = 1; list[2] = 1; list[3] = 0; }
    kernel void interpolate(constant Frame& f [[buffer(0)]], constant Arena& a [[buffer(1)]], constant float* edges [[buffer(6)]], device Record* records [[buffer(3)]], device uchar4* picture [[buffer(4)]], device uint* list [[buffer(10)]],
                     device atomic_uint* counts [[buffer(11)]], device Paint* paint [[buffer(7)]], device const float* clear [[buffer(12)]], constant uint& block [[buffer(13)]], uint2 cell [[thread_position_in_grid]]) {
        const uint w = f.size.x; const uint2 id = 2 * cell; const uint i = id.y * w + id.x, at[3] = { i + 1, i + w, i + w + 1 };
        const bool3 inside = bool3(id.x + 1 < w, id.y + 1 < f.size.y, id.x + 1 < w && id.y + 1 < f.size.y); bool agree = false;
        if (id.x + 2 < w && id.y + 2 < f.size.y) {
            const uint from[4] = { i, i + 2, i + 2 * w, i + 2 * w + 2 }; Record r[4]; int4 c[4], low = 255, high = 0; float near = 1e9f, far = 0; int hits = 0;
            for (int k = 0; k < 4; ++k) {
                r[k] = records[from[k]]; c[k] = int4(picture[from[k]]); low = min(low, c[k]); high = max(high, c[k]);
                if (r[k].owner != kNothing) { ++hits; near = min(near, r[k].t); far = max(far, r[k].t); }
            }
            agree = all(high - low < int(f.agreesWithin)) && (hits == 0 || (hits == 4 && far <= 1.05f * near));
            // Four rays that saw nothing do not say that nothing thin is between them. The ray that the block shares does, when it got all
            // the way. Where it stopped near something, one for these pixels alone goes on for as long as there is room for it. (Clear.of_neighbour)
            if (agree && hits == 0 && block > 0) {
                float t = clear[WORDS * (id.y / block * ((w + block - 1) / block) + id.x / block)];
                if (t < f.far) {
                    const Aim look = aim(cell, 2, f, edges); PIECE(piece)
                    for (int i = 0; i < 100 && t < f.far; ++i) { const float e = marchBlocks(ALONG(piece, f.eye.xyz, look.rd, t), f, a, kClears), gap = look.spread * t; if (e < 1.1f * gap) break; t += e - gap; }
                }
                agree = t >= f.far;
            }
            if (agree) {
                const int4 mixed[3] = { (c[0] + c[1] + 1) / 2, (c[0] + c[2] + 1) / 2, (c[0] + c[1] + c[2] + c[3] + 2) / 4 };
                for (int k = 0; k < 3; ++k) {
                    // What is evenly spaced on the screen is so in 1 / depth.
                    Record m = r[0];
                    if (hits) { const float first = 1.0f / r[0].t; m.t = k < 2 ? 2.0f / (first + 1.0f / r[k + 1].t) : 4.0f / (first + 1.0f / r[1].t + 1.0f / r[2].t + 1.0f / r[3].t); }
                    #if EYES
                    const int parts = k < 2 ? 2 : 4; half4 orbit = 0; half2 shade = 0; float3 n = 0; for (int c = 0; c < parts; ++c) { const int from_c = k == 1 && c == 1 ? 2 : c; if (hits) n += unpackNormal(r[from_c].normal); if (PALETTE) { orbit += paint[from[from_c]].orbit; shade += paint[from[from_c]].shade; } }
                    if (hits) m.normal = packNormal(n); if (PALETTE) paint[at[k]] = { orbit / half(parts), shade / half(parts), half2(0) };
                    #endif
                    records[at[k]] = m; picture[at[k]] = uchar4(mixed[k]);
                }
            }
        }
        // A SIMD group takes its places on the list together, so that neighbours stay neighbours there.
        const uint count = agree ? 0 : uint(inside.x) + uint(inside.y) + uint(inside.z), before = simd_prefix_exclusive_sum(count), all = simd_sum(count);
        uint start = 0; if (simd_is_first() && all) { start = atomic_fetch_add_explicit(counts + 3, all, memory_order_relaxed); atomic_fetch_max_explicit(counts, (start + all + 63) / 64, memory_order_relaxed); }
        uint next = simd_broadcast_first(start) + before + 4;
        if (!agree) for (int k = 0; k < 3; ++k) if (inside[k]) { const uint2 p = id + uint2(k != 1, k != 0); list[next++] = p.y << 16 | p.x; }
    }
    """
    /// The same between rays four pixels apart, for every second pixel. Each is only filled in where one look at the shape says that the surface is there.
    static let settling = """
    kernel void settle(constant Arena& a [[buffer(1)]], constant float* edges [[buffer(6)]], device const float* clear [[buffer(12)]], constant Frame& f [[buffer(0)]], device Record* records [[buffer(3)]], device uchar4* picture [[buffer(4)]], device uint* list [[buffer(10)]],
                     device atomic_uint* counts [[buffer(11)]], device Paint* paint [[buffer(7)]], uint2 cell [[thread_position_in_grid]]) {
        const uint w = f.size.x; const uint2 id = 4 * cell; const uint i = id.y * w + id.x, at[3] = { i + 2, i + 2 * w, i + 2 * w + 2 };
        const bool3 inside = bool3(id.x + 2 < w, id.y + 2 < f.size.y, id.x + 2 < w && id.y + 2 < f.size.y); bool agree = false; bool3 settled = false;
        if (id.x + 4 < w && id.y + 4 < f.size.y) {
            const uint from[4] = { i, i + 4, i + 4 * w, i + 4 * w + 4 }; Record r[4]; int4 c[4], low = 255, high = 0; float near = 1e9f, far = 0; int hits = 0;
            for (int k = 0; k < 4; ++k) {
                r[k] = records[from[k]]; c[k] = int4(picture[from[k]]); low = min(low, c[k]); high = max(high, c[k]);
                if (r[k].owner != kNothing) { ++hits; near = min(near, r[k].t); far = max(far, r[k].t); }
            }
            agree = all(high - low < int(f.agreesWithin)) && (hits == 0 || (hits == 4 && far <= 1.05f * near));
            if (agree) {
                const int4 mixed[3] = { (c[0] + c[1] + 1) / 2, (c[0] + c[2] + 1) / 2, (c[0] + c[1] + c[2] + c[3] + 2) / 4 };
                for (int k = 0; k < 3; ++k) {
                    // What is evenly spaced on the screen is so in 1 / depth.
                    Record m = r[0];
                    if (hits) { const float a = 1.0f / r[0].t; m.t = k < 2 ? 2.0f / (a + 1.0f / r[k + 1].t) : 4.0f / (a + 1.0f / r[1].t + 1.0f / r[2].t + 1.0f / r[3].t); }
                    // Is it there? A ray that lands is as far from the surface as this place must be, neither inside something nor over a gap. Where
                    // nothing was hit, the shared rays must have found nothing either.
                    const uint2 to = id + 2 * uint2(k != 1, k != 0);
                    if (hits) {
                        const Aim look = aim(to, 1, f, edges); int who; float tear = 1e9f; const float touching = f.hitSize * look.pixel * m.t * f.step, e = marchRest(SEEN(f.eye.xyz + m.t * look.rd), f, a, who, tear);
                        settled[k] = who == int(r[0].owner) && e > -0.25f * touching && e < 1.5f * touching;
                    } else settled[k] = clear[WORDS * (to.y / 2 * ((w + 1) / 2) + to.x / 2)] >= f.far;
                    if (!settled[k]) continue;
                    #if EYES
                    const int parts = k < 2 ? 2 : 4; half4 orbit = 0; half2 shade = 0; float3 n = 0; for (int c = 0; c < parts; ++c) { const int from_c = k == 1 && c == 1 ? 2 : c; if (hits) n += unpackNormal(r[from_c].normal); if (PALETTE) { orbit += paint[from[from_c]].orbit; shade += paint[from[from_c]].shade; } }
                    if (hits) m.normal = packNormal(n); if (PALETTE) paint[at[k]] = { orbit / half(parts), shade / half(parts), half2(0) };
                    #endif
                    records[at[k]] = m; picture[at[k]] = uchar4(mixed[k]);
                }
            }
        }
        // A SIMD group takes its places on the list together, so that neighbours stay neighbours there.
        const bool3 wanted = inside && !settled; const uint count = uint(wanted.x) + uint(wanted.y) + uint(wanted.z), before = simd_prefix_exclusive_sum(count), all = simd_sum(count);
        uint start = 0; if (simd_is_first() && all) { start = atomic_fetch_add_explicit(counts + 3, all, memory_order_relaxed); atomic_fetch_max_explicit(counts, (start + all + 63) / 64, memory_order_relaxed); }
        uint next = simd_broadcast_first(start) + before + 4;
        for (int k = 0; k < 3; ++k) if (wanted[k]) { const uint2 p = id + 2 * uint2(k != 1, k != 0); list[next++] = p.y << 16 | p.x; }
    }
    """

    /// The look pass has its own library. It reads the hit record and can never touch geometry.
    static let look = common + """

    // Linear light to sRGB and back.
    static float3 encoded(float3 c) { return select(1.055f * pow(max(c, 1e-6f), 1.0f / 2.4f) - 0.055f, 12.92f * c, c <= 0.0031308f); }
    static float3 decoded(float3 c) { return select(pow((c + 0.055f) / 1.055f, 2.4f), c / 12.92f, c <= 0.04045f); }
    struct Look { float4 sky; float ambient; uint count; float2 pad; };
    static float3 gradientAt(float t, constant float4* stops, int count, float smoothing, bool loops) {
        t = saturate(t); if (count == 1) return stops[0].rgb;
        const float first = stops[0].w, last = stops[count - 1].w; int a = count - 1, b = count - 1; float x = 0;
        if (t < first || t >= last) {
            if (!loops) return t < first ? stops[0].rgb : stops[count - 1].rgb;
            b = 0; const float gap = 1.0f - last + first; x = gap > 0 ? (t >= last ? t - last : t + 1.0f - last) / gap : 0.0f;
        } else for (int i = 0; i < count - 1; ++i) if (t >= stops[i].w && t <= stops[i + 1].w) { a = i; b = i + 1; const float gap = stops[b].w - stops[a].w; x = gap > 0 ? (t - stops[a].w) / gap : 0.0f; break; }
        return mix(stops[a].rgb, stops[b].rgb, mix(x, x * x * (3.0f - 2.0f * x), smoothing));
    }
    AIR_FUNCTIONS
    #if AIR
    #define AIR_TAKEN , float2 passing, constant float4* air
    #define AIR_GIVEN , passing, air
    #define THROUGH_AIR(C) C = throughAir(C, r, rd, passing, f, air);
    #define OVER_GRADE(C) C = overGrade(C, r, rd, passing, f, air);
    #if PASSING
    #define AIR_BUFFERS , constant float4* air [[buffer(8)]], device const half2* passed [[buffer(9)]]
    #define AIR_READ const float2 passing = float2(passed[id.y * f.size.x + id.x]);
    #else
    #define AIR_BUFFERS , constant float4* air [[buffer(8)]]
    #define AIR_READ const float2 passing = 0;
    #endif
    #else
    #define AIR_TAKEN
    #define AIR_GIVEN
    #define THROUGH_AIR(C)
    #define OVER_GRADE(C)
    #define AIR_BUFFERS
    #define AIR_READ
    #endif
    // One pixel the way the app colours it: gradient, sun and spotlight, what lies in between, then the grade. Linear light, 0 to 1.
    static float3 painted(Record r, Paint paint, float3 rd, constant Frame& f, constant float4* v, constant float4* colors AIR_TAKEN) {
        float3 c = 0; const float inverse = v[4].z; const half4 orbit = paint.orbit;
        if (r.owner != kNothing) {
            const float3 n = unpackNormal(r.normal), p = f.eye.xyz + r.t * rd; const int mapping = int(v[0].y); float t = orbit.x;
            if (mapping == 1) t = orbit.y; else if (mapping == 2) t = saturate(r.t * inverse * 0.1f); else if (mapping == 3) t = orbit.z;
            else if (mapping == 4) t = saturate(n.y * 0.5f + 0.5f); else if (mapping == 5) t = mix(float(orbit.x), float(orbit.y), saturate(v[1].z));
            float3 own = gradientAt(fract(t * v[0].z + v[0].w), v + 9, int(v[0].x), v[1].x, v[1].y > 0);
            // A level with a colour of its own takes that in place of the gradient's.
            const float4 whole = colors[r.owner & 0xffffff]; if (whole.w > 0) { const float4 level = colors[uint(whole.w) + (r.owner >> 24)]; if (level.w > 0) own = level.rgb; }
    #if SURFACE
            c = surfaced(own, p, n, rd, paint, f, v, air);
    #else
            const float3 to = (v[3].xyz - p) * inverse; const float far = max(length(to), 1e-6f); const float3 spot = to / far, warm = 1.0f + clamp(v[4].x, -1.0f, 1.0f) * float3(0.25f, 0, -0.45f);
            const float bright = max(dot(spot, n), 0.0f) * pow(far, -2.25f) * 0.25f * v[3].w * float(paint.shade.y), sunny = max(dot(v[2].xyz, n), 0.0f) * v[2].w * float(paint.shade.x) * (r.light > 0 ? 1.0f : 0.0f);
            const float ambient = (0.15f + 0.1f * (n.y * 0.5f + 0.5f)) * mix(1.0f, float(orbit.w), v[1].w);
            c = own * (bright * warm + sunny + ambient);
            const float edge = max(1.0f - saturate(-dot(n, rd)), 0.0f), glance = 0.04f + 0.96f * edge * edge * edge * edge * edge;
            c += 2.0f * glance * (pow(max(dot(n, normalize(spot - rd)), 1e-6f), v[4].y) * bright * warm + pow(max(dot(n, normalize(v[2].xyz - rd)), 1e-6f), v[4].y) * sunny);
    #endif
        }
        THROUGH_AIR(c)
        c = clamp(c, 0.0f, 8.0f);
        if (v[4].w > 0) {   // around the colour wheel
            const float3 y = float3(dot(c, float3(0.299f, 0.587f, 0.114f)), dot(c, float3(0.596f, -0.274f, -0.322f)), dot(c, float3(0.211f, -0.523f, 0.312f)));
            const float i = y.y * v[8].x - y.z * v[8].y, q = y.y * v[8].y + y.z * v[8].x;
            c = mix(c, saturate(float3(y.x + 0.956f * i + 0.621f * q, y.x - 0.272f * i - 0.647f * q, y.x - 1.106f * i + 1.703f * q)), v[4].w);
        }
        c = mix(float3(dot(c, float3(0.2126f, 0.7152f, 0.0722f))), c, v[6].x); c = (c - 0.5f) * v[6].y + 0.5f;
        OVER_GRADE(c)
        if (v[5].w > 1e-3f) {
            const float light = dot(c, float3(0.299f, 0.587f, 0.114f)), from = mix(0.52f, 0.22f, v[5].w);
            float amount = smoothstep(from - 0.18f, from + 0.18f, light) * (0.18f + 1.25f * v[5].w);
    #if PASSING
            if (r.owner != kNothing) amount += smoothstep(0.04f, 0.35f, saturate(passing.x * v[8].w)) * (0.25f + 0.95f * v[5].w);
    #endif
            c += mix(v[5].rgb, saturate(c + 0.08f), 0.35f) * amount;
        }
        c *= 1.0f + v[6].w;
        c = mix(float3(dot(c, float3(0.299f, 0.587f, 0.114f))), c, 1.0f + (1.0f - max(c.r, max(c.g, c.b))) * v[7].x);
        c += v[7].y * (1.0f - c);
        if (abs(v[7].z) > 1e-3f) { const float3 d = c - 0.5f; c = sign(d) * 0.5f * pow(abs(d) * 2.0f, 1.0f / (1.0f + 0.7f * v[7].z)) + 0.5f; }
        if (v[8].z > 1e-3f) {   // darker towards the picture's edges, whose half size is in the `w`s
            const float2 at = saturate(0.5f + 0.5f * float2(dot(rd, f.right.xyz) / f.right.w, dot(rd, f.up.xyz) / f.up.w) / max(dot(rd, f.forward.xyz), 1e-6f)), q = at * (1.0f - at);
            c *= mix(1.0f, 0.5f + 0.5f * pow(max(16.0f * q.x * q.y, 1e-4f), 0.2f), v[8].z);
        }
        c = max(c, 0.0f);
        c = mix(min(c, 1.0f), saturate(c * (2.51f * c + 0.03f) / (c * (2.43f * c + 0.59f) + 0.14f)), v[7].w);
        return saturate(pow(max(c, 1e-4f), v[6].z));
    }
    // How much of a hit is left near the edge of the solid the scene is cut to.
    static float kept(Record r, float3 rd, constant Frame& f) {
        return f.edge.y > 0 && r.owner != kNothing ? 1.0f - smoothstep(-f.edge.y, 0.0f, solidEdge(mirrored(f.eye.xyz + r.t * rd, f) - f.bounds.xyz, f.bounds.w, f.edge.x)) : 1.0f;
    }
    kernel void look(constant Frame& f [[buffer(0)]], constant Look& look [[buffer(1)]], constant float4* colors [[buffer(2)]],
                     device const Record* in [[buffer(3)]], device uchar4* out [[buffer(4)]], constant float* edges [[buffer(6)]],
                     constant float4* palette [[buffer(5)]], device const Paint* orbits [[buffer(7)]] AIR_BUFFERS, PIXEL) {
        PICK
        const Record r = in[id.y * f.size.x + id.x]; AIR_READ
        const float left = kept(r, aim(id, 1, f, edges).rd, f);
        // Where the room behind the scene shows, nothing hit is clear. What glows there is added to the room.
        const uchar alpha = f.edge.w > 0 ? (r.owner == kNothing ? 0 : f.edge.z > 0 ? uchar(255.0f * left + 0.5f) : 255) : 255;
        if (palette[0].x > 0) {
            out[id.y * f.size.x + id.x] = uchar4(uchar3(encoded(left * painted(r, orbits[id.y * f.size.x + id.x], aim(id, 1, f, edges).rd, f, palette, colors AIR_GIVEN)) * 255.0f + 0.5f), alpha); return;
        }
        float3 c = look.sky.rgb * mix(1.15f, 0.6f, saturate(0.5f - aim(id, 1, f, edges).rd.y));
        if (r.owner != kNothing) {
            const float3 n = unpackNormal(r.normal);
            const float4 whole = colors[r.owner & 0xffffff]; const float3 own = whole.w > 0 ? colors[uint(whole.w) + (r.owner >> 24)].rgb : whole.rgb;
            c = own * (look.ambient * (0.65f + 0.35f * n.y) * (0.5f + look.sky.rgb) + (1.0f - look.ambient) * r.light);
        }
        { const float3 rd = aim(id, 1, f, edges).rd; (void)rd; THROUGH_AIR(c) OVER_GRADE(c) }
        out[id.y * f.size.x + id.x] = uchar4(uchar3(encoded(left * saturate(c)) * 255.0f + 0.5f), alpha);
    }
    // Where a ray found nothing the depth is as far as can be but not 0: a headset takes 0 for a pixel nobody drew.
    // Which end is far depends on the projection: 0 on a headset, 1 in many windows.
    // Puts the finished picture on a display that wants colour and depth, pixel for pixel. `depths` turns a distance straight
    // ahead into the display's depth.
    struct Corner { float4 at [[position]]; uint layer [[render_target_array_index]]; };
    struct Shown { float4 color [[color(0)]]; float depth [[depth(any)]]; };
    vertex Corner corner(uint i [[vertex_id]], constant uint& layer [[buffer(0)]]) { return { float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1), layer }; }
    fragment Shown shown(Corner c [[stage_in]], constant Frame& f [[buffer(0)]], constant float2& depths [[buffer(1)]], device const uchar4* picture [[buffer(2)]],
                         device const Record* records [[buffer(3)]], constant float* edges [[buffer(6)]], constant float2& corner [[buffer(7)]], constant uint& decodes [[buffer(8)]],
                         constant float* places [[buffer(9)]], constant uint2& shown [[buffer(10)]]) {
        // `shown` is the display's size where fewer pixels were drawn, and `places` where each of its own falls among them.
        const uint2 at = uint2(c.at.xy - corner); const float2 place = shown.x ? float2(places[min(at.x, shown.x - 1)], places[shown.x + min(at.y, shown.y - 1)]) : float2(at) + 0.5f;
        const uint2 id = min(uint2(place), f.size - 1); const uint i = id.y * f.size.x + id.x; const Record r = records[i];
        const float ahead = r.t * dot(aim(id, 1, f, edges).rd, f.forward.xyz);
        float3 stored = float3(picture[i].rgb) / 255.0f;
        if (shown.x) {   // smoothly between the four nearest
            const float2 q = max(place - 0.5f, 0.0f), w = fract(q); const uint2 a = min(uint2(q), f.size - 1), b = min(a + 1, f.size - 1);
            #define AT(X, Y) float3(picture[(Y) * f.size.x + (X)].rgb)
            stored = mix(mix(AT(a.x, a.y), AT(b.x, a.y), w.x), mix(AT(a.x, b.y), AT(b.x, b.y), w.x), w.y) / 255.0f;
        }
        return { float4(decodes == 2 ? sqrt(decoded(stored)) : decodes ? decoded(stored) : stored, float(picture[i].a) / 255.0f), r.owner == kNothing ? clamp(-depths.x, 1e-7f, 1.0f - 1e-6f) : clamp((depths.y - depths.x * ahead) / ahead, 1e-7f, 1.0f) };
    }
    // Puts the finished picture on screen.
    kernel void show(device const uchar4* picture [[buffer(0)]], texture2d<float, access::write> screen [[texture(0)]], uint2 id [[thread_position_in_grid]]) {
        screen.write(float4(picture[id.y * screen.get_width() + id.x]) / 255.0f, id);
    }
    """
}

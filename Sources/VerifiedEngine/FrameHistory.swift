import Foundation
import Metal
import simd

/// Antialiasing built up from earlier frames. Every frame's rays are shifted by a part of a pixel, and each eye's last picture
/// is lined up with this frame by its own hit distances and the way the head moved. A picture traced with fewer pixels than are
/// shown fills in the same way. It stands beside the renderer, which knows nothing of it: trace `traced`, then `encode`.
/// Only the head's movement is followed. What moves by itself is held to the colours around it, so it is smoothed less.
public final class FrameHistory {
    /// How many frames a pixel remembers at most. More is smoother, and slower to follow what changes by itself.
    public var longest: Float = 16
    /// How far from the colours around it, in their own spread, a remembered colour may be.
    public var room: Float = 1.25

    /// Linear light for each of the 256 values that a picture holds: nine pixels are read for every one shown, and a power for each colour is slow.
    private static let linear: [Float] = (0..<256).map { let c = Float($0) / 255; return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4) }
    private struct Place { var eye = SIMD4<Float>(), right = SIMD4<Float>(), up = SIMD4<Float>(), forward = SIMD4<Float>() }
    private struct Gather { var now = Place(), was = Place(), traced = SIMD2<UInt32>(), shown = SIMD2<UInt32>(), shift = SIMD2<Float>(), longest: Float = 0, room: Float = 0, isFresh: UInt32 = 0, pad = SIMD3<UInt32>() }
    private struct Eye { var view: EyeView, edges: MTLBuffer, pictures: [MTLTexture], distances: [MTLTexture], last: Int }
    private let device: MTLDevice, pipeline: MTLComputePipelineState, showPipeline: MTLRenderPipelineState?, writesDepth: MTLDepthStencilState, decodes: Bool
    private var eyes: [Eye?] = [], frame = 0, shift = SIMD2<Float>()

    /// Compiles, so make it away from the thread that draws. With the formats of a display it can also `show`.
    public init(device: MTLDevice, color: MTLPixelFormat = .invalid, depth: MTLPixelFormat = .invalid) throws {
        self.device = device; let library = try device.makeLibrary(source: Self.source, options: nil)
        pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "gather")!)
        let about = MTLRenderPipelineDescriptor(); about.vertexFunction = library.makeFunction(name: "whole"); about.fragmentFunction = library.makeFunction(name: "remembered")
        about.colorAttachments[0].pixelFormat = color; about.depthAttachmentPixelFormat = depth
        showPipeline = color == .invalid ? nil : try device.makeRenderPipelineState(descriptor: about)
        // A display that encodes sRGB itself, or keeps linear light, takes the colours as they are remembered.
        decodes = [.bgra8Unorm_srgb, .rgba8Unorm_srgb, .rgba16Float].contains(color)
        let state = MTLDepthStencilDescriptor(); state.depthCompareFunction = .always; state.isDepthWriteEnabled = true; writesDepth = device.makeDepthStencilState(descriptor: state)!
    }

    /// Adds what is remembered of an eye to a render pass with a depth attachment and one slice, at `corner` of its target, as `Renderer.show` does with a picture.
    public func show(eye i: Int, corner: SIMD2<Float> = .zero, in encoder: MTLRenderCommandEncoder) {
        guard let showPipeline, eyes.indices.contains(i), let eye = eyes[i] else { return }
        let view = eye.view; var shown = Shown(right: SIMD4(view.right, 0), up: SIMD4(view.up, 0), forward: SIMD4(view.forward, view.far), depths: SIMD2(view.depths.x, view.depths.y * view.unit), corner: corner, width: UInt32(view.width), encodes: decodes ? 0 : 1)
        encoder.setRenderPipelineState(showPipeline); encoder.setDepthStencilState(writesDepth)
        encoder.setViewport(MTLViewport(originX: Double(corner.x), originY: Double(corner.y), width: Double(view.width), height: Double(view.height), znear: 0, zfar: 1))
        encoder.setFragmentBytes(&shown, length: MemoryLayout<Shown>.stride, index: 0); encoder.setFragmentBuffer(eye.edges, offset: 0, index: 1)
        encoder.setFragmentTexture(eye.pictures[eye.last], index: 0); encoder.setFragmentTexture(eye.distances[eye.last], index: 1)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    }
    private struct Shown { var right: SIMD4<Float>, up: SIMD4<Float>, forward: SIMD4<Float>, depths: SIMD2<Float>, corner: SIMD2<Float>, width: UInt32, encodes: UInt32, pad = SIMD2<UInt32>() }

    /// Forgets everything: for another scene, or after a jump.
    public func reset() { eyes = [] }

    /// Starts a frame: the views to trace for those that are shown, shifted, and with `share` of their columns and rows.
    public func traced(_ shown: [EyeView], share: SIMD2<Float> = SIMD2(1, 1)) -> [EyeView] {
        // The fewer pixels are traced, the more places there are to visit.
        let places = Int((16 / (share.x * share.y)).rounded()); frame = frame % max(places, 1) + 1
        shift = SIMD2(Self.halton(frame, 2), Self.halton(frame, 3)) - 0.5
        return shown.map { view in
            var view = view; view.columns = Self.edges(view.columns, share: share.x, shift: shift.x); view.rows = Self.edges(view.rows, share: share.y, shift: shift.y); return view
        }
    }
    private static func halton(_ index: Int, _ base: Int) -> Float {
        var i = index, part: Float = 1, sum: Float = 0; while i > 0 { part /= Float(base); sum += part * Float(i % base); i /= base }; return sum
    }
    /// Pixels may have any widths, so places between edges are found along them. Past the ends the last width goes on.
    static func edges(_ edges: [Float], share: Float, shift: Float) -> [Float] {
        let last = edges.count - 2, count = max(Int((share * Float(last + 1)).rounded()), 1), step = Float(last + 1) / Float(count)
        return (0...count).map { let p = (Float($0) + shift) * step, i = min(max(Int(p.rounded(.down)), 0), last); return edges[i] + (p - Float(i)) * (edges[i + 1] - edges[i]) }
    }

    /// What is remembered of an eye: linear colour, with what covers the room in alpha.
    public func picture(eye: Int) -> MTLTexture? { eyes.indices.contains(eye) ? eyes[eye].map { $0.pictures[$0.last] } : nil }

    /// Takes in the pictures that `renderer` made of the traced views, in the same command buffer or an earlier one.
    public func encode(_ renderer: Renderer, traced: [EyeView], shown: [EyeView], to command: MTLCommandBuffer) {
        while eyes.count < shown.count { eyes.append(nil) }
        let encoder = command.makeComputeCommandEncoder()!; encoder.label = "Frame History"; encoder.setComputePipelineState(pipeline); encoder.setBytes(Self.linear, length: 1024, index: 5)
        for (i, view) in shown.enumerated() {
            let edges = view.columns + view.rows, buffer = device.makeBuffer(bytes: edges, length: edges.count * 4, options: .storageModeShared)!
            let old = eyes[i].flatMap { $0.view.width == view.width && $0.view.height == view.height ? $0 : nil }
            var eye = old ?? Eye(view: view, edges: buffer, pictures: textures(view, .rgba16Float), distances: textures(view, .rgba16Float), last: 0)
            var g = Gather(now: Self.place(view), was: Self.place(eye.view), traced: SIMD2(UInt32(traced[i].width), UInt32(traced[i].height)), shown: SIMD2(UInt32(view.width), UInt32(view.height)), shift: shift, longest: longest, room: room)
            g.isFresh = old == nil || Self.jumped(eye.view, view) ? 1 : 0
            encoder.setBytes(&g, length: MemoryLayout<Gather>.stride, index: 0)
            encoder.setBuffer(renderer.picture(eye: i), offset: 0, index: 1); encoder.setBuffer(renderer.records(eye: i), offset: 0, index: 2)
            encoder.setBuffer(buffer, offset: 0, index: 3); encoder.setBuffer(eye.edges, offset: 0, index: 4)
            let next = 1 - eye.last
            encoder.setTextures([eye.pictures[eye.last], eye.distances[eye.last], eye.pictures[next], eye.distances[next]], range: 0..<4)
            encoder.dispatchThreads(MTLSize(width: view.width, height: view.height, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
            eye.view = view; eye.edges = buffer; eye.last = next; eyes[i] = eye
        }
        encoder.endEncoding()
    }
    /// Nobody's head goes half a metre or 20 degrees in one frame.
    private static func jumped(_ a: EyeView, _ b: EyeView) -> Bool { simd_distance(a.eye, b.eye) > 0.5 * b.unit || simd_dot(a.forward, b.forward) < cos(20 * .pi / 180) }
    private static func place(_ v: EyeView) -> Place { Place(eye: SIMD4(v.eye, v.far), right: SIMD4(v.right, 0), up: SIMD4(v.up, 0), forward: SIMD4(v.forward, 0)) }
    private func textures(_ view: EyeView, _ format: MTLPixelFormat) -> [MTLTexture] {
        let about = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: view.width, height: view.height, mipmapped: false)
        about.usage = [.shaderRead, .shaderWrite]; about.storageMode = .private; return (0..<2).map { _ in device.makeTexture(descriptor: about)! }
    }

    private static let source = """
    #include <metal_stdlib>
    using namespace metal;
    struct Record { float t; uint normal, owner; float light; };
    struct Place { float4 eye, right, up, forward; };   // eye.w: how far is drawn
    struct Gather { Place now, was; uint2 traced, shown; float2 shift; float longest, room; uint isFresh; uint3 pad; };
    // Evenly seen steps, as brightness and two colours apart: what lies between two colours stays between them.
    static float3 apart(float3 c) { c = sqrt(max(c, 0.0f)); return float3(0.25f * (c.r + c.b) + 0.5f * c.g, 0.5f * (c.r - c.b), 0.5f * c.g - 0.25f * (c.r + c.b)); }
    static float3 joined(float3 y) { const float a = y.x - y.z; const float3 c = max(float3(a + y.y, y.x + y.z, a - y.y), 0.0f); return c * c; }
    // Which of the uneven columns, or rows, looks towards `x`, and where in it. Neighbours have nearly the same width, so a few steps find it.
    static float along(float x, constant float* edges, uint count, float i) {
        for (int n = 0; n < 3; ++n) { const uint k = uint(clamp(i, 0.0f, float(count - 1))); i = float(k) + (x - edges[k]) / (edges[k + 1] - edges[k]); }
        return i;
    }
    // Between pixels without the blur that straight mixing adds at every frame: Catmull-Rom, in five looks.
    static float4 sharp(texture2d<float> from, float2 at) {
        constexpr sampler smooth(coord::normalized, filter::linear, address::clamp_to_edge);
        const float2 size = float2(from.get_width(), from.get_height()), c = floor(at - 0.5f) + 0.5f, f = at - c;
        const float2 w0 = f * (-0.5f + f * (1.0f - 0.5f * f)), w1 = 1.0f + f * f * (-2.5f + 1.5f * f), w2 = f * (0.5f + f * (2.0f - 1.5f * f)), w3 = f * f * (-0.5f + 0.5f * f), w = w1 + w2;
        const float2 a = (c - 1.0f) / size, b = (c + w2 / w) / size, d = (c + 2.0f) / size;
        const float k0 = w.x * w0.y, k1 = w0.x * w.y, k2 = w.x * w.y, k3 = w3.x * w.y, k4 = w.x * w3.y;
        return max((k0 * from.sample(smooth, float2(b.x, a.y)) + k1 * from.sample(smooth, float2(a.x, b.y)) + k2 * from.sample(smooth, b) + k3 * from.sample(smooth, float2(d.x, b.y)) + k4 * from.sample(smooth, float2(b.x, d.y))) / (k0 + k1 + k2 + k3 + k4), 0.0f);
    }
    kernel void gather(constant Gather& g [[buffer(0)]], device const uchar4* picture [[buffer(1)]], device const Record* records [[buffer(2)]], constant float* edges [[buffer(3)]], constant float* wasEdges [[buffer(4)]], constant float* linear [[buffer(5)]],
                       texture2d<float> was [[texture(0)]], texture2d<float> wasFar [[texture(1)]], texture2d<float, access::write> out [[texture(2)]], texture2d<float, access::write> far [[texture(3)]], uint2 id [[thread_position_in_grid]]) {
        // This frame: the nine traced pixels around, by how near their rays went to this pixel's middle.
        const float2 share = float2(g.traced) / float2(g.shown), at = (float2(id) + 0.5f) * share - g.shift; const int2 mid = int2(floor(at));
        const int2 last = int2(g.traced) - 1; const float2 off = float2(mid) + 0.5f - at;   // a weight is one across times one down
        const float3 across = off.x + float3(-1, 0, 1), down = off.y + float3(-1, 0, 1), kx = exp(-2.3f * across * across / (share.x * share.x)), ky = exp(-2.3f * down * down / (share.y * share.y)), lx = exp(-2.3f * across * across), ly = exp(-2.3f * down * down);
        float4 close = 0, wide = 0; float near = g.now.eye.w; float3 mean = 0, square = 0;
        for (int y = 0; y < 3; ++y) { const uint row = uint(clamp(mid.y + y - 1, 0, last.y)) * g.traced.x; for (int x = 0; x < 3; ++x) {
            const uint i = row + uint(clamp(mid.x + x - 1, 0, last.x)); const uchar4 stored = picture[i]; const float4 c = float4(linear[stored.r], linear[stored.g], linear[stored.b], float(stored.a) / 255.0f);
            close += kx[x] * ky[y] * c; wide += lx[x] * ly[y] * c; const float3 s = apart(c.rgb); mean += s; square += s * s;
            if ((x == 1) == (y == 1)) { const float t = records[i].t; if (t >= 0) near = min(near, t); }   // the middle and the corners
        } }
        const float closest = (kx.x + kx.y + kx.z) * (ky.x + ky.y + ky.z), widest = (lx.x + lx.y + lx.z) * (ly.x + ly.y + ly.z);
        // What the display is told: the distance of the ray that went nearest to this pixel's middle, not of the nearest thing around.
        const int2 own = clamp(mid, int2(0), last); const float hit = records[own.y * int(g.traced.x) + own.x].t, shown = hit < 0 ? g.now.eye.w : hit;
        mean /= 9.0f; const float3 differ = max(square / 9.0f - mean * mean, 0.0f), spread = g.room * sqrt(differ) + 0.004f;
        // All alike: whatever is remembered would be held to this one colour, so nothing is looked up. It counts as new, or it would linger beside an edge that comes.
        const float solid = wide.a / widest;
        if (max3(differ.x, differ.y, differ.z) < 1e-6f && (solid < 0.001f || solid > 0.999f)) { out.write(float4(wide.rgb / widest, round(solid)), id); far.write(float4(near, 1.0f, shown, 0), id); return; }
        // Where this was one frame ago. What is hit is lined up by its place, what is not by its direction alone.
        constant float* rows = edges + g.shown.x + 1; constant float* wasRows = wasEdges + g.shown.x + 1;
        const float2 look = 0.5f * float2(edges[id.x] + edges[id.x + 1], rows[id.y] + rows[id.y + 1]);
        const float3 rd = normalize(g.now.forward.xyz + look.x * g.now.right.xyz + look.y * g.now.up.xyz); const bool isHit = near < g.now.eye.w;
        const float3 v = isHit ? g.now.eye.xyz + near * rd - g.was.eye.xyz : rd; const float ahead = dot(v, g.was.forward.xyz);
        float count = 0; float4 old = 0;
        if (!g.isFresh && ahead > 0) {
            const float2 from = float2(along(dot(v, g.was.right.xyz) / ahead, wasEdges, g.shown.x, float(id.x) + 0.5f), along(dot(v, g.was.up.xyz) / ahead, wasRows, g.shown.y, float(id.y) + 0.5f));
            if (all(from >= 0.0f) && all(from < float2(g.shown))) {
                const float2 then = wasFar.read(uint2(from)).xy; old = sharp(was, from); count = min(then.y, g.longest);
                // Something else was there: it has just come out from behind, or in front. It counts for little until it proves right.
                const float expected = isHit ? length(v) : g.was.eye.w; if (abs(then.x - expected) > 0.1f * min(then.x, expected)) count = min(count, 1.0f);
                // No further from the colours around than they are from each other.
                const float3 s = apart(old.rgb), away = s - mean, much = abs(away) / spread; const float m = max3(much.x, much.y, much.z); if (m > 1.0f) old.rgb = joined(mean + away / m);
            }
        }
        const float weight = min(closest, 1.0f), sum = count + weight;
        float4 c = count < 0.5f ? wide / widest : (old * count + close / max(closest, 1e-6f) * weight) / sum; if (c.a > 0.998f) c.a = 1.0f;   // what is whole stays whole
        out.write(c, id); far.write(float4(near, min(max(sum, 0.5f), g.longest), shown, 0), id);
    }
    struct Shown { float4 right, up, forward; float2 depths, corner; uint width, encodes; uint2 pad; };   // forward.w: how far is drawn
    struct Painted { float4 color [[color(0)]]; float depth [[depth(any)]]; };
    vertex float4 whole(uint i [[vertex_id]]) { return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }
    // As the renderer's own: a ray that found nothing is as far as can be, but never the 0 that a headset takes for a pixel nobody drew.
    fragment Painted remembered(float4 at [[position]], constant Shown& s [[buffer(0)]], constant float* edges [[buffer(1)]], texture2d<float> picture [[texture(0)]], texture2d<float> far [[texture(1)]]) {
        const uint2 id = uint2(at.xy - s.corner); constant float* rows = edges + s.width + 1; const float4 c = picture.read(id); const float t = far.read(id).z;
        const float2 look = 0.5f * float2(edges[id.x] + edges[id.x + 1], rows[id.y] + rows[id.y + 1]);
        const float ahead = t / length(float3(look, 1.0f)), depth = t < 0.999f * s.forward.w ? clamp((s.depths.y - s.depths.x * ahead) / ahead, 1e-7f, 1.0f) : clamp(-s.depths.x, 1e-7f, 1.0f - 1e-6f);
        const float3 e = select(1.055f * pow(max(c.rgb, 1e-6f), 1.0f / 2.4f) - 0.055f, 12.92f * c.rgb, c.rgb <= 0.0031308f);
        return { float4(s.encodes ? e : c.rgb, c.a), depth };
    }
    """
}

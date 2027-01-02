import Metal
import simd

/// Tiny pictures of many versions of one scene at once, for whoever compares settings instead of showing them. A picture
/// holds no colours, only how near the first surface is each way. All versions have the same program: they may differ in
/// values, never in structure.
public final class Glimpses: @unchecked Sendable {
    public enum Problem: Error { case noDevice, otherProgram }
    /// Where the pictures look from and how near is near.
    public struct View: Sendable {
        /// Turns the viewer's space (x right, y up, looking along -z) into the scene's. Lengths in it may be resized.
        public var sceneFromEye: simd_float4x4
        /// A ray begins this far out and ends there, in the scene's units.
        public var first: Float, far: Float
        /// What is this near or nearer counts as 1, in the viewer's units. Twice as far is a half, and nothing at all is 0.
        public var near: Float = 1
        /// The part of the picture ahead to look at, its middle and half its size one unit away. Without it the six sides
        /// around the viewer are looked at, in two rows of three: ahead, right, back, then left, up, down.
        public var ahead: SIMD4<Float>?
        public init(sceneFromEye: simd_float4x4, first: Float, far: Float) { self.sceneFromEye = sceneFromEye; self.first = first; self.far = far }
    }
    private struct Ask { var near: Float, first: Float, metre: Float, loose: Float, window = SIMD4<Float>(), side: UInt32, ahead: UInt32, steps: UInt32, pad: UInt32 = 0 }

    private let device: MTLDevice, queue: MTLCommandQueue, pipeline: MTLComputePipelineState
    private let source: String, words: Int
    /// Few enough rays in one go that a display which draws meanwhile does not wait long.
    private static let most = 64 * 384

    /// Compiles the program for scenes built like `scene`, which may take seconds.
    public init(device: MTLDevice, scene: Scene) throws {
        let compiled = Self.compile(scene)
        guard let queue = device.makeCommandQueue() else { throw Problem.noDevice }
        self.device = device; self.queue = queue; source = compiled.geometrySource; words = compiled.wordCount
        let library = try device.makeLibrary(source: source + Self.kernel, options: nil)
        pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "glimpse", constantValues: MTLFunctionConstantValues()))
        queue.label = "Glimpses"
    }

    /// Only the shape: what colours it, or hangs in the air, is not in the picture.
    private static func bare(_ scene: Scene) -> Scene { var scene = scene; scene.palette = nil; scene.surface = nil; scene.atmospheres = []; return scene }
    private static func compile(_ scene: Scene) -> CompiledScene { SceneCompiler.compile(bare(scene), strategy: .marched) }

    /// One picture for each scene, three sides wide and two high, row by row from the top left.
    public func pictures(_ scenes: [Scene], from view: View, side: Int = 8) async throws -> [[Float]] {
        guard let first = scenes.first else { return [] }
        guard Self.compile(first).geometrySource == source else { throw Problem.otherProgram }
        let arenas = scenes.map { SceneCompiler.pack(Self.bare($0)) }, pixels = 6 * side * side
        guard arenas.allSatisfy({ $0.count == words }) else { throw Problem.otherProgram }
        let all = arenas.flatMap { $0 }
        guard let values = device.makeBuffer(bytes: all, length: all.count * 4, options: .storageModeShared),
              let out = device.makeBuffer(length: scenes.count * pixels * 4, options: .storageModeShared) else { throw Problem.noDevice }
        func axis(_ k: Int) -> SIMD3<Float> { let c = view.sceneFromEye[k]; return simd_normalize(SIMD3(c.x, c.y, c.z)) }
        let at = view.sceneFromEye[3], ahead = view.sceneFromEye[2], metre = simd_length(SIMD3(ahead.x, ahead.y, ahead.z))
        var frame = Frame(); frame.eye = SIMD4(at.x, at.y, at.z, 0); frame.right = SIMD4(axis(0), 0); frame.up = SIMD4(axis(1), 0); frame.forward = SIMD4(-axis(2), 0)
        frame.viewer = SIMD4(first.mirrors?.seen(SIMD3(at.x, at.y, at.z)) ?? SIMD3(at.x, at.y, at.z), 0); frame.far = view.far
        frame.place(first)
        var ask = Ask(near: view.near, first: view.first, metre: metre, loose: view.ahead.map { 0.014 * $0.z } ?? 0.03, side: UInt32(side), ahead: view.ahead == nil ? 0 : 1, steps: view.ahead == nil ? 110 : 160)
        if let window = view.ahead { ask.window = window }

        let some = max(1, Self.most / pixels); var last: MTLCommandBuffer?
        for start in stride(from: 0, to: scenes.count, by: some) {
            guard let command = queue.makeCommandBuffer(), let encoder = command.makeComputeCommandEncoder() else { throw Problem.noDevice }
            encoder.setComputePipelineState(pipeline)
            encoder.setBytes(&frame, length: MemoryLayout<Frame>.stride, index: 0)
            encoder.setBuffer(values, offset: 0, index: 1); encoder.setBytes(&ask, length: MemoryLayout<Ask>.stride, index: 2); encoder.setBuffer(out, offset: 0, index: 3)
            var from = UInt32(start); encoder.setBytes(&from, length: 4, index: 4)
            encoder.dispatchThreads(MTLSize(width: pixels, height: min(some, scenes.count - start), depth: 1), threadsPerThreadgroup: MTLSize(width: pipeline.threadExecutionWidth, height: 1, depth: 1))
            encoder.endEncoding()
            if start + some < scenes.count { command.commit() } else { last = command }
        }
        if let last {
            await withCheckedContinuation { done in last.addCompletedHandler { _ in done.resume() }; last.commit() }
            if let error = last.error { throw error }
        }
        let read = UnsafeBufferPointer(start: out.contents().assumingMemoryBound(to: Float.self), count: scenes.count * pixels)
        return scenes.indices.map { Array(read[$0 * pixels..<($0 + 1) * pixels]) }
    }

    private static let kernel = """

    struct Ask { float near, first, metre, loose; float4 window; uint side, ahead, steps, pad; };
    kernel void glimpse(constant Frame& f [[buffer(0)]], constant Arena* all [[buffer(1)]], constant Ask& ask [[buffer(2)]], device float* out [[buffer(3)]], constant uint& from [[buffer(4)]],
                        uint2 id [[thread_position_in_grid]]) {
        constant Arena& a = all[from + id.y]; const uint side = ask.side; const uint2 at = uint2(id.x % (3 * side), id.x / (3 * side));
        float3 d;
        if (ask.ahead) {
            const float2 p = (float2(at) + 0.5f) / float2(3 * side, 2 * side) * 2.0f - 1.0f; d = float3(ask.window.xy + float2(p.x, -p.y) * ask.window.zw, -1);
        } else {
            const uint2 face = at / side; const float2 q = (float2(at - face * side) + 0.5f) / float(side) * 2.0f - 1.0f, p = float2(q.x, -q.y); const uint way = face.y * 3 + face.x;
            d = way == 0 ? float3(p, -1) : way == 1 ? float3(1, p.y, p.x) : way == 2 ? float3(-p.x, p.y, 1) : way == 3 ? float3(-1, p.y, -p.x) : way == 4 ? float3(p.x, 1, p.y) : float3(p.x, -1, -p.y);
        }
        const float3 rd = normalize(d.x * f.right.xyz + d.y * f.up.xyz - d.z * f.forward.xyz);
        float t = ask.first, seen = 0;
        for (uint i = 0; i < ask.steps && t < f.far; ++i) {
            int who; float tear = 1e9f; const float e = marchAll(SEEN(f.eye.xyz + t * rd), f, a, who, tear);
            if (e < ask.loose * t) { seen = min(ask.near * ask.metre / t, 1.0f); break; }
            t += kTears ? min(e, tear + 0.25f * ask.loose * t + 1e-5f) : e;
        }
        out[(from + id.y) * 6 * side * side + id.x] = seen;
    }
    """
}

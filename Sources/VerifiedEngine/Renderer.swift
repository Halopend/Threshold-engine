import Metal
import Synchronization
import simd

public struct Frame {
    var eye = SIMD4<Float>(), viewer = SIMD4<Float>(), right = SIMD4<Float>(), up = SIMD4<Float>(), forward = SIMD4<Float>(), light = SIMD4<Float>()
    var lightRight = SIMD4<Float>(), lightUp = SIMD4<Float>(), marched = SIMD4<Float>()
    /// The clearing: radius, squareness, fade, strength.
    var clearing = SIMD4<Float>()
    /// How far from the viewer the clearing still changes anything, squared.
    var reach: Float = 0, far: Float = 200, size = SIMD2<UInt32>()
    var lightCells: UInt32 = 0
    /// The shortest step any formula asks for. Hits are as near as with full steps.
    var step: Float = 1
    var shadows: UInt32 = 1, hitSize: Float = 0.5
    /// For a palette: how many passes may colour, whether corners darken, and the scene's units in one of the shape's.
    var steps: UInt32 = 1000, passes: UInt32 = 0, corners: Float = 0, unit: Float = 1
    /// Where a palette's spotlight is. Then 1 for the app's soft shadows, 2 for its even shade when shadows are off, 0 for exact ones.
    var spot = SIMD4<Float>()
    /// The middle of the grid of distances, and half its width. 0 is no grid.
    var grid = SIMD4<Float>()
    /// The solid the scene is cut to: centre and radius, 0 for none. Then its shape, its soft edge, whether that turns clear, and
    /// whether the room shows.
    var bounds = SIMD4<Float>(), edge = SIMD4<Float>()
    /// A point on the line where the mirrors meet, and how many there are. Then the two that are walls of the slice that is kept,
    /// facing into it, the first with how strongly they fold.
    var mirrorsAt = SIMD4<Float>(), mirrorA = SIMD4<Float>(), mirrorB = SIMD4<Float>()
    /// How many steps an atmosphere that asks for them reads as 1.
    var countedSteps: Float = 100
    /// What a scene's nearness fades by with distance.
    var nearnessFade: Float = 0
    /// How far out that begins.
    var nearnessClear: Float = 1.5
    /// Adaptive sampling: how far apart four colours may be, of 255, to be interpolated between.
    var agreesWithin: Float = 12
    /// For a formula that says how its rays step: the start, then how near is a hit: at least, more by distance, and as a share of it.
    var stepping = SIMD4<Float>()

    /// What a distance reads of a scene besides its nodes: the room kept clear, the solid it is cut to, and the mirrors before it.
    mutating func place(_ scene: Scene) {
        if let c = scene.clearing { clearing = SIMD4(c.radius, min(max(c.squareness, 0), 6), max(c.fade, 1e-4), min(max(c.strength, 0), 1)); let far = clearing.x * (clearing.y > 0 ? Float(3).squareRoot() : 1) + 2 * clearing.z; reach = far * far }
        if let b = scene.bounds { bounds = SIMD4(b.centre, b.radius); edge = SIMD4(b.shape, max(b.fade, 0), b.fadesOut ? 1 : 0, 0) }
        if let m = scene.mirrors { let (a, b) = m.walls; mirrorsAt = SIMD4(m.centre, Float(max(m.count, 1))); mirrorA = SIMD4(a, min(max(m.strength, 0), 1)); mirrorB = SIMD4(b, 0) }
    }
}

/// What the geometry pass leaves for the look pass, one per pixel.
public struct Record: Sendable {
    public var t: Float, normal: UInt32
    /// The node's place in the scene, with the level of a repeat above it.
    var hit: UInt32
    public var light: Float
    public var owner: UInt32 { hit == Self.nothing ? hit : hit & 0xff_ffff }
    /// 0 is the shape a repeat starts from, 1 its first copies.
    public var level: Int { hit == Self.nothing ? 0 : Int(hit >> 24) }
    public static let nothing: UInt32 = 0xffff_ffff
}

public final class Renderer {
    public struct Options: Sendable {
        public var strategy = Strategy.solved, sharesRays = true, sharesShadows = true, castsShadows = true
        /// How near counts as a hit, in pixels.
        public var hitSize: Float
        /// The most steps a ray may take. One that runs out draws nothing.
        public var steps: Int
        /// Compiles the scene's values into the program: for one that is finished.
        public var isLocked: Bool
        /// Solves every repeat that can be, for exact edges. Marching the others is two to four times faster.
        public var isExact: Bool
        /// Reads soft shadows, and the wider part of dark corners, from a coarse grid of distances made each frame.
        public var bakesShade = true
        /// Lets blocks of rays go on where an atmosphere counts how close rays pass: a block counts along its middle ray and
        /// hands that down. Much faster in a scene with glow. The glow is then a little different from ray to ray.
        /// A scene that counts steps hands down both counts.
        public var sharesPassing = false
        /// How many steps an atmosphere that asks for them reads as 1.
        public var countedSteps = 100
        /// Makes the program for the number of passes each formula has now: up to a fifth faster where a formula's loop has no
        /// way out but its count. A change of that number then makes the pipelines again, from the library that is there.
        public var fixesPasses = false
        /// Adaptive sampling: draws every second pixel each way, interpolates between four that agree in depth and colour, and draws the rest.
        /// Fewer rays, but what is thinner than two pixels can be missed, and a frame is only kept while its look stays too.
        public var adaptiveSampling = false
        /// How far apart, of 255, the colours of four rays may be for adaptive sampling to interpolate between them. More is
        /// faster and leaves out fainter detail; edges in depth are always drawn.
        public var agreesWithin = 12
        /// Whether adaptive sampling looks for what is thinner than the gap between its first rays. Off for the picture from before that.
        public var seeksThinShapes = true
        /// Stops rays after some steps and packs those that are not there yet into full groups of threads, which otherwise wait for
        /// their longest ray. The same picture. Worth it where long and short rays are neighbours.
        public var regroupsRays = false
        /// A lane whose ray is done takes the next ray at once, so a group of threads never waits for its longest. The same picture.
        public var refillsLanes = false
        /// The second eye takes what the first one saw, where the shared rays prove that nothing stands in front, and traces the rest.
        public var sharesEyes = false
        /// Rays step further than what is known to be clear and check afterwards that nothing was passed. Fewer steps for the same hits.
        public var takesLongSteps = false
        /// Both eyes, and passes that do not need each other, run at once, so the GPU does not run empty at the end of each.
        public var overlaps = false
        /// Normals, shadows and what a surface is coloured by are only worked out for a packed list of hits.
        public var queuesHits = false
        /// All groups of lanes take their next rays from one line for the whole eye.
        public var sharesQueue = false
        /// Adaptive sampling begins with every fourth pixel, and fills in between them where the shape itself says that this is right.
        public var startsCoarse = false
        public init(strategy: Strategy = .solved, isExact: Bool = false, sharesRays: Bool = true, sharesShadows: Bool = true, castsShadows: Bool = true, hitSize: Float = 0.5, steps: Int = 1000, isLocked: Bool = false) {
            self.isLocked = isLocked; self.isExact = isExact
            self.hitSize = hitSize; self.steps = steps; self.castsShadows = castsShadows; self.strategy = strategy; self.sharesRays = sharesRays; self.sharesShadows = sharesShadows
        }
    }
    public struct Timing: Sendable { public var light = 0.0, geometry = 0.0, look = 0.0; public var total: Double { light + geometry + look } }

    public let device: MTLDevice
    /// Geometry programs built so far. A value or look edit must not raise it.
    public var geometryCompiles: Int { built.withLock { $0.geometryCompiles } }
    public var lastCompileSeconds: Double { built.withLock { $0.lastCompileSeconds } }
    private let queue: MTLCommandQueue, showPipeline: MTLComputePipelineState
    private let lookLibrary: MTLLibrary, writesDepth: MTLDepthStencilState
    private var shownPipelines: [[UInt]: MTLRenderPipelineState] = [:]
    fileprivate struct Program { let blocks, lightBlocks, geometry: MTLComputePipelineState, nearby, landings, orbits, bake, emptied, interpolate, noneWait, resumed, trace, finish, chunks, borrow, blanked, settle: MTLComputePipelineState? }
    /// What was built so far. Behind a lock, so that one thread can build while another draws.
    private struct Built: @unchecked Sendable {
        var programs: [CompiledScene.Key: Program] = [:], geometryCompiles = 0, lastCompileSeconds = 0.0
        /// One for each surface and list of atmospheres, by their functions' names.
        var looks: [[String]: MTLComputePipelineState] = [:]
        /// The compiled source of the shapes, which programs with other numbers of passes are made from too.
        var libraries: [String: any MTLLibrary] = [:]
        /// Source that did not compile, so a window asking 60 times a second is told, not kept waiting. It fails for every number of passes.
        var failures: [String: any Error] = [:]
        /// Programs that could not be made from source that did compile. Another number of passes may still work.
        var programFailures: [CompiledScene.Key: any Error] = [:]
        /// The program asked for last. A scene is asked for again every frame, and finding it by its long source hashed all
        /// of that text: most of the time `ready` took. This compares the text instead and hashes nothing.
        var last: (key: CompiledScene.Key, program: Program)?
        mutating func program(_ key: CompiledScene.Key) -> Program? {
            if let last, last.key == key { return last.program }
            guard let known = programs[key] else { return nil }
            last = (key, known); return known
        }
        func failure(_ key: CompiledScene.Key) -> (any Error)? { failures[key.source] ?? programFailures[key] }
    }
    private let built = Mutex(Built())
    /// What the light's map was made for. The camera is not in it, unless a formula takes more iterations nearer the eye: its shape then follows the eye.
    private struct LightKey: Equatable { let program: CompiledScene.Key, arena: [Float], light: SIMD3<Float> }
    private var lightKey: LightKey?, lightBuffers: [MTLBuffer] = [], lightCells: UInt32 = 0
    private static let lightSizes: [UInt32] = [16, 4, 1]
    /// A quick map while the scene or the light changes, a finer one once they hold still.
    private static let quickCells: UInt32 = 512, fineCells: UInt32 = 1024
    /// Maps made so far. Moving the camera must not raise it, but for a formula that takes more iterations nearer the eye.
    public private(set) var lightMaps = 0
    /// Everything the hit record depends on. While it stays the same, the record is kept and only the look runs.
    private struct FrameKey: Equatable { let program: CompiledScene.Key, arena: [Float], frame: [UInt8], columns: [Float], rows: [Float], sharesRays: Bool, sharesShadows: Bool, look: [SIMD4<Float>], looks: [String] }
    /// What the grid of distances was made from: the shape, and what a distance reads of a frame. While these stay, so does the grid.
    private struct GridKey: Equatable { let program: CompiledScene.Key, arena: [Float], reads: [SIMD4<Float>] }
    private var gridKey: GridKey?
    /// What is kept for each eye.
    private struct Eye {
        var width = 0, height = 0, words = 1, key: FrameKey?, columns: [Float] = [], rows: [Float] = []
        var records: MTLBuffer!, picture: MTLBuffer!, edges: MTLBuffer!, blocks: [MTLBuffer] = [], orbits: MTLBuffer!, passed: MTLBuffer?, list: MTLBuffer?, shadeList: MTLBuffer?, traceList: MTLBuffer?, inverse: MTLBuffer!, chunked: MTLBuffer!, line: MTLBuffer!
    }
    private var eyes = [Eye()]
    /// Turn off to time frames, or to compare them.
    public var keepsFrames = true
    /// Hit records made so far, one for each eye. A still scene seen from a still camera must not raise it.
    public private(set) var frames = 0
    /// The first eye's.
    public var records: MTLBuffer! { eyes[0].records }
    public var picture: MTLBuffer! { eyes[0].picture }
    public func records(eye: Int) -> MTLBuffer { eyes[eye].records }
    public func picture(eye: Int) -> MTLBuffer { eyes[eye].picture }
    private static let blockSizes: [UInt32] = [16, 4, 2]
    /// Rays that wait for the next round, of one eye at a time, and how many. Then how many steps each round has; the last goes to the end.
    private var waiting: [MTLBuffer] = []
    private lazy var heads = device.makeBuffer(length: 16 * 64, options: .storageModePrivate)!
    static let inverse = 4096
    /// How many times its clear way a step may be.
    nonisolated(unsafe) public static var longest: Float = 2
    /// Nearer than this many hit distances steps are plain, so that rays land as they always did.
    nonisolated(unsafe) public static var plainWithin: Float = 0
    /// How many steps the lanes take before idle ones look for a new ray.
    nonisolated(unsafe) public static var turn = 6
    /// How many lanes must be idle before a group asks for more, and how many groups there are, with one line for all.
    nonisolated(unsafe) public static var idle = 4, workers = 1024
    /// A picture with fewer pixels keeps no more than 256 groups busy.
    private static let fewPixels = 2_000_000
    /// For timing: the stages after this many are left out.
    nonisolated(unsafe) public static var stages = Int.max
    /// How many rays a SIMD group is given: on the screen a stretch 16 pixels wide.
    nonisolated(unsafe) public static var chunk = 128
    private lazy var chunked = device.makeBuffer(length: 16, options: .storageModePrivate)!
    nonisolated(unsafe) public static var rounds = [8, 8, 16, 16, 16, 16, 32, 32, 32, 32, 64]
    private static let gridCells = 128
    private lazy var grid: MTLTexture = {
        let about = MTLTextureDescriptor(), n = Self.gridCells; about.textureType = .type3D; about.pixelFormat = .r16Float
        about.width = n; about.height = n; about.depth = n; about.usage = [.shaderRead, .shaderWrite]; about.storageMode = .private; return device.makeTexture(descriptor: about)!
    }()

    /// Compiled beforehand, by source. What it does not know is compiled here.
    private let precompiled: @Sendable (String) -> MTLLibrary?
    private func library(_ source: String) throws -> MTLLibrary { try precompiled(source) ?? device.makeLibrary(source: source, options: nil) }

    /// The source of every program that drawing `scene` takes, for an app that compiles them beforehand.
    public static func sources(for scene: Scene, options: Options = Options()) -> [String] {
        let options = fitting(options, scene)
        return [ShaderLibrary.look(nil, []), SceneCompiler.compile(scene, strategy: options.strategy, isExact: options.isExact, isLocked: options.isLocked, sharesPassing: options.sharesPassing, fixesPasses: options.fixesPasses, adaptiveSampling: options.adaptiveSampling, regroupsRays: options.regroupsRays, refillsLanes: options.refillsLanes, sharesEyes: options.sharesEyes, takesLongSteps: options.takesLongSteps, overlaps: options.overlaps, queuesHits: options.queuesHits, sharesQueue: options.sharesQueue, startsCoarse: options.startsCoarse).geometrySource,
                ShaderLibrary.look(surface(scene), scene.atmospheres, adaptiveSampling: options.adaptiveSampling)]
    }

    /// - Parameter precompiled: a library for exactly this source, if there is one.
    public init(device: MTLDevice, precompiled: @escaping @Sendable (String) -> MTLLibrary? = { _ in nil }) throws {
        self.device = device; self.precompiled = precompiled
        queue = device.makeCommandQueue()!
        let own = ShaderLibrary.look(nil, []), library = try precompiled(own) ?? device.makeLibrary(source: own, options: nil)
        let look = Built(looks: [[]: try device.makeComputePipelineState(function: library.makeFunction(name: "look")!)])
        built.withLock { $0 = look }
        showPipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "show")!)
        lookLibrary = library
        let depth = MTLDepthStencilDescriptor(); depth.depthCompareFunction = .always; depth.isDepthWriteEnabled = true; writesDepth = device.makeDepthStencilState(descriptor: depth)!
    }

    /// A scene whose programs are built, so that drawing it never waits for a compiler.
    public struct Ready {
        public let scene: Scene
        /// Whether all rays come from one line. Scenes that are solved, not marched, go without.
        public var isWavefront: Bool { compiled.sharesQueue }
        fileprivate let options: Options, compiled: CompiledScene, program: Program, look: MTLComputePipelineState
    }

    /// The scene with its programs, or nil while they are not built. Never compiles. Throws when they are known not to compile.
    public func ready(_ scene: Scene, options: Options = Options()) throws -> Ready? {
        let options = Self.fitting(options, scene), compiled = SceneCompiler.compile(scene, strategy: options.strategy, isExact: options.isExact, isLocked: options.isLocked, sharesPassing: options.sharesPassing, fixesPasses: options.fixesPasses, adaptiveSampling: options.adaptiveSampling, regroupsRays: options.regroupsRays, refillsLanes: options.refillsLanes, sharesEyes: options.sharesEyes, takesLongSteps: options.takesLongSteps, overlaps: options.overlaps, queuesHits: options.queuesHits, sharesQueue: options.sharesQueue, startsCoarse: options.startsCoarse), key = Self.lookKey(scene, options)
        // A program that is built did not fail, so its source is not looked up among the failures.
        let (program, look, failure) = built.withLock { let known = $0.program(compiled.key); return (known, $0.looks[key], (known == nil ? $0.failure(compiled.key) : nil) ?? $0.failures[Self.name(key)]) }
        if let failure { throw failure }
        guard let program, let look else { return nil }
        return Ready(scene: scene, options: options, compiled: compiled, program: program, look: look)
    }

    /// The same, and builds what is missing. Other threads may draw meanwhile.
    @discardableResult
    public func prepare(_ scene: Scene, options: Options = Options()) throws -> Ready {
        let options = Self.fitting(options, scene), compiled = SceneCompiler.compile(scene, strategy: options.strategy, isExact: options.isExact, isLocked: options.isLocked, sharesPassing: options.sharesPassing, fixesPasses: options.fixesPasses, adaptiveSampling: options.adaptiveSampling, regroupsRays: options.regroupsRays, refillsLanes: options.refillsLanes, sharesEyes: options.sharesEyes, takesLongSteps: options.takesLongSteps, overlaps: options.overlaps, queuesHits: options.queuesHits, sharesQueue: options.sharesQueue, startsCoarse: options.startsCoarse)
        return Ready(scene: scene, options: options, compiled: compiled, program: try program(compiled), look: try lookPipeline(scene, options))
    }

    /// What is cut to a solid or stands behind mirrors is marched: a solved shape would need a rule of its own for every kind. So
    /// is what an atmosphere asks for steps or nearness: a solved ray takes no steps, and would glow nowhere. The light's map is made
    /// of straight rays, and mirrors that move with the viewer would have it made again for every frame.
    private static func fitting(_ options: Options, _ scene: Scene) -> Options {
        var options = options
        // What follows the eye has rays of its own, whose threads take the next pixel already.
        if SceneCompiler.following(scene) != nil {
            options.isLocked = false; options.adaptiveSampling = false; options.regroupsRays = false; options.refillsLanes = false; options.sharesEyes = false; options.takesLongSteps = false
            options.overlaps = false; options.queuesHits = false; options.sharesQueue = false; options.startsCoarse = false
        }
        // Rays that share a step would all land where one of them does. A coarse grid knows nothing of the cuts they pass through.
        if let (_, steps) = SceneCompiler.steps(scene) { options.sharesRays = false; options.sharesPassing = false; options.bakesShade = false; options.steps = max(steps.count, 1) }
        guard scene.bounds != nil || scene.readsPassing || scene.mirrors != nil else { return options }
        options.strategy = .marched; options.isExact = false; if scene.mirrors != nil { options.sharesShadows = false }; return options
    }

    private func program(_ compiled: CompiledScene) throws -> Program {
        let key = compiled.key, (known, failure, kept) = built.withLock { let known = $0.program(key); return (known, known == nil ? $0.failure(key) : nil, $0.libraries[key.source]) }
        if let known { return known }; if let failure { throw failure }
        let start = ContinuousClock.now
        let library: MTLLibrary
        do { library = try kept ?? self.library(key.source) } catch { built.withLock { $0.failures[key.source] = error }; throw error }
        built.withLock { $0.libraries[key.source] = library }
        // Without a value for its constant, a formula reads its number of passes.
        let constants = MTLFunctionConstantValues()
        for (index, passes) in key.fixedPasses { var passes = Int32(passes); constants.setConstantValue(&passes, type: .int, index: index) }
        func pipeline(_ name: String) throws -> MTLComputePipelineState { try device.makeComputePipelineState(function: library.makeFunction(name: name, constantValues: constants)) }
        let made: Program
        do { made = Program(blocks: try pipeline("blocks"), lightBlocks: try pipeline("lightBlocks"), geometry: try pipeline("geometry"), nearby: compiled.marchesNearby ? try pipeline("nearby") : nil, landings: compiled.follows ? try pipeline("landings") : nil, orbits: compiled.gathers ? try pipeline("orbits") : nil, bake: compiled.gathers ? try pipeline("bake") : nil, emptied: compiled.adaptiveSampling ? try pipeline("emptied") : nil, interpolate: compiled.adaptiveSampling ? try pipeline("interpolate") : nil, noneWait: compiled.regroupsRays ? try pipeline("noneWait") : nil, resumed: compiled.regroupsRays ? try pipeline("resumed") : nil, trace: compiled.refillsLanes ? try pipeline("trace") : nil, finish: compiled.refillsLanes ? try pipeline("finish") : nil, chunks: compiled.refillsLanes ? try pipeline("chunks") : nil, borrow: compiled.sharesEyes ? try pipeline("borrow") : nil, blanked: compiled.refillsLanes ? try pipeline("blanked") : nil, settle: compiled.startsCoarse ? try pipeline("settle") : nil)
        } catch { built.withLock { $0.programFailures[key] = error }; throw error }
        let seconds = (ContinuousClock.now - start) / .seconds(1)
        built.withLock { $0.geometryCompiles += 1; $0.lastCompileSeconds = seconds; $0.programs[key] = made }
        return made
    }

    /// A surface is lit by the palette's lights, so there is none without one.
    private static func surface(_ scene: Scene) -> Surface? { scene.palette == nil ? nil : scene.surface }
    private static func lookKey(_ scene: Scene, _ options: Options) -> [String] { (options.adaptiveSampling ? ["adaptive"] : []) + (surface(scene).map { [$0.function] } ?? []) + scene.atmospheres.map(\.function) }
    private static func name(_ look: [String]) -> String { "look:" + look.joined(separator: ",") }

    /// The look, by itself: another surface or atmosphere never compiles the shape again, unless it is the first to count how rays pass.
    private func lookPipeline(_ scene: Scene, _ options: Options) throws -> MTLComputePipelineState {
        let key = Self.lookKey(scene, options), (known, failure) = built.withLock { ($0.looks[key], $0.failures[Self.name(key)]) }
        if let known { return known }; if let failure { throw failure }
        do {
            let library = try library(ShaderLibrary.look(Self.surface(scene), scene.atmospheres, adaptiveSampling: options.adaptiveSampling)), made = try device.makeComputePipelineState(function: library.makeFunction(name: "look")!)
            built.withLock { $0.looks[key] = made }; return made
        } catch { built.withLock { $0.failures[Self.name(key)] = error }; throw error }
    }

    private func fit(_ i: Int, to view: EyeView, words: Int) {
        let w = view.width, h = view.height
        if eyes[i].width != w || eyes[i].height != h || eyes[i].words != words {
            eyes[i] = Eye(width: w, height: h, words: words, records: device.makeBuffer(length: w * h * MemoryLayout<Record>.stride, options: .storageModeShared), picture: device.makeBuffer(length: w * h * 4, options: .storageModeShared),
                          blocks: Self.blockSizes.map { device.makeBuffer(length: ((w + Int($0) - 1) / Int($0)) * ((h + Int($0) - 1) / Int($0)) * 4 * words, options: .storageModePrivate)! }, orbits: device.makeBuffer(length: w * h * 16, options: .storageModeShared), chunked: device.makeBuffer(length: 16, options: .storageModePrivate), line: device.makeBuffer(length: 16, options: .storageModePrivate))
        }
        if eyes[i].columns != view.columns || eyes[i].rows != view.rows {   // a new buffer: the GPU may still read the last one
            let edges = view.columns + view.rows
            // Which pixel a direction falls in: the first one of each even share of the view, sideways and then up.
            func inverse(_ e: [Float]) -> [Float] { var k = 0; return (0..<Self.inverse).map { let at = e[0] + (e.last! - e[0]) * Float($0) / Float(Self.inverse); while k < e.count - 2, (e[k + 1] - at) * (e.last! - e[0]) <= 0 { k += 1 }; return Float(k) } }
            let back = inverse(view.columns) + inverse(view.rows); eyes[i].inverse = device.makeBuffer(bytes: back, length: back.count * 4, options: .storageModeShared)
            eyes[i].edges = device.makeBuffer(bytes: edges, length: edges.count * 4, options: .storageModeShared); eyes[i].columns = view.columns; eyes[i].rows = view.rows
        }
    }

    /// Forgets the light's map, so the next frame makes it again. For timing.
    public func forgetLight() { lightKey = nil }

    /// Draws the scene and waits. The picture is in `picture`, 8-bit RGBA; the hit record in `records`.
    @discardableResult
    public func render(_ scene: Scene, camera: Camera, width: Int, height: Int, options: Options = Options()) throws -> Timing {
        try render(scene, views: [EyeView(camera, width: width, height: height)], options: options)
    }
    /// The same for any number of eyes. Each has its own picture and record; what does not depend on the eye is made once.
    @discardableResult
    public func render(_ scene: Scene, views: [EyeView], options: Options = Options()) throws -> Timing {
        var timing = Timing()
        try encode(prepare(scene, options: options), views: views) { part, body in timing[keyPath: part] += run(body) }
        return timing
    }
    /// The same, for a frame that is on its way to a display: adds the work to `command` and does not wait.
    public func encode(_ scene: Scene, views: [EyeView], options: Options = Options(), to command: MTLCommandBuffer) throws {
        try encode(prepare(scene, options: options), views: views, to: command)
    }
    public func encode(_ ready: Ready, views: [EyeView], to command: MTLCommandBuffer) {
        encode(ready, views: views) { part, body in
            let encoder = ready.compiled.overlaps && part == \.geometry ? command.makeComputeCommandEncoder(dispatchType: .concurrent)! : command.makeComputeCommandEncoder()!; body(encoder); encoder.endEncoding()
        }
    }

    private func encode(_ ready: Ready, views: [EyeView], pass: (WritableKeyPath<Timing, Double>, (MTLComputeCommandEncoder) -> Void) -> Void) {
        while eyes.count < views.count { eyes.append(Eye()) }
        // A surface may bring a sun of its own.
        var scene = ready.scene; let surface = Self.surface(scene), options = ready.options, compiled = ready.compiled, program = ready.program
        if let sun = surface?.sun, let place = scene.nodes.first?.placement { scene.light = simd_normalize(place.rotation.act(sun)) }
        for (i, view) in views.enumerated() { fit(i, to: view, words: compiled.blockWords) }
        if compiled.queuesHits { for i in views.indices where eyes[i].traceList == nil { eyes[i].traceList = device.makeBuffer(length: (eyes[i].width * eyes[i].height + 4) * 4, options: .storageModePrivate) } }
        if compiled.sharesEyes, eyes.count > 1, eyes[1].shadeList == nil { let n = (eyes[1].width * eyes[1].height + 4) * 4; eyes[1].traceList = device.makeBuffer(length: n, options: .storageModePrivate); eyes[1].shadeList = device.makeBuffer(length: n, options: .storageModePrivate) }
        if options.adaptiveSampling || compiled.refillsLanes { for i in views.indices where eyes[i].list == nil { eyes[i].list = device.makeBuffer(length: (eyes[i].width * eyes[i].height + 4) * 4, options: .storageModePrivate); eyes[i].key = nil } }
        if compiled.countsPassing { for i in views.indices where eyes[i].passed == nil { eyes[i].passed = device.makeBuffer(length: eyes[i].width * eyes[i].height * 4, options: .storageModePrivate); eyes[i].key = nil } }
        let arena = SceneCompiler.pack(scene)
        precondition(arena.count == compiled.wordCount, "program and arena layout must match")
        var shared = Frame(light: SIMD4(scene.light, 0))
        let sideways = abs(scene.light.y) < 0.9 ? SIMD3<Float>(0, 1, 0) : SIMD3(1, 0, 0), lightRight = simd_normalize(simd_cross(sideways, scene.light))
        shared.lightRight = SIMD4(lightRight, 0); shared.lightUp = SIMD4(simd_cross(scene.light, lightRight), 0)
        shared.marched = SceneCompiler.marchedBounds(scene, strategy: options.strategy, isExact: options.isExact)
        shared.shadows = options.castsShadows ? 1 : 0; shared.hitSize = options.hitSize; shared.agreesWithin = Float(options.agreesWithin); shared.steps = UInt32(options.steps); shared.countedSteps = Float(max(options.countedSteps, 1)); shared.nearnessFade = max(scene.nearnessFade, 0); shared.nearnessClear = max(scene.nearnessClear, 0)
        if let p = scene.palette { shared.passes = p.gathers || surface?.readsOrbit == true ? UInt32(max(p.passes, 1)) : 0; shared.corners = p.corners > 0 ? 1 : 0; shared.unit = p.unit; if p.softShadows { shared.shadows = 0; shared.spot = SIMD4(p.spot, options.castsShadows ? 1 : 2) }
            if let surface { if !surface.readsOpenness { shared.corners = 0 }; if !surface.readsShadows { shared.shadows = 0; shared.spot.w = 0 } } }
        if let (_, s) = SceneCompiler.steps(scene) { shared.stepping = SIMD4(s.start, s.floor, s.slope, s.cone) }
        if scene.palette == nil, let first = scene.nodes.first { shared.unit = first.placement.scale }
        shared.place(scene)
        if options.bakesShade, let p = scene.palette, let viewer = views.first?.viewer, shared.corners > 0 || shared.spot.w == 1 { shared.grid = Self.grid(around: viewer, in: Self.behind(scene.mirrors, SceneCompiler.marchedBounds(scene, strategy: .marched)), unit: p.unit) }
        if let m = scene.mirrors { shared.marched = Self.behind(m, shared.marched) }
        shared.edge.w = scene.showsRoom ? 1 : 0
        for case .formula(let f) in scene.nodes.map(\.content) { shared.step = min(shared.step, f.step) }
        var frames = views.map { view in
            var frame = shared; frame.eye = SIMD4(view.eye, 0); frame.viewer = SIMD4(scene.mirrors?.seen(view.viewer) ?? view.viewer, simd_distance(view.eye, view.viewer)); frame.right = SIMD4(view.right, view.span.x); frame.up = SIMD4(view.up, view.span.y); frame.forward = SIMD4(view.forward, 0)
            frame.far = view.far; frame.size = SIMD2(UInt32(view.width), UInt32(view.height)); return frame
        }
        struct Look { var sky: SIMD4<Float>, ambient: Float, count: UInt32, pad = SIMD2<Float>() }
        var look = Look(sky: SIMD4(scene.sky, 0), ambient: scene.ambient, count: UInt32(scene.nodes.count))
        // Each node's colour, and in `w` where its levels' own colours start. 0 is none. A level's `w` says whether it has one:
        // where there is a palette, the others keep the palette's.
        var colors = scene.nodes.map { SIMD4($0.color, 0) } + [SIMD4<Float>()]
        for (i, node) in scene.nodes.enumerated() where !node.levelColors.isEmpty || !node.levelPulses.isEmpty {
            colors[i].w = Float(colors.count)
            colors += (0...node.levels).map { SIMD4(node.color(ofLevel: $0, at: scene.time), node.levelColors[$0] == nil && node.levelPulses[$0] == nil ? 0 : 1) }
        }
        let palette = scene.palette.flatMap { $0.stops.isEmpty ? nil : $0.packed(at: scene.time) } ?? [.zero]
        let air = Self.air(scene, surface)
        // What is interpolated goes by the finished colours, so such a frame is kept only while they stay.
        let isAdaptive = options.adaptiveSampling, seen = isAdaptive ? [look.sky + SIMD4(0, 0, 0, look.ambient)] + colors + palette + (surface != nil || !scene.atmospheres.isEmpty ? air : []) : []
        // The light's map is not in it: it changes how fast shadows are found, not where they are.
        let keys = zip(views, frames).map { view, frame in FrameKey(program: compiled.key, arena: arena, frame: withUnsafeBytes(of: frame) { Array($0) }, columns: view.columns, rows: view.rows, sharesRays: options.sharesRays, sharesShadows: options.sharesShadows, look: seen, looks: isAdaptive ? Self.lookKey(scene, options) : []) }
        let drawn = views.indices.filter { !(keepsFrames && keys[$0] == eyes[$0].key) }
        if lightBuffers.isEmpty { lightBuffers = Self.lightSizes.map { let n = Int(Self.fineCells / $0); return device.makeBuffer(length: n * n * 4, options: .storageModePrivate)! } }
        if !drawn.isEmpty && shared.shadows != 0 && options.sharesShadows && compiled.hasMarchedNodes {
            let lightWanted = LightKey(program: compiled.key, arena: arena, light: scene.light)
            let wanted = lightWanted == lightKey ? Self.fineCells : Self.quickCells
            shared.lightCells = wanted; for i in frames.indices { frames[i].lightCells = wanted }
            if lightWanted != lightKey || lightCells != wanted {
                pass(\.light) { encoder in
                    encoder.setComputePipelineState(program.lightBlocks)
                    encoder.setBytes(&shared, length: MemoryLayout<Frame>.stride, index: 0); bind(arena, to: encoder)
                    var parent: UInt32 = 0
                    for (i, block) in Self.lightSizes.enumerated() {
                        var pass = SIMD2<UInt32>(block, parent)
                        encoder.setBytes(&pass, length: 8, index: 2)
                        encoder.setBuffer(lightBuffers[max(i - 1, 0)], offset: 0, index: 3); encoder.setBuffer(lightBuffers[i], offset: 0, index: 4)
                        dispatch(encoder, Int(wanted / block), Int(wanted / block))
                        parent = block
                    }
                }
                lightKey = lightWanted; lightCells = wanted; lightMaps += 1
            }
        }

        // A distance reads the viewer only where room is cleared around them. A camera that turns, or moves through a shape without
        // such room, finds the grid as it left it.
        let gridWanted = drawn.isEmpty || shared.grid.w <= 0 ? nil : GridKey(program: compiled.key, arena: arena, reads: [shared.grid, scene.clearing == nil ? .zero : frames[drawn[0]].viewer * SIMD4(1, 1, 1, 0), shared.clearing, shared.bounds, shared.edge, shared.mirrorsAt, shared.mirrorA, shared.mirrorB])
        // What follows the eye is told where that is only now: the light's map and the grid are of the whole shape, and stay.
        let (near, placed, pixelAt) = Self.followed(scene, compiled, arena, options, views, frames)
        // Everything a pixel's hit takes, once `parent` says how far blocks of that size are clear.
        func trace(_ encoder: MTLComputeCommandEncoder, _ i: Int, _ parent: UInt32, _ pixels: Pixels) {
            var eye = eyes[i], shaded = eyes[i], pixels = pixels, pass = SIMD2<UInt32>(1, parent)
            if i == 1, views.count == 2, parent > 0, let borrow = program.borrow, let blanked = program.blanked, let shade = eye.shadeList, let rest = eye.traceList {
                encoder.setComputePipelineState(blanked); for list in [shade, rest] { encoder.setBuffer(list, offset: 0, index: 0); dispatch(encoder, 1, 1) }
                encoder.setBytes(&frames[1], length: MemoryLayout<Frame>.stride, index: 0); encoder.setBytes(&frames[0], length: MemoryLayout<Frame>.stride, index: 12); encoder.setBytes(&pass, length: 8, index: 2)
                let theirs = eyes[0]; encoder.setBuffer(eye.blocks.last!, offset: 0, index: 3); encoder.setBuffer(eye.records, offset: 0, index: 4); if let passed = eye.passed { encoder.setBuffer(passed, offset: 0, index: 7); encoder.setBuffer(theirs.passed, offset: 0, index: 8); encoder.setBuffer(theirs.blocks.last!, offset: 0, index: 9) }
                for (k, b) in [theirs.edges, theirs.inverse, theirs.records, theirs.picture, theirs.orbits, eye.orbits, shade, shade, rest, rest].enumerated() { encoder.setBuffer(b, offset: 0, index: 13 + k) }
                encoder.setComputePipelineState(borrow); dispatch(encoder, eye, pixels)
                eye.list = rest; shaded.list = shade; pixels = .listed
            }
            encoder.setBytes(&pass, length: 8, index: 2); encoder.setBuffer(eye.records, offset: 0, index: 4)
            if let nearby = program.nearby { encoder.setComputePipelineState(nearby); dispatch(encoder, eye, pixels) }
            if let passed = eye.passed, compiled.countsPassing { encoder.setBuffer(passed, offset: 0, index: 7) }
            if let landings = program.landings {
                encoder.setComputePipelineState(landings); encoder.setThreadgroupMemoryLength(16, index: 0)
                encoder.dispatchThreadgroups(MTLSize(width: (eye.width + 31) / 32, height: (eye.height + 31) / 32, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
            encoder.setComputePipelineState(program.geometry)
            if let tracer = program.trace, let finish = program.finish, let chunks = program.chunks {
                var every = SIMD2<UInt32>(pixels == .quarter ? 2 : 1, UInt32(Self.chunk / 16)); let one = MTLSize(width: tracer.threadExecutionWidth, height: 1, depth: 1), span = 16 * Int(every.x), tall = span * Self.chunk / 256
                if pixels == .listed {
                    encoder.setComputePipelineState(chunks); encoder.setBuffer(eye.list, offset: 0, index: 0); encoder.setBuffer(chunked, offset: 0, index: 1); encoder.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                    encoder.setBytes(&frames[i], length: MemoryLayout<Frame>.stride, index: 0); bind(arena, to: encoder)
                }
                encoder.setComputePipelineState(tracer); encoder.setBytes(&every, length: 8, index: 12); if let list = eye.list { var listed: UInt32 = pixels == .listed ? 1 : 0; encoder.setBuffer(list, offset: 0, index: 10); encoder.setBytes(&listed, length: 4, index: 11) }
                if pixels == .listed { encoder.dispatchThreadgroups(indirectBuffer: chunked, indirectBufferOffset: 0, threadsPerThreadgroup: one) }
                else { encoder.dispatchThreadgroups(MTLSize(width: (eye.width + span - 1) / span, height: (eye.height + tall - 1) / tall, depth: 1), threadsPerThreadgroup: one) }
                encoder.setComputePipelineState(finish); dispatch(encoder, shaded, pixels)
            } else if let resumed = program.resumed, let noneWait = program.noneWait {
                let size = eye.width * eye.height * (compiled.countsPassing ? 40 : 16); if (waiting.first?.length ?? 0) < size { waiting = (0..<2).map { _ in device.makeBuffer(length: size, options: .storageModePrivate)! } }
                let ends = Self.rounds.reduce(into: [Int]()) { $0.append(($0.last ?? 0) + $1) } + [Int(UInt32.max >> 1)], heads = heads
                encoder.setComputePipelineState(noneWait); encoder.setBuffer(heads, offset: 0, index: 15); encoder.dispatchThreads(MTLSize(width: ends.count + 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                for (k, end) in ends.enumerated() {
                    var round = SIMD4<UInt32>(UInt32(k), k == 0 ? 0 : UInt32(ends[k - 1]), UInt32(end), 0)
                    encoder.setBytes(&round, length: 16, index: 12); encoder.setBuffer(waiting[1 - k % 2], offset: 0, index: 13); encoder.setBuffer(waiting[k % 2], offset: 0, index: 14)
                    if k == 0 { encoder.setComputePipelineState(program.geometry); dispatch(encoder, eye, pixels); encoder.setComputePipelineState(resumed) }
                    else { encoder.dispatchThreadgroups(indirectBuffer: heads, indirectBufferOffset: 16 * k, threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)) }
                }
            } else { dispatch(encoder, eye, pixels) }
            if let orbits = program.orbits {
                // How many levels share the gradient. 0 for a shape without any.
                bind(scene.nodes.map { UInt32($0.levels > 0 ? $0.levels + 1 : 0) } + [0], at: 8, to: encoder)
                encoder.setBuffer(eye.orbits, offset: 0, index: 7); encoder.setComputePipelineState(orbits); dispatch(encoder, shaded, pixels)
            }
        }
        func paint(_ which: [Int], _ pixels: Pixels) { pass(\.look) { encoder in
            encoder.setComputePipelineState(ready.look)
            encoder.setBytes(&look, length: MemoryLayout<Look>.stride, index: 1); bind(colors, at: 2, to: encoder); bind(palette, at: 5, to: encoder); if surface != nil || !scene.atmospheres.isEmpty { bind(air, at: 8, to: encoder) }
            for i in which {
                encoder.setBytes(&frames[i], length: MemoryLayout<Frame>.stride, index: 0); encoder.setBuffer(eyes[i].edges, offset: 0, index: 6)
                encoder.setBuffer(eyes[i].records, offset: 0, index: 3); encoder.setBuffer(eyes[i].picture, offset: 0, index: 4); encoder.setBuffer(eyes[i].orbits, offset: 0, index: 7); if scene.readsPassing { encoder.setBuffer(eyes[i].passed, offset: 0, index: 9) }
                dispatch(encoder, eyes[i], pixels)
            }
        } }
        // The same passes for every eye at once, one stage after another. Within a stage nothing waits.
        if compiled.overlaps, let tracer = program.trace, let shadeHits = program.finish, let chunks = program.chunks, let blanked = program.blanked, !drawn.isEmpty {
            pass(\.geometry) { e in
                func wait() { e.memoryBarrier(scope: [.buffers, .textures]) }
                var stage = 0
                func each(_ body: (Int) -> Void) { stage += 1; if stage > Self.stages { return }; for i in drawn { body(i) }; wait() }
                func eye(_ i: Int) { e.setBytes(&frames[i], length: MemoryLayout<Frame>.stride, index: 0); bind(arena, to: e); e.setBuffer(eyes[i].edges, offset: 0, index: 6); e.setBuffer(lightBuffers.last!, offset: 0, index: 5) }
                func blank(_ list: MTLBuffer?) { e.setComputePipelineState(blanked); e.setBuffer(list, offset: 0, index: 0); dispatch(e, 1, 1) }
                let shares = options.sharesRays, parent = shares ? Self.blockSizes.last! : 0, first: Pixels = program.settle != nil && shares ? .sixteenth : isAdaptive ? .quarter : .all, narrow = MTLSize(width: tracer.threadExecutionWidth, height: 1, depth: 1)
                // Traces some pixels of every eye and colours them. The list they are on, if any, is ready.
                func rays(_ pixels: Pixels) {
                    if pixels == .listed { for i in drawn { e.setComputePipelineState(chunks); e.setBuffer(eyes[i].list, offset: 0, index: 0); e.setBuffer(eyes[i].chunked, offset: 0, index: 1); dispatch(e, 1, 1) } }
                    if compiled.sharesQueue { for i in drawn { blank(eyes[i].line) } }
                    if compiled.queuesHits { for i in drawn { blank(eyes[i].traceList) } }
                    if pixels == .listed || compiled.queuesHits || compiled.sharesQueue { wait() }
                    var pass = SIMD2<UInt32>(1, parent), every = SIMD2<UInt32>(pixels == .sixteenth ? 4 : pixels == .quarter ? 2 : 1, UInt32(Self.chunk / 16)), listed: UInt32 = pixels == .listed ? 1 : 0; let span = 16 * Int(every.x), tall = span * Self.chunk / 256
                    each { i in eye(i); e.setComputePipelineState(tracer); e.setBytes(&pass, length: 8, index: 2); e.setBytes(&every, length: 8, index: 12); e.setBytes(&listed, length: 4, index: 11); e.setBuffer(eyes[i].list, offset: 0, index: 10)
                        e.setBuffer(eyes[i].blocks.last!, offset: 0, index: 3); e.setBuffer(eyes[i].records, offset: 0, index: 4); if let passed = eyes[i].passed { e.setBuffer(passed, offset: 0, index: 7) }
                        if compiled.queuesHits { e.setBuffer(eyes[i].traceList, offset: 0, index: 8); e.setBuffer(eyes[i].traceList, offset: 0, index: 9) }
                        if compiled.sharesQueue { e.setBuffer(eyes[i].line, offset: 0, index: 13); e.dispatchThreadgroups(MTLSize(width: options.seeksThinShapes && eyes[i].width * eyes[i].height < Self.fewPixels ? min(Self.workers, 256) : Self.workers, height: 1, depth: 1), threadsPerThreadgroup: narrow) }
                        else if pixels == .listed { e.dispatchThreadgroups(indirectBuffer: eyes[i].chunked, indirectBufferOffset: 0, threadsPerThreadgroup: narrow) }
                        else { e.dispatchThreadgroups(MTLSize(width: (eyes[i].width + span - 1) / span, height: (eyes[i].height + tall - 1) / tall, depth: 1), threadsPerThreadgroup: narrow) } }
                    func onHits(_ i: Int) { var eye = eyes[i]; if compiled.queuesHits { eye.list = eye.traceList }; dispatch(e, eye, compiled.queuesHits ? .listed : pixels) }
                    each { i in eye(i); e.setComputePipelineState(shadeHits); e.setBuffer(eyes[i].records, offset: 0, index: 4); onHits(i) }
                    if let orbits = program.orbits { each { i in eye(i); e.setComputePipelineState(orbits); e.setTexture(grid, index: 0); bind(scene.nodes.map { UInt32($0.levels > 0 ? $0.levels + 1 : 0) } + [0], at: 8, to: e)
                        e.setBuffer(eyes[i].records, offset: 0, index: 4); e.setBuffer(eyes[i].orbits, offset: 0, index: 7); onHits(i) } }
                    each { i in eye(i); e.setComputePipelineState(ready.look); e.setBytes(&look, length: MemoryLayout<Look>.stride, index: 1); bind(colors, at: 2, to: e); bind(palette, at: 5, to: e); if surface != nil || !scene.atmospheres.isEmpty { bind(air, at: 8, to: e) }
                        e.setBuffer(eyes[i].records, offset: 0, index: 3); e.setBuffer(eyes[i].picture, offset: 0, index: 4); e.setBuffer(eyes[i].orbits, offset: 0, index: 7); if scene.readsPassing { e.setBuffer(eyes[i].passed, offset: 0, index: 9) }
                        dispatch(e, eyes[i], pixels) }
                }
                if let bake = program.bake, let gridWanted, gridWanted != gridKey { let n = Self.gridCells
                    eye(drawn[0]); e.setTexture(grid, index: 0); e.setComputePipelineState(bake); e.dispatchThreads(MTLSize(width: n, height: n, depth: n), threadsPerThreadgroup: MTLSize(width: 4, height: 4, depth: 4)) }
                if isAdaptive { for i in drawn { blank(eyes[i].list) } }
                if shares { for (k, block) in Self.blockSizes.enumerated() { var pass = SIMD2<UInt32>(block, k == 0 ? 0 : Self.blockSizes[k - 1])
                    each { i in eye(i); e.setComputePipelineState(program.blocks); e.setBytes(&pass, length: 8, index: 2); e.setBuffer(eyes[i].blocks[max(k - 1, 0)], offset: 0, index: 3); e.setBuffer(eyes[i].blocks[k], offset: 0, index: 4)
                        dispatch(e, (eyes[i].width + Int(block) - 1) / Int(block), (eyes[i].height + Int(block) - 1) / Int(block)) } } } else { wait() }
                rays(first)
                if first == .sixteenth, let settle = program.settle {
                    each { i in eye(i); e.setComputePipelineState(settle); e.setBuffer(eyes[i].records, offset: 0, index: 3); e.setBuffer(eyes[i].picture, offset: 0, index: 4); e.setBuffer(eyes[i].orbits, offset: 0, index: 7); e.setBuffer(eyes[i].blocks.last!, offset: 0, index: 12)
                        e.setBuffer(eyes[i].list, offset: 0, index: 10); e.setBuffer(eyes[i].list, offset: 0, index: 11); dispatch(e, (eyes[i].width + 3) / 4, (eyes[i].height + 3) / 4) }
                    rays(.listed); for i in drawn { blank(eyes[i].list) }; wait()
                }
                if let interpolate = program.interpolate {
                    each { i in eye(i); e.setComputePipelineState(interpolate); var block = options.seeksThinShapes ? parent : 0; e.setBytes(&block, length: 4, index: 13); e.setBuffer(eyes[i].blocks.last!, offset: 0, index: 12); e.setBuffer(eyes[i].records, offset: 0, index: 3); e.setBuffer(eyes[i].picture, offset: 0, index: 4); e.setBuffer(eyes[i].orbits, offset: 0, index: 7)
                        e.setBuffer(eyes[i].list, offset: 0, index: 10); e.setBuffer(eyes[i].list, offset: 0, index: 11); dispatch(e, (eyes[i].width + 1) / 2, (eyes[i].height + 1) / 2) }
                    rays(.listed)
                }
            }
            for i in drawn { eyes[i].key = keys[i] }; self.frames += drawn.count; if program.bake != nil, let gridWanted { gridKey = gridWanted }
            // An eye that saw nothing new may still have new colours.
            if !isAdaptive, drawn.count < views.count { paint(views.indices.filter { !drawn.contains($0) }, .all) }
            return
        }
        func finish(_ drawn: [Int], _ painted: [Int]) {
        if !drawn.isEmpty { pass(\.geometry) { encoder in
            bind(arena, to: encoder); encoder.setBuffer(lightBuffers.last!, offset: 0, index: 5)
            if let bake = program.bake, let gridWanted, gridWanted != gridKey {   // the room kept clear is centred on the viewer, so one grid serves every eye
                let n = Self.gridCells; encoder.setBytes(&frames[drawn[0]], length: MemoryLayout<Frame>.stride, index: 0); encoder.setTexture(grid, index: 0); encoder.setComputePipelineState(bake)
                encoder.dispatchThreads(MTLSize(width: n, height: n, depth: n), threadsPerThreadgroup: MTLSize(width: 4, height: 4, depth: 4))
            } else if program.orbits != nil { encoder.setTexture(grid, index: 0) }
            if compiled.follows { bind(placed, to: encoder) }
            for i in drawn {
                let eye = eyes[i]; var parent: UInt32 = 0, frame = near[i]
                encoder.setBytes(&frame, length: MemoryLayout<Frame>.stride, index: 0); encoder.setBuffer(eye.edges, offset: 0, index: 6)
                encoder.setBuffer(eye.blocks[0], offset: 0, index: 3)
                if options.sharesRays && compiled.hasMarchedNodes {
                    encoder.setComputePipelineState(program.blocks)
                    for (k, block) in Self.blockSizes.enumerated() {
                        var pass = SIMD2<UInt32>(block, parent)
                        encoder.setBytes(&pass, length: 8, index: 2)
                        encoder.setBuffer(eye.blocks[max(k - 1, 0)], offset: 0, index: 3); encoder.setBuffer(eye.blocks[k], offset: 0, index: 4)
                        // A block sees the shape in the detail of its own size, so that it cannot step over thin folds.
                        if let at = pixelAt { var coarse = placed; coarse[at] *= Float(block); bind(coarse, to: encoder) }
                        dispatch(encoder, (eye.width + Int(block) - 1) / Int(block), (eye.height + Int(block) - 1) / Int(block))
                        parent = block
                    }
                    encoder.setBuffer(eye.blocks.last!, offset: 0, index: 3)
                    if pixelAt != nil { bind(placed, to: encoder) }
                }
                trace(encoder, i, parent, isAdaptive ? .quarter : .all)
            }
        } }
        for i in drawn { eyes[i].key = keys[i] }; self.frames += drawn.count; if program.bake != nil, let gridWanted { gridKey = gridWanted }
        guard let empty = program.emptied, let interpolate = program.interpolate else { paint(painted, .all); return }
        if drawn.isEmpty { return }
        paint(drawn, .quarter)
        pass(\.geometry) { encoder in
            bind(arena, to: encoder); encoder.setBuffer(lightBuffers.last!, offset: 0, index: 5); if program.orbits != nil { encoder.setTexture(grid, index: 0) }
            for i in drawn {
                let eye = eyes[i]
                encoder.setComputePipelineState(empty); encoder.setBuffer(eye.list, offset: 0, index: 0); dispatch(encoder, 1, 1)
                encoder.setBytes(&frames[i], length: MemoryLayout<Frame>.stride, index: 0); encoder.setBuffer(eye.records, offset: 0, index: 3); encoder.setBuffer(eye.picture, offset: 0, index: 4)
                encoder.setBuffer(eye.list, offset: 0, index: 10); encoder.setBuffer(eye.list, offset: 0, index: 11)
                if let orbits = eye.orbits, compiled.sharesEyes { encoder.setBuffer(orbits, offset: 0, index: 7) }; encoder.setBuffer(eye.edges, offset: 0, index: 6); encoder.setComputePipelineState(interpolate); var block = options.seeksThinShapes && options.sharesRays && compiled.hasMarchedNodes ? Self.blockSizes.last! : 0; encoder.setBytes(&block, length: 4, index: 13); encoder.setBuffer(eye.blocks.last!, offset: 0, index: 12); dispatch(encoder, (eye.width + 1) / 2, (eye.height + 1) / 2)
                encoder.setBuffer(eye.blocks.last!, offset: 0, index: 3); encoder.setBuffer(eye.edges, offset: 0, index: 6)
                trace(encoder, i, options.sharesRays && compiled.hasMarchedNodes ? Self.blockSizes.last! : 0, .listed)
            }
        }
        paint(drawn, .listed)
        }
        // The second eye reads what the first one has finished.
        if compiled.sharesEyes { for i in views.indices { finish(drawn.filter { $0 == i }, [i]) } } else { finish(drawn, Array(views.indices)) }
    }

    /// For a formula that follows the eye: the frames measured from the viewer, and the values with what it asked for. Single
    /// precision then holds the small distances to what is near, not where that lies in the scene. `pixelAt`: where the size of a
    /// pixel stands among them.
    private static func followed(_ scene: Scene, _ compiled: CompiledScene, _ arena: [Float], _ options: Options, _ views: [EyeView], _ frames: [Frame]) -> ([Frame], [Float], pixelAt: Int?) {
        guard compiled.follows, let view = views.first, let node = scene.nodes.first, let f = SceneCompiler.following(scene), let follows = f.follows, let from = f.eyeValues else { return (frames, arena, nil) }
        let at = view.viewer, here = SIMD4(at, 0), start = compiled.layout[node.id]!.lowerBound; var arena = arena
        func way(_ k: Int) -> Double { let w = arena[(start + 4 * k)...].prefix(4).map(Double.init); return w[0] * Double(at.x) + w[1] * Double(at.y) + w[2] * Double(at.z) + w[3] }
        let eye = SIMD3(way(0), way(1), way(2)); for k in 0..<3 { arena[start + 4 * k + 3] = 0 }
        arena[start + 13] = 1e6   // the container is not around the viewer
        func finest(_ edges: [Float]) -> Float { zip(edges, edges.dropFirst()).reduce(Float.infinity) { min($0, abs($1.1 - $1.0)) } }
        let pixel = 2 * options.hitSize * min(finest(view.columns), finest(view.rows)), first = start + SceneCompiler.placedWords + from
        for (k, v) in follows(f.values, eye, pixel).enumerated() { arena[first + k] = v }
        return (frames.map { var f = $0; f.eye -= here; f.viewer -= here; f.marched -= here; f.bounds -= here; f.spot -= here; f.grid -= here; return f }, arena, first)
    }

    /// What the atmospheres read: the way into the first shape's space, the time and the inverse of its size, then the surface's values and theirs.
    private static func air(_ scene: Scene, _ surface: Surface?) -> [SIMD4<Float>] {
        func rows(_ v: [Float]) -> [SIMD4<Float>] { (0..<4).map { SIMD4(v[4 * $0], v[4 * $0 + 1], v[4 * $0 + 2], v[4 * $0 + 3]) } }
        let place = scene.nodes.first?.placement ?? Placement(), back = simd_float3x3(place.rotation.inverse) * (1 / place.scale), move = -(back * place.position)
        return (0..<3).map { SIMD4(back[0][$0], back[1][$0], back[2][$0], move[$0]) } + [SIMD4(Float(scene.time), 1 / place.scale, 0, 0)]
            + (surface.map { s in rows(s.values) + [SIMD4(s.usesSceneColors ? 1 : 0, scene.palette?.spotSize ?? 0, scene.palette?.sunLevel ?? 1, s.sun == nil ? 0 : 1), SIMD4(s.sun ?? .zero, 0)] } ?? [])
            + scene.atmospheres.flatMap { rows($0.values) }
    }

    /// A ball that holds all mirror images of what `ball` holds. Reflecting keeps the distance to the line's point. Mirrors that
    /// fold only in part do not, so nothing is left out for them.
    private static func behind(_ mirrors: Mirrors?, _ ball: SIMD4<Float>) -> SIMD4<Float> {
        guard let m = mirrors, ball.w > 0 else { return ball }
        return SIMD4(m.centre, m.strength < 1 ? 1000 : simd_distance(m.centre, SIMD3(ball.x, ball.y, ball.z)) + ball.w)
    }

    /// As far around the viewer as soft shadows look, but no further than the shape goes. It moves by whole cells, so that
    /// what it gets slightly wrong stands still.
    private static func grid(around viewer: SIMD3<Float>, in ball: SIMD4<Float>, unit: Float) -> SIMD4<Float> {
        guard ball.w > 0 else { return .zero }
        let half = min(3 * unit, 1.05 * ball.w), cell = 2 * half / Float(gridCells), room = SIMD3<Float>(repeating: max(ball.w - half, 0)), centre = SIMD3(ball.x, ball.y, ball.z)
        return SIMD4((simd_clamp(viewer, centre - room, centre + room) / cell).rounded(.toNearestOrAwayFromZero) * cell, half)
    }

    /// Copies the last picture to a texture of the same size and shows it. Returns nil when the sizes differ.
    @discardableResult
    public func show(on drawable: MTLDrawable?, texture: MTLTexture) -> MTLCommandBuffer? {
        let (width, height) = (eyes[0].width, eyes[0].height)
        guard let picture, texture.width == width, texture.height == height else { return nil }
        let command = queue.makeCommandBuffer()!, encoder = command.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(showPipeline)
        encoder.setBuffer(picture, offset: 0, index: 0); encoder.setTexture(texture, index: 0)
        dispatch(encoder, width, height)
        encoder.endEncoding()
        if let drawable { command.present(drawable) }
        command.commit()
        return command
    }

    /// Adds the last picture of one eye to a render pass that has a depth attachment, at `corner` of its target and in `layer`.
    /// The pass must not have a rate map: the picture already has the display's own pixels, so each goes to its place as it is.
    /// `storesRoots` writes the square root of linear light, for an upscaler that wants evenly seen steps in a target of floats.
    public func show(eye i: Int, view: EyeView, corner: SIMD2<Float> = .zero, layer: Int = 0, storesRoots: Bool = false, color: MTLPixelFormat, depth: MTLPixelFormat, in encoder: MTLRenderCommandEncoder) throws {
        let format = [color.rawValue, depth.rawValue]
        if shownPipelines[format] == nil {
            let about = MTLRenderPipelineDescriptor(); about.vertexFunction = lookLibrary.makeFunction(name: "corner"); about.fragmentFunction = lookLibrary.makeFunction(name: "shown")
            about.colorAttachments[0].pixelFormat = color; about.depthAttachmentPixelFormat = depth; about.inputPrimitiveTopology = .triangle
            shownPipelines[format] = try device.makeRenderPipelineState(descriptor: about)
        }
        var frame = Frame(), layer = UInt32(layer), corner = corner, depths = SIMD2(view.depths.x, view.depths.y * view.unit)
        frame.size = SIMD2(UInt32(view.width), UInt32(view.height)); frame.right = SIMD4(view.right, 0); frame.up = SIMD4(view.up, 0); frame.forward = SIMD4(view.forward, 0)
        // A target that encodes sRGB itself, or keeps linear light, wants the colours back in linear light.
        var decodes: UInt32 = storesRoots ? 2 : [.bgra8Unorm_srgb, .rgba8Unorm_srgb, .rgba16Float].contains(color) ? 1 : 0
        let isMerged = !view.shownColumns.isEmpty, shown = isMerged ? SIMD2(view.shownColumns.count, view.shownRows.count) : SIMD2(view.width, view.height)
        var merged = isMerged ? SIMD2(UInt32(shown.x), UInt32(shown.y)) : .zero; let places = isMerged ? view.shownColumns + view.shownRows : [0]
        encoder.setFragmentBuffer(device.makeBuffer(bytes: places, length: places.count * 4, options: .storageModeShared), offset: 0, index: 9); encoder.setFragmentBytes(&merged, length: 8, index: 10)
        encoder.setRenderPipelineState(shownPipelines[format]!); encoder.setDepthStencilState(writesDepth)
        encoder.setViewport(MTLViewport(originX: Double(corner.x), originY: Double(corner.y), width: Double(shown.x), height: Double(shown.y), znear: 0, zfar: 1))
        encoder.setVertexBytes(&layer, length: 4, index: 0)
        encoder.setFragmentBytes(&frame, length: MemoryLayout<Frame>.stride, index: 0); encoder.setFragmentBytes(&depths, length: 8, index: 1)
        encoder.setFragmentBuffer(eyes[i].picture, offset: 0, index: 2); encoder.setFragmentBuffer(eyes[i].records, offset: 0, index: 3); encoder.setFragmentBuffer(eyes[i].edges, offset: 0, index: 6)
        encoder.setFragmentBytes(&corner, length: 8, index: 7); encoder.setFragmentBytes(&decodes, length: 4, index: 8)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
    }

    /// Small arenas travel with the commands; a large one, from many-faced solids, gets a buffer.
    private func bind<T: BitwiseCopyable>(_ values: [T], at index: Int = 1, to encoder: MTLComputeCommandEncoder) {
        let length = values.count * MemoryLayout<T>.stride
        if length <= 4096 { encoder.setBytes(values, length: length, index: index) } else { encoder.setBuffer(device.makeBuffer(bytes: values, length: length, options: .storageModeShared), offset: 0, index: index) }
    }

    /// Every pixel, one in each 2 by 2, or those on the eye's list.
    private enum Pixels { case all, quarter, listed, sixteenth }
    private func dispatch(_ encoder: MTLComputeCommandEncoder, _ eye: Eye, _ pixels: Pixels) {
        var listed: UInt32 = pixels == .listed ? 1 : pixels == .sixteenth ? 2 : 0
        if let list = eye.list { encoder.setBuffer(list, offset: 0, index: 10); encoder.setBytes(&listed, length: 4, index: 11) }
        if pixels == .all { dispatch(encoder, eye.width, eye.height); return }
        if pixels == .sixteenth { dispatch(encoder, (eye.width + 3) / 4, (eye.height + 3) / 4) } else if pixels == .quarter { dispatch(encoder, (eye.width + 1) / 2, (eye.height + 1) / 2) }
        else { encoder.dispatchThreadgroups(indirectBuffer: eye.list!, indirectBufferOffset: 0, threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)) }
    }
    private func dispatch(_ encoder: MTLComputeCommandEncoder, _ w: Int, _ h: Int) {
        encoder.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
    }
    private func run(_ body: (MTLComputeCommandEncoder) -> Void) -> Double {
        let command = queue.makeCommandBuffer()!, encoder = command.makeComputeCommandEncoder()!
        body(encoder); encoder.endEncoding(); command.commit(); command.waitUntilCompleted()
        precondition(command.status == .completed, "\(String(describing: command.error))")
        return (command.gpuEndTime - command.gpuStartTime) * 1000
    }
}

import Foundation
import Metal
import Testing
import simd
@testable import VerifiedEngine

@Suite("A scene's formula")
struct SceneFormulaTests {
    @Test("Every scene opens at its saved values, and changing them compiles nothing", .enabled(if: EngineTests.hasApp))
    func values() throws {
        let engine = EngineTests.engine, app = EngineTests.app
        func files(_ folder: URL, _ kind: String) throws -> [URL] { try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil).filter { $0.pathExtension == kind } }
        let kleinian = try FormulaFile(contentsOf: engine.appending(path: "Formulas/Kleinian.threshfx"))
        let formulas = SceneFile.formulas(try (files(engine.appending(path: "Formulas"), "threshfx") + files(app.appending(path: "Threshold/Examples/Formulas/DE"), "threshfx")).compactMap { try? FormulaFile(contentsOf: $0, helpers: [kleinian]) })
        let scenes = try files(app.appending(path: "Threshold/Examples/Scenes"), "thresh").compactMap { try? SceneFile(data: Data(contentsOf: $0), formulas: formulas, atmospheres: EngineTests.atmospheres, surfaces: EngineTests.surfaces) }
        var withControls = 0
        for file in scenes {
            #expect(SceneCompiler.pack(file.scene(with: [:])) == SceneCompiler.pack(file.scene))
            guard let formula = file.formula, let p = formula.parameters.first else { continue }
            withControls += 1; #expect(file.value(p).isFinite)
            let changed = file.scene(with: [p.index: file.value(p) + 0.25], iterations: file.iterations + 1), before = SceneCompiler.pack(file.scene), after = SceneCompiler.pack(changed)
            #expect(zip(before, after).filter { $0 != $1 }.count == 2, "only the value and the iterations")
            #expect(SceneCompiler.compile(changed).geometrySource == SceneCompiler.compile(file.scene).geometrySource)
        }
        #expect(withControls > 0)
    }

    @Test("The scenes that must work open whole", .enabled(if: EngineTests.hasApp))
    func mustHaves() throws {
        let engine = EngineTests.engine, app = EngineTests.app
        func files(_ folder: URL) throws -> [URL] { try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil) }
        let kleinian = try FormulaFile(contentsOf: engine.appending(path: "Formulas/Kleinian.threshfx"))
        let formulas = SceneFile.formulas(try (files(engine.appending(path: "Formulas")) + files(app.appending(path: "Threshold/Examples/Formulas/DE"))).compactMap { try? FormulaFile(contentsOf: $0, helpers: [kleinian]) })
        let scenes = try (files(app.appending(path: "Threshold/Examples/Scenes")) + files(app.appending(path: "Threshold/Examples/Music Presets")) + files(engine.appending(path: "Scenes"))).compactMap { try? SceneFile(data: Data(contentsOf: $0), formulas: formulas, atmospheres: EngineTests.atmospheres, surfaces: EngineTests.surfaces) }
        for name in ["Dancing Math", "Reap x2", "A Space Ring Odyssey", "Start", "Tuned", "Tunnel", "Mandala"] {
            let file = scenes.first { $0.name == name }
            #expect(file != nil, "\(name)"); #expect(file?.missing == [], "\(name)")
        }
    }

    @Test("A formula that says how its rays step, and which way it faces, is drawn that way")
    func ownSteps() throws {
        func file(_ march: String) throws -> FormulaFile {
            let source = """
            #define THRESHOLD_CUSTOM_RADIAL_REPEAT float2(0.7f, 0.0f)
            float DE_Ball_Dist(float3 p, FormulaParams fp, float3x3 r, int n) { return length(p) - 1.0f; }
            #define THRESHOLD_CUSTOM_NORMAL_GRADIENT ballFaces
            float3 ballFaces(float3 p, FormulaParams fp, int n, float e, float d) { return float3(0, 1, 0); }
            """
            let effect: [String: Any] = ["kind": "fractal", "id": "ball", "name": "Ball", "entry": "DE_Ball", "source": source]
            var body = effect; if !march.isEmpty { body["marchProfile"] = ["startDistance": 0.05, "hitThresholdScale": 1] }
            return try FormulaFile(data: JSONSerialization.data(withJSONObject: ["threshfx": 2, "effect": body]))
        }
        let renderer = try Renderer(device: MTLCreateSystemDefaultDevice()!), side = 64, camera = Camera(eye: SIMD3(0, 0, 3)), middle = side * side / 2 + side / 2
        func record(_ scene: Scene) throws -> Record { try renderer.render(scene, camera: camera, width: side, height: side, options: .init(hitSize: 0.1)); return renderer.records.contents().load(fromByteOffset: middle * MemoryLayout<Record>.stride, as: Record.self) }
        let stepped = try file("own"), plain = try file("")
        #expect(stepped.steps != nil && stepped.notes.isEmpty); #expect(plain.steps == nil && plain.notes.count == 1)
        var shape = stepped.formula(); let own = Scene(nodes: [Node(.formula(shape))]), usual = try record(Scene(nodes: [Node(.formula(plain.formula()))])), hit = try record(own)
        #expect(abs(hit.t - 2) < 0.01 && abs(usual.t - 2) < 0.01); #expect(hit.normal != usual.normal, "it faces the way the file says")
        #expect(SceneCompiler.compile(own).geometrySource.contains("#define STEPPED 1")); #expect(!SceneCompiler.compile(Scene(nodes: [Node(.formula(plain.formula()))])).geometrySource.contains("#define STEPPED 1"))
        // Two steps end at a jump on the way, and the ray has not landed.
        shape.steps?.count = 2; #expect(try record(Scene(nodes: [Node(.formula(shape))])).owner == Record.nothing)
        // Not with something that bends space before it, and also behind mirrors and with a palette.
        shape.steps?.count = 100; var bent = Node(.formula(shape)); bent.transforms = [Transform(.projection(radius: 1), amount: 0)]
        #expect(!SceneCompiler.compile(Scene(nodes: [bent])).geometrySource.contains("#define STEPPED 1"))
        var mirrored = own; mirrored.palette = Palette(); mirrored.mirrors = Mirrors(centre: .zero, axis: SIMD3(0, 0, 1), start: SIMD3(1, 0, 0), count: 6)
        #expect(abs(try record(mirrored).t - 2) < 0.01)
    }

    @Test("A Mandelbox file is the app's recurrence, worked out here in double precision")
    func mandelbox() throws {
        let engine = EngineTests.engine
        let f = try FormulaFile(contentsOf: engine.appending(path: "Formulas/Mandelbox.threshfx")).formula([0: 0.92, 1: 1, 2: 0.5, 3: 3.15], iterations: 5, container: 6)
        let camera = Camera(eye: SIMD3(1.3, 2, 9)), renderer = try Renderer(device: MTLCreateSystemDefaultDevice()!)
        try renderer.render(Scene(nodes: [Node(.formula(f))]), camera: camera, width: 160, height: 90)
        let records = renderer.records.contents().bindMemory(to: Record.self, capacity: 160 * 90), view = EyeView(camera, width: 160, height: 90); var hits = 0, wrong = 0
        func distance(_ at: SIMD3<Double>) -> Double {
            var p = at, w = 1.0
            for _ in 0..<5 {
                p = 2 * simd_clamp(p, SIMD3(repeating: -1), SIMD3(repeating: 1)) - p
                let k = min(max(1 / simd_length_squared(p), 1), 4) * 3.15 / 0.92; p = p * k + at; w = w * k + 1
            }
            return (simd_length(p) - 2.15) / w - pow(3.15, -4)
        }
        for y in 0..<90 { for x in 0..<160 where records[y * 160 + x].owner == 0 {
            let ray = simd_normalize(view.forward + 0.5 * (view.columns[x] + view.columns[x + 1]) * view.right + 0.5 * (view.rows[y] + view.rows[y + 1]) * view.up), t = records[y * 160 + x].t
            let p = SIMD3<Double>(view.eye) + Double(t) * SIMD3<Double>(ray); hits += 1
            if abs(simd_length(p) - 6) > 0.05, distance(p) > 0.7 * Double(t * (view.columns[1] - view.columns[0])) { wrong += 1 }
        } }
        #expect(hits > 500 && wrong <= hits / 200, "\(wrong) of \(hits)")
    }

    @Test("A formula told to gets one more iteration for each rate nearer the eye, as a value, and none where it was not asked")
    func finer() throws {
        // A ball as large as its iterations: 4 of them make it of radius 0.4.
        let source = "float DE_Grow_Dist(float3 pos, FormulaParams fp, float3x3 rot, int iterations) { return length(pos) - 0.1f * float(iterations); }\\n"
            + "float DE_Grow(float3 pos, FormulaParams fp, float3x3 rot, int iterations, int colorIterations, thread OrbitData& orbit) { return DE_Grow_Dist(pos, fp, rot, iterations); }\\n"
        let file = try FormulaFile(data: Data("{\"threshfx\": 2, \"effect\": {\"kind\": \"fractal\", \"id\": \"t.grow\", \"name\": \"Grow\", \"entry\": \"DE_Grow\", \"defaultIterations\": 4, \"source\": \"\(source)\"}}".utf8))
        let plain = file.formula(), eye = SIMD3<Float>(0, 0, 8)
        #expect(plain.values.count == 33 && plain.values[27...].allSatisfy { $0 == 0 }); #expect(plain.count == 0)
        let renderer = try Renderer(device: MTLCreateSystemDefaultDevice()!)
        func middle(_ shape: Formula, fixes: Bool = false) throws -> Float {
            var options = Renderer.Options(hitSize: 0.1); options.fixesPasses = fixes
            try renderer.render(Scene(nodes: [Node(.formula(shape))]), camera: Camera(eye: eye), width: 65, height: 65, options: options)
            return renderer.records.contents().assumingMemoryBound(to: Record.self)[32 * 65 + 32].t
        }
        // A ray stops a tenth of a pixel, about 0.01, before the ball: the balls are 0.1 apart.
        #expect(abs(try middle(plain) - 7.6) < 0.03)
        // From 8 away with a reach of 32 and a rate of 2: log 4 / log 2 = 2 more near the middle, so a radius of 0.6.
        let nearer = file.formula(finer: .init(eye: eye, reach: 32, rate: 2)); #expect(SceneCompiler.compile(Scene(nodes: [Node(.formula(nearer))]), fixesPasses: true).fixedPasses.isEmpty, "never fixed")
        #expect(SceneCompiler.compile(Scene(nodes: [Node(.formula(nearer))])).geometrySource == SceneCompiler.compile(Scene(nodes: [Node(.formula(plain))])).geometrySource, "zooming asks for no other shader")
        _ = try middle(nearer); let compiles = renderer.geometryCompiles
        #expect(abs(try middle(nearer) - 7.4) < 0.03); #expect(abs(try middle(nearer, fixes: true) - 7.4) < 0.03)
        // It takes the nearest whole number: the surface, 7.6 away, gets one more from a reach of 7.6 · √2, about 10.75. The most is kept.
        #expect(abs(try middle(file.formula(finer: .init(eye: eye, reach: 10.5, rate: 2))) - 7.6) < 0.03)
        #expect(abs(try middle(file.formula(finer: .init(eye: eye, reach: 12, rate: 2))) - 7.5) < 0.03)
        #expect(abs(try middle(file.formula(finer: .init(eye: eye, reach: 1e6, rate: 2, most: 3))) - 7.3) < 0.03)
        // Further than the reach it is the formula's own number, and so it is for a rate that proves nothing.
        #expect(abs(try middle(file.formula(finer: .init(eye: eye, reach: 2, rate: 2))) - 7.6) < 0.03)
        #expect(abs(try middle(file.formula(finer: .init(eye: eye, reach: 32, rate: 1))) - 7.6) < 0.03)
        #expect(renderer.geometryCompiles == compiles, "values, not programs")
    }

    @Test("A ray that leaves a nearer number of iterations for a further one stops at the further one's shape")
    func finerCrossing() throws {
        // A ball that shrinks with its iterations: 4 of them leave a radius of 0.8, 5 leave 0.7.
        let source = "float DE_Shrink_Dist(float3 pos, FormulaParams fp, float3x3 rot, int iterations) { return length(pos) - (1.2f - 0.1f * float(iterations)); }\\n"
            + "float DE_Shrink(float3 pos, FormulaParams fp, float3x3 rot, int iterations, int colorIterations, thread OrbitData& orbit) { return DE_Shrink_Dist(pos, fp, rot, iterations); }\\n"
        let file = try FormulaFile(data: Data("{\"threshfx\": 2, \"effect\": {\"kind\": \"fractal\", \"id\": \"t.shrink\", \"name\": \"Shrink\", \"entry\": \"DE_Shrink\", \"defaultIterations\": 4, \"source\": \"\(source)\"}}".utf8))
        let renderer = try Renderer(device: MTLCreateSystemDefaultDevice()!), eye = SIMD3<Float>(0, 0, 2), side = 65
        func records(_ shape: Formula, shares: Bool = true) throws -> [Record] {
            var options = Renderer.Options(); options.sharesRays = shares
            try renderer.render(Scene(nodes: [Node(.formula(shape))]), camera: Camera(eye: eye), width: side, height: side, options: options)
            return Array(UnsafeBufferPointer(start: renderer.records.contents().assumingMemoryBound(to: Record.self), count: side * side))
        }
        // With a reach of 1.6 and a rate of 2, 5 iterations hold within 1.6 / √2, about 1.13 of the eye, and 4 beyond. The ball of 4
        // begins 1.2 away. Just inside the sphere, the ball of 5 is 0.17 off: a step that long would end 0.1 inside the ball of 4.
        let crossing = try records(file.formula(finer: .init(eye: eye, reach: 1.6, rate: 2)))
        // A hit is half a pixel wide, about 0.01 here.
        #expect(abs(crossing[32 * side + 32].t - 1.2) < 0.012)
        // Every ray finds what the same ball finds with one number throughout, and so does each on its own.
        let plain = try records(file.formula()), alone = try records(file.formula(finer: .init(eye: eye, reach: 1.6, rate: 2)), shares: false)
        for (got, wanted) in zip(crossing + alone, plain + plain) { #expect(got.owner == wanted.owner && (got.owner == Record.nothing || abs(got.t - wanted.t) < 0.03), "\(got.t) for \(wanted.t)") }
        // Nearer, the sphere cuts the ball of 4, which begins 0.7 away: within 1.1 / √2 there is only the ball of 5, which
        // begins beyond it. So the ray meets the ball of 4 where the sphere is, about 0.78 away.
        let near = SIMD3<Float>(0, 0, 1.5), cut = file.formula(finer: .init(eye: near, reach: 1.1, rate: 2))
        try renderer.render(Scene(nodes: [Node(.formula(cut))]), camera: Camera(eye: near), width: side, height: side)
        #expect(abs(renderer.records.contents().assumingMemoryBound(to: Record.self)[32 * side + 32].t - 1.1 / Float(2).squareRoot()) < 0.012)
        // Values that prove nothing, or add nothing, leave the formula as it was, number written in and all.
        for none in [FormulaFile.Finer(eye: eye, reach: 1.6, rate: 2, most: 0), .init(eye: eye, reach: 1.6, rate: 2, most: -3), .init(eye: SIMD3(.nan, 0, 0), reach: 1.6, rate: 2), .init(eye: eye, reach: .nan, rate: 2), .init(eye: eye, reach: 1.6, rate: .infinity)] {
            let shape = file.formula(finer: none); #expect(shape.values == file.formula().values && shape.count == 0 && shape.eyeValues == nil)
        }
    }
}

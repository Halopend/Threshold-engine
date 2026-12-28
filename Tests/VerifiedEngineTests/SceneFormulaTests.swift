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
        func record(_ scene: Scene) throws -> Record { try renderer.render(scene, camera: camera, width: side, height: side); return renderer.records.contents().load(fromByteOffset: middle * MemoryLayout<Record>.stride, as: Record.self) }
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
}

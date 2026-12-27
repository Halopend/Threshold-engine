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
        for name in ["Dancing Math", "Reap x2", "Clowning Around", "A Space Ring Odyssey", "Start", "Tuned", "Tunnel", "Mandala"] {
            let file = scenes.first { $0.name == name }
            #expect(file != nil, "\(name)"); #expect(file?.missing == [], "\(name)")
        }
        // Rays went through surfaces where its formula jumps from one wedge to the next.
        guard var file = scenes.first(where: { $0.name == "Clowning Around" }), case .formula(let formula) = file.scene.nodes[0].content else { return }
        let renderer = try Renderer(device: MTLCreateSystemDefaultDevice()!), side = 200; file.scene.atmospheres = []
        func depths(step: Float, _ options: Renderer.Options) throws -> [Float] {
            var careful = formula; careful.step = step; file.scene.nodes[0].content = .formula(careful); try renderer.render(file.scene, camera: file.camera, width: side, height: side, options: options)
            return UnsafeBufferPointer(start: renderer.records.contents().bindMemory(to: Record.self, capacity: side * side), count: side * side).map { $0.owner == Record.nothing ? .infinity : $0.t }
        }
        let truth = try depths(step: 0.05, .init(sharesRays: false, castsShadows: false, steps: 20000)), usual = try depths(step: 1, .init(castsShadows: false))
        let past = zip(usual, truth).count { $1.isFinite && $0 > 1.02 * $1 }; #expect(past < side * side / 200, "\(past) of \(side * side)")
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

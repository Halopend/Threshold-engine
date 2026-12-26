import Metal
import VerifiedEngine

/// Some scenes' formulas say that surfaces are further away than they are. Rays then jump past them, and whole blocks of
/// pixels do so together. Shorter steps cure it and cost speed, so each scene gets the longest ones that leave no blocks
/// behind, found by drawing its first view beside one with very short steps.
enum StepLength {
    private static let choices: [Float] = [1, 0.8, 0.65, 0.5], size = SIMD2(1024, 992)

    /// The share of its distance each step should go, or nil where that is not known to help.
    static func find(_ file: SceneFile, device: MTLDevice) throws -> Float? {
        let formulas = file.scene.nodes.compactMap { node in if case .formula(let f) = node.content { f } else { nil } }
        guard !formulas.isEmpty, formulas.allSatisfy(\.sharesRays) else { return nil }   // one that jumps on purpose is not cured by this
        let renderer = try Renderer(device: device); renderer.keepsFrames = false
        var camera = file.camera; camera.fieldOfView = 1.6; let view = EyeView(camera, width: size.x, height: size.y)
        func depths(_ step: Float, _ options: Renderer.Options) throws -> [Float] {
            var scene = file.scene.stepping(step); scene.palette = nil
            try renderer.render(scene, views: [view], options: options)
            let records = renderer.records.contents().assumingMemoryBound(to: Record.self)
            return (0..<size.x * size.y).map { records[$0].owner == Record.nothing ? .infinity : records[$0].t }
        }
        let truth = try depths(0.25, .init(sharesRays: false, castsShadows: false, steps: 6000))
        for step in choices.dropLast() where holes(try depths(step, .init(castsShadows: false)), truth) <= 10 { return step }
        return choices.last
    }

    /// Tiles of 8 by 8 pixels where most rays went past what is there.
    private static func holes(_ drawn: [Float], _ truth: [Float]) -> Int {
        var count = 0
        for y in stride(from: 0, to: size.y, by: 8) { for x in stride(from: 0, to: size.x, by: 8) {
            var past = 0
            for j in 0..<8 { for i in 0..<8 { let k = (y + j) * size.x + x + i; if truth[k] < .infinity && drawn[k] > 1.02 * truth[k] { past += 1 } } }
            if past > 40 { count += 1 }
        } }
        return count
    }
}

extension VerifiedEngine.Scene {
    /// The same scene, with every formula's steps this much shorter.
    func stepping(_ share: Float) -> VerifiedEngine.Scene {
        var scene = self
        for i in scene.nodes.indices { if case .formula(var f) = scene.nodes[i].content { f.step *= share; scene.nodes[i].content = .formula(f) } }
        return scene
    }
}

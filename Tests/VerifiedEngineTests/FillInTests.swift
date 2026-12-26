import Metal
import Testing
import simd
@testable import VerifiedEngine

@Suite("Fewer pixels", .serialized)
struct FillInTests {
    let renderer = try! Renderer(device: MTLCreateSystemDefaultDevice()!)
    func draw(_ scene: Scene, _ fills: Bool, _ width: Int, _ height: Int) throws -> [Record] {
        var options = Renderer.Options(); options.fillsIn = fills
        try renderer.render(scene, camera: Camera(eye: SIMD3(2.4, 1.9, 4.2)), width: width, height: height, options: options)
        return Array(UnsafeBufferPointer(start: renderer.records.contents().bindMemory(to: Record.self, capacity: width * height), count: width * height))
    }

    @Test("Filled pixels lie on the surface they are between, and edges and thin shapes are drawn", arguments: [(320, 180), (321, 179)])
    func same(width: Int, height: Int) throws {
        let level = PolytopeRepeat.Level(group: .cube, corner: 2, distance: 1.3, ratio: 0.4, turn: 0.3, shape: .solid(corner: 2))
        let scenes = [Scene(nodes: [Node(.polytopeRepeat(PolytopeRepeat(shape: .solid(corner: 2), levels: [level, level])))]),
                      Scene(nodes: [Node(.solid(Solid(.dodecahedron)))]), Scene(nodes: [Node(.formula(.mandelbox(iterations: 6)), placement: Placement(scale: 0.3))])]
        for scene in scenes {
            let all = try draw(scene, false, width, height), few = try draw(scene, true, width, height), hits = all.count { $0.owner != Record.nothing }
            #expect(hits > 1000)
            let missed = zip(all, few).count { $0.owner != $1.owner }, deep = zip(all, few).count { $0.owner == $1.owner && $0.owner != Record.nothing && abs($0.t - $1.t) > 0.01 * $0.t }
            #expect(missed <= hits / 200, "\(missed) of \(hits)"); #expect(deep <= hits / 100, "\(deep) of \(hits)")
        }
    }
}

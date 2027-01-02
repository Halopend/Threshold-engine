import Metal
import Testing
import simd
@testable import VerifiedEngine

@Suite("Glimpses")
struct GlimpsesTests {
    private static let ball = "static float test_ball(float3 p, constant float* v) { return length(p) - v[0]; }"
    private static func scene(_ radius: Float, at place: SIMD3<Float> = .zero, clearing: Clearing? = nil) -> Scene {
        Scene(nodes: [Node(.formula(Formula(function: "test_ball", source: ball, values: [radius], container: 100)), placement: Placement(position: place))], clearing: clearing)
    }
    private static func from(_ eye: SIMD3<Float>, scale: Float = 1) -> Glimpses.View {
        Glimpses.View(sceneFromEye: simd_float4x4(SIMD4(scale, 0, 0, 0), SIMD4(0, scale, 0, 0), SIMD4(0, 0, scale, 0), SIMD4(eye, 1)), first: 0.02, far: 100)
    }
    /// The middle four of side `k`.
    private static func middle(_ picture: [Float], _ k: Int) -> [Float] { [3, 4].flatMap { y in [3, 4].map { picture[((k / 3) * 8 + y) * 24 + (k % 3) * 8 + $0] } } }

    @Test("Each picture has its own values, more of them than go to the GPU at once")
    func values() async throws {
        let glimpses = try Glimpses(device: MTLCreateSystemDefaultDevice()!, scene: Self.scene(1)), radii = (0..<150).map { 0.8 + Float($0) * 0.01 }
        let seen = try await glimpses.pictures(radii.map { Self.scene($0) }, from: Self.from(SIMD3(0, 0, 4)))
        #expect(seen.count == 150)
        for (radius, picture) in zip(radii, seen) {
            #expect(picture.count == 384)
            // The middle four look an eighth to the side and up, and a ray lands once the ball is within 0.03 of its length.
            let along = 4 / Float(1 + 2.0 / 64).squareRoot(); func reached(_ r: Float) -> Float { along - (r * r - 16 + along * along).squareRoot() }
            for v in Self.middle(picture, 0) { #expect(1 / v <= reached(radius) + 0.001 && 1 / v >= reached(radius + 0.03 * 4) - 0.001, "a ball of \(radius): \(1 / v) away") }
            for k in 1..<6 { #expect(Self.middle(picture, k) == [0, 0, 0, 0]) }
        }
    }

    @Test("The six sides are ahead, right, back, left, up and down, and the scene may be resized")
    func sides() async throws {
        let ways: [SIMD3<Float>] = [SIMD3(0, 0, -1), SIMD3(1, 0, 0), SIMD3(0, 0, 1), SIMD3(-1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, -1, 0)]
        let glimpses = try Glimpses(device: MTLCreateSystemDefaultDevice()!, scene: Self.scene(1))
        let seen = try await glimpses.pictures(ways.map { Self.scene(1, at: 5 * $0) }, from: Self.from(.zero, scale: 2))
        for (k, picture) in seen.enumerated() { for other in 0..<6 {
            if other == k { for v in Self.middle(picture, k) { #expect(abs(1 / v - 2) < 0.2, "4 of the scene's units are 2 of the viewer's") } } else { #expect(Self.middle(picture, other) == [0, 0, 0, 0]) }
        } }
    }

    @Test("A window ahead shows only what is in it, and the room kept clear is clear")
    func window() async throws {
        let device = MTLCreateSystemDefaultDevice()!, glimpses = try Glimpses(device: device, scene: Self.scene(1)); var view = Self.from(SIMD3(0, 0, 4)); view.ahead = SIMD4(0, 0, 0.1, 0.1)
        #expect(try await glimpses.pictures([Self.scene(1)], from: view)[0].allSatisfy { $0 > 0 })
        view.ahead = SIMD4(1, 0, 0.1, 0.1); #expect(try await glimpses.pictures([Self.scene(1)], from: view)[0].allSatisfy { $0 == 0 })
        // Inside the ball, with a room of 1 cleared: the wall is there, and not at once.
        let clear = Self.scene(3, clearing: Clearing(radius: 1)), inside = try Glimpses(device: device, scene: clear); var around = Self.from(.zero); around.near = 0.5
        for v in try await inside.pictures([clear], from: around)[0] { #expect(abs(v - 0.5) < 0.1) }
        await #expect(throws: Glimpses.Problem.self) { try await glimpses.pictures([clear], from: around) }
    }
}

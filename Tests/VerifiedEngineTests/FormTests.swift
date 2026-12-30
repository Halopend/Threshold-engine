import Foundation
import Metal
import Testing
import simd
@testable import VerifiedEngine

/// The app's plain shapes that no mirrors make, against what each one is: which points are in it. Uses none of their distances.
@Suite("Forms", .serialized)
struct FormTests {
    typealias V = SIMD3<Double>
    let renderer = try! Renderer(device: MTLCreateSystemDefaultDevice()!)

    /// The app's number for a shape, two sizes it might have, and whether a point is in it.
    static let shapes: [(kind: FormKind, number: Int, a: Double, b: Double, holds: @Sendable (V) -> Bool)] = [
        (.roundedBox, 1, 1, 0.3, { p in simd_length(simd_max(simd_abs(p) - 0.7, .zero)) < 0.3 }),
        (.torus, 2, 1, 0.25, { p in simd_length(p - simd_normalize(V(p.x, 0, p.z))) < 0.25 }),
        (.capsule, 5, 1, 0.35, { p in simd_length(p - V(0, min(max(p.y, -1), 1), 0)) < 0.35 }),
        (.cylinder, 6, 1, 0.75, { p in abs(p.y) < 1 && p.x * p.x + p.z * p.z < 0.5625 }),
        (.cone, 7, 1, 0.85, { p in abs(p.y) < 1 && (p.x * p.x + p.z * p.z).squareRoot() < 0.85 * (1 - p.y) / 2 }),
        (.hexagonalPrism, 8, 1, 0.85, { p in abs(p.y) < 1 && (0..<6).allSatisfy { k in let t = Double(k) * .pi / 3; return p.x * sin(t) + p.z * cos(t) < 0.85 } }),
        (.pyramid, 9, 1.6, 0.9, { p in abs(p.y) < 0.8 && max(abs(p.x), abs(p.z)) < 0.9 * (0.8 - p.y) / 1.6 }),
        // Inside the box, and near its side along two axes at least.
        (.boxFrame, 14, 1, 0.1, { p in let q = simd_abs(p); return q.max() < 1 && (0..<3).count { q[$0] > 0.8 } >= 2 }),
        (.infiniteCross, 15, 0.33, 0, { p in let q = simd_abs(p); return (0..<3).count { q[$0] < 0.33 } >= 2 }),
        (.slab, 16, 0.25, 0, { p in abs(p.y) < 0.25 }),
        (.ellipsoid, 17, 1, 0.6, { p in p.x * p.x + p.z * p.z + p.y * p.y / 0.36 < 1 }),
        (.superquadric, 18, 1, 4, { p in let s = p * p; return simd_dot(s, s) < 1 }),
        (.link, 19, 0.6, 0.18, { p in let y = p.y - min(max(p.y, -0.6), 0.6), r = (p.x * p.x + y * y).squareRoot() - 0.6; return r * r + p.z * p.z < 0.0324 }),
        (.gyroid, 20, 2, 0.08, { p in let k = Double.pi; return abs(sin(k * p.x) * cos(k * p.y) + sin(k * p.y) * cos(k * p.z) + sin(k * p.z) * cos(k * p.x)) < 0.08 * 3.0.squareRoot() * k }),
        (.schwarzP, 21, 2, 0.08, { p in let k = Double.pi; return abs(cos(k * p.x) + cos(k * p.y) + cos(k * p.z)) < 0.08 * 3.0.squareRoot() * k }),
        (.cuboctahedron, 22, 1, 0, { p in let q = simd_abs(p), s = 0.5.squareRoot(); return q.max() < s && q.sum() < 2 * s }),
        (.stellatedOctahedron, 24, 1, 0, { p in [1.0, -1].contains { s in let q = s * p; return q.x + q.y + q.z < 1 && q.x - q.y - q.z < 1 && q.y - q.x - q.z < 1 && q.z - q.x - q.y < 1 } }),
    ]
    static func scene(_ number: Int, _ a: Double, _ b: Double, _ copies: String = "", _ warps: String = "") throws -> SceneFile {
        try SceneFile(data: Data("""
        {"name":"S","fractalType":"constructionPrimitive","fractalIterations":8,"formulaParamValues":[\(number),\(a),\(b),0,0],"position":[0,0,0],"scale":1,"spaceWarpOps":[\(warps)],
         "sceneState":{"geometry":{"scenePrimitives":[],"primitiveRepeats":[\(copies)]}}}
        """.utf8), formulas: [:])
    }
    /// Draws a scene, which the app turns a quarter first, and follows some rays point by point: nothing before a hit, the shape right after it, and nothing where none is.
    func check(_ scene: Scene, eye: V, hits least: Int, _ note: String, holds: (V) -> Bool) throws {
        let side = 240, f = -simd_normalize(eye), r = simd_normalize(simd_cross(f, V(0, 1, 0))), u = simd_cross(r, f), px = 2 * tan(0.4) / Double(side), far = simd_length(eye) + 3
        try renderer.render(scene, camera: Camera(eye: SIMD3<Float>(eye), fieldOfView: 0.8), width: side, height: side, options: .init(hitSize: 0.1))
        let drawn = UnsafeBufferPointer(start: renderer.records.contents().bindMemory(to: Record.self, capacity: side * side), count: side * side), turn = simd_quatd(angle: .pi / 2, axis: V(0, 1, 0))
        var hits = 0, wrong = 0
        for i in stride(from: 0, to: side * side, by: 101) {
            let d = simd_normalize(f + (Double(i % side) - Double(side - 1) / 2) * px * r - (Double(i / side) - Double(side - 1) / 2) * px * u), isHit = drawn[i].owner == 0, t = isHit ? Double(drawn[i].t) : far
            func at(_ t: Double, _ off: V = .zero) -> Bool { holds(turn.act(eye + t * d + off)) }
            if isHit { hits += 1 }
            // Within a pixel of an edge either answer will do.
            let size = 1.5 * px * t, passed = stride(from: 0.03, to: t - 3 * size, by: 0.03).contains { s in at(s) && [r, -r, u, -u].allSatisfy { at(s, 1.5 * px * s * $0) } }
            let lands = !isHit || (0...3).contains { k in at(t + Double(k) * 0.7 * size) || [r, -r, u, -u].contains { at(t + Double(k) * 0.7 * size, size * $0) } }
            if passed || !lands { wrong += 1 }
        }
        #expect(hits > least && Double(wrong) < 0.02 * Double(hits), "\(note): \(wrong) wrong, \(hits) hits")
    }

    @Test("Every form is the shape it is named after, alone and through transforms", arguments: shapes.map(\.kind))
    func alone(kind: FormKind) throws {
        let (_, number, a, b, holds) = Self.shapes.first { $0.kind == kind }!, file = try Self.scene(number, a, b); #expect(file.missing.isEmpty)
        // An endless one is looked at from a place it leaves free.
        let eye: V = switch kind { case .infiniteCross: V(2.1, 1.7, 2.6); case .gyroid: V(0.45, 0.62, 0.52); case .schwarzP: V(0.05, 0.1, 0.15); default: V(2.1, 1.7, 2.6) }
        try check(file.scene, eye: eye, hits: 40, "\(kind)", holds: holds)
        let folded = try Self.scene(number, a, b, "", #"{"type":12,"axis":[1,0,0],"strength":1,"p1":0.2,"p2":0}"#)   // a mirror at x = 0.2
        #expect(folded.missing.isEmpty && folded.scene.nodes[0].transforms.count >= 1)
        try check(folded.scene, eye: eye, hits: 40, "\(kind) folded") { p in holds(Self.mirrored(p)) }
    }
    static func mirrored(_ p: V) -> V { V(p.x < 0.2 ? 0.4 - p.x : p.x, p.y, p.z) }

    @Test("A form fits its ball, and is touched where it ends", arguments: shapes.map(\.kind).filter { !$0.isEndless })
    func contact(kind: FormKind) {
        let (_, _, a, b, holds) = Self.shapes.first { $0.kind == kind }!, form = Form(kind, Float(a), Float(b)); var furthest = 0.0
        for i in 0..<400 {   // directions spread evenly
            let y = 1 - (Double(i) + 0.5) / 200, t = 2.399963 * Double(i), r = (1 - y * y).squareRoot(), u = V(r * cos(t), y, r * sin(t))
            let last = stride(from: 2.6, to: 0, by: -0.002).first { holds($0 * u) } ?? 0, touch = Double(form.contact(SIMD3<Float>(u)))
            furthest = max(furthest, last)
            // A hole has no surface to touch: there it is how far the shape reaches that way.
            if [.torus, .link, .boxFrame].contains(kind) { #expect(touch > last - 0.003) } else { #expect(abs(touch - last) < 0.004, "\(kind) \(u): \(touch), \(last)") }
        }
        #expect(furthest < Double(form.reach) + 0.003); #expect(abs(form.fitted.reach - 1) < 1e-5)
    }

    /// Where the app puts copies: a corner, an edge's middle and a face's of each solid that meet.
    static func places(_ polytope: String) -> [V] {
        let phi = (1 + 5.0.squareRoot()) / 2
        let all: [V] = switch polytope {
        case "tetrahedron": [V(1, 1, -1), V(1, 0, 0), V(1, 1, 1)]
        case "cube": [V(1, 1, 1), V(1, 1, 0), V(1, 0, 0)]
        case "octahedron": [V(1, 0, 0), V(1, 1, 0), V(1, 1, 1)]
        case "icosahedron": [V(1, 0, phi), V(0, 0, 1), V(0, phi, 2 * phi + 1)]
        default: [V(0, phi, 2 * phi + 1), V(0, 0, 1), V(1, 0, phi)]
        }
        return all.map(simd_normalize)
    }

    /// Into the part of space around those three places, mirror by mirror.
    static func fold(_ polytope: String) -> (V) -> V {
        let w = places(polytope), mirrors = (0..<3).map { i in let n = simd_normalize(simd_cross(w[(i + 1) % 3], w[(i + 2) % 3])); return simd_dot(n, w[i]) < 0 ? -n : n }
        return { p in var p = p, moved = true; while moved { moved = false; for m in mirrors { let a = simd_dot(p, m); if a < -1e-12 { p -= 2 * a * m; moved = true } } }; return p }
    }

    @Test("Copies on another solid than the level before stand where the app puts them", arguments: [("icosahedron", "cube"), ("cube", "icosahedron"), ("tetrahedron", "dodecahedron"), ("icosahedron", "tetrahedron")])
    func mixed(first: String, second: String) throws {
        let file = try Self.scene(0, 1, 0, #"{"polytope":"\#(first)","position":"corners","size":0.45,"gap":0.1,"levels":2,"rules":[{},{},{"polytope":"\#(second)","position":"faces"}]}"#); #expect(file.missing.isEmpty)
        let one = Self.fold(first), two = Self.fold(second), away = 1.1 * 1.45, site = Self.places(first)[0], last = Self.places(second)[2]
        try check(file.scene, eye: V(3.4, 2.9, 4.6), hits: 40, "balls on a \(first), then a \(second)") { p in
            let q = (one(p) - away * site) / 0.45; return min(simd_length(p), simd_length(q), simd_length((two(q) - away * last) / 0.45)) < 1
        }
    }

    @Test("Repeated forms stand where the app puts them, whatever solid they sit on, with a shape of its own for a level", arguments: ["tetrahedron", "cube", "octahedron", "icosahedron", "dodecahedron"], ["corners", "edges", "faces"])
    func repeated(polytope: String, position: String) throws {
        let site = Self.places(polytope)[["corners", "edges", "faces"].firstIndex(of: position)!], fold = Self.fold(polytope)
        for (first, second) in [(FormKind.boxFrame, FormKind.boxFrame), (.cone, .link)] {
            let one = Self.shapes.first { $0.kind == first }!, two = Self.shapes.first { $0.kind == second }!
            let rule = first == second ? "" : #","rules":[{},{},{"shape":{"kind":"\#(second.rawValue)","a":\#(two.a),"b":\#(two.b)}}]"#
            let file = try Self.scene(one.number, one.a, one.b, #"{"polytope":"\#(polytope)","position":"\#(position)","size":0.45,"gap":0.1,"levels":2\#(rule)}"#); #expect(file.missing.isEmpty)
            let forms = [Form(first, Float(one.a), Float(one.b)), Form(first, Float(one.a), Float(one.b)), Form(second, Float(two.a), Float(two.b))], u = SIMD3<Float>(site)
            let away = (1...2).map { 1.1 * Double(forms[$0 - 1].contact(u) + 0.45 * forms[$0].contact(-u)) }
            try check(file.scene, eye: V(3.4, 2.9, 4.6), hits: 40, "\(first), \(second) on \(position) of a \(polytope)") { p in
                if one.holds(p) { return true }
                let q = (fold(p) - away[0] * site) / 0.45; if one.holds(q) { return true }
                return two.holds((fold(q) - away[1] * site) / 0.45)
            }
        }
    }

    @Test("A palette colours a form by the way to its middle, at its own size, whatever is in front of it", arguments: ["", #"{"type":12,"axis":[1,0,0],"strength":1,"p1":-1,"p2":0}"#], [0, 2])
    func palette(warp: String, levels: Int) throws {
        let copies = levels == 0 ? "" : #"{"polytope":"cube","position":"faces","size":0.45,"gap":1,"levels":\#(levels)}"#
        var scene = try Self.scene(5, 0.4, 0.15, copies, warp).scene, palette = Palette(); let eye = SIMD3<Float>(0.3, 0.2, 2.4)
        palette.stops = [SIMD4(1, 0, 0, 0), SIMD4(0, 0, 1, 1)]; palette.mapping = .trap; scene.palette = palette
        try renderer.render(scene, camera: Camera(eye: eye, fieldOfView: 0.8), width: 200, height: 200)
        let records = renderer.records.contents().bindMemory(to: Record.self, capacity: 40000), picture = renderer.picture.contents().bindMemory(to: SIMD4<UInt8>.self, capacity: 40000)
        let f = -simd_normalize(eye), r = simd_normalize(simd_cross(f, SIMD3(0, 1, 0))), u = simd_cross(r, f), px = 2 * tan(Float(0.4)) / 200; var near = 0, far = 0
        for i in 0..<40000 where records[i].owner == 0 && records[i].level == 0 {   // a capsule, red at its middle and bluer at its ends. A mirror's image of it is further off
            let d = simd_normalize(f + (Float(i % 200) - 99.5) * px * r - (Float(i / 200) - 99.5) * px * u), away = simd_length(eye + records[i].t * d), c = picture[i]
            if away < 0.25 { near += 1; #expect(c.x > c.z) } else if away > 0.52, away < 0.6 { far += 1; #expect(c.z >= c.x) }
        }
        #expect(near > 50 && far > 20, "\(near) near, \(far) far")
    }

    @Test("Sizing a form or moving its copies does not compile, a level's colour is its own, and asking for exact edges still draws it")
    func values() throws {
        func node(_ b: Float, _ distance: Float) -> Node { Node(.polytopeRepeat(PolytopeRepeat(shape: .form(Form(.boxFrame, 1, b)), levels: [.init(group: .cube, corner: 2, distance: distance, ratio: 0.45, shape: .form(Form(.boxFrame, 1, b)))]))) }
        var scene = Scene(nodes: [node(0.1, 1.3)]); let camera = Camera(eye: SIMD3(2.4, 1.9, 4.2))
        func draw(_ options: Renderer.Options = .init()) throws -> (records: [Record], picture: [SIMD4<UInt8>]) {
            try renderer.render(scene, camera: camera, width: 200, height: 200, options: options)
            return (Array(UnsafeBufferPointer(start: renderer.records.contents().bindMemory(to: Record.self, capacity: 40000), count: 40000)), Array(UnsafeBufferPointer(start: renderer.picture.contents().bindMemory(to: SIMD4<UInt8>.self, capacity: 40000), count: 40000)))
        }
        let plain = try draw(), compiles = renderer.geometryCompiles
        scene.nodes[0].levelColors = [1: SIMD3(1, 0, 0)]; let coloured = try draw(); var own = 0
        for i in 0..<40000 { let isOwn = plain.records[i].owner == 0 && plain.records[i].level == 1; if isOwn { own += 1; #expect(coloured.picture[i].y == 0) } else { #expect(coloured.picture[i] == plain.picture[i]) } }
        #expect(own > 200)
        scene.nodes[0].content = node(0.2, 1.4).content; let thicker = try draw(); #expect(renderer.geometryCompiles == compiles)
        for options in [Renderer.Options(isExact: true), .init(isLocked: true)] {
            let other = try draw(options), apart = zip(thicker.records, other.records).count { $0.owner != $1.owner || $0.owner == 0 && abs($0.t - $1.t) > 0.01 * $0.t }; #expect(apart < 100, "\(apart)")
        }
    }
}

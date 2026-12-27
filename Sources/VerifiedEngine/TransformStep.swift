import Foundation
import simd

/// One step of a scene's list of transforms, as the app edits and saves it: a kind by its number, and that kind's own numbers.
/// The app's live scenes and its files are both read through this, so they cannot differ.
public struct TransformStep: Sendable {
    /// The general Möbius step: an inversion, if it has one, then a similarity.
    public struct Mobius: Sendable {
        public var inverts = false, limitsStretch = true, scale: Float = 1, radius: Float = 1
        public var centre = SIMD3<Float>(), move = SIMD3<Float>(), axis = SIMD3<Float>(0, 1, 0), degrees: Float = 0
        public init() {}
    }
    public var kind: Int, strength: Float, p1: Float, p2: Float, p3: Float, axis: SIMD3<Float>, mobius: Mobius?
    /// Steps in a row with the same group run together, over and over.
    public var group: String?, passes = 1
    /// Whether each pass of its group adds the point the group started from. The engine has no such group.
    public var addsStart = false
    public init(kind: Int, strength: Float, p1: Float, p2: Float, p3: Float = 1, axis: SIMD3<Float>, mobius: Mobius? = nil) {
        self.kind = kind; self.strength = strength; self.p1 = p1; self.p2 = p2; self.p3 = p3; self.axis = axis; self.mobius = mobius
    }

    /// The engine's transforms for it, or nil when it has none. The limits are the app's own.
    var transforms: [Transform]? {
        let o = self, p = Int(max(o.p1.rounded(), 2)), q = Int(max(o.p2.rounded(), 2))
        func made(_ map: SpaceMap, whole: Bool = false) -> [Transform] { [Transform(map, amount: whole ? 1 : o.strength)] }
        // Rings that begin at R are rings that begin at 1, seen through a scale by R.
        // The scale passes through the blend and the turn, so this holds at every amount.
        func begun(at radius: Float, _ rings: [Transform]) -> [Transform] {
            let start = max(radius, 0.05)
            return start == 1 ? rings : [Transform(.scale(1 / start))] + rings + [Transform(.scale(start))]
        }
        func turn(_ degrees: Float, _ axis: SIMD3<Float>) -> simd_quatf { simd_quatf(angle: degrees * .pi / 180, axis: simd_length(axis) > 1e-6 ? simd_normalize(axis) : SIMD3(0, 1, 0)) }
        switch o.kind {
        case 0: return o.strength > 0 ? made(.twist(axis: o.axis, turn: (o.p2 > 0.5 ? -1.5 : 1.5) * o.strength), whole: true) : []
        case 1: return o.strength > 0 ? made(.bend(axis: o.axis, turn: 1.5 * o.strength), whole: true) : []
        case 2:   // a mirror for each axis, as strong as its share
            return [SIMD3<Float>(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)].map { Transform(.planeFold(normal: $0, distance: 0), amount: min(max(o.strength, 0), 1) * simd_dot(simd_clamp(o.axis, .zero, .one), $0)) }
        case 3: return made(.boxFold(limit: max(o.p1, 0.01) * o.axis, repeats: o.p2 > 0.5))
        case 4: let inner = max(o.p1, 0.01); return made(.sphereFold(inner: inner, outer: max(o.p2, inner + 0.01)))
        case 5: return made(.inversion(centre: o.axis, radius: max(o.p1, 0.05)))
        case 6: return made(.kaleidoscope(segments: o.p1, rotation: o.p2 * .pi / 180, axis: o.axis))
        case 7: return made(.ripple(axis: o.axis, height: max(o.strength, 0), frequency: max(o.p1, 0.01), phase: o.p2 * .pi / 180), whole: true)
        case 8: let inner = max(o.p1, 0.05); return made(.tubeFold(inner: inner, outer: max(o.p2, inner + 0.05), axis: o.axis))
        case 9: return o.p2 == 0 ? made(.shells(spacing: o.p1)) : nil
        case 10: return begun(at: o.axis.x, made(.scaleRepeat(ratio: o.p1, phase: o.p2)))
        case 11:
            // Curved honeycombs and round solids. Flat ones and other curved tilings are not here yet.
            guard 2 * (p + q) > p * q else { return nil }
            let r = Int(max(o.axis.x.rounded(), 0)), size = o.axis.y > 0 ? o.axis.y : 1
            guard r >= 3, p >= 3, q >= 3 else { return made(.mirrors(p: p, q: q, turn: o.axis.z)) }
            let a = cos(Double.pi / Double(q)) / sin(Double.pi / Double(p)), c = cos(Double.pi / Double(r))
            if c * c > 1 - a * a + 1e-6 { return made(.honeycomb(p: p, q: q, r: r, size: size, turn: o.axis.z)) }
            return c * c < 1 - a * a - 1e-6 ? made(.mirrors(p: p, q: q, turn: o.axis.z)) : nil
        case 12: return made(.planeFold(normal: o.axis, distance: o.p1))
        case 13: return made(.mengerFold)
        case 14:
            let size = max(o.p1, 0.05)
            func edge(_ s: Float) -> Float { s < 0.05 ? 0 : max(size * s, 0.05) }
            return made(.tiling(cell: SIMD3(edge(o.axis.x), edge(o.axis.y), edge(o.axis.z)), mirrored: o.p2 > 0.5))
        case 15: return made(.scale(o.strength))
        case 16: return made(.offsetFold(o.axis))
        case 17:
            let outer = max(o.axis.x, 0.05)
            return made(.mandelboxStep(limit: max(o.p1, 0.01), inner: min(max(o.p2, 0.01), 0.99 * outer), outer: outer, scale: o.strength))
        case 18: return made(.mirrors(p: 5, q: 3, turn: o.axis.z))
        case 19: return made(.compression(radius: max(o.p1, 0.1), width: min(max(o.p2, 0.02), 0.12), core: min(max(o.axis.x, 0.05), 0.95), amount: max(o.strength, 0)), whole: true)
        case 20: return [Transform(.similarity(scale: 1, rotation: turn(o.strength, o.axis), move: .zero))]
        case 21: return [Transform(.similarity(scale: 1, rotation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), move: min(max(o.strength, 0), 1) * o.axis))]
        case 22: return made(.vortex(axis: o.axis, turn: o.strength * .pi / 180, radius: max(o.p1, 0.05)), whole: true)
        case 23: return begun(at: o.p3, made(.spiralRepeat(ratio: o.p1, phase: o.p2, axis: o.axis, turn: o.strength * .pi / 180)))
        case 24: return made(.squares(add: SIMD2(o.p1, o.p2), passes: Int(min(max((o.strength + 0.5).rounded(.down), 0), 16))), whole: true)
        case 25: return made(.pinch(centre: o.axis, radius: max(o.p1, 0.05), amount: o.strength), whole: true)
        case 26: return made(.helix(rise: max(o.p1, 0.05), radius: max(o.p2, 0), turn: o.strength * .pi / 180), whole: true)
        case 27:   // only whole powers are proven
            guard o.strength >= 2, o.strength == o.strength.rounded() else { return nil }
            return made(.bulbStep(power: Int(o.strength), limit: max(o.p1, 1.5), add: o.p2 > 0.5 ? o.axis : nil), whole: true)
        case 28: return o.strength > 0 ? made(.ring(axis: o.axis, radius: o.strength, copies: Int(max(o.p1.rounded(), 1))), whole: true) : []
        case 29:
            // A turn through the fourth dimension is an inversion, a half turn, and a mirror through a point. (turn4_eq)
            let half = remainder(o.strength, 360) * .pi / 360, s = sin(half), n = simd_length(o.axis) > 1e-6 ? simd_normalize(o.axis) : SIMD3(0, 1, 0), radius = max(o.p1, 0.05)
            guard abs(s) > 1e-3 else { return [] }
            let away = radius * cos(half) / s * n
            return [Transform(.inversion(centre: away, radius: radius / abs(s), isLimited: false)), Transform(.similarity(scale: -1, rotation: simd_quatf(angle: .pi, axis: n), move: .zero))]
        case 30:
            guard let g = o.mobius, g.scale != 0, g.scale.isFinite else { return nil }
            let centre = g.inverts ? g.centre : .zero, turn = turn(g.degrees, g.axis)
            let place = Transform(.similarity(scale: g.scale, rotation: turn, move: g.move - g.scale * turn.act(centre)))
            return g.inverts ? [Transform(.inversion(centre: centre, radius: g.radius, isLimited: g.limitsStretch)), place] : [place]
        default: return nil
        }
    }

    /// All steps in order, with their groups written out, and how many of them the engine lacks.
    public static func chain(_ steps: [TransformStep]) -> (transforms: [Transform], missing: Int) {
        var all: [Transform] = [], missing = 0, i = 0
        while i < steps.count {
            var j = i + 1; if let group = steps[i].group { while j < steps.count, steps[j].group == group { j += 1 } }
            let passes = steps[i].group == nil ? 1 : max(steps[i].passes, 1), read = steps[i..<j].map(\.transforms)
            if read.contains(where: { $0 == nil }) || (steps[i].group != nil && (steps[i].addsStart || !all.isEmpty && read.contains { $0!.contains { $0.map.usesStart } })) || passes * (j - i) > 96 { missing += j - i }
            else { for _ in 0..<passes { all += read.flatMap { $0! } } }
            i = j
        }
        return (all, missing)
    }
}

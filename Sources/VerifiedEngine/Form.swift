import simd

/// A shape with a distance of its own, in 3D, where no mirrors make it. Two numbers size it, as in the app. Marched, never solved.
/// Its distance is asked for where a copy stands, before any folding, so it may have less symmetry than the copies' places. Each
/// changes no faster than the way to it does, so no step goes too far, whatever it is repeated on. (Clear.mono)
public enum FormKind: String, CaseIterable, Sendable {
    case roundedBox, torus, capsule, cylinder, cone, hexagonalPrism, pyramid
    case boxFrame, ellipsoid, superquadric, link, cuboctahedron, stellatedOctahedron
    /// These go on for ever, so nothing can sit on them. They are cut where the scene ends.
    case infiniteCross, slab, gyroid, schwarzP

    public var isEndless: Bool { switch self { case .infiniteCross, .slab, .gyroid, .schwarzP: true; default: false } }
    /// The second number of a superquadric is a power. All others are lengths.
    var secondIsLength: Bool { self != .superquadric }

    /// `static float <name>(float3 p, float a, float b)`.
    var source: String {
        let body = switch self {
        case .roundedBox: "const float3 q = abs(p) - (a - b); return length(max(q, 0.0f)) + min(max(q.x, max(q.y, q.z)), 0.0f) - b;"
        case .torus: "return length(float2(length(p.xz) - a, p.y)) - b;"
        case .capsule: "p.y -= clamp(p.y, -a, a); return length(p) - b;"
        case .cylinder: "const float2 q = float2(length(p.xz) - b, abs(p.y) - a); return length(max(q, 0.0f)) + min(max(q.x, q.y), 0.0f);"
        // The nearer of the flat base and the slanted side.
        case .cone: """
            const float2 q = float2(length(p.xz), p.y), side = float2(-b, 2.0f * a);
                const float2 base = float2(max(q.x - (q.y < 0 ? b : 0.0f), 0.0f), abs(q.y) - a), slant = q - float2(0, a) + side * saturate(dot(float2(0, a) - q, side) / dot(side, side));
                const float e = sqrt(min(dot(base, base), dot(slant, slant))); return slant.x < 0 && base.y < 0 ? -e : e;
            """
        case .hexagonalPrism: "const float3 q = abs(p); return max(q.y - a, max(q.x * 0.8660254f + q.z * 0.5f, q.z) - b);"
        // Half its height above and below the middle. `a` is the height, `b` half the base's width.
        case .pyramid: "return max((a * (max(abs(p.x), abs(p.z)) - b) + b * (p.y + 0.5f * a)) / sqrt(a * a + b * b), -p.y - 0.5f * a);"
        // Largest coordinate first, the nearest of the twelve bars is the one along the last. Whatever part of the frame is on that
        // side of the mirrors through its middle is part of this bar, and no image of a part is nearer than the part itself.
        // (foldAll_dist_le)
        case .boxFrame: """
            const float3 q = abs(p); const float low = min(q.x, q.y), high = max(q.x, q.y), least = min(low, q.z);
                const float3 o = float3(abs(float2(max(high, q.z), max(low, min(high, q.z))) - a + b) - b, least - a);
                return length(max(o, 0.0f)) + min(max(o.x, max(o.y, o.z)), 0.0f);
            """
        // By its shortest radius, so that it is never too far.
        case .ellipsoid: "return (length(p / float3(a, b, a)) - 1.0f) * min(a, b);"
        // A norm of power b grows up to 3^(1/b - 1/2) times as fast as a length, below 2.
        case .superquadric: """
            const float3 q = abs(p) / a; const float n = clamp(b, 1.0f, 8.0f), most = max(q.x, max(q.y, q.z));
                const float size = most > 0 ? most * pow(dot(pow(q / most, n), float3(1)), 1.0f / n) : 0.0f; return (size - 1.0f) * a / max(1.0f, pow(3.0f, 1.0f / n - 0.5f));
            """
        case .link: "return length(float2(length(float2(p.x, max(abs(p.y) - a, 0.0f))) - a, p.z)) - b;"
        case .cuboctahedron: "const float3 q = abs(p); return max(max(q.x, max(q.y, q.z)) - 0.70710678f * a, 0.57735027f * (q.x + q.y + q.z) - 0.81649658f * a);"
        // Two tetrahedra. By size, their furthest faces are |x| + |y| + |z| and the same with the least one's sign turned.
        case .stellatedOctahedron: "const float3 q = abs(p); return 0.57735027f * (q.x + q.y + q.z - 2.0f * min(q.x, min(q.y, q.z)) - a);"
        // The nearest bar is the one along the largest coordinate, for the frame's reason.
        case .infiniteCross: "const float3 q = abs(p); const float low = min(q.x, q.y), high = max(q.x, q.y); const float2 o = float2(max(low, min(high, q.z)), min(low, q.z)) - a; return length(max(o, 0.0f)) + min(max(o.x, o.y), 0.0f);"
        case .slab: "return abs(p.y) - a;"
        // The wave's slope is at most sqrt(3) for each unit of its angle.
        case .gyroid: "const float k = 6.2831853f / a; const float3 s = p * k; return abs(dot(sin(s), cos(s.yzx))) / (1.7320508f * k) - b;"
        case .schwarzP: "const float k = 6.2831853f / a; const float3 c = cos(p * k); return abs(c.x + c.y + c.z) / (1.7320508f * k) - b;"
        }
        return "static float \(rawValue)(float3 p, float a, float b) { \(body) }"
    }
}

/// A form at its size.
public struct Form: Hashable, Sendable {
    public var kind: FormKind
    public var a: Float, b: Float
    public init(_ kind: FormKind, _ a: Float, _ b: Float = 0) {
        // None is thinner than a thousandth. A frame's bars and a box's corners end at its middle, and a wall may have no thickness.
        let least: Float = switch kind { case .roundedBox, .boxFrame, .gyroid, .schwarzP: 0; default: 0.001 }
        self.kind = kind; self.a = max(a, 0.001); self.b = max(b, least)
        if kind == .roundedBox || kind == .boxFrame { self.b = min(self.b, self.a) }
        if kind == .superquadric { self.b = min(max(b, 1), 8) }
    }

    /// A ball around the middle that holds it.
    public var reach: Float {
        switch kind {
        case .roundedBox, .boxFrame, .superquadric, .stellatedOctahedron: a * Float(3).squareRoot()
        case .torus, .capsule: a + b
        case .link: 2 * a + b
        case .cylinder, .cone: (a * a + b * b).squareRoot()
        case .hexagonalPrism: (a * a + b * b * 4 / 3).squareRoot()
        case .pyramid: (a * a / 4 + 2 * b * b).squareRoot()
        case .ellipsoid: max(a, b)
        case .cuboctahedron: a
        case .infiniteCross, .slab, .gyroid, .schwarzP: .infinity
        }
    }
    /// The same form where it fits a ball of radius 1.
    var fitted: Form { var f = self; f.a = a / reach; if kind.secondIsLength { f.b = b / reach }; return f }

    /// How far from the middle another shape touches it, along a unit direction: its surface, or for one with a hole how far it
    /// reaches that way.
    func contact(_ u: SIMD3<Float>) -> Float {
        let q = simd_abs(u), sum = q.sum(), most = q.max(), across = (u.x * u.x + u.z * u.z).squareRoot()
        func over(_ x: Float, _ y: Float) -> Float { y > 1e-6 ? x / y : .infinity }
        switch kind {
        case .roundedBox:
            // Between the ball inside it and its corner without the rounding, by halves.
            var low = a, high = a / most
            for _ in 0..<24 { let t = (low + high) / 2; if simd_length(simd_max(q * t - (a - b), .zero)) < b { low = t } else { high = t } }
            return b > 0 ? low : high
        case .torus: return a * across + b
        case .boxFrame: return a * sum
        case .link: return a * ((u.x * u.x + u.y * u.y).squareRoot() + q.y) + b
        case .capsule: let side = over(b, across); return q.y * side <= a ? side : a * q.y + max(b * b - a * a * across * across, 0).squareRoot()
        case .cylinder: return min(over(a, q.y), over(b, across))
        case .cone: return min(over(a * b, 2 * a * across + b * u.y), over(a, -u.y))
        case .hexagonalPrism: return min(over(a, q.y), over(b, max(q.x * 0.8660254 + q.z / 2, q.z)))
        case .pyramid: return min(over(a * b / 2, a * max(q.x, q.z) + b * u.y), over(a / 2, -u.y))
        case .ellipsoid: return 1 / simd_length(u / SIMD3(a, b, a))
        case .superquadric: let s = q / most; return a / (most * pow(pow(s.x, b) + pow(s.y, b) + pow(s.z, b), 1 / b))
        case .cuboctahedron: return a * min(0.70710678 / most, 1.4142136 / sum)
        case .stellatedOctahedron: return a / (sum - 2 * q.min())
        case .infiniteCross, .slab, .gyroid, .schwarzP: return .infinity
        }
    }

    /// An endless one as a formula, cut where its node ends.
    func formula() -> Formula {
        let name = "\(kind.rawValue)Alone"
        return Formula(function: name, source: "\(kind.source)\nstatic float \(name)(float3 p, constant float* v) { return \(kind.rawValue)(p, v[0], v[1]); }\nstatic float3 \(name)Orbit(float3 p, constant float*, int) { return fromMiddle(p); }",
                       values: [a, b], container: .infinity, guarantee: .safe, isCut: true, orbit: name + "Orbit")
    }
}

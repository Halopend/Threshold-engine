import Foundation
import simd

/// What lies between the eye and a surface: fog, a glow, a tint by depth. Each takes the colour so far and gives the next, so
/// a scene can have any number, in order. They run in the look pass, before the grade or in the middle of it, and never touch the shape.
/// Which files there are, and their order, is structure. Their values are not.
public struct Atmosphere: Sendable, Equatable {
    let function: String, source: String
    /// The file's 16 parameters.
    public var values: [Float]
    /// Whether it asks how close the ray passed to surfaces on its way, which the march then has to keep count of.
    public let readsPassing: Bool
    /// Whether it asks how many steps the ray took. Those are whole numbers, which rays that start together would show.
    public let readsSteps: Bool
    /// `// @graded`: it goes over the colours after their saturation and contrast, and after all atmospheres that do not. Light that is
    /// added then keeps the tint its file gives it.
    let followsGrade: Bool
}

/// An atmosphere from a `.threshfx` file, written as for the app: `float3 Atmosphere_X(AtmosphereInput, FormulaParams)`.
public struct AtmosphereFile: Sendable, Identifiable {
    public let id: String, name: String, author: String?
    public let parameters: [FormulaFile.Parameter]
    /// What the file says about its controls, line by line, for whoever draws them.
    public let designations: [String]
    private let made: Atmosphere

    public init(data: Data) throws {
        let body = try EffectBody.read(data, kind: "atmosphere"), (text, entry) = try body.code()
        guard text.firstMatch(of: try! Regex("\\bfloat3\\s+\(entry)\\s*\\(")) != nil else { throw FormulaFile.Problem.missing(entry) }
        id = body.id; name = body.name; author = body.author; parameters = body.parameters(declaredIn: text); designations = EffectBody.designations(in: text)
        var values = [Float](repeating: 0, count: 16); for p in parameters { values[p.index] = p.initial }
        let function = "atmosphere_" + EffectBody.hash(entry + text)
        made = Atmosphere(function: function, source: EffectBody.wrapped(text, function: function, entry: entry, input: "AtmosphereInput"), values: values, readsPassing: text.contains(/\.\s*(glow|steps)\b/), readsSteps: text.contains(/\.\s*steps\b/),
                          followsGrade: text.contains(/(?m)^\s*\/\/\s*@graded\b/))
    }
    public init(contentsOf url: URL) throws { try self.init(data: Data(contentsOf: url)) }

    /// - Parameter values: by parameter index. One left out takes its default.
    public func atmosphere(_ values: [Int: Float] = [:]) -> Atmosphere {
        var next = made; for (i, value) in values where next.values.indices.contains(i) { next.values[i] = value }
        return next
    }
}

extension ShaderLibrary {
    /// What the format promises an atmosphere and a surface. Positions and directions are in the first shape's own space.
    private static let inputs = """
    namespace formula_support {
    struct AtmosphereInput { float3 color, rayOrigin, rayDirection; float distance; bool hit; float glow, time, steps; };
    struct PrecomputedLighting { float3 spotLightPosition; float lightIntensity, spotSize, spotWarmth, sunStrength; float3 sunDir; float sunDiffuseScale, specPower; float2 surfaceLighting; };
    struct SurfaceInput {
        float3 position, normal, viewDirection, baseColor; PrecomputedLighting lighting; float time; bool useSceneColors; float3 spotDirection; float spotAttenuation, spotShadow, sunShadow;
        float3 sunDirection; float trap, colorMix; float3 cameraRight, cameraUp, cameraBack; float openness;
    };
    }
    """

    /// The look pass for a surface and these atmospheres. `air` holds the way into the first shape's space, the time and the
    /// inverse of the shape's size, then the surface's own numbers if there is one, then 16 for each atmosphere. `passing` is
    /// what the geometry pass counted on the way.
    static func look(_ surface: Surface?, _ all: [Atmosphere], adaptiveSampling: Bool = false) -> String {
        if adaptiveSampling { return "#define ADAPTIVE 1\n" + look(surface, all) }
        guard surface != nil || !all.isEmpty else { return look.replacing("AIR_FUNCTIONS", with: "") }
        var sources: [String] = surface.map { [$0.source] } ?? []; for a in all where !sources.contains(a.source) { sources.append(a.source) }
        let first = surface == nil ? 4 : 4 + surfaceRows
        return "#define AIR 1\n#define SURFACE \(surface == nil ? 0 : 1)\n#define PASSING \(all.contains(where: \.readsPassing) ? 1 : 0)\n" + look.replacing("AIR_FUNCTIONS", with: """
        \(FormulaFile.support)
        \(inputs)
        \(sources.joined(separator: "\n"))
        static float3 inShape(constant float4* air, float4 x) { return float3(dot(air[0], x), dot(air[1], x), dot(air[2], x)); }
        static formula_support::FormulaParams given(constant float4* v) {
            formula_support::FormulaParams fp; for (int i = 0; i < 16; ++i) fp.params[i] = v[i / 4][i % 4];
            fp.rotMatrix1 = fp.rotMatrix2 = float3x3(1.0f); fp.rotationFlags = 0; return fp;
        }
        static formula_support::AtmosphereInput between(float3 c, Record r, float3 rd, float2 passing, constant Frame& f, constant float4* air) {
            formula_support::AtmosphereInput x;
            x.color = c; x.rayOrigin = inShape(air, float4(f.eye.xyz, 1)); x.rayDirection = normalize(inShape(air, float4(rd, 0)));
            x.hit = r.owner != kNothing; x.distance = x.hit ? r.t * air[3].y : 1000.0f; x.time = air[3].x; x.glow = passing.x; x.steps = passing.y; return x;
        }
        static float3 throughAir(float3 c, Record r, float3 rd, float2 passing, constant Frame& f, constant float4* air) {
            formula_support::AtmosphereInput x = between(c, r, rd, passing, f, air);
        \(all.enumerated().filter { !$1.followsGrade }.map { k, a in "    x.color = max(\(a.function)(x, given(air + \(first + 4 * k))), 0.0f);" }.joined(separator: "\n"))
            return x.color;
        }
        // The same for those that go over the graded colours, which may be below 0 here.
        static float3 overGrade(float3 c, Record r, float3 rd, float2 passing, constant Frame& f, constant float4* air) {
            formula_support::AtmosphereInput x = between(c, r, rd, passing, f, air);
        \(all.enumerated().filter { $1.followsGrade }.map { k, a in "    x.color = \(a.function)(x, given(air + \(first + 4 * k)));" }.joined(separator: "\n"))
            return x.color;
        }
        \(surface.map { surface in """
        // `v` is the palette, as in `painted`, and `own` its colour here.
        static float3 surfaced(float3 own, float3 p, float3 n, float3 rd, Paint paint, constant Frame& f, constant float4* v, constant float4* air) {
            formula_support::SurfaceInput x; constant float4* s = air + 8;
            x.position = inShape(air, float4(p, 1)); x.normal = normalize(inShape(air, float4(n, 0))); x.viewDirection = -normalize(inShape(air, float4(rd, 0)));
            x.baseColor = own; x.time = air[3].x; x.useSceneColors = s[0].x > 0;
            const float3 spot = inShape(air, float4(v[3].xyz, 1)), to = spot - x.position; const float far = max(length(to), 1e-6f);
            x.lighting = { spot, v[3].w, s[0].y, v[4].x, s[0].z, inShape(air, float4(v[2].xyz, 0)) / air[3].y, v[2].w, v[4].y, float2(0) };
            x.spotDirection = to / far; x.spotAttenuation = far * sqrt(far); x.spotShadow = \(surface.readsShadows ? "float(paint.shade.y)" : "1.0f"); x.sunShadow = \(surface.readsShadows ? "float(paint.shade.x)" : "1.0f");
            x.sunDirection = s[0].w > 0 ? s[1].xyz : x.lighting.sunDir; x.trap = float(paint.orbit.x) * float(paint.orbit.x); x.colorMix = v[1].z;
            x.openness = mix(1.0f, float(paint.orbit.w), v[1].w);
            x.cameraRight = normalize(inShape(air, float4(f.right.xyz, 0))); x.cameraUp = normalize(inShape(air, float4(f.up.xyz, 0))); x.cameraBack = -normalize(inShape(air, float4(f.forward.xyz, 0)));
            return max(\(surface.function)(x, given(air + 4)), 0.0f);
        }
        """ } ?? "")
        """)
    }
    /// The surface's 16 numbers, then what else it is told.
    static let surfaceRows = 6
}

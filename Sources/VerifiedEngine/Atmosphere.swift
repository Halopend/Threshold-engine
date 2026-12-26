import Foundation
import simd

/// What lies between the eye and a surface: fog, a glow, a tint by depth. Each takes the colour so far and gives the next, so
/// a scene can have any number, in order. They run in the look pass, before the grade, and never touch the shape.
/// Which files there are, and their order, is structure. Their values are not.
public struct Atmosphere: Sendable, Equatable {
    let function: String, source: String
    /// The file's 16 parameters.
    public var values: [Float]
    /// Whether it asks how close the ray passed to surfaces on its way, which the march then has to keep count of.
    public let readsPassing: Bool
}

/// An atmosphere from a `.threshfx` file, written as for the app: `float3 Atmosphere_X(AtmosphereInput, FormulaParams)`.
public struct AtmosphereFile: Sendable, Identifiable {
    public let id: String, name: String, author: String?
    public let parameters: [FormulaFile.Parameter]
    private let made: Atmosphere

    public init(data: Data) throws {
        let body = try EffectBody.read(data, kind: "atmosphere"), (text, entry) = try body.code()
        guard text.firstMatch(of: try! Regex("\\bfloat3\\s+\(entry)\\s*\\(")) != nil else { throw FormulaFile.Problem.missing(entry) }
        id = body.id; name = body.name; author = body.author; parameters = body.parameters(declaredIn: text)
        var values = [Float](repeating: 0, count: 16); for p in parameters { values[p.index] = p.initial }
        let function = "atmosphere_" + EffectBody.hash(entry + text)
        made = Atmosphere(function: function, source: """
        namespace \(function)_file {
        using namespace formula_support;
        \(text)
        }
        \(EffectBody.undefining(text))
        static float3 \(function)(formula_support::AtmosphereInput input, formula_support::FormulaParams fp) { return \(function)_file::\(entry)(input, fp); }
        """, values: values, readsPassing: text.contains(/\.\s*(glow|steps)\b/))
    }
    public init(contentsOf url: URL) throws { try self.init(data: Data(contentsOf: url)) }

    /// - Parameter values: by parameter index. One left out takes its default.
    public func atmosphere(_ values: [Int: Float] = [:]) -> Atmosphere {
        var next = made; for (i, value) in values where next.values.indices.contains(i) { next.values[i] = value }
        return next
    }
}

extension ShaderLibrary {
    /// What the format promises an atmosphere. Positions and directions are in the first shape's own space. The app's fog is not
    /// a setting here but a file like any other, so its colour and amount are always 0.
    private static let atmosphereInput = """
    namespace formula_support { struct AtmosphereInput { float3 color, rayOrigin, rayDirection; float distance; bool hit; float glow, time; float3 fogColor; float fogIntensity, steps; }; }
    """

    /// The look pass for these atmospheres. `air` holds the way into the first shape's space, the time and the inverse of the
    /// shape's size, then 16 numbers for each. `passing` is what the geometry pass counted on the way.
    static func look(_ all: [Atmosphere]) -> String {
        guard !all.isEmpty else { return look.replacing("AIR_FUNCTIONS", with: "") }
        var sources: [String] = []; for a in all where !sources.contains(a.source) { sources.append(a.source) }
        return "#define AIR 1\n#define PASSING \(all.contains(where: \.readsPassing) ? 1 : 0)\n" + look.replacing("AIR_FUNCTIONS", with: """
        \(FormulaFile.support)
        \(atmosphereInput)
        \(sources.joined(separator: "\n"))
        static float3 throughAir(float3 c, Record r, float3 rd, float2 passing, constant Frame& f, constant float4* air) {
            formula_support::AtmosphereInput x; formula_support::FormulaParams fp; const float4 eye = float4(f.eye.xyz, 1), way = float4(rd, 0);
            fp.rotMatrix1 = fp.rotMatrix2 = float3x3(1.0f); fp.rotationFlags = 0;
            x.color = c; x.rayOrigin = float3(dot(air[0], eye), dot(air[1], eye), dot(air[2], eye)); x.rayDirection = normalize(float3(dot(air[0], way), dot(air[1], way), dot(air[2], way)));
            x.hit = r.owner != kNothing; x.distance = x.hit ? r.t * air[3].y : 1000.0f; x.time = air[3].x; x.glow = passing.x; x.steps = passing.y; x.fogColor = 0; x.fogIntensity = 0;
        \(all.enumerated().map { k, a in "    for (int i = 0; i < 16; ++i) fp.params[i] = air[\(4 + 4 * k) + i / 4][i % 4];\n    x.color = max(\(a.function)(x, fp), 0.0f);" }.joined(separator: "\n"))
            return x.color;
        }
        """)
    }
}

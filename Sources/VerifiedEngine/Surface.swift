import Foundation
import simd

/// What a surface looks like where a ray lands on it: metal, glass, windows. It takes the place of the palette's own shading,
/// and may use the palette's colours. A scene has one, or none. It runs in the look pass and never touches the shape.
/// Needs a palette, which holds the lights. Which file it is, is structure. Its values are not.
public struct Surface: Sendable, Equatable {
    let function: String, source: String
    /// The file's 16 parameters.
    public var values: [Float]
    /// Whether the file may take the palette's colours in place of its own.
    public var usesSceneColors = true
    /// `// @shadows`: it asks for the two lights' shadows. Others save the work.
    public let readsShadows: Bool
    let readsOrbit: Bool
    /// `input.openness`: how much of the light all around reaches the place. Others save the work.
    let readsOpenness: Bool
    /// `// @sun x y z`: where the sun is for this file, in the first shape's own space.
    let sun: SIMD3<Float>?
}

/// A surface effect from a `.threshfx` file, written as for the app: `float3 Surface_X(SurfaceInput, FormulaParams)`.
public struct SurfaceFile: Sendable, Identifiable {
    public let id: String, name: String, author: String?
    public let parameters: [FormulaFile.Parameter]
    /// What the file says about its controls, line by line, for whoever draws them.
    public let designations: [String]
    private let made: Surface

    public init(data: Data) throws {
        let body = try EffectBody.read(data, kind: "surface"), (text, entry) = try body.code()
        guard text.firstMatch(of: try! Regex("\\bfloat3\\s+\(entry)\\s*\\(")) != nil else { throw FormulaFile.Problem.missing(entry) }
        // Where the formula's loop ended is not kept for each pixel.
        if text.contains(/\.\s*orbitPoint\b/) { throw FormulaFile.Problem.forbidden("orbitPoint") }
        id = body.id; name = body.name; author = body.author; parameters = body.parameters(declaredIn: text); designations = EffectBody.designations(in: text)
        var values = [Float](repeating: 0, count: 16); for p in parameters { values[p.index] = p.initial }
        let function = "surface_" + EffectBody.hash(entry + text), sun = text.firstMatch(of: /(?m)^\s*\/\/\s*@sun\s+(\S+)\s+(\S+)\s+(\S+)/).flatMap { m in
            [m.1, m.2, m.3].compactMap { Float($0) }.count == 3 ? SIMD3(Float(m.1)!, Float(m.2)!, Float(m.3)!) : nil }
        made = Surface(function: function, source: EffectBody.wrapped(text, function: function, entry: entry, input: "SurfaceInput"), values: values,
                       readsShadows: text.contains(/(?m)^\s*\/\/\s*@shadows\b/), readsOrbit: text.contains(/\.\s*trap\b/), readsOpenness: text.contains(/\.\s*openness\b/), sun: sun.flatMap { simd_length($0) > 1e-6 ? $0 : nil })
    }
    public init(contentsOf url: URL) throws { try self.init(data: Data(contentsOf: url)) }

    /// - Parameter values: by parameter index. One left out takes its default.
    public func surface(_ values: [Int: Float] = [:], usesSceneColors: Bool = true) -> Surface {
        var next = made; for (i, value) in values where next.values.indices.contains(i) { next.values[i] = value }
        next.usesSceneColors = usesSceneColors; return next
    }
}

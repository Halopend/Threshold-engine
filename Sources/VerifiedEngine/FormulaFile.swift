import Foundation
import simd

/// A distance formula from a `.threshfx` file: its Metal source, and the controls that source declares.
public struct FormulaFile: Sendable, Identifiable {
    public struct Parameter: Sendable, Identifiable {
        public var index: Int, name: String, initial: Float, range: ClosedRange<Float>, step: Float
        public var isSwitch = false
        /// Named values, when it is a choice between a few.
        public var choices: [(name: String, value: Float)] = []
        public var id: Int { index }
    }
    public enum Problem: Error, LocalizedError {
        case format(String), kind(String, String), signature(Int), missing(String), forbidden(String), helper(String)
        public var errorDescription: String? {
            switch self {
            case .format(let why): "This is not a formula file: \(why)"
            case .kind(let kind, let wanted): "This file holds a \(kind) effect, not a \(wanted) one."
            case .signature(let n): "This formula uses signature \(n). The engine reads signature 1."
            case .missing(let name): "The source has no function named \(name)."
            case .forbidden(let word): "A formula may not contain \(word)."
            case .helper(let name): "This formula calls \(name), which was not given."
            }
        }
    }

    public var id: String, name: String, author: String?
    public var parameters: [Parameter]
    public var iterations: Int
    /// What the file says about its controls, line by line, for whoever draws them.
    public var designations: [String]
    /// What the file asks of the app's marcher that this engine does not do.
    public var notes: [String]
    /// Whether it says that its distance jumps at the edge of every scale step. Rays stop there.
    let tears: Bool
    /// How its rays step, if it says so. Its look may depend on it.
    let steps: Formula.Steps?
    /// Whether it brings the direction it is shaded by.
    let faces: Bool
    /// The function a distance comes from, in the file's own source.
    let entry: String, source: String
    private let function: String, program: String
    /// Whether the file also says what to colour by.
    let gathers: Bool

    /// - Parameter helpers: formulas this one may call. A file names the ones it needs, or, from before
    ///   files did that, simply calls them.
    public init(data: Data, helpers: [FormulaFile] = []) throws {
        let body = try EffectBody.read(data, kind: "fractal"), (text, entry) = try body.code()
        guard Self.defines(entry + "_Dist", in: text) else { throw Problem.missing(entry + "_Dist") }

        gathers = Self.defines(entry, in: text)
        id = body.id; name = body.name; author = body.author; self.entry = entry
        iterations = body.defaultIterations ?? 8
        var needed = helpers.filter { helper in helper.entry != entry && text.firstMatch(of: try! Regex("\\b\(helper.entry)(_Dist)?\\s*\\(")) != nil }
        for name in body.dependencies ?? body.shaderContract?.dependencies ?? [] {
            let wanted = "de_" + name.lowercased()
            guard let helper = helpers.first(where: { $0.entry.lowercased() == wanted }) else { throw Problem.helper(name) }
            if !needed.contains(where: { $0.entry == helper.entry }) { needed.append(helper) }
        }
        source = (needed.map(\.source) + [text]).joined(separator: "\n")
        faces = text.contains("#define THRESHOLD_CUSTOM_NORMAL_GRADIENT")
        // Many files say how to march, only to be quick. One that also brings the direction it is shaded by was made to look as those steps leave it.
        steps = !faces ? nil : (body.marchProfile ?? body.shaderContract?.marchProfile).map { let near = $0.hitThresholdScale ?? 1; return Formula.Steps(start: $0.startDistance ?? 0.05, floor: 0.0005 * near, slope: 0.0008 * near) }
        notes = faces && steps == nil ? ["It brings its own shading direction. This engine measures the direction instead."] : []
        tears = text.contains("#define THRESHOLD_CUSTOM_RADIAL_REPEAT")
        (function, program) = Self.program(source, entry: self.entry, gathers: gathers, tears: tears, faces: faces)
        parameters = body.parameters(declaredIn: text); designations = EffectBody.designations(in: text)
    }

    public init(contentsOf url: URL, helpers: [FormulaFile] = []) throws { try self.init(data: Data(contentsOf: url), helpers: helpers) }

    /// The name of its function in the engine, and the source of that function. Made once: a scene asks for its formula every frame.
    private static func program(_ source: String, entry: String, gathers: Bool, tears: Bool, faces: Bool) -> (String, String) {
        // Named after its source, so two files never clash and the same file is compiled once.
        let name = "formula_" + EffectBody.hash(entry + source)
        return (name, """
        namespace \(name)_file {
        using namespace formula_support;
        \(source)
        \(tears ? """
        // Its (logarithm of the scale, phase) say where the edges are, all of them balls around the middle.
        static float \(name)_edge(float3 p) {
            const float2 rings = THRESHOLD_CUSTOM_RADIAL_REPEAT; if (rings.x <= 0) return 1e9f;
            const float r = length(p), o = floor(log(max(r, 1e-10f)) / rings.x - rings.y) + rings.y;
            return max(min(r - exp(o * rings.x), exp((o + 1.0f) * rings.x) - r), 0.0f);
        }
        // The next of them along a ray, also where a long step would go into one and out again.
        static float \(name)_crossing(float3 p, float3 d) {
            const float2 rings = THRESHOLD_CUSTOM_RADIAL_REPEAT; if (rings.x <= 0) return 1e9f;
            const float r = length(p), o = floor(log(max(r, 1e-10f)) / rings.x - rings.y) + rings.y, inner = exp(o * rings.x), outer = exp((o + 1.0f) * rings.x);
            const float b = dot(p, d); const float3 side = cross(p, d); const float past = dot(side, side), within = inner * inner - past;
            const bool enters = b < 0 && within > 0; const float root = sqrt(max(enters ? within : outer * outer - past, 0.0f));
            return max((enters ? -root : root) - b, 0.0f);
        }
        """ : "")
        \(faces ? """
        static float \(name)_fewer(float3 p, constant float* v) {
            FormulaParams fp; for (int i = 0; i < 16; ++i) fp.params[i] = v[i + 1];
            fp.rotMatrix1 = float3x3(float3(v[17], v[18], v[19]), float3(v[20], v[21], v[22]), float3(v[23], v[24], v[25]));
            fp.rotMatrix2 = float3x3(1.0f); fp.rotationFlags = v[26] > 0 ? 1u : 0u;
            return \(entry)_Dist(p, fp, fp.rotMatrix1, max(int(v[0]) * 2 / 5, 3));
        }
        static float3 \(name)_facing(float3 p, constant float* v, float t) {
            FormulaParams fp; for (int i = 0; i < 16; ++i) fp.params[i] = v[i + 1];
            fp.rotMatrix1 = float3x3(float3(v[17], v[18], v[19]), float3(v[20], v[21], v[22]), float3(v[23], v[24], v[25]));
            fp.rotMatrix2 = float3x3(1.0f); fp.rotationFlags = v[26] > 0 ? 1u : 0u;
            // The app asks with fewer passes, and tells the distance with all of them.
            const float3 q = abs(p); const float e = max(0.0005f * t, max(0.0001f, 2.4e-7f * max(q.x, max(q.y, q.z))));
            return THRESHOLD_CUSTOM_NORMAL_GRADIENT(p, fp, max(int(v[0]) * 2 / 5, 3), e, \(entry)_Dist(p, fp, fp.rotMatrix1, int(v[0])));
        }
        """ : "")
        }
        \(EffectBody.undefining(source))
        static float \(name)(float3 p, constant float* v, int passes) {
            formula_support::FormulaParams fp;
            for (int i = 0; i < 16; ++i) fp.params[i] = v[i + 1];
            fp.rotMatrix1 = float3x3(float3(v[17], v[18], v[19]), float3(v[20], v[21], v[22]), float3(v[23], v[24], v[25]));
            fp.rotMatrix2 = float3x3(1.0f); fp.rotationFlags = v[26] > 0 ? 1u : 0u;
            return \(name)_file::\(entry)_Dist(p, fp, fp.rotMatrix1, passes);
        }
        // Nearer the eye a hit is smaller, and takes more iterations to settle: one more for each `rate` nearer than `reach`.
        // `v[27...29]` is the eye, `v[30]` the reach, `v[31]` is 1 / log(rate), or 0 for the same number everywhere, and `v[32]` the most to add.
        static float \(name)(float3 p, constant float* v) {
            if (v[31] <= 0.0f) return \(name)(p, v, int(v[0]));
            const float d = max(distance(p, float3(v[27], v[28], v[29])), 1e-20f);
            const int most = int(v[32]), here = int(clamp(floor(log(v[30] / d) * v[31] + 0.5f), 0.0f, v[32]));
            float e = \(name)(p, v, int(v[0]) + here);
            // A distance clears only the shape its own number of iterations makes, and that number holds between two spheres
            // about the eye. A step that would pass one of them is held to it, or to the distance of the number beyond it where
            // that is longer: so it is the least of the distances of every number its ball reaches.
            for (int i = here; i > 0 && e > 0.0f; --i) {   // outwards, to fewer
                const float sphere = v[30] * exp((0.5f - float(i)) / v[31]) - d;
                if (e <= sphere) break;
                e = min(e, max(sphere, \(name)(p, v, int(v[0]) + i - 1)));
            }
            for (int i = here; i < most && e > 0.0f; ++i) {   // inwards, to more
                const float sphere = d - v[30] * exp((-0.5f - float(i)) / v[31]);
                if (e <= sphere) break;
                e = min(e, max(sphere, \(name)(p, v, int(v[0]) + i + 1)));
            }
            return e;
        }
        \(gathers ? """
        static float3 \(name)_orbit(float3 p, constant float* v, int passes) {
            formula_support::FormulaParams fp; for (int i = 0; i < 16; ++i) fp.params[i] = v[i + 1];
            fp.rotMatrix1 = float3x3(float3(v[17], v[18], v[19]), float3(v[20], v[21], v[22]), float3(v[23], v[24], v[25]));
            fp.rotMatrix2 = float3x3(1.0f); fp.rotationFlags = v[26] > 0 ? 1u : 0u;
            formula_support::OrbitData o; o.trap = 1.0f; o.trapIteration = 0; o.trapPosition = o.finalP = float3(0); o.iterationsUsed = int(v[0]);
            \(name)_file::\(entry)(p, fp, fp.rotMatrix1, int(v[0]), passes, o);
            return float3(sqrt(saturate(o.trap)), float(o.trapIteration) / float(max(o.iterationsUsed, 1)), atan2(o.trapPosition.y, o.trapPosition.x) * 0.15915494f + 0.5f);
        }
        """ : "")
        """)
    }

    private static func defines(_ name: String, in text: String) -> Bool { text.firstMatch(of: try! Regex("\\bfloat\\s+\(name)\\s*\\(")) != nil }

    /// A shape from this file. All of these are values: changing one never compiles.
    /// - Parameters:
    ///   - values: by parameter index. One left out takes its default.
    ///   - turn: applied on every pass of the formula's loop, for formulas that use it.
    ///   - container: the ball the shape is cut to. Many of these fractals go on forever.
    ///   - step: how much of the formula's distance to move. Below 1 is slower and misses less.
    ///   - finer: more iterations for what is nearer the eye. Only for a formula proven to expand by `rate` at every iteration.
    public func formula(_ values: [Int: Float] = [:], iterations: Int? = nil, finer: Finer? = nil, turn: simd_quatf? = nil, container: Float = 2, step: Float = 1) -> Formula {
        // Anything that proves nothing, or adds nothing, is the same number everywhere.
        let asked = finer.flatMap { $0.most > 0 && $0.rate > 1 && $0.rate.isFinite && $0.reach > 0 && $0.reach.isFinite && $0.eye.x.isFinite && $0.eye.y.isFinite && $0.eye.z.isFinite ? $0 : nil }
        let nearer: [Float] = asked.map { [$0.eye.x, $0.eye.y, $0.eye.z, $0.reach, 1 / log($0.rate), Float($0.most)] } ?? [0, 0, 0, 0, 0, 0]
        var slots = [Float](repeating: 0, count: 16)
        for p in parameters { slots[p.index] = values[p.index] ?? p.initial }
        for (index, value) in values where slots.indices.contains(index) { slots[index] = value }
        let m = simd_float3x3(turn ?? simd_quatf(angle: 0, axis: SIMD3(0, 1, 0)))
        var made = Formula(function: function, source: program, values: [Float(iterations ?? self.iterations)] + slots + (0..<3).flatMap { [m[$0].x, m[$0].y, m[$0].z] } + [turn == nil ? 0 : 1] + nearer,
        container: container, isCut: true, step: step, prelude: Self.support, orbit: gathers ? function + "_orbit" : nil, tear: tears ? "\(function)_file::\(function)_edge" : nil)
        // A number that changes from place to place cannot be written into the program.
        made.count = asked == nil ? 0 : nil; made.eyeValues = asked == nil ? nil : 27; made.steps = steps; if tears { made.crossing = "\(function)_file::\(function)_crossing" }; if faces { made.facing = "\(function)_file::\(function)_facing"; made.fewer = "\(function)_file::\(function)_fewer" }
        return made
    }

    /// More iterations where the eye is nearer, so a surface keeps its detail however close it is looked at.
    ///
    /// A hit is a size on screen: at distance `t` it is `t / reach` of what it is at `reach`. For a formula that expands by `rate`
    /// or more at every iteration, the ceiling on every later estimate falls as much after `j` more iterations with
    /// `reach / t ≤ c · rateʲ`, within the margin `c` (`zoom_iterations`, `ceiling_le_of_zoom`). `j` is
    /// `log(reach / t) / log(rate)` rounded to the nearest whole number, which keeps `c` at `√rate` (`zoom_rounded`).
    /// What is assumed and not proven: that the formula's own number is the right one at `reach`, and that the orbits it
    /// draws stay within one size at every number.
    ///
    /// The number changes at spheres about the eye, and each number makes a shape of its own. A step is held to what its own
    /// number clears: it stops at the next sphere, or goes on as far as the number beyond it also allows. So rays may cross
    /// from one number to the next, either way, with nothing more than each number's distance being a lower bound.
    ///
    /// The eye must be in the shape's own space, and rays straight: it is not for a node with transforms or behind mirrors.
    public struct Finer: Sendable, Equatable {
        /// The eye, in the shape's own space.
        public var eye: SIMD3<Float>
        /// The distance at which the formula's own number of iterations is the right one. Nearer than this gets more.
        public var reach: Float
        /// The least the formula multiplies sizes by at each iteration. It must be proven, and above 1.
        public var rate: Float
        /// The most iterations to add.
        public var most: Int
        public init(eye: SIMD3<Float>, reach: Float, rate: Float, most: Int = 8) { self.eye = eye; self.reach = reach; self.rate = rate; self.most = most }
    }

    /// What the format promises a formula: its parameters, and the helpers every formula could call.
    static let support = """
    #ifndef FORCE_INLINE
    #define FORCE_INLINE static inline __attribute__((always_inline))
    #endif
    namespace formula_support {
    struct FormulaParams { float params[16]; float3x3 rotMatrix1, rotMatrix2; uint rotationFlags; };
    struct OrbitData { float trap; int trapIteration; float3 trapPosition, finalP; int iterationsUsed; float derivativeW = 1.0f; float3x3 jacobian = float3x3(1.0f); bool hasJacobian = false; };
    constant float kEpsLen = 1e-16f, kEpsAcos = 1e-8f, kLn2 = 0.6931471805599453f, kLog2_10 = 3.32192809488736234787f;
    FORCE_INLINE bool hasRot1Precomputed(FormulaParams fp) { return (fp.rotationFlags & 1u) != 0u; }
    FORCE_INLINE float3x3 rotationMatrix3(float3 v, float degrees) {
        float a = degrees * M_PI_F / 180.0f, c = cos(a), s = sin(a), t = 1.0f - c; v = normalize(v);
        return float3x3(float3(t*v.x*v.x + c, t*v.x*v.y - s*v.z, t*v.x*v.z + s*v.y), float3(t*v.x*v.y + s*v.z, t*v.y*v.y + c, t*v.y*v.z - s*v.x),
                        float3(t*v.x*v.z - s*v.y, t*v.y*v.z + s*v.x, t*v.z*v.z + c));
    }
    FORCE_INLINE float clamp11(float x) { return clamp(x, -1.0f, 1.0f); }
    FORCE_INLINE bool isIdentityRotation3(float3x3 m) {
        return all(abs(m[0] - float3(1, 0, 0)) <= 1e-6f) && all(abs(m[1] - float3(0, 1, 0)) <= 1e-6f) && all(abs(m[2] - float3(0, 0, 1)) <= 1e-6f);
    }
    FORCE_INLINE bool isFastIntegerPower(float p) {
        return p == 2.0f || p == 3.0f || p == 4.0f || p == 5.0f || p == 6.0f || p == 8.0f || p == 10.0f || p == 12.0f || p == 16.0f;
    }
    // r^p from r^2, by multiplying where the power allows.
    FORCE_INLINE float fastPowFromR2(float r2, float p) {
        float r4 = r2 * r2;
        if (p == 2.0f) return r2;
        if (p == 4.0f) return r4;
        if (p == 6.0f) return r4 * r2;
        if (p == 8.0f) return r4 * r4;
        if (p == 10.0f) return r4 * r4 * r2;
        if (p == 12.0f) return r4 * r4 * r4;
        if (p == 16.0f) { float r8 = r4 * r4; return r8 * r8; }
        return powr(max(r2, 1e-20f), 0.5f * p);
    }
    FORCE_INLINE float fastPowR(float r, float p) { return isFastIntegerPower(p) && p != 3.0f && p != 5.0f ? fastPowFromR2(r * r, p) : powr(max(r, 1e-10f), p); }
    FORCE_INLINE float2 unitComplexMul(float2 a, float2 b) { return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
    FORCE_INLINE float2 unitComplexPow(float2 u, float p) {
        float2 u2 = unitComplexMul(u, u); if (p == 2.0f) return u2;
        if (p == 3.0f) return unitComplexMul(u2, u);
        float2 u4 = unitComplexMul(u2, u2); if (p == 4.0f) return u4;
        if (p == 5.0f) return unitComplexMul(u4, u);
        if (p == 6.0f) return unitComplexMul(u4, u2);
        float2 u8 = unitComplexMul(u4, u4); if (p == 8.0f) return u8;
        if (p == 10.0f) return unitComplexMul(u8, u2);
        if (p == 12.0f) return unitComplexMul(u8, u4);
        return unitComplexMul(u8, u8);
    }
    FORCE_INLINE float safePow(float a, float b) { return exp2(b * log2(max(a, 1e-30f))); }
    FORCE_INLINE float signedPow(float s, float e) { return sign(s) * exp2(e * log2(max(abs(s), 1e-30f))); }
    FORCE_INLINE void UpdateTrapMinR2(thread float& trap, thread int& trapIter, thread float3& trapPos, float r2, int i, int colorIterations, float3 p) {
        if (i < colorIterations && r2 < trap) { trap = r2; trapIter = i; trapPos = p; }
    }
    FORCE_INLINE float3 mapProjectToSphere(float3 p, float radius) { float l = dot(p, p); return l <= 1e-12f ? float3(radius, 0, 0) : p * (radius * rsqrt(l)); }
    }
    """
}

/// What every kind of `.threshfx` file holds. Both versions of the format, and the same object inside a scene.
struct EffectBody: Decodable {
    struct Contract: Decodable { var version: Int?, dependencies: [String]?, marchProfile: March? }
    struct March: Decodable { var startDistance: Float?, hitThresholdScale: Float? }
    struct Param: Decodable { var index: Int, name: String, `default`: Float, min: Float, max: Float, step: Float?, isBool: Bool?, isHidden: Bool? }
    // On a line of its own: in one list with optional ones, a debug build does not compile.
    var id: String, name: String
    var kind: String?, author: String?, source: String?, metalSource: String?
    var entry: String?, functionStem: String?, abi: Int?, shaderContract: Contract?, dependencies: [String]?, marchProfile: March?
    var params: [Param]?, defaultIterations: Int?
}

extension EffectBody {
    static func read(_ data: Data, kind wanted: String) throws -> EffectBody {
        struct File: Decodable { var threshfx: Int?, version: Int?, effect: EffectBody?, formula: EffectBody? }
        let body: EffectBody
        do {
            let file = try JSONDecoder().decode(File.self, from: data)
            if let version = file.threshfx, version != 2 { throw FormulaFile.Problem.format("it needs a newer version (\(version)).") }
            guard let found = file.effect ?? file.formula else { throw FormulaFile.Problem.format("it has no effect in it.") }
            body = found
        } catch let error as DecodingError { throw FormulaFile.Problem.format("\(error.localizedDescription)") }
        if (body.kind ?? "fractal") != wanted { throw FormulaFile.Problem.kind(body.kind ?? "fractal", wanted) }
        let signature = body.abi ?? body.shaderContract?.version ?? 1
        guard signature == 1 else { throw FormulaFile.Problem.signature(signature) }
        return body
    }

    /// Its source and the name of its function, once both are safe to compile.
    func code() throws -> (String, String) {
        let prefix = ["atmosphere": "Atmosphere_", "surface": "Surface_"][kind ?? ""] ?? "DE_"
        guard let text = source ?? metalSource, let entry = entry ?? functionStem.map({ prefix + $0 }) else { throw FormulaFile.Problem.format("it has no source.") }
        // The name goes into the program, so it has to be only a name.
        guard entry.wholeMatch(of: /[A-Za-z_][A-Za-z0-9_]*/) != nil else { throw FormulaFile.Problem.format("its function has no usable name.") }
        let code = text.replacing(/\/\/[^\n]*/, with: "")
        // An effect is a few functions. It may not read files while compiling, or add passes and buffers.
        for word in ["#include", "#import", "#pragma", "__has_include", "[[", "namespace", "??/"] where code.contains(word) { throw FormulaFile.Problem.forbidden(word) }
        if let word = code.firstMatch(of: /\b(kernel|vertex|fragment)\b/) { throw FormulaFile.Problem.forbidden(String(word.1)) }
        return (text, entry)
    }

    func parameters(declaredIn text: String) -> [FormulaFile.Parameter] {
        params.map { list in
            list.filter { $0.isHidden != true }.compactMap { Self.parameter($0.index, $0.name, $0.default, $0.min, $0.max, $0.step, $0.isBool == true) }
        } ?? Self.declared(in: text)
    }

    /// Names a function after its source, so two files never clash and the same file is compiled once.
    static func hash(_ text: String) -> String {
        var hash: UInt64 = 0xcbf29ce484222325; for byte in text.utf8 { hash = (hash ^ UInt64(byte)) &* 0x100000001b3 }
        return String(hash, radix: 16)
    }
    /// An effect's source in a room of its own, behind one function.
    static func wrapped(_ text: String, function: String, entry: String, input: String) -> String { """
        namespace \(function)_file {
        using namespace formula_support;
        \(text)
        }
        \(undefining(text))
        static float3 \(function)(formula_support::\(input) input, formula_support::FormulaParams fp) { return \(function)_file::\(entry)(input, fp); }
        """ }
    /// What a file says about its controls, line by line: `@param`, `@choice`, `@group`, `@section` and whatever else starts with
    /// an @, without the slashes. The engine only needs the numbers. How to show them is for whoever draws the controls.
    static func designations(in text: String) -> [String] { text.split(separator: "\n").compactMap { $0.firstMatch(of: /^\s*\/\/\s*(@\w.*?)\s*$/).map { String($0.1) } } }
    static func undefining(_ source: String) -> String {
        Set(source.matches(of: /(?m)^[ \t]*#[ \t]*define[ \t]+([A-Za-z_][A-Za-z0-9_]*)/).map { String($0.1) }).sorted().map { "#undef \($0)" }.joined(separator: "\n")
    }

    private static func parameter(_ index: Int, _ name: String, _ initial: Float, _ low: Float, _ high: Float, _ step: Float?, _ isSwitch: Bool) -> FormulaFile.Parameter? {
        guard (0..<16).contains(index), low < high, low.isFinite, high.isFinite, initial.isFinite else { return nil }
        return .init(index: index, name: name, initial: min(max(initial, low), high), range: low...high, step: step ?? 0, isSwitch: isSwitch)
    }

    /// `// @param 0 "Name" default=1 min=0 max=2 step=0.1 bool` and `// @choice 0 "Name" value=1`.
    private static func declared(in text: String) -> [FormulaFile.Parameter] {
        var all: [FormulaFile.Parameter] = []
        for line in text.split(separator: "\n") {
            guard let m = line.firstMatch(of: /^\s*\/\/\s*@(param|choice)\s+(\d+)\s+"((?:[^"\\]|\\.)+)"(.*)$/), let index = Int(m.2) else { continue }
            let name = String(m.3.replacing(/\\(.)/) { $0.1 }), words = m.4.split(separator: " ")
            func value(_ key: String) -> Float? { words.first { $0.hasPrefix(key + "=") }.flatMap { Float($0.dropFirst(key.count + 1)) } }
            if m.1 == "choice" {
                if let i = all.firstIndex(where: { $0.index == index }), let v = value("value") { all[i].choices.append((name, v)) }
            } else if !words.contains("hidden"), !all.contains(where: { $0.index == index }), let initial = value("default"), let low = value("min"), let high = value("max"),
                      let made = parameter(index, name, initial, low, high, value("step"), words.contains("bool")) { all.append(made) }
        }
        return all
    }
}

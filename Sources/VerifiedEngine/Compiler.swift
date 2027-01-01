import Foundation
import simd

/// What a scene compiles to: the source for exactly the nodes it has, and where each node's numbers go.
public struct CompiledScene: Sendable {
    /// Source of the geometry passes. The same whether passes are fixed or not: equal source, same library.
    public let geometrySource: String
    /// The number of passes of each formula that has it fixed, by its node's index, which is also the index of its function constant.
    public let fixedPasses: [Int: Int]
    /// Equal keys, same pipelines.
    struct Key: Hashable { let source: String, fixedPasses: [Int: Int] }
    var key: Key { Key(source: geometrySource, fixedPasses: fixedPasses) }
    /// Words of the field arena, by node.
    public let layout: [NodeID: Range<Int>]
    public let wordCount: Int
    public let hasMarchedNodes: Bool
    /// Whether room cleared around the viewer has to be marched before shapes behind folds are solved.
    public let marchesNearby: Bool
    /// Whether a palette asks for more about each hit than the record holds.
    public let gathers: Bool
    /// Whether its formula is told where the eye is.
    public let follows: Bool
    /// Whether an atmosphere asks how close rays passed to surfaces.
    public let countsPassing: Bool
    /// How many numbers a block of rays hands down: its depth, and the count when that is shared.
    public let blockWords: Int
    /// Whether its passes leave pixels to be interpolated.
    public let adaptiveSampling: Bool
    /// Whether rays wait for a next round, so that groups of threads stay full.
    public let regroupsRays: Bool
    /// Whether lanes whose ray is done take the next one.
    public let refillsLanes: Bool
    /// Whether the second eye takes from the first what both see.
    public let sharesEyes: Bool
    /// Whether both eyes and passes that do not need each other run at once, and whether what follows a hit goes by a list of hits.
    public let overlaps: Bool, queuesHits: Bool, sharesQueue: Bool, startsCoarse: Bool
}

/// How nodes with an equation are drawn. `marched` exists to compare against.
public enum Strategy: Sendable { case solved, marched }

public enum SceneCompiler {
    /// - Parameter isLocked: compile the values in as well. Faster to draw, but any change of a value compiles.
    /// - Parameter sharesPassing: blocks of rays count how close they pass as well, for a scene whose atmospheres ask that.
    /// - Parameter fixesPasses: fix each formula's number of passes in the pipelines, so that its loop is written out. The source
    ///   stays the same, and a change of that number only specializes it again; every other value stays a value.
    /// - Parameter adaptiveSampling: the passes draw only the pixels they are told to, and one more interpolates the others.
    /// - Parameter isExact: solve every repeat that can be, for exact edges. Marching is two to four times faster for repeats on
    ///   polytopes, but for cubes on the corners of cubes, and for solid repeats behind mirrors and similarities.
    public static func compile(_ scene: Scene, strategy: Strategy = .solved, isExact: Bool = false, isLocked: Bool = false, sharesPassing: Bool = false, fixesPasses: Bool = false, adaptiveSampling: Bool = false, regroupsRays: Bool = false, refillsLanes: Bool = false, sharesEyes: Bool = false, takesLongSteps: Bool = false, overlaps: Bool = false, queuesHits: Bool = false, sharesQueue: Bool = false, startsCoarse: Bool = false) -> CompiledScene {
        let sharesQueue = sharesQueue || startsCoarse, startsCoarse = startsCoarse && adaptiveSampling && steps(scene) == nil, refillsLanes = refillsLanes || sharesEyes || takesLongSteps || overlaps || queuesHits || sharesQueue || startsCoarse, numbers = isLocked ? "kLocked" : "a.v", shares = (scene.readsSteps ? 2 : 0) + (sharesPassing && scene.readsPassing ? 1 : 0)
        var layout: [NodeID: Range<Int>] = [:], next = 0
        var functions: [String: String] = [:], forms = "", preludes: [String] = [], solve = "", occlude = "", march = "", blocks = "", rest = "", bent = "", bentHits = "", hasMarched = false, tears = false, orbits = "", alongside = ""
        var counted = "", fixedPasses: [Int: Int] = [:]
        // A node's formula, through a function that hands it the number of passes where the pipeline has one. Without it the formula
        // reads its values. Each node has its own constant: two may have the same formula and different numbers.
        func function(_ f: Formula, _ index: Int) -> String {
            guard let at = f.count, at < f.values.count else { return f.function }
            // A number that changes from place to place cannot be fixed.
            if fixesPasses, f.eyeValues == nil, f.values[at] >= 0, f.values[at] < 1e6 { fixedPasses[index] = Int(f.values[at]) }
            counted += """
            constant int kPasses\(index) [[function_constant(\(index))]];
            static float counted\(index)(float3 p, constant float* v) { if (is_function_constant_defined(kPasses\(index))) return \(f.function)(p, v, kPasses\(index)); return \(f.function)(p, v); }

            """
            return "counted\(index)"
        }
        for (index, node) in scene.nodes.enumerated() {
            let words = pack(node).count
            layout[node.id] = next..<(next + words)
            let v = "\(numbers) + \(next)", isSolved = isExact && strategy == .solved && node.canBeSolvedThroughFolds, strategy = node.transforms.isEmpty ? best(strategy, for: node.content, isExact: isExact) : .marched
            let before = march; if scene.palette != nil { orbits += orbit(node, index, words: "\(numbers) + ", at: next) }
            if !node.transforms.isEmpty {
                // Words: a placement as for a formula, each transform's own, then the shape's, unplaced.
                hasMarched = true; tears = tears || node.transforms.contains { $0.map.tears }
                var at = next + placedWords, maps = "", bends = "", rest: String?, read: [String: Int] = [:]
                for t in node.transforms.merged { let m = t.map.packed(amount: t.amount)
                    // A transform with the numbers of an earlier one reads that one's words: the passes of a group are
                    // read once. Its own words stay in the arena, so nothing moves when they come to differ.
                    let key = m.function + m.words.map { "\($0.bitPattern)" }.joined(separator: " "), from = read[key, default: at]; read[key] = from
                    if isSolved { bends += "m = \(m.function.replacingOccurrences(of: "map", with: "bend").replacingOccurrences(of: "Whole", with: ""))(m, \(numbers) + \(from)); " }
                    // The first tear is looked across. Any after it only stop the step.
                    let isFirst = t.map.looksAcross && rest == nil, name = isFirst ? m.function.replacingOccurrences(of: "<false>", with: "") : m.function
                    let call = "m = \(name)(m, \(numbers) + \(from)\(isFirst ? ", x" : t.map.usesStart ? ", from" : "")); "
                    if let r = rest { rest = r + call } else { maps += call; if isFirst { rest = "" } }
                    at += m.words.count
                }
                let shape: String
                switch node.content {
                case .cubeRepeat(let r): shape = "cubeDistance<\(r.dimension), \(r.levels), \(r.shape.rawValue)>(m.p, \(numbers) + \(at), level)"
                case .polytopeRepeat(let r):
                    if r.hasForms { forms += self.forms(r, index) }
                    shape = "\(distance(r, index))(m.p, \(numbers) + \(at), level)"
                    if isSolved {
                        bent += "FOLDED(folded\(index), \(bends), \(outside(r)), \(v), \(numbers) + \(at), \(walk(r)))\n"
                        bentHits += "    { SolvedHit h = folded\(index)(o, d, from, min(limit, best.t), a); if (h.t < best.t) { best = h; owner = \(index) | h.level << 24; } }\n"
                    }
                case .solid(let s): shape = "solidDistance<\(s.normals.count)>(m.p, \(numbers) + \(at))"
                case .formula(let f):
                    functions[f.function] = f.source; shape = "\(function(f, index))(m.p, \(numbers) + \(at))"
                    if let tear = f.tear { tears = true; let call = "tearAt(m, \(tear)(m.p)); "; if let r = rest { rest = r + call } else { maps += call } }
                    if !f.prelude.isEmpty, !preludes.contains(f.prelude) { preludes.append(f.prelude) }
                }
                march += "    { int level = 0; \(rest.map { "TORN(\(v), \(maps), \($0), \(shape))" } ?? "WARPED(\(v), \(maps), \(shape))") if (e < best) { best = e; owner = \(index) | level << 24; } }\n"
            } else { switch node.content {
            case .cubeRepeat(let r):
                let shape = "<\(r.dimension), \(r.levels), \(r.shape.rawValue)>"
                if strategy == .solved {
                    solve += "    { SolvedHit h = walk\(shape)(o, d, best.t, \(v)); if (h.t < best.t) { best = h; owner = \(index) | h.level << 24; } }\n"
                    occlude += "    if (walk\(shape)(o, d, 1e9f, \(v)).t < 1e9f) return true;\n"
                    alongside += "    best = min(best, cubeDistance\(shape)(p, \(v), level));\n"
                } else {
                    march += "    { int level = 0; float e = cubeDistance\(shape)(p, \(v), level); if (e < best) { best = e; owner = \(index) | level << 24; } }\n"; hasMarched = true
                }
            case .polytopeRepeat(let r):
                if r.hasForms { forms += self.forms(r, index) }
                if strategy == .solved {
                    solve += "    { SolvedHit h = \(walk(r))(o, d, best.t, \(v)); if (h.t < best.t) { best = h; owner = \(index) | h.level << 24; } }\n"
                    occlude += "    if (\(walk(r, normal: "false"))(o, d, 1e9f, \(v)).t < 1e9f) return true;\n"
                    alongside += "    best = min(best, \(distance(r, index))(p, \(v), level));\n"
                } else {
                    march += "    { int level = 0; float e = \(distance(r, index))(p, \(v), level); if (e < best) { best = e; owner = \(index) | level << 24; } }\n"; hasMarched = true
                }
            case .solid(let s):
                let faces = "<\(s.normals.count)>"
                if strategy == .solved {
                    solve += "    { SolvedHit h = solidHit\(faces)(o, d, \(v)); if (h.t < best.t) { best = h; owner = \(index) | h.level << 24; } }\n"
                    occlude += "    if (solidHit\(faces)(o, d, \(v)).t < 1e9f) return true;\n"
                    alongside += "    best = min(best, solidDistance\(faces)(p, \(v)));\n"
                } else {
                    march += "    { const int level = 0; float e = solidDistance\(faces)(p, \(v)); if (e < best) { best = e; owner = \(index) | level << 24; } }\n"; hasMarched = true
                }
            case .formula(let f):
                functions[f.function] = f.source; hasMarched = true; tears = tears || f.tear != nil
                if !f.prelude.isEmpty, !preludes.contains(f.prelude) { preludes.append(f.prelude) }
                march += "    { const int level = 0; FORMULA(\(function(f, index)), \(v), \(f.isCut)) \(f.tear.map { "tear = min(tear, \($0)(q) * w[12]); " } ?? "")if (e < best) { best = e; owner = \(index) | level << 24; } }\n"
            } }
            blocks += march.dropFirst(before.count)
            if !isSolved { rest += march.dropFirst(before.count) }
            next += words
        }
        // Every form of the scene once, whichever nodes and levels have it.
        let kinds = Set(scene.nodes.flatMap { n in if case .polytopeRepeat(let r) = n.content { (0...r.levels.count).compactMap { r.form(ofFrame: $0)?.kind } } else { [FormKind]() } }).sorted { $0.rawValue < $1.rawValue }
        let count = max(next, 1), stepped = steps(scene), following = Self.following(scene)
        // Only the first node is there, and its words are the first.
        let own = (stepped?.0 ?? following).map { f in """
        // How far the next jump of the distance is, and the direction the formula says it faces.
        static float nextJump(float3 p, float3 d, constant Arena& a) { constant float* w = \(numbers); \(f.crossing.map { "const float3 way = placed(float4(d, 0), w); return \($0)(placed(float4(p, 1), w), normalize(way)) * w[12];" } ?? "(void)w; return 1e9f;") }
        \(f.facing.map { """
        #define FACES 1
        static float3 facing(float3 p, float t, constant Arena& a) {
            constant float* w = \(numbers); const float3 g = \($0)(placed(float4(p, 1), w), w + \(placedWords), t / w[12]);
            return normalize(g.x * float3(w[0], w[1], w[2]) + g.y * float3(w[4], w[5], w[6]) + g.z * float3(w[8], w[9], w[10]));
        }
        """ } ?? "")
        \(f.fewer.map { """
        #define FEWER 1
        static float fewerPasses(float3 p, constant Frame& f, constant Arena& a) { const bool clearing = kClears; FORMULA(\($0), \(numbers), \(f.isCut)) return e; }
        """ } ?? "")
        """ } ?? ""
        let source = (adaptiveSampling ? "#define ADAPTIVE 1\n" : refillsLanes ? "#define ADAPTIVE 1\n#define EVERY 1\n" : "") + """
        #define STEPPED \(stepped == nil ? 0 : 1)
        #define SIGNED \(following == nil ? 0 : 1)
        #define PASSING \(scene.readsPassing ? 1 : 0)
        #define SHARED \(shares)
        #define BEHIND_MIRRORS \(scene.mirrors == nil ? 0 : 1)
        \(ShaderLibrary.common)
        struct Arena { float v[\(count)]; };
        \(isLocked ? "constant float kLocked[] = { \(pack(scene).map { $0.isFinite ? "\($0)f" : "0.0f" }.joined(separator: ", ")) };" : "")
        \(ShaderLibrary.cubeRepeat)
        \(ShaderLibrary.polytopeRepeat)
        \(ShaderLibrary.cornerCubes)
        \(scene.nodes.contains { !$0.transforms.isEmpty } ? ShaderLibrary.transforms : "")
        \(bent.isEmpty ? "" : ShaderLibrary.folds + "\n" + bent)
        \(preludes.joined(separator: "\n"))
        \(functions.sorted { $0.key < $1.key }.map(\.value).joined(separator: "\n"))
        \(counted)
        \(kinds.map(\.source).joined(separator: "\n"))
        \(forms)
        static SolvedHit solveAll(float3 o, float3 d, constant Arena& a, thread int& owner) {
            SolvedHit best = { 1e9f, float3(0) }; owner = -1;
        \(solve)    return best;
        }
        static bool occludedBySolved(float3 o, float3 d, constant Arena& a) {
        \(occlude)    return false;
        }
        constant bool kClears = \(scene.clearing != nil);
        constant bool kTears = \(tears), kBounds = \(scene.bounds != nil);
        static float marchAll(float3 p, constant Frame& f, constant Arena& a, thread int& owner, thread float& tear) {
            const bool clearing = kClears;
            float best = 1e9f; owner = -1;
        \(march)    return kBounds ? max(best, solidEdge(p - f.bounds.xyz, f.bounds.w, f.edge.x)) : best;
        }
        // The same for a block of rays.
        static float marchBlocks(float3 p, constant Frame& f, constant Arena& a, bool clearing) {
            float best = 1e9f, tear = 1e9f; int owner;
        \(blocks)    best = min(best, tear); return kBounds ? max(best, solidEdge(p - f.bounds.xyz, f.bounds.w, f.edge.x)) : best;
        }
        // Only the nodes that cannot be solved.
        static float marchRest(float3 p, constant Frame& f, constant Arena& a, thread int& owner, thread float& tear) {
        \(bent.isEmpty ? "    return marchAll(p, f, a, owner, tear);" : "    const bool clearing = kClears; float best = 1e9f; owner = -1;\n\(rest)    return best;")
        }
        constant bool kMarches = \(!rest.isEmpty), kFolds = \(!bent.isEmpty);
        static void solveFolded(float3 o, float3 d, float from, float limit, constant Arena& a, thread SolvedHit& best, thread int& owner) {
        \(bentHits)}
        \(own)
        \(ShaderLibrary.geometryPasses)
        \(regroupsRays ? [ShaderLibrary.regrouping, ShaderLibrary.geometry(waits: true), ShaderLibrary.geometry("resumed", waits: true, resumes: true)].joined(separator: "\n") : ShaderLibrary.geometry())
        \(refillsLanes && bent.isEmpty ? (takesLongSteps && stepped == nil && !tears ? "#undef RELAXED\n#define RELAXED 1\n#define RELAXED_MOST \(Renderer.longest)f\n#define RELAXED_NEAR \(Renderer.plainWithin)f\n" : "") + "#define SHAREDQUEUE \(sharesQueue ? 1 : 0)\n#define IDLE \(Renderer.idle)\n#define QUEUED \(queuesHits ? 1 : 0)\n#define TURN \(Renderer.turn)\n#define RAYS \(Renderer.chunk)\n" + ShaderLibrary.refilling : "")
        #define PALETTE \(scene.palette != nil)
        #define INVERSE \(Renderer.inverse)
        #define EYES \(sharesEyes ? 1 : 0)
        \(sharesEyes ? ShaderLibrary.borrowing : "")
        \(scene.palette == nil ? "" : ShaderLibrary.orbits(orbits, alongside))
        """ + (adaptiveSampling ? "\n" + ShaderLibrary.interpolation + (startsCoarse && bent.isEmpty && hasMarched ? "\n" + ShaderLibrary.settling : "") : "")
        return CompiledScene(geometrySource: source, fixedPasses: fixedPasses, layout: layout, wordCount: count, hasMarchedNodes: hasMarched, marchesNearby: scene.clearing != nil && !bent.isEmpty, gathers: scene.palette != nil, follows: following != nil, countsPassing: scene.readsPassing, blockWords: shares == 3 ? 3 : shares > 0 ? 2 : 1, adaptiveSampling: adaptiveSampling, regroupsRays: regroupsRays, refillsLanes: refillsLanes && bent.isEmpty && hasMarched, sharesEyes: sharesEyes && bent.isEmpty && hasMarched, overlaps: (overlaps || queuesHits || sharesQueue) && bent.isEmpty && hasMarched, queuesHits: queuesHits && bent.isEmpty && hasMarched, sharesQueue: sharesQueue && bent.isEmpty && hasMarched, startsCoarse: startsCoarse && bent.isEmpty && hasMarched)
    }

    /// The formula that follows the eye, where it can: nothing stands beside it or bends space before it.
    static func following(_ scene: Scene) -> Formula? {
        guard scene.nodes.count == 1, scene.mirrors == nil, scene.nodes[0].transforms.isEmpty, case .formula(let f) = scene.nodes[0].content, f.follows != nil else { return nil }
        return f
    }

    /// The formula that says how rays step, where it can: it stands alone, and nothing bends space before it.
    static func steps(_ scene: Scene) -> (Formula, Formula.Steps)? {
        guard scene.nodes.count == 1, scene.nodes[0].transforms.isEmpty, case .formula(let f) = scene.nodes[0].content, let steps = f.steps else { return nil }
        return (f, steps)
    }

    /// What a palette colours by, at a point of node `index`. A repeat's level is in the hit record already, and one that grows from a
    /// form is coloured by the way to its middle as well.
    private static func orbit(_ node: Node, _ index: Int, words: String, at start: Int) -> String {
        let name: String, isPlaced: Bool
        switch node.content {
        case .formula(let f): guard let orbit = f.orbit else { return "" }; name = orbit; isPlaced = true
        case .polytopeRepeat(let r): guard r.form(ofFrame: 0) != nil else { return "" }; name = "formOrbit"; isPlaced = false
        default: return ""
        }
        // Its own rows hold its placement.
        if !isPlaced, node.transforms.isEmpty { return "    case \(index): return formOrbit(p, \(words)\(start), passes);\n" }
        var at = start + placedWords, maps = ""
        for t in node.transforms.merged { let m = t.map.packed(amount: t.amount); maps += "m = \(m.function)(m, \(words)\(at)\(t.map.usesStart ? ", from" : "")); "; at += m.words.count }
        let start = "constant float* w = \(words)\(start); "
        return "    case \(index): { \(start)" + (maps.isEmpty ? "const float3 q = placed(float4(p, 1), w); return \(name)(q, \(words)\(at), passes); }\n"
            : "Warp m = { placed(float4(p, 1), w), 1.0f, 0.0f, 1e9f, 1e9f }; const float3 from = m.p; (void)from; \(maps)return \(name)(m.p, \(words)\(at), passes); }\n")
    }

    /// Solved, where that is wanted and either faster or asked for.
    private static func best(_ wanted: Strategy, for content: Content, isExact: Bool) -> Strategy {
        if case .polytopeRepeat(let r) = content, r.hasForms || !isExact && !r.levels.isEmpty && !r.isCornerCubes { return .marched }
        return wanted
    }

    /// The functions that draw a repeat.
    private static func walk(_ r: PolytopeRepeat, normal: String = "true") -> String {
        r.isCornerCubes ? "cornerWalk<\(r.dimension), \(r.levels.count), \(normal)>" : "chamberWalk\(chamberShape(r).dropLast()), \(normal)>"
    }
    private static func distance(_ r: PolytopeRepeat, _ index: Int) -> String {
        // Levels after the last one drawn find nothing nearer: the loop need not reach them.
        let last = (0...r.levels.count).last { r.shape(ofFrame: $0) != .none } ?? 0
        return r.isCornerCubes ? "cornerDistance<\(r.dimension), \(last), \((0...r.levels.count).reduce(UInt64(0)) { $0 | (r.shape(ofFrame: $1) != .none ? 1 << UInt64($1) : 0) })ul>" : "chamberDistance<\(r.dimension), \(r.levels.count), \(groupsShape(r)), \(r.levels.indices.reduce(UInt64(0)) { $0 | (r.levels[$1].turn != 0 || r.levels[$1].tilt != 0 ? 1 << UInt64($1) : 0) })ul, \(kindsShape(r))\(r.hasForms ? ", Forms\(index)" : "")>"
    }
    /// What the levels of a repeat draw that have a form: at a point in the copy's own frame, for its size.
    private static func forms(_ r: PolytopeRepeat, _ index: Int) -> String {
        let cases = (0...r.levels.count).compactMap { k in r.form(ofFrame: k).map { f in
            "case \(k): return \(f.kind.rawValue)(p, v[0] * s, v[1]\(f.kind.secondIsLength ? " * s" : ""));" } }
        return "struct Forms\(index) { static float at(int k, float3 p, float s, constant float* v) { switch (k) { \(cases.joined(separator: " ")) } return 1e9f; } };\n"
    }
    /// How far `q` is from its container, at least. Only for a repeat without a placement of its own.
    private static func outside(_ r: PolytopeRepeat) -> String {
        let n = r.dimension, scale = "v[0]"
        if !r.isCornerCubes { return "length(q) - \(scale) * v[\(2 + 5 * n + n * n)]" }
        return n == 3 ? "max(abs(q.x), max(abs(q.y), abs(q.z))) - \(scale) * v[\(2 + 4 * n)]" : "length(q) - \(scale) * \(Float(n).squareRoot())f * v[\(2 + 4 * n)]"
    }

    /// When every level folds by one polytope, its mirrors are compiled in: most of their numbers are 0
    /// or 1. Otherwise they are read as values.
    private static func chamberShape(_ r: PolytopeRepeat) -> String {
        let groups = Set((0...r.levels.count).map(r.group(ofFrame:)))
        return "<\(r.dimension), \(r.levels.count), \(groups.count == 1 ? groups.first!.number : 0)>"
    }

    /// What every level draws, three bits each: nothing, a ball, the cube of a cube's or a tesseract's mirrors, any other solid, a form.
    private static func kindsShape(_ r: PolytopeRepeat) -> String {
        let kinds = (0...r.levels.count).map { k -> UInt64 in
            if r.form(ofFrame: k) != nil { return 4 }
            let plane = r.plane(ofFrame: k), group = r.group(ofFrame: k), isCube = (group == .cube || group == .tesseract) && Float(plane.normal[0]) > 0.9999
            return Float(plane.height) > 0 ? (isCube ? 2 : 3) : Float(plane.height) == 0 ? 1 : 0
        }
        return "\(kinds.indices.reduce(UInt64(0)) { $0 | kinds[$1] << (3 * UInt64($1)) })ul"
    }

    /// The polytope of every level, three bits each.
    private static func groupsShape(_ r: PolytopeRepeat) -> String { "\((0...r.levels.count).reduce(UInt64(0)) { $0 | UInt64(r.group(ofFrame: $1).number) << (3 * UInt64($1)) })ul" }

    /// A ball that holds every marched node: centre, then radius. Nothing outside it can cast a marched shadow.
    static func marchedBounds(_ scene: Scene, strategy wanted: Strategy, isExact: Bool = false) -> SIMD4<Float> {
        let balls = scene.nodes.compactMap { node -> SIMD4<Float>? in
            if !node.transforms.isEmpty { return SIMD4(node.placement.position, node.ball * node.placement.scale) }
            let strategy = best(wanted, for: node.content, isExact: isExact)
            switch node.content {
            case .formula(let f): return SIMD4(node.placement.position, node.container(f) * node.placement.scale)
            case .cubeRepeat(let c) where strategy == .marched: return SIMD4(node.placement.position, Float(containers(c)[0]) * node.placement.scale)
            case .solid(let s) where strategy == .marched:
                return SIMD4(node.placement.position, Float(s.reach) * node.placement.scale)
            case .polytopeRepeat(let r) where strategy == .marched: return SIMD4(node.placement.position, Float(r.containers[0]) * node.placement.scale)
            case .cubeRepeat, .solid, .polytopeRepeat: return nil
            }
        }
        guard let first = balls.first else { return .zero }
        return balls.dropFirst().reduce(first) { a, b in
            let gap = SIMD3(b.x - a.x, b.y - a.y, b.z - a.z), distance = simd_length(gap)
            if distance + b.w <= a.w { return a }
            if distance + a.w <= b.w { return b }
            let radius = (distance + a.w + b.w) / 2
            return SIMD4(SIMD3(a.x, a.y, a.z) + gap * ((radius - a.w) / distance), radius)
        }
    }

    /// From the last level back: entry k holds level k and everything deeper. (level_subset)
    fileprivate static func containers(_ c: CubeRepeat) -> [Double] {
        var around = [Double](repeating: 1, count: c.levels + 1)
        for k in stride(from: c.levels - 1, through: 0, by: -1) { around[k] = max(1, Double(c.site) + Double(c.ratio) * around[k + 1]) }
        return around
    }

    /// The whole arena. Written every frame: it is a few hundred bytes.
    public static func pack(_ scene: Scene) -> [Float] {
        let words = scene.nodes.flatMap(pack)
        return words.isEmpty ? [0] : words
    }

    /// The slice and the placement in one: 4 words for each of the `n` coordinates.
    private static func rows(_ n: Int, _ columns: [[Double]], _ offsets: [Float], _ turn: simd_double3x3, _ shift: SIMD3<Double>) -> [Double] {
        (0..<n).flatMap { axis -> [Double] in
            let row = SIMD3(columns[0][axis], columns[1][axis], columns[2][axis])
            let offset = axis >= 3 && axis - 3 < offsets.count ? Double(offsets[axis - 3]) : 0
            return [simd_dot(row, turn[0]), simd_dot(row, turn[1]), simd_dot(row, turn[2]), simd_dot(row, shift) + offset]
        }
    }

    /// Where the three directions of the picture point in `n` dimensions, after the slice's turns.
    private static func slice(_ n: Int, _ turns: [(Int, Int, Float)]) -> [[Double]] {
        var columns = (0..<3).map { i in (0..<n).map { $0 == i ? 1.0 : 0.0 } }
        for (i, j, angle) in turns where i < n && j < n {
            let cs = cos(Double(angle)), sn = sin(Double(angle))
            for k in 0..<3 { let x = columns[k][i], y = columns[k][j]; columns[k][i] = cs * x - sn * y; columns[k][j] = sn * x + cs * y }
        }
        return columns
    }

    /// The way into a marched node: 3 rows of 4, scale, container, step.
    static let placedWords = 15
    private static func placed(_ p: Placement, container: Float, step: Float) -> [Float] {
        let turn = simd_double3x3(simd_quatd(p.rotation).inverse) * (1 / Double(p.scale)), shift = -(turn * SIMD3<Double>(p.position))
        return (0..<3).flatMap { r in [turn[0][r], turn[1][r], turn[2][r], shift[r]].map(Float.init) } + [p.scale, container, step]
    }

    /// One node's numbers, in the order its shader reads them. Anything that is the same for every
    /// pixel is worked out here, in double precision.
    static func pack(_ node: Node) -> [Float] {
        guard node.transforms.isEmpty else {
            var plain = node; plain.transforms = []; plain.placement = Placement()
            var step: Float = 1, inner = pack(plain)
            if case .formula(let f) = node.content { step = f.step; inner = f.values }
            return placed(node.placement, container: node.ball, step: step) + node.transforms.merged.flatMap { $0.map.packed(amount: $0.amount).words } + inner
        }
        let scale = Double(node.placement.scale), back = simd_double3x3(simd_quatd(node.placement.rotation).inverse)
        let position = SIMD3<Double>(node.placement.position)
        // World to node: q = R⁻¹ (p - position) / scale.
        let turn = back * (1 / scale), shift = -(turn * position)
        switch node.content {
        case .solid(let s):
            // Each face goes through the slice and the placement, and arrives as a plane in the scene:
            // a unit normal and a height. A face the slice runs along keeps its sign as a height.
            let columns = slice(s.dimension, s.sliceTurns)
            // First, the ball around it: where the slice comes nearest to its centre, and how much of the ball
            // is left there. A negative square means the slice passes it by.
            let offset = (0..<s.dimension).map { $0 >= 3 && $0 - 3 < s.sliceOffset.count ? Double(s.sliceOffset[$0 - 3]) : 0 }
            let near = -SIMD3((0..<3).map { k in zip(columns[k], offset).reduce(0) { $0 + $1.0 * $1.1 } })
            let left = s.reach * s.reach - offset.reduce(0) { $0 + $1 * $1 } + simd_length_squared(near)
            let centre = position + simd_double3x3(simd_quatd(node.placement.rotation)) * near * scale
            let ball = [centre.x, centre.y, centre.z, left * scale * scale * 1.0001].map(Float.init)
            return ball + s.normals.flatMap { n -> [Float] in
                let across = SIMD3((0..<3).map { k in zip(columns[k], n).reduce(0) { $0 + $1.0 * $1.1 } })
                let extra = zip(s.sliceOffset, n.dropFirst(3)).reduce(0) { $0 + Double($1.0) * $1.1 }
                let l = SIMD3(simd_dot(across, turn[0]), simd_dot(across, turn[1]), simd_dot(across, turn[2]))
                let height = 1 - extra - simd_dot(across, shift), size = simd_length(l)
                return size > 1e-9 ? [l.x / size, l.y / size, l.z / size, height / size].map(Float.init) : [0, 0, 0, height >= 0 ? 1 : -1]
            }
        case .formula(let f):
            return placed(node.placement, container: node.container(f), step: f.step) + f.values
        case .polytopeRepeat(let r):
            return ([scale] + rows(r.dimension, slice(r.dimension, r.sliceTurns), r.sliceOffset, turn, shift) + (r.isCornerCubes ? r.cornerWords() : r.words())).map(Float.init)
        case .cubeRepeat(let c):
            // The slice, with the placement already merged into it (law: ray_affine).
            let columns = slice(c.dimension, c.sliceTurns)
            let words = [scale, Double(c.site), Double(c.ratio)] + rows(c.dimension, columns, c.sliceOffset, turn, shift)
            return (words + containers(c)).map(Float.init)
        }
    }
}

private extension Node {
    /// A solid repeat behind mirrors and similarities can be solved piece by piece. (folded_solve)
    var canBeSolvedThroughFolds: Bool { if case .polytopeRepeat(let r) = content { !r.hasForms && !transforms.isEmpty && transforms.allSatisfy(\.map.keepsRaysStraight) } else { false } }
    func container(_ f: Formula) -> Float { f.container.isFinite ? f.container : reach }
    /// What a node with transforms is cut to.
    var ball: Float {
        let own: Double
        switch content {
        case .formula(let f): return container(f)
        case .solid(let s): own = s.reach
        case .cubeRepeat(let c): own = SceneCompiler.containers(c)[0]
        case .polytopeRepeat(let r): own = r.containers[0]
        }
        // The shape's own container, seen back through the transforms. A little more, for rounding.
        let whole = transforms.reversed().reduce(Optional(Float(own))) { r, t in r.flatMap { t.map.container(before: $0, amount: t.amount) } }
        return min(reach, whole.map { 1.001 * $0 } ?? reach)
    }
}

private extension simd_quatd {
    init(_ q: simd_quatf) { self.init(ix: Double(q.imag.x), iy: Double(q.imag.y), iz: Double(q.imag.z), r: Double(q.real)) }
}

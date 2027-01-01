import Foundation
import simd

/// A scene saved by the app, read for its shape: one fractal, where it sits, the room cleared around the
/// viewer, the view it opens on, and its colours and lights. Music is not read: lights that follow it stand as in silence.
public struct SceneFile: Sendable {
    public enum Problem: Error, LocalizedError {
        case unreadable, noFormula(String)
        public var errorDescription: String? {
            switch self {
            case .unreadable: "This is not a Threshold scene."
            case .noFormula(let kind): "The engine has no formula for this scene's fractal (\(kind))."
            }
        }
    }
    public var name: String, scene: Scene, camera: Camera
    /// What shapes this scene and is not drawn. Empty means the shape is all there.
    public var missing: [String]
    /// The formula its shape comes from, with the controls it declares. nil for a plain solid or a repeat of one.
    public var formula: FormulaFile?
    /// Whether the app moves it along a rail as it plays. It opens here where it starts.
    public var moves: Bool

    /// What the formula was saved with: `v[0]` is its iterations, and parameter `i` is `v[i + 1]`.
    private var saved: [Float]? { if formula != nil, case .formula(let f) = scene.nodes[0].content { f.values } else { nil } }
    public var iterations: Int { saved.map { Int($0[0]) } ?? 0 }
    public func value(_ parameter: FormulaFile.Parameter) -> Float { saved?[parameter.index + 1] ?? parameter.initial }
    /// The scene with other values for its formula, by parameter index. Those left out stay as saved. Never compiles.
    public func scene(with values: [Int: Float], iterations: Int? = nil) -> Scene {
        guard formula != nil, case .formula(var f) = scene.nodes[0].content else { return scene }
        for (i, value) in values where (0..<16).contains(i) { f.values[i + 1] = value }
        if let iterations { f.values[0] = Float(iterations) }
        var changed = scene; changed.nodes[0].content = .formula(f); return changed
    }

    public static let fogID = "threshold.atmosphere.fog", glowID = "threshold.atmosphere.glow", simpleID = "threshold.surface.simple"

    /// The names the app gives its own fractals. Those a scene brings along go by their file's name.
    public static func formulas(_ files: [FormulaFile]) -> [String: FormulaFile] {
        let own = ["Kleinian": "kleinian", "Mandelbox": "mandelbox", "Theli Pseudo Kleinian": "theliPseudoKleinian", "Mandelbulb": "mandelbulb", "Menger Sponge": "menger", "Quaternion Julia": "quaternionJulia", "Octahedron": "octahedron", "Menger Sphere": "mengerSphere"]
        return Dictionary(files.map { (own[$0.name] ?? $0.name, $0) }) { a, _ in a }
    }

    /// - Parameter formulas: by the name the app gives each fractal, such as `kleinian`.
    /// - Parameter atmospheres, surfaces: those a scene may ask for, by their files' IDs.
    public init(data: Data, formulas: [String: FormulaFile], atmospheres: [AtmosphereFile] = [], surfaces: [SurfaceFile] = []) throws {
        struct Bubble { var on = false, radius: Float = 1.8, shape: Float = 0, fades = true, fade: Float = 0.1, strength: Float = 0.5 }
        struct Body: Decodable {
            struct Warp: Decodable {
                var type: Int, isEnabled: Bool?, strength: Float, p1: Float, p2: Float, axis: [Float]?, controlAxis: [Float]?, control2: Float?, initialRadius: Float?
                var kaleidoscopeRotationDegrees: Float?, shellOffset: Float?
                var groupID: String?, groupEnabled: Bool?, groupIterations: Int?, groupMode: String?, mobius: Mobius?
            }
            struct Mobius: Decodable { var inverts: Bool?, limitsStretch: Bool?, scale: Float?, radius: Float?, centre: [Float]?, move: [Float]?, rotationAxis: [Float]?, rotationDegrees: Float? }
            struct Switch: Decodable { var enabled: Bool? }
            struct Reference: Decodable { var name: String? }
            struct State: Decodable { struct Color: Decodable { var vignetteStrength: Float? }; var geometry: Geometry?, color: Color? }
            struct Geometry: Decodable { var primitiveRepeats: [SolidCopies]?, scenePrimitives: [Anything]? }
            var name: String, fractalType: String, fractalIterations: Float, fractalScale: Float?, formulaParamValues: [Float]?, embeddedFormula: Reference?
            var position: [Float], scale: Float, detailScale: Float?
            var worldRotationX: Float?, worldRotationY: Float?, worldRotationZ: Float?, worldRotationW: Float?
            var safetyBubbleEnabled: Bool?, safetyBubbleRadius: Float?, safetyBubbleShape: Float?, safetyBubbleBlend: Float?, safetyBubbleFadeEnabled: Bool?, safetyBubbleFadeWidth: Float?
            struct Stop: Decodable { var color: [Float], position: Float }
            struct Gradient: Decodable { var stops: [Stop]?, mappingMode: Int?, repeatCount: Float?, offset: Float?, smoothing: Float? }
            struct Colours: Decodable { var gradient: Gradient? }
            struct Effect: Decodable { var enabled: Bool?, intensity: Float?, strength: Float?, speed: Float?, mirrorLoop: Bool?, colorRed: Float?, colorGreen: Float?, colorBlue: Float?, rangeStart: Float?, rangeEnd: Float? }
            struct Effects: Decodable { struct File: Decodable { var id: String? }; var effect: File?, atmosphere: File?, parameterValues: [Float]?, atmosphereValues: [Float]?, useSceneColors: Bool? }
            var surfaceEffect: Effects?, simpleAmbientFill: Float?
            struct Lights: Decodable { var spotSize: Float?, spotAzimuth: Float?, spotElevation: Float?, spotWarmth: Float?, sunAzimuth: Float?, sunElevation: Float?, sunStrength: Float? }
            var gradientState: Colours?, colorMix: Float?, colorIterations: Float?, fogEffect: Effect?, glowEffect: Effect?, bloomEffect: Effect?, gradientCycleEffect: Effect?, hueRotationEffect: Effect?
            var lights: Lights?, lightingMode: String?, lightingSoftness: Float?, spotlightBrightness: Float?, aoStrength: Float?, tonemapStrength: Float?
            var colorSchemeSaturation: Float?, colorSchemeContrast: Float?, colorSchemeGamma: Float?, colorSchemeVibrance: Float?, colorSchemeShadows: Float?, colorSchemeHighlights: Float?, colorSchemeCurve: Float?
            var spaceWarpOps: [Warp]?, boundingShapeEnabled: Bool?, sphereProjectionEnabled: Bool?, sphereProjectionBlend: Float?, sphereProjectionRadius: Float?, sphericalInversionMode: String?, boundToSpaceEnabled: Bool?, linearRailEffect: Switch?, sceneState: State?
        }
        guard let body = try? JSONDecoder().decode(Body.self, from: try Self.unpacked(data)), body.position.count == 3 else { throw Problem.unreadable }
        let kind = body.fractalType == "custom" ? body.embeddedFormula?.name ?? "custom" : body.fractalType
        // The app draws from 3 in front of the origin, looking down -z, 60 degrees high.
        let position = SIMD3(body.position[0], body.position[1], body.position[2]), eye = SIMD3<Float>(0, 0, 3), size = body.scale * (body.detailScale ?? 1)
        let turn = simd_quatf(ix: body.worldRotationX ?? 0, iy: body.worldRotationY ?? 0, iz: body.worldRotationZ ?? 0, r: body.worldRotationW ?? 1) * simd_quatf(angle: -.pi / 2, axis: SIMD3(0, 1, 0))   // the app turns every scene a quarter first
        // How far the app looks, in the fractal's own units, and further for one drawn small.
        let isEndless = kind == "kleinian" || kind == "theliPseudoKleinian", floor: Float = isEndless ? 0.02 : 0.15, near: Float = isEndless ? 24 : 12
        var far = min(isEndless ? 420 : 80, near / max(min(size, body.scale), floor))
        if size < floor { far = max(far, min(880, (simd_length(eye - position) + near) / max(size, 1e-4))) }
        far = max(far, 4)
        // The app stops at that distance even inside a shape that ends, and leaves a hole where its middle should be. Look past it.
        if !isEndless { far = max(far, (simd_length(eye - position) + near) / size) }
        let around = simd_length(eye - position) / size + far; var given = body.formulaParamValues ?? []
        // The app keeps a Mandelbox's scale beside its other numbers.
        // It also draws its points towards the ball in every pass, where other shapes are drawn there once, before their transforms.
        let toBall = body.sphereProjectionEnabled == true ? body.sphereProjectionBlend ?? 0 : 0, ball = body.sphereProjectionRadius ?? 1
        if kind == "mandelbox" { given = given.prefix(3) + [body.fractalScale ?? 2.8, toBall, ball] }
        var content: Content, last: [Transform] = [], own: [Int: SIMD3<Float>] = [:], lost: [String] = []
        if let file = formulas[kind] {
            content = .formula(file.formula(Dictionary(uniqueKeysWithValues: given.prefix(16).enumerated().map { ($0.offset, $0.element) }), iterations: max(Int(body.fractalIterations), 2), container: around))
        } else if kind == "constructionPrimitive", given.count > 4 {
            (content, last, own, lost) = try Self.solid(given, copies: (body.sceneState?.geometry?.primitiveRepeats ?? []).first { $0.isEnabled ?? true })
            if body.sceneState?.geometry?.scenePrimitives?.isEmpty == false { lost.append("added objects") }
        } else { throw Problem.noFormula(kind) }
        var clearing: Clearing?
        if body.safetyBubbleEnabled == true {
            let radius = body.safetyBubbleRadius ?? 1.8, fades = body.safetyBubbleFadeEnabled ?? true
            clearing = Clearing(radius: radius, squareness: body.safetyBubbleShape ?? 0, fade: fades ? (body.safetyBubbleFadeWidth ?? 0.1) * min(radius / 0.5, 1) : 0, strength: body.safetyBubbleBlend ?? 0.5)
            if clearing!.radius <= 0 { clearing = nil }
        }
        if case .formula = content { formula = formulas[kind] }
        name = body.name; moves = body.linearRailEffect?.enabled == true
        scene = Scene(nodes: [Node(content, placement: Placement(position: position, scale: size, rotation: simd_normalize(turn)), color: SIMD3(0.9, 0.7, 0.45), reach: around)], clearing: clearing)
        scene.nodes[0].levelColors = own
        camera = Camera(eye: eye, target: eye - SIMD3(0, 0, 1), fieldOfView: .pi / 3, far: far * size)
        scene.palette = palette(); if let sun = scene.palette?.sun { scene.light = simd_normalize(sun) }
        // The app's own numbers for its lights and grade (makePrecomputedLighting), in the scene's space. What a file
        // leaves out takes the value the app gives it.
        func palette() -> Palette? {
            guard let g = body.gradientState?.gradient, let stops = g.stops?.filter({ $0.color.count == 3 }).prefix(8), !stops.isEmpty else { return nil }
            func on(_ e: Body.Effect?) -> Body.Effect? { e?.enabled == true ? e : nil }
            func color(_ e: Body.Effect, _ usual: SIMD3<Float>) -> SIMD3<Float> { SIMD3(e.colorRed ?? usual.x, e.colorGreen ?? usual.y, e.colorBlue ?? usual.z) }
            func direction(_ azimuth: Float, _ elevation: Float) -> SIMD3<Float> { let a = azimuth * .pi / 180, e = elevation * .pi / 180; return SIMD3(sin(a) * cos(e), sin(e), cos(a) * cos(e)) }
            var p = Palette(); let turn = simd_normalize(turn)
            p.stops = stops.map { SIMD4($0.color[0], $0.color[1], $0.color[2], $0.position) }.sorted { $0.w < $1.w }
            p.mapping = Palette.Mapping(rawValue: g.mappingMode ?? 5) ?? .trap; p.repeats = g.repeatCount ?? 1; p.offset = g.offset ?? 0; p.smoothing = g.smoothing ?? 1
            p.loops = body.gradientCycleEffect.map { $0.mirrorLoop ?? true } ?? true; p.mix = body.colorMix ?? 0.5; p.passes = max(Int(body.colorIterations ?? 8), 1); p.unit = size; p.corners = body.aoStrength ?? 0
            let vibrance = body.colorSchemeVibrance ?? 0.8, softness = min(max(body.lightingSoftness ?? 0.35, 0), 1), soft = SIMD3<Float>(0.3235, 0.0924, 0.2773), sharp = SIMD3<Float>(0.7420, 0.2119, 0.6360), l = body.lights
            let blended = soft + (sharp - soft) * vibrance; var sun = blended + (soft - blended) * softness
            if let a = l?.sunAzimuth, let e = l?.sunElevation, a != 49.399 || e != 12.234 { sun = direction(a, e) * simd_length(sun) }
            // Where the moving and musical lights stand at the start, in silence.
            var spot = SIMD3<Float>(2, 1.5, 2), bright: Float = 1; let start: Float = 15
            switch body.lightingMode {
            case "audioReactive": spot = SIMD3(1.5, 1, 1.5); bright = 0.5
            case "visualizer": spot = SIMD3(2 * sin(1.5 * start), 1, 2 * cos(1.5 * start)); bright = 0.3
            case "animated": spot = SIMD3(-0.78 + 3 * sin(2.14 * 15.03), 0.05 + 2.5 * sin(0.942 * 15.03 + 1.3), 0.05 + 3.5 * cos(3.594 * 15.03)); bright = 0.9
            default: if let a = l?.spotAzimuth, let e = l?.spotElevation, a != 45 || e != 27.938 { spot = direction(a, e) * simd_length(spot) }
            }
            p.sun = turn.act(sun); p.sunStrength = (0.15 + 0.05 * softness) * (l?.sunStrength ?? 1); p.spot = position + size * turn.act(spot); p.spotWarmth = l?.spotWarmth ?? 0; p.spotSize = l?.spotSize ?? p.spotSize; p.sunLevel = l?.sunStrength ?? 1
            let intensity: Float = 0.7 + 0.5 * vibrance; p.spotStrength = bright * (intensity + (1 - intensity) * softness) * (body.spotlightBrightness ?? 1); p.shininess = 20 + 90 * (1 - softness)
            if let bloom = on(body.bloomEffect) { p.bloom = color(bloom, SIMD3(1, 0.96, 0.88)); p.bloomStrength = bloom.strength ?? 0.2; p.bloomPassing = on(body.glowEffect)?.intensity ?? 0 }
            if let cycle = on(body.gradientCycleEffect) { p.cycling = cycle.speed ?? 0.1 }
            if let hue = on(body.hueRotationEffect) { p.hueSpeed = hue.speed ?? 0.1; p.hueAmount = hue.intensity ?? 0.5 }
            p.saturation = body.colorSchemeSaturation ?? 1.7; p.contrast = body.colorSchemeContrast ?? 1; p.gamma = body.colorSchemeGamma ?? 1; p.vibrance = vibrance
            p.shadows = body.colorSchemeShadows ?? 0; p.highlights = body.colorSchemeHighlights ?? 0; p.curve = body.colorSchemeCurve ?? 0; p.tonemap = body.tonemapStrength ?? 0; p.vignette = body.sceneState?.color?.vignetteStrength ?? 1
            return p
        }
        // The app's own settings for fog and glow are files here, in the order the app applies them.
        var between: [Atmosphere] = []
        func numbered(_ v: [Float]?) -> [Int: Float] { Dictionary(uniqueKeysWithValues: (v ?? []).enumerated().map { ($0.offset, $0.element) }) }
        func add(_ id: String, _ effect: Body.Effect, _ amount: Float, _ usual: SIMD3<Float>) {
            guard let file = atmospheres.first(where: { $0.id == id }) else { lost.append(id == Self.fogID ? "Fog" : "Glow"); return }
            var values: [Int: Float] = [0: amount, 1: effect.colorRed ?? usual.x, 2: effect.colorGreen ?? usual.y, 3: effect.colorBlue ?? usual.z]
            if id == Self.fogID { values[4] = effect.rangeStart; values[5] = effect.rangeEnd }   // one that is not saved keeps the file's own
            between.append(file.atmosphere(values))
        }
        if scene.palette != nil {
            if let fog = body.fogEffect, fog.enabled ?? true { add(Self.fogID, fog, (fog.intensity ?? 0.32) * min(max(size, 1e-4), 1), SIMD3(0.01, 0.015, 0.02)) }
            if let glow = body.glowEffect, glow.enabled == true, let amount = glow.intensity, amount > 0 { add(Self.glowID, glow, amount, SIMD3(0.95, 0.97, 1)) }
            if let id = body.surfaceEffect?.atmosphere?.id {   // the app's one atmosphere, after its fog and glow
                if let file = atmospheres.first(where: { $0.id == id }) { between.append(file.atmosphere(numbered(body.surfaceEffect?.atmosphereValues))) } else { lost.append("its atmosphere") }
            }
            scene.atmospheres = between
            if let id = body.surfaceEffect?.effect?.id {
                if let file = surfaces.first(where: { $0.id == id }) { scene.surface = file.surface(numbered(body.surfaceEffect?.parameterValues), usesSceneColors: body.surfaceEffect?.useSceneColors ?? true) } else { lost.append("its surface effect") }
            } else if body.surfaceEffect == nil, body.lightingMode == "simple" {   // from before surface effects were files
                if let file = surfaces.first(where: { $0.id == Self.simpleID }) { scene.surface = file.surface([0: body.simpleAmbientFill ?? 0.16], usesSceneColors: false) } else { lost.append("its surface effect") }
            }
        }
        let steps = (body.spaceWarpOps ?? []).filter { ($0.isEnabled ?? true) && ($0.groupEnabled ?? true) }.map { o -> TransformStep in
            func v(_ a: [Float]?, _ standard: SIMD3<Float>) -> SIMD3<Float> { a.map { $0.count == 3 ? SIMD3($0[0], $0[1], $0[2]) : standard } ?? standard }
            // For some kinds `axis` was saved long before it meant anything, and what counts is `controlAxis`. So with some second numbers.
            let late: [Int: SIMD3<Float>] = [2: .one, 3: .one, 5: .zero, 6: SIMD3(0, 1, 0), 10: SIMD3(1, 1, 0), 14: .one, 17: .one, 18: .zero]
            let second: Float = switch o.type { case 6: o.kaleidoscopeRotationDegrees ?? 0; case 9: o.shellOffset ?? 0; case 10, 14: o.control2 ?? 0; default: o.p2 }
            var step = TransformStep(kind: o.type, strength: o.strength, p1: o.p1, p2: second, p3: o.initialRadius ?? 1, axis: late[o.type].map { v(o.controlAxis, $0) } ?? v(o.axis, SIMD3(0, 1, 0)))
            step.mobius = o.mobius.map { g in
                var m = TransformStep.Mobius(); m.inverts = g.inverts ?? false; m.limitsStretch = g.limitsStretch ?? true; m.scale = g.scale ?? 1; m.radius = g.radius ?? 1
                m.centre = v(g.centre, .zero); m.move = v(g.move, .zero); m.axis = v(g.rotationAxis, SIMD3(0, 1, 0)); m.degrees = g.rotationDegrees ?? 0; return m
            }
            step.group = o.groupID; step.passes = o.groupIterations ?? 1; step.addsStart = (o.groupMode ?? "repeatOutput") != "repeatOutput"; return step
        }
        let (all, left) = TransformStep.chain(steps)
        scene.nodes[0].set((toBall > 0 && kind != "mandelbox" ? [Transform(.projection(radius: ball), amount: toBall)] : []) + all, then: last)
        missing = lost + [left > 0 ? "\(left) space transform\(left == 1 ? "" : "s")" : nil, body.boundingShapeEnabled == true ? "Bounding Shape" : nil,
                   (body.sphericalInversionMode ?? "off") != "off" ? "Spherical Inversion" : nil, body.boundToSpaceEnabled == true ? "Bound to Space" : nil,
                   (body.safetyBubbleEnabled == true && (body.safetyBubbleShape ?? 0) > 1) ? "Safety Bubble's shape" : nil].compactMap { $0 }
    }

    /// One of the app's plain solids, alone or repeated, at the engine's size: it fits a ball of radius 1, and
    /// a scale at the end of the transforms brings it to its own.
    fileprivate static func solid(_ values: [Float], copies: SolidCopies?) throws -> (Content, [Transform], [Int: SIMD3<Float>], [String]) {
        /// A shape by the mirrors and the corner its faces look at, and the ball around it for a size of 1. nil mirrors fit all.
        typealias Shape = (group: MirrorGroup?, shape: PolytopeRepeat.Shape, radius: Float)
        func shape(_ kind: String, _ a: Float, _ b: Float) -> Shape? {
            let size = max(a, 0.001), reach = Float(0.85065080835204 * (15 - 6 * 5.0.squareRoot()).squareRoot())   // its faces are this much nearer than its size
            return switch kind {
            case "sphere", "mandelboxSeed", "mandelbulbSeed": (nil, .ball, size)
            case "box" where b <= 0: (.cube, .solid(corner: 2), size * Float(3).squareRoot())
            case "octahedron": (.cube, .solid(corner: 0), size)
            case "rhombicDodecahedron": (.cube, .solid(corner: 1), size)
            case "tetrahedron": (.tetrahedron, .solid(corner: 2), size * Float(3).squareRoot())
            case "dodecahedron": (.icosahedron, .solid(corner: 0), size * reach)
            case "icosahedron": (.icosahedron, .solid(corner: 2), size * reach)
            default: FormKind(rawValue: kind == "box" ? "roundedBox" : kind).flatMap { k in
                let form = Form(k, a, b); return k.isEndless ? nil : (nil, .form(form), form.reach) }
            }
        }
        let kinds = [0: "sphere", 1: "box", 3: "octahedron", 4: "mandelboxSeed", 10: "tetrahedron", 11: "icosahedron", 12: "dodecahedron", 13: "mandelbulbSeed", 23: "rhombicDodecahedron",
                     2: "torus", 5: "capsule", 6: "cylinder", 7: "cone", 8: "hexagonalPrism", 9: "pyramid", 14: "boxFrame", 15: "infiniteCross", 16: "slab", 17: "ellipsoid", 18: "superquadric", 19: "link", 20: "gyroid", 21: "schwarzP", 22: "cuboctahedron", 24: "stellatedOctahedron"], number = Int(values[0].rounded())
        // An endless one stays alone, as in the app.
        if let name = kinds[number], let kind = FormKind(rawValue: name), kind.isEndless { return (.formula(Form(kind, values[1], values[2]).formula()), [], [:], values[3] > 0.5 ? ["Hollow"] : []) }
        guard let kind = kinds[number], let scene = shape(kind, values[1], values[2]) else { throw Problem.noFormula("plain solid \(number)") }
        var lost = values[3] > 0.5 ? ["Hollow"] : [], shapes = [scene], levels: [PolytopeRepeat.Level] = [], gaps: [Float] = [], drawn = [true], colors: [Int: SIMD3<Float>] = [:]
        func lose(_ what: String) { if !lost.contains(what) { lost.append(what) } }
        if let c = copies {
            let rules = c.rules ?? [], last = Int(c.levels.rounded(.up)), first = min(c.showFrom ?? 0, last)
            func rule(_ k: Int) -> SolidCopies.Rule { k < rules.count ? rules[k] : .init() }
            func isDrawn(_ k: Int) -> Bool { k >= first && (rule(k).mode ?? "draw") == "draw" }
            drawn = [isDrawn(0)]
            // Its own colour stands in for the gradient, so a place on the gradient no longer counts.
            func ownColour(_ r: SolidCopies.Rule) -> SIMD3<Float>? { r.ownColour.flatMap { $0.count == 3 ? SIMD3($0[0], $0[1], $0[2]) : nil } }
            colors[0] = ownColour(rule(0))
            if drawn[0], rule(0).colour != nil, colors[0] == nil { lose("a level's own colour") }
            if c.isKepler == true { lose("Kepler's solids") }
            if c.levels != Float(last) { lose("a part-grown level") }
            for k in stride(from: 1, through: last, by: 1) where rule(k).mode != "skip" {
                let r = rule(k), on = r.polytope ?? c.polytope
                // Skipped levels are not among the engine's, so its numbers can be lower than the app's.
                colors[levels.count + 1] = ownColour(r)
                if isDrawn(k), r.colour != nil, ownColour(r) == nil { lose("a level's own colour") }
                // Corners, edges and faces, by the mirrors' corners.
                let polytopes: [String: (MirrorGroup, [Int])] = ["tetrahedron": (.tetrahedron, [0, 1, 2]), "cube": (.cube, [0, 1, 2]), "octahedron": (.cube, [2, 1, 0]), "icosahedron": (.icosahedron, [0, 1, 2]), "dodecahedron": (.icosahedron, [2, 1, 0])]
                guard let (group, places) = polytopes[on], let place = ["corners", "edges", "faces"].firstIndex(of: r.position ?? c.position) else { lose("copies on a \(on)"); break }
                if (r.turn ?? c.turn ?? 0) != 0 { lose("turned copies") }
                if (r.tilt ?? c.tilt ?? 0) != 0 { lose("tilted copies") }
                // How a level joins the others only shows if it and one before it are drawn.
                if isDrawn(k), drawn.contains(true) {
                    if (r.blend ?? c.blend ?? 0) != 0 { lose("blended copies") }
                    if let how = r.combine, how != "add" { lose("a level that \(how)s") }
                }
                var own = scene; if let s = r.shape { if let made = shape(s.kind, s.a ?? 1, s.b ?? 0) { own = made } else { lose("a level made of a \(s.kind)") } }
                levels.append(.init(group: group, corner: places[place], ratio: (r.size ?? c.size) * own.radius / shapes.last!.radius, shape: own.shape)); shapes.append(own); gaps.append(r.gap ?? c.gap ?? 0); drawn.append(isDrawn(k))
            }
        }
        // Alone, a solid still takes its faces from a polytope: that of copies which are not drawn. A form has no need of one.
        if case .form = scene.shape {} else if levels.isEmpty { levels = [.init(group: scene.group ?? .cube, corner: 0, distance: 0, shape: .none)] }
        var made = PolytopeRepeat(shape: scene.shape, levels: levels)
        for k in shapes.indices { if let group = shapes[k].group, group != made.group(ofFrame: k) { lose("a solid on a polytope with other mirrors") } }
        for k in gaps.indices { made.levels[k].distance = made.touching(k) * (1 + gaps[k]) }
        if !drawn[0] { made.shape = .none }
        for k in gaps.indices where !drawn[k + 1] { made.levels[k].shape = .none }
        return (.polytopeRepeat(made), [Transform(.scale(1 / scene.radius))], colors, lost)
    }

    /// Scenes are gzipped, or plain JSON. Foundation unpacks what is between gzip's header and its 8-byte end.
    static func unpacked(_ data: Data) throws -> Data {
        let bytes = [UInt8](data)
        guard bytes.count > 18, bytes[0] == 0x1f, bytes[1] == 0x8b else { return data }
        var at = 10; let flags = bytes[3]
        if flags & 4 != 0 { at += 2 + Int(bytes[at]) + Int(bytes[at + 1]) << 8 }
        for flag in [8, 16] as [UInt8] where flags & flag != 0 { while at < bytes.count, bytes[at] != 0 { at += 1 }; at += 1 }
        if flags & 2 != 0 { at += 2 }
        guard at < bytes.count - 8 else { throw Problem.unreadable }
        guard let plain = try? (Data(bytes[at..<(bytes.count - 8)]) as NSData).decompressed(using: .zlib) else { throw Problem.unreadable }
        return plain as Data
    }
}

private struct Anything: Decodable {}

/// The app's repeat of a plain solid, as it saves one.
public struct SolidCopies: Decodable, Sendable {
    public init(json: Data) throws { self = try JSONDecoder().decode(SolidCopies.self, from: json) }
    struct Shape: Decodable { var kind: String, a: Float?, b: Float? }
    struct Rule: Decodable { var mode: String?, combine: String?, polytope: String?, sides: Int?, position: String?, size: Float?, gap: Float?, turn: Float?, tilt: Float?, blend: Float?, shape: Shape?, colour: Float?, ownColour: [Float]? }
    var isEnabled: Bool?, isKepler: Bool?, polytope: String, position: String, size: Float, gap: Float?, turn: Float?, tilt: Float?, blend: Float?, levels: Float, showFrom: Int?, rules: [Rule]?
}

/// One of the app's plain solids, alone or repeated, from the numbers the app keeps for it.
public struct SolidShape: Sendable {
    public let content: Content
    /// What brings it to its own size, after any other transforms.
    public let transforms: [Transform]
    /// The levels with a colour of their own, for `Node.levelColors`.
    public let levelColors: [Int: SIMD3<Float>]
    /// What it has that the engine does not draw.
    public let missing: [String]
    /// - Parameter values: the kind, two sizes and whether it is hollow, as the app saves them.
    public init(values: [Float], copies: SolidCopies? = nil) throws {
        (content, transforms, levelColors, missing) = try SceneFile.solid(values, copies: copies.flatMap { $0.isEnabled ?? true ? $0 : nil })
    }
}

public extension Node {
    /// Puts the scene's transforms before those that bring a solid to its size. A size alone becomes part of the placement,
    /// so that the solid can be solved.
    mutating func set(_ chain: [Transform], then last: [Transform]) {
        transforms = chain + last
        if chain.isEmpty, last.count == 1, case .scale(let s) = last[0].map { transforms = []; placement.scale /= s }
    }
}

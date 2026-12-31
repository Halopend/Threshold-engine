import AppKit
import CoreGraphics
import Foundation
import ImageIO
import Metal
import MetalFX
import UniformTypeIdentifiers
import VerifiedEngine
import simd

// history <repo> <out> <motion,…> <scene>…   Two eyes with a headset's uneven pixels, 2048 x 1952 each, of which a piece in the middle is judged.
let args = CommandLine.arguments, env = ProcessInfo.processInfo.environment
let repo = URL(fileURLWithPath: args[1]), out = args[2], motions = args[3].split(separator: ",").map(String.init), names = Array(args.dropFirst(4))
func files(_ p: String, _ kind: String) -> [URL] { ((try? FileManager.default.contentsOfDirectory(at: repo.appending(path: p), includingPropertiesForKeys: nil)) ?? []).filter { $0.pathExtension.hasPrefix(kind) }.sorted { $0.path < $1.path } }
let kleinian = try FormulaFile(contentsOf: repo.appending(path: "Engine/Formulas/Kleinian.threshfx"))
let formulas = SceneFile.formulas((files("Engine/Formulas", "threshfx") + files("Threshold/Examples/Formulas/DE", "threshfx")).compactMap { try? FormulaFile(contentsOf: $0, helpers: [kleinian]) })
let airs = files("Engine/Formulas/Atmospheres", "threshfx").compactMap { try? AtmosphereFile(contentsOf: $0) }, surfaces = files("Threshold/Examples/Formulas/Surface", "threshfx").compactMap { try? SurfaceFile(contentsOf: $0) }
let scenes = ["Threshold/Examples/Scenes", "Threshold/Examples/Mixed", "Threshold/Examples/Music Presets", "Engine/Scenes"].flatMap { files($0, "thresh") }.compactMap { try? SceneFile(data: Data(contentsOf: $0), formulas: formulas, atmospheres: airs, surfaces: surfaces) }
func unpacked(_ d: Data) -> Data {
    guard d.count > 18, d[0] == 0x1f else { return d }; let p = Process(), i = Pipe(), o = Pipe(); p.executableURL = URL(fileURLWithPath: "/usr/bin/gunzip"); p.arguments = ["-c"]; p.standardInput = i; p.standardOutput = o
    try! p.run(); DispatchQueue.global().async { i.fileHandleForWriting.write(d); try? i.fileHandleForWriting.close() }; return o.fileHandleForReading.readDataToEndOfFile()
}
func packed(_ name: String) -> SceneFile? {
    for u in ["Scenes", "Mixed", "Music Presets"].flatMap({ files("Threshold/Examples/\($0)", "thresh") }) {
        guard let data = try? Data(contentsOf: u), let body = try? JSONSerialization.jsonObject(with: unpacked(data)) as? [String: Any], body["name"] as? String == name else { continue }
        var own = formulas
        if let e = body["embeddedFormula"] as? [String: Any], e["metalSource"] != nil { var b: [String: Any] = ["kind": "fractal", "id": e["id"]!, "name": e["name"]!, "functionStem": e["functionStem"]!, "source": e["metalSource"]!, "dependencies": (e["shaderContract"] as? [String: Any])?["dependencies"] ?? []]
            if let p = e["params"] { b["params"] = p }; if let m = (e["shaderContract"] as? [String: Any])?["marchProfile"] { b["marchProfile"] = m }
            if let d = try? JSONSerialization.data(withJSONObject: ["threshfx": 2, "effect": b]) { own[e["name"] as! String] = try? FormulaFile(data: d, helpers: [kleinian]) } }
        return try? SceneFile(data: unpacked(data), formulas: own, atmospheres: airs, surfaces: surfaces)
    }
    return nil
}
let device = MTLCreateSystemDefaultDevice()!, queue = device.makeCommandQueue()!
let W = 2048, H = 1952, piece = 512, first = Int(env["FIRST"] ?? "12")!, judged = Int(env["JUDGED"] ?? "6")!, many = Int(env["RAYS"] ?? "32")!, moves = env["MOVES"] != nil, adaptive = env["ADAPTIVE"] != nil

// The columns and rows of an eye: finest in the middle, a quarter as fine at the edge.
let spacing: (columns: [Float], rows: [Float]) = {
    func along(_ n: Int) -> [Float] {   // each pixel as wide as one over its rate
        var sizes = (0..<n).map { i -> Float in let x = abs(2 * (Float(i) + 0.5) / Float(n) - 1); return 1 / (x < 0.45 ? 1 : max(1 - 1.36 * (x - 0.45), 0.25)) }
        let sum = sizes.reduce(0, +); sizes = sizes.map { $0 * 2 / sum }; var e: [Float] = [-1]; for s in sizes { e.append(e.last! + s) }; return e
    }
    return (along(W), along(H).map { -$0 })
}()
/// The head at a frame, in the scene.
func head(_ file: SceneFile, _ motion: String, _ k: Int) -> (at: SIMD3<Float>, turn: simd_quatf) {
    let i = Float(k); var x = SIMD3<Float>(), yaw: Float = 0, nod: Float = 0
    switch motion {
    case "still": x = 0.0004 * SIMD3(sin(i * 0.31), sin(i * 0.23 + 1), sin(i * 0.17)); yaw = 0.0003 * sin(i * 0.27); nod = 0.0002 * sin(i * 0.19)
    case "slow": x = SIMD3(0.002 * i, 0.0005 * sin(i), 0); yaw = 0.2 * i * .pi / 180
    default: let way = i + 0.6 * sin(i * 0.9); x = SIMD3(0.015 * way, 0.003 * sin(i * 0.5), 0); yaw = 2 * way * .pi / 180; nod = 0.004 * sin(i * 0.6)   // 15 mm and 2 degrees a frame, unevenly
    }
    return (x, simd_quatf(angle: -yaw, axis: SIMD3(0, 1, 0)) * simd_quatf(angle: nod, axis: SIMD3(1, 0, 0)))
}
struct Extra { var hit: Float = 0.5, steps = 100, more: [Atmosphere] = [] }
func extra(_ name: String) -> Extra {
    var e = Extra()
    for u in ["Threshold/Examples/Scenes", "Threshold/Examples/Mixed", "Threshold/Examples/Music Presets", "Engine/Scenes"].flatMap({ files($0, "thresh") }) {
        guard let data = try? Data(contentsOf: u), let body = try? JSONSerialization.jsonObject(with: unpacked(data)) as? [String: Any], body["name"] as? String == name else { continue }
        let q = (body["sceneState"] as? [String: Any])?["quality"] as? [String: Any]; if let h = q?["hitDistance"] as? Double { e.hit = Float(h) }; if let n = q?["baseMaxRaySteps"] as? Int { e.steps = n }
        for l in (body["surfaceEffect"] as? [String: Any])?["moreAtmospheres"] as? [[String: Any]] ?? [] { if let id = (l["effect"] as? [String: Any])?["id"] as? String, let a = airs.first(where: { $0.id == id }) { e.more.append(a.atmosphere(Dictionary(uniqueKeysWithValues: (l["values"] as? [Double] ?? []).enumerated().map { ($0.offset, Float($0.element)) }))) } }
        return e
    }
    return e
}
var own = Extra()
func views(_ file: SceneFile, _ motion: String, _ k: Int) -> [EyeView] {
    let f = simd_normalize(file.camera.target - file.camera.eye), r = simd_normalize(simd_cross(f, SIMD3(0, 1, 0))), u = simd_cross(r, f), h = head(file, motion, k), base = simd_float3x3(r, u, -f), turn = base * simd_float3x3(h.turn)
    let at = file.camera.eye + base * h.at, a = (W - piece) / 2 + Int(env["OX"] ?? "0")!, b = (H - piece) / 2 + Int(env["OY"] ?? "0")!
    return [Float(-0.032), 0.032].map { side in
        var v = EyeView(eye: at + side * turn[0], right: turn[0], up: turn[1], forward: -turn[2], columns: Array(spacing.columns[a...a + piece]), rows: Array(spacing.rows[b...b + piece]), far: file.camera.far); v.viewer = at; return v
    }
}
func scene(_ file: SceneFile, _ k: Int) -> Scene { var s = file.scene; s.atmospheres += own.more; if moves { s.time = Double(k) / 90; for n in s.nodes.indices { s.nodes[n].placement.scale *= 1 + 0.02 * sin(Float(k) * 2 * .pi / 45) } }; return s }
var options: Renderer.Options { var o = Renderer.Options(hitSize: own.hit); o.countedSteps = own.steps; o.adaptiveSampling = adaptive; o.sharesPassing = env["SHARES"] != nil; return o }


let poses: [String: [Float]] = [
    "Dancing Math": [-0.00019069242989644408, 0.32305818796157837, 0.005958651192486286, 7.64828840260634e-08, 0.016701972112059593, -0.9998605251312256, -1, 5.960465188081798e-08, -7.549791547489804e-08, -5.8335377417506606e-08, -0.9998605251312256, -0.016701972112059593, 24, 0.26570791006088257],
    "Start": [2.4036290645599365, -0.11567151546478271, 0.007216997444629669, -0.152538001537323, -0.048731036484241486, -0.9870954751968384, -0.22270403802394867, 0.9747897386550903, -0.01370859146118164, -0.9628785252571106, -0.21773900091648102, 0.15954506397247314, 12, 0.3084777891635895],
    "Tuned": [0.004611413925886154, -0.017513878643512726, 0.001869536587037146, -0.0011692836415022612, 0.06071382388472557, -0.9981544613838196, -0.9998154640197754, -0.01921280100941658, 2.5949941573344404e-06, 0.019177109003067017, -0.9979702830314636, -0.06072511151432991, 24, 0.10492109507322311],
    "Tunnel": [0.005193045828491449, -0.017039507627487183, 0.009742332622408867, 0.0013456930173560977, -0.07016356289386749, -0.9975345134735107, -0.9998154640197754, -0.01921280100941658, 2.594963689261931e-06, 0.019165536388754845, -0.9973504543304443, 0.07017648220062256, 24, 0.10492109507322311],
    "Reap x2": [0.06750771403312683, -0.18075454235076904, 1.2945501804351807, -0.10790685564279556, 0.14378730952739716, -0.9837079048156738, 0.7998224496841431, 0.600236713886261, 5.644465872478577e-08, -0.590457558631897, 0.7867916822433472, 0.1797739714384079, 218.91061401367188, 18.18181610107422],
]



// bench <repo> <out folder or -> <time|check> <scene>…   WAYS: names from the table below, the first is what the others are compared with. VIEWS: opening, saved, mac.
func edges(_ e: [Float], _ n: Int) -> [Float] { (0...n).map { let p = Float($0) * Float(e.count - 1) / Float(n), i = min(Int(p), e.count - 2); return e[i] + (p - Float(i)) * (e[i + 1] - e[i]) } }
func set(_ way: String, _ o: inout Renderer.Options) {
    for part in way.split(separator: "+") { switch part {
        case "off": break
        case "adaptive": o.adaptiveSampling = true
        case "glow": o.sharesPassing = true
        case "packed": o.regroupsRays = true
        case "refill": o.refillsLanes = true
        case "eyes": o.sharesEyes = true
        case "long": o.takesLongSteps = true
        case "over": o.overlaps = true
        case "line": o.sharesQueue = true
        case let p where p.hasPrefix("i"): Renderer.idle = Int(p.dropFirst())!
        case let p where p.hasPrefix("w"): Renderer.workers = Int(p.dropFirst())!
        case "coarse": o.startsCoarse = true
        case let p where p.hasPrefix("n"): Renderer.plainWithin = Float(p.dropFirst())!
        case "hits": o.queuesHits = true
        case let p where p.hasPrefix("t"): Renderer.turn = Int(p.dropFirst())!
        case let p where p.hasPrefix("m"): Renderer.longest = Float(p.dropFirst())!
        case let p where p.hasPrefix("c"): Renderer.chunk = Int(p.dropFirst())!
        default: fatalError("no way called \(part)") } }
}
func save(_ p: UnsafeMutablePointer<UInt32>, _ w: Int, _ h: Int, _ to: String) {
    let c = CGContext(data: p, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 4 * w, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
    let d = CGImageDestinationCreateWithURL(URL(fileURLWithPath: to) as CFURL, UTType.png.identifier as CFString, 1, nil)!; CGImageDestinationAddImage(d, c.makeImage()!, nil); CGImageDestinationFinalize(d)
}
let ways = (env["WAYS"] ?? "off,refill").split(separator: ",").map(String.init), seenFrom = (env["VIEWS"] ?? "opening,saved").split(separator: ",").map(String.init), rounds = Int(env["ROUNDS"] ?? "7")!
if let turn = env["TURN"] { Renderer.turn = Int(turn)! }
for name in names { guard let file = scenes.first(where: { $0.name == name && $0.missing.isEmpty }) ?? packed(name) else { print(name, "cannot be loaded"); continue }; own = extra(name)
    for view in seenFrom { guard view != "opening" || poses[name] != nil else { continue }
        let (w, h) = view == "mac" ? (1920, 1080) : (2624, 2560); let r = try Renderer(device: device); r.keepsFrames = false
        var axes: [SIMD3<Float>], far = file.camera.far, unit: Float = 1
        if view == "opening" { let given = poses[name]!, place = file.scene.nodes[0].placement; func v(_ i: Int) -> SIMD3<Float> { SIMD3(given[i], given[i + 1], given[i + 2]) }
            axes = [place.position + place.scale * place.rotation.act(v(0)), place.rotation.act(v(3)), place.rotation.act(v(6)), place.rotation.act(v(9))]; far = given[12] * place.scale; unit = given[13] * place.scale }
        else { let f = simd_normalize(file.camera.target - file.camera.eye), x = simd_normalize(simd_cross(f, SIMD3(0, 1, 0))); axes = [file.camera.eye - (view == "saved" ? 0.032 * x : .zero), x, simd_cross(x, f), f] }
        // The head moves 15 mm and turns 2 degrees a frame with MOVING.
        let quick: Float = env["MOVING"] != nil ? 1 : 0
        func views(_ k: Int) -> [EyeView] { let turn = simd_quatf(angle: (0.02 + 1.98 * quick) * Float(k) * .pi / 180, axis: axes[2]), x = turn.act(axes[1]), f = turn.act(axes[3]), at = axes[0] + quick * 0.015 * Float(k) * unit * axes[1]
            if view == "mac" { let up = tan(file.camera.fieldOfView / 2), across = up * Float(w) / Float(h); var v = EyeView(eye: at, right: x, up: axes[2], forward: f, columns: (0...w).map { across * (2 * Float($0) / Float(w) - 1) }, rows: (0...h).map { up * (1 - 2 * Float($0) / Float(h)) }, far: far); v.viewer = at; return [v] }
            return [Float(0), 0.064].map { side in var v = EyeView(eye: at + side * unit * x, right: x, up: axes[2], forward: f, columns: edges(spacing.columns, w), rows: edges(spacing.rows, h), far: far); v.viewer = at + 0.032 * unit * x; v.unit = unit; return v } }
        var s = file.scene; s.atmospheres += own.more; var t = [[Double]](repeating: [], count: ways.count), first: [[UInt32]] = []
        let ready = try ways.map { way in Renderer.turn = 6; Renderer.chunk = 128; Renderer.longest = 2; Renderer.plainWithin = 0; Renderer.idle = 4; Renderer.workers = 1024; var o = Renderer.Options(hitSize: own.hit); o.countedSteps = own.steps; o.fixesPasses = true; set(way, &o); return try r.prepare(s, options: o) }
        func draw(_ i: Int, _ k: Int) -> Double { var spare = Renderer.Options(); Renderer.turn = 6; Renderer.chunk = 128; Renderer.longest = 2; Renderer.plainWithin = 0; Renderer.idle = 4; Renderer.workers = 1024; set(ways[i], &spare); let c = queue.makeCommandBuffer()!; r.encode(ready[i], views: views(k), to: c); c.commit(); c.waitUntilCompleted(); precondition(c.status == .completed, "\(String(describing: c.error))"); return (c.gpuEndTime - c.gpuStartTime) * 1000 }
        // Against the mean of 16 rays a pixel, at head speed: how far each way is from it over a few frames, and how much of its error is new in each frame.
        if motions == ["truth"] {
            var sums = [[Double]](repeating: [0, 0, 0], count: ways.count), old = [[Int16]](repeating: [], count: ways.count); let count = w * h
            func colours(_ i: Int, _ v: [EyeView], _ body: (Int, Int32) -> Void) { let c = queue.makeCommandBuffer()!; r.encode(ready[i], views: v, to: c); c.commit(); c.waitUntilCompleted(); let p = r.picture(eye: 0).contents().bindMemory(to: UInt8.self, capacity: 4 * count); for j in 0..<count { for q in 0..<3 { body(3 * j + q, Int32(p[4 * j + q])) } } }
            for k in 1...3 { let v = [views(k)[0]]; var mean = [Int32](repeating: 0, count: 3 * count)
                mean.withUnsafeMutableBufferPointer { m in for a in 0..<4 { for b in 0..<4 { var u = v[0]; func moved(_ e: [Float], _ by: Float) -> [Float] { e.indices.map { let n = min($0, e.count - 2); return e[$0] + by * (e[n + 1] - e[n]) } }
                    u.columns = moved(u.columns, (Float(a) - 1.5) / 4); u.rows = moved(u.rows, (Float(b) - 1.5) / 4); colours(0, [u]) { m[$0] += $1 } } } }
                for i in ways.indices { var now = [Int16](repeating: 0, count: 3 * count), square = 0.0, change = 0.0
                    now.withUnsafeMutableBufferPointer { n in colours(i, v) { n[$0] = Int16($1 - (mean[$0] + 8) / 16) } }
                    for j in stride(from: 0, to: 3 * count, by: 1) { let d = Double(now[j]); square += d * d; if k > 1 { let c = Double(now[j] - old[i][j]); change += c * c } }
                    sums[i][0] += square; if k > 1 { sums[i][1] += change }; old[i] = now } }
            for i in ways.indices { print(String(format: "%@ | %@ | %@ | error against 16 rays %.2f levels, change of error from frame to frame %.2f", name, view, ways[i], (sums[i][0] / Double(9 * count)).squareRoot(), (sums[i][1] / Double(6 * count)).squareRoot())) }; fflush(stdout)
        } else if motions == ["stages"] {
            let what = ["blocks 16", "blocks 4", "blocks 2", "rays", "normals", "corners", "colour", "interpolate", "rays, rest", "normals, rest", "corners, rest", "colour, rest"]
            for i in ways.indices { let coarse = ways[i].contains("coarse"), rest = ["rays", "normals", "corners", "colour"], what = coarse ? Array(what[0..<3]) + rest + ["settle"] + rest + ["interpolate"] + rest : what; var last = 0.0, line = "\(name) | \(view) | \(ways[i]) |"; _ = draw(i, 0)
                for n in 1...(coarse ? 17 : ways[i].contains("adaptive") ? 12 : 7) { Renderer.stages = n; let ms = (0..<3).map { draw(i, $0) }.sorted()[1]; line += String(format: " %@ %.1f,", what[n - 1], ms - last); last = ms }
                Renderer.stages = .max; print(line + String(format: " all %.1f", last)); fflush(stdout) }
        } else if motions == ["check"] {
            for (i, way) in ways.enumerated() { _ = draw(i, 3)
                let eyes = views(3).indices.map { r.picture(eye: $0).contents().bindMemory(to: UInt32.self, capacity: w * h) }
                if out != "-" { for (e, p) in eyes.enumerated() { save(p, w, h, "\(out)/\(name) \(view) \(way) \(e).png") } }
                if i == 0 { first = eyes.map { Array(UnsafeBufferPointer(start: $0, count: w * h)) }; continue }
                var line = "\(name) | \(view) | \(way) against \(ways[0]) |"
                for (e, p) in eyes.enumerated() { var off = 0, bad = 0, sum = 0.0; for j in 0..<w * h { let a = first[e][j], b = p[j]; if a == b { continue }; var most = 0; for c in [0, 8, 16] { let d = abs(Int(a >> UInt32(c) & 255) - Int(b >> UInt32(c) & 255)); most = max(most, d); sum += Double(d * d) }; if most > 2 { off += 1 }; if most > 24 { bad += 1 } }
                    line += String(format: " eye %d: over 2 levels %.3f%%, over 24 %.3f%%, PSNR %.1f;", e, 100 * Double(off) / Double(w * h), 100 * Double(bad) / Double(w * h), 10 * log10(65025 / max(sum / Double(3 * w * h), 1e-9))) }
                print(line); fflush(stdout)
            }
        } else {
            for k in 0..<(rounds + 1) { for i in ways.indices { let ms = draw(i, k); if k > 0 { t[i].append(ms) } } }
            let m = t.map { $0.sorted()[$0.count / 2] }; for (i, way) in ways.enumerated() { print(String(format: "%@ | %@ | %@ | %.1f ms (%.1f to %.1f) %.2f", name, view, way, m[i], t[i].min()!, t[i].max()!, m[i] / m[0])) }; fflush(stdout)
        } } }

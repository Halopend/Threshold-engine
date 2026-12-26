import CompositorServices
import SwiftUI
import VerifiedEngine

/// The verified engine on Vision Pro, for development: pick one of the app's scenes, stand in it, and read what a
/// frame costs. Not shipped, so its text is not translated.
@main
struct EngineVisionApp: App {
    @State private var model = VisionModel()

    var body: some SwiftUI.Scene {
        WindowGroup { ControlView(model: model) }.defaultSize(width: 480, height: 880)
        ImmersiveSpace(id: "engine") {
            CompositorLayer(configuration: Layer()) { layer in
                let hands = Hands(model.shared); layer.onSpatialEvent = { hands.moved($0) }
                FrameLoop.start(layer, model.shared)
            }
        }.immersionStyle(selection: .constant(.full), in: .full)
    }
}

/// What the display would choose by itself.
nonisolated(unsafe) var usual: Float = 0.5

struct Layer: CompositorLayerConfiguration {
    func makeConfiguration(capabilities: LayerRenderer.Capabilities, configuration: inout LayerRenderer.Configuration) {
        configuration.depthFormat = .depth32Float
        configuration.colorFormat = .bgra8Unorm_srgb
        configuration.isFoveationEnabled = capabilities.supportsFoveation
        // Room for the best there is. The slider sets what is used, and the display starts with its own choice.
        if configuration.isFoveationEnabled { usual = capabilities.defaultRenderQuality.rawValue; configuration.maxRenderQuality = .init(1); if Sharpness.shared.quality == 0 { Sharpness.shared.quality = usual } }
        configuration.layout = capabilities.supportedLayouts(options: []).contains(.layered) ? .layered : .dedicated
    }
}

struct ControlView: View {
    @Bindable var model: VisionModel
    @State private var quality = 0.5
    @Environment(\.openImmersiveSpace) private var open
    @Environment(\.dismissImmersiveSpace) private var dismiss

    var body: some View {
        Form {
            Section("Scene") {
                Picker("Scene", selection: $model.name) { ForEach(model.scenes, id: \.name) { Text($0.name).tag($0.name) } }
                Button(model.isInside ? "Leave" : "Enter") { Task { await toggle() } }.disabled(model.isTiming)   // a scene would share the GPU with the test
                Button("Back to the start") { model.goBack() }
                Text("Pinch and drag to move the scene. Pinch with both hands and pull apart to make it larger.").font(.callout).foregroundStyle(.secondary)
            }
            if let file = model.file { SceneFormula(file: file, changes: $model.changes) }
            Section("How it is drawn") {
                Toggle("Scene colours", isOn: $model.paints)
                Toggle("Shadows", isOn: $model.castsShadows)
                Toggle("Share rays", isOn: $model.sharesRays)
                Toggle("Baked shade", isOn: $model.bakesShade)
                Toggle("Fewer pixels", isOn: $model.fillsIn)
                Toggle("Lock the shape", isOn: $model.locks)
                LabeledContent("Render quality") { Slider(value: $quality, in: 0.1...1).onChange(of: quality) { Sharpness.shared.quality = Float(quality) }.disabled(!model.isInside) }
                Text(String(format: "%.0f%%. The display would choose %.0f%%.", quality * 100, usual * 100)).font(.callout).foregroundStyle(.secondary)
                LabeledContent("Foveation") { Slider(value: $model.foveation, in: 0...10) }
            }
            Section("Speed test") {
                Button(model.isTiming ? "Timing…" : "Time the Must-Have Scenes") { model.time() }.disabled(model.isTiming || model.isInside)
                ForEach(model.timings) { row in LabeledContent(row.id, value: row.whole.map { String(format: "%.1f ms", $0) } ?? row.problem ?? "") }
                Text(String(format: "Both eyes, from fixed views. The goal is %.1f ms. Leave the scene first.", SpeedTest.goal)).font(.callout).foregroundStyle(.secondary)
            }
            Section("Does the sharp area follow your eyes?") {
                TimelineView(.periodic(from: .now, by: 0.2)) { _ in
                    let s = Sharpness.shared.seen
                    if let now = s.now {
                        LabeledContent("Sharpest at", value: String(format: "%.1f° across, %.1f° up", now.x, now.y))
                        LabeledContent("Has moved", value: String(format: "%.1f° across, %.1f° up", s.moved.x, s.moved.y))
                    } else { Text("Enter a scene first.") }
                }.monospacedDigit()
                Button("Start Again") { Sharpness.shared.reset() }
                Text("In a scene, tap Start Again, hold your head still and look far left, right, up and down. If the numbers stay near 0, it does not follow them.").font(.callout).foregroundStyle(.secondary)
            }
            Section("Last frames") {
                TimelineView(.periodic(from: .now, by: 0.5)) { _ in
                    let r = model.shared.readout
                    if let problem = r.problem { Text(problem).foregroundStyle(.red) }
                    FrameReadout(meter: r.meter, width: r.drawn.x, height: r.drawn.y)
                    LabeledContent("Each eye covers", value: "\(r.covers.x) × \(r.covers.y)")
                }.monospacedDigit()
            }
        }
        .onChange(of: model.isInside) { if model.isInside { quality = Double(Sharpness.shared.quality) } }
        .task { if CommandLine.arguments.contains("--speed-test") { model.time() }; if CommandLine.arguments.contains("--enter") { await toggle() } }
    }

    private func toggle() async {
        if model.isInside { await dismiss(); model.isInside = false } else if !model.isTiming, case .opened = await open(id: "engine") { model.isInside = true }
    }
}

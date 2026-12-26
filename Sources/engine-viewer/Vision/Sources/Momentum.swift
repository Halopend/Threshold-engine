import Foundation
import VerifiedEngine
import simd

/// The room's standing as hands move it, the way the app does it: hands move a goal, and what is drawn follows on a
/// critically damped spring. The spring keeps its speed when a hand lets go, so the scene glides to a stop.
struct Momentum: Sendable {
    /// Where the hands put it, and what is drawn.
    private(set) var goal: Standing, shown: Standing
    private var speed = SIMD3<Float>()
    /// The app's numbers: seconds the spring takes, how much further than the hand a scene goes, and the furthest one report
    /// of a hand may take it, in metres of the room, so that a hand that was lost and found again does not throw it.
    private static let settling: Float = 0.35, reach: Float = 3, furthest: Float = 0.3

    init(_ standing: Standing = Standing()) { goal = standing; shown = standing }

    /// One hand moved.
    mutating func drag(from old: SIMD3<Float>, to new: SIMD3<Float>) {
        let way = Self.reach * (new - old), length = simd_length(way); guard length > 0 else { return }
        // Finer in a scene made large, and further in one made small.
        let finer = min(max(pow(goal.scale, 0.3), 0.5), 2)
        goal.drag(from: .zero, to: way * (min(length, Self.furthest) / length) * finer)
    }
    /// Two hands moved. They hold it, so it stays close to them.
    mutating func pinch(from old: (SIMD3<Float>, SIMD3<Float>), to new: (SIMD3<Float>, SIMD3<Float>)) { goal.pinch(from: old, to: new) }

    /// Once a frame.
    mutating func step(_ seconds: Float) {
        guard seconds > 0 else { return }
        if abs(goal.scale - shown.scale) > 1e-3 * goal.scale {
            // Size and place together, so what is between two hands stays there.
            let share = 1 - exp(-seconds / 0.045); speed = .zero
            shown.scale += share * (goal.scale - shown.scale); shown.offset += share * (goal.offset - shown.offset)
        } else {
            let rate = 2 / Self.settling, left = shown.offset - goal.offset, push = (speed + rate * left) * seconds, fade = exp(-rate * seconds)
            speed = (speed - rate * push) * fade
            shown.scale = goal.scale; shown.offset = goal.offset + (left + push) * fade
        }
    }
}

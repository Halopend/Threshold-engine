// swift-tools-version: 6.0
import Foundation
import PackageDescription
let engine = ProcessInfo.processInfo.environment["ENGINE_PATH"]!
let package = Package(name: "bench", platforms: [.macOS(.v15)], dependencies: [.package(name: "VerifiedEngine", path: engine)],
  targets: [.executableTarget(name: "bench", dependencies: [.product(name: "VerifiedEngine", package: "VerifiedEngine")], swiftSettings: [.swiftLanguageMode(.v5)] + (engine.hasSuffix("engine-grid") ? [.define("GRID")] : []))])

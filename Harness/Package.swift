// swift-tools-version: 6.0
// Linux/macOS test harness for KeyboardCore (sources are symlinked from ../Sources).
import PackageDescription

let package = Package(
    name: "Harness",
    targets: [
        .target(name: "CKernels", cSettings: [.unsafeFlags(["-O3", "-fno-math-errno", "-fassociative-math", "-fno-signed-zeros", "-fno-trapping-math"])]),
        .target(name: "KeyboardCore", dependencies: ["CKernels"]),
        .executableTarget(name: "corecheck", dependencies: ["KeyboardCore"]),
    ],
    swiftLanguageModes: [.v5]
)

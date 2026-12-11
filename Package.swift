// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "SwipeKeyboard",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        // Main app (container that hosts the keyboard + setup instructions).
        .library(name: "SwipeKeyboard", targets: ["SwipeKeyboard"]),
        // The keyboard extension itself (declared in xtool.yml `extensions`).
        .library(name: "SwipeKeyboardExtension", targets: ["SwipeKeyboardExtension"]),
    ],
    targets: [
        // Hot loops in C, always optimized (xtool builds debug by default).
        .target(
            name: "CKernels",
            cSettings: [.unsafeFlags(["-O3", "-fno-math-errno", "-fassociative-math", "-fno-signed-zeros", "-fno-trapping-math"])]
        ),
        // Optimized even in debug builds: the swipe decoder is too slow at -Onone.
        .target(name: "KeyboardCore", dependencies: ["CKernels"], swiftSettings: [.unsafeFlags(["-O"])]),
        .target(name: "SwipeKeyboard", dependencies: ["KeyboardCore"]),
        .target(
            name: "SwipeKeyboardExtension",
            dependencies: ["KeyboardCore"],
            resources: [.copy("Resources")]
        ),
    ],
    swiftLanguageModes: [.v5]
)

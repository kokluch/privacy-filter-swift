// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "PrivacyFilterKit",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "PrivacyFilterKit",
            targets: ["PrivacyFilterKit"]
        ),
        .executable(
            name: "privacy-filter-cli",
            targets: ["PrivacyFilterCLI"]
        ),
    ],
    dependencies: [
        .package(url: "https://github.com/huggingface/swift-transformers", from: "0.1.17"),
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.21.2"),
    ],
    targets: [
        .target(
            name: "PrivacyFilterKit",
            dependencies: [
                .product(name: "Transformers", package: "swift-transformers"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift"),
                .product(name: "MLXFast", package: "mlx-swift"),
            ],
            path: "Sources/PrivacyFilterKit"
        ),
        .executableTarget(
            name: "PrivacyFilterCLI",
            dependencies: ["PrivacyFilterKit"],
            path: "Sources/privacy-filter-cli"
        ),
        .testTarget(
            name: "PrivacyFilterKitTests",
            dependencies: ["PrivacyFilterKit"],
            path: "Tests/PrivacyFilterKitTests",
            resources: [
                .copy("Fixtures"),
            ]
        ),
    ]
)

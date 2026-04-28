import Foundation
import Testing
@testable import PrivacyFilterKit

private struct Fixture: Decodable {
    let messages: [Sample]
    struct Sample: Decodable {
        let text: String
        let names: [String]
    }
}

/// Golden-set tests run only when a converted model bundle is available.
/// Set `PRIVACY_FILTER_MODEL_DIR` to an artifacts/06_bundle/<name>/ directory.
@Suite("Golden set", .enabled(if: ProcessInfo.processInfo.environment["PRIVACY_FILTER_MODEL_DIR"] != nil))
struct GoldenSetTests {
    @Test("Extracted names match the labelled fixture")
    func extractedNamesMatch() async throws {
        let envPath = ProcessInfo.processInfo.environment["PRIVACY_FILTER_MODEL_DIR"]
        let modelDir = URL(fileURLWithPath: try #require(envPath))
        let kit = try await PrivacyFilterKit(source: .directory(modelDir))

        let fixtureURL = try #require(
            Bundle.module.url(forResource: "golden_messages", withExtension: "json", subdirectory: "Fixtures")
        )
        let fixture = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: fixtureURL))

        for sample in fixture.messages {
            let actual = Set(try await kit.extractNames(from: sample.text))
            let expected = Set(sample.names)
            #expect(actual == expected, "Mismatch on: \(sample.text)\n got: \(actual)\n want: \(expected)")
        }
    }
}

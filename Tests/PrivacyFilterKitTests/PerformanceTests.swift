import Foundation
import Testing
@testable import PrivacyFilterKit

@Suite("Performance", .enabled(if: ProcessInfo.processInfo.environment["PRIVACY_FILTER_MODEL_DIR"] != nil))
struct PerformanceTests {
    @Test("Per-message inference budget", .timeLimit(.minutes(1)))
    func inferenceBudget() async throws {
        let envPath = ProcessInfo.processInfo.environment["PRIVACY_FILTER_MODEL_DIR"]
        let modelDir = URL(fileURLWithPath: try #require(envPath))
        let kit = try await PrivacyFilterKit(source: .directory(modelDir))

        let messages = [
            "Hi Alice, your package arrives tomorrow.",
            "Bonjour Jean Dupont, votre RDV est confirmé demain à 9h.",
            "Reminder: meeting with Dr. Marie Curie and Mr. Bob about Q4.",
        ]

        // Warm-up
        _ = try await kit.extractNames(from: messages[0])

        let iterations = 10
        let start = ContinuousClock.now
        for _ in 0..<iterations {
            for message in messages {
                _ = try await kit.extractNames(from: message)
            }
        }
        let elapsed = ContinuousClock.now - start
        let perMessage = elapsed / Double(iterations * messages.count)
        print("Average per-message inference: \(perMessage)")
    }
}

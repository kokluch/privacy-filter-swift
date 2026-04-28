// Standalone example. Run with:
//   swift run privacy-filter-cli --model-dir /path/to/bundle "Hi Alice"
// or copy this snippet into an app or playground that depends on PrivacyFilterKit.

import Foundation
import PrivacyFilterKit

@main
struct BasicExtraction {
    static func main() async throws {
        let modelDir = URL(fileURLWithPath: "/path/to/privacy-filter-int4-v0.1.0")
        let kit = try await PrivacyFilterKit(source: .directory(modelDir))

        let message = "Bonjour Jean Dupont, votre code est 7421 et votre RDV demain à 9h."

        let names = try await kit.extractNames(from: message)
        print("Names:", names)

        for entity in try await kit.extractEntities(from: message) {
            let lower = message.distance(from: message.startIndex, to: entity.range.lowerBound)
            let upper = message.distance(from: message.startIndex, to: entity.range.upperBound)
            print("\(entity.type.rawValue) [\(lower),\(upper)) \(entity.text)")
        }
    }
}

import Foundation

public enum ModelSource: Sendable {
    case bundle(Bundle, subdirectory: String?)
    case directory(URL)
}

public struct Entity: Sendable, Equatable {
    public let type: EntityType
    public let text: String
    public let range: Range<String.Index>

    public init(type: EntityType, text: String, range: Range<String.Index>) {
        self.type = type
        self.text = text
        self.range = range
    }
}

public actor PrivacyFilterKit {
    private let tokenizer: TokenizerWrapper
    private let model: PrivacyFilterModel
    private let decoder: BIOESDecoder
    private let labels: LabelTable

    public init(source: ModelSource) async throws {
        let bundle = try ModelLoader.resolve(source: source)
        self.labels = bundle.labels
        self.tokenizer = try await TokenizerWrapper(directory: bundle.directory)
        self.model = try PrivacyFilterModel(directory: bundle.directory, config: bundle.modelConfig)
        self.decoder = BIOESDecoder(labels: bundle.labels, transitions: bundle.transitions)
    }

    public func extractNames(from text: String) async throws -> [String] {
        let entities = try await extractEntities(from: text)
        var seen = Set<String>()
        var ordered: [String] = []
        for entity in entities where entity.type == .person {
            if seen.insert(entity.text).inserted {
                ordered.append(entity.text)
            }
        }
        return ordered
    }

    public func extractEntities(from text: String) async throws -> [Entity] {
        let encoded = try tokenizer.encode(text)
        let logits = try model.forward(inputIds: encoded.ids)
        let labelIds = decoder.decode(logits: logits)
        return SpanBuilder.entities(
            labelIds: labelIds,
            labels: labels,
            offsets: encoded.offsets,
            text: text
        )
    }
}

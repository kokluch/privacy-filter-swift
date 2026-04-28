import Foundation

public struct ModelBundle: Sendable {
    public let directory: URL
    public let labels: LabelTable
    public let transitions: [[Float]]
    public let modelConfig: ModelConfig
}

public struct ModelConfig: Sendable, Codable {
    public let hiddenSize: Int
    public let numLayers: Int
    public let numAttentionHeads: Int
    public let numKeyValueHeads: Int
    public let numExperts: Int
    public let topK: Int
    public let vocabSize: Int
    public let maxPositionEmbeddings: Int
    public let numLabels: Int
}

public enum ModelLoaderError: Error, Equatable {
    case directoryNotFound(URL)
    case missingFile(String)
    case manifestMismatch(String)
}

public enum ModelLoader {
    public static func resolve(source: ModelSource) throws -> ModelBundle {
        let directory: URL
        switch source {
        case let .directory(url):
            directory = url
        case let .bundle(bundle, subdirectory):
            guard let url = bundle.url(forResource: subdirectory ?? ".", withExtension: nil) else {
                throw ModelLoaderError.directoryNotFound(bundle.bundleURL)
            }
            directory = url
        }

        guard FileManager.default.fileExists(atPath: directory.path) else {
            throw ModelLoaderError.directoryNotFound(directory)
        }

        let labels = try loadLabels(in: directory)
        let transitions = try loadTransitions(in: directory, labels: labels)
        let modelConfig = try loadConfig(in: directory)

        return ModelBundle(
            directory: directory,
            labels: labels,
            transitions: transitions,
            modelConfig: modelConfig
        )
    }

    private static func loadLabels(in directory: URL) throws -> LabelTable {
        let url = directory.appendingPathComponent("id2label.json")
        let data = try Data(contentsOf: url)
        let raw = try JSONDecoder().decode([String: String].self, from: data)
        var mapped: [Int: String] = [:]
        for (key, value) in raw {
            guard let id = Int(key) else {
                throw ModelLoaderError.manifestMismatch("id2label key not an Int: \(key)")
            }
            mapped[id] = value
        }
        return try LabelTable(idToLabel: mapped)
    }

    private static func loadTransitions(in directory: URL, labels: LabelTable) throws -> [[Float]] {
        let url = directory.appendingPathComponent("transitions.json")
        if FileManager.default.fileExists(atPath: url.path) {
            let data = try Data(contentsOf: url)
            let raw = try JSONDecoder().decode([[Float]].self, from: data)
            guard raw.count == labels.count else {
                throw ModelLoaderError.manifestMismatch(
                    "transitions.json size \(raw.count) != \(labels.count)"
                )
            }
            return raw
        }
        return BIOESDecoder.validityMask(labels: labels)
    }

    private static func loadConfig(in directory: URL) throws -> ModelConfig {
        let url = directory.appendingPathComponent("model_config.json")
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(ModelConfig.self, from: data)
    }
}

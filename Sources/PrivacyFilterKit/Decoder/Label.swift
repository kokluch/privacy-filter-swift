import Foundation

public enum EntityType: String, Sendable, CaseIterable, Codable {
    case accountNumber = "account_number"
    case address = "private_address"
    case email = "private_email"
    case person = "private_person"
    case phone = "private_phone"
    case url = "private_url"
    case date = "private_date"
    case secret = "secret"
}

public enum Boundary: String, Sendable, Equatable {
    case begin = "B"
    case inside = "I"
    case end = "E"
    case single = "S"
    case outside = "O"
}

public struct Label: Sendable, Equatable, Hashable {
    public let id: Int
    public let raw: String
    public let boundary: Boundary
    public let entity: EntityType?

    public init(id: Int, raw: String) {
        self.id = id
        self.raw = raw
        if raw == "O" {
            self.boundary = .outside
            self.entity = nil
            return
        }
        let parts = raw.split(separator: "-", maxSplits: 1, omittingEmptySubsequences: false)
        guard parts.count == 2,
              let boundary = Boundary(rawValue: String(parts[0])),
              let entity = EntityType(rawValue: String(parts[1])) else {
            self.boundary = .outside
            self.entity = nil
            return
        }
        self.boundary = boundary
        self.entity = entity
    }
}

public struct LabelTable: Sendable {
    public let labels: [Label]
    public let outsideId: Int

    public init(idToLabel: [Int: String]) throws {
        let sorted = idToLabel.sorted { $0.key < $1.key }
        let parsed = sorted.map { Label(id: $0.key, raw: $0.value) }
        guard let outside = parsed.first(where: { $0.boundary == .outside }) else {
            throw LabelTableError.missingOutsideClass
        }
        self.labels = parsed
        self.outsideId = outside.id
    }

    public subscript(id: Int) -> Label {
        labels[id]
    }

    public var count: Int { labels.count }
}

public enum LabelTableError: Error, Equatable {
    case missingOutsideClass
}

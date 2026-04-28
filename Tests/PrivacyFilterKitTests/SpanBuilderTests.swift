import Foundation
import Testing
@testable import PrivacyFilterKit

@Suite("SpanBuilder")
struct SpanBuilderTests {
    private static func table() throws -> LabelTable {
        try LabelTable(idToLabel: [
            0: "O",
            1: "B-private_person",
            2: "I-private_person",
            3: "E-private_person",
            4: "S-private_person",
        ])
    }

    @Test("Single token span with diacritics")
    func single() throws {
        let labels = try Self.table()
        let text = "Hi José"
        let utf8 = Array(text.utf8)
        // Locate "José" UTF-8 range.
        let start = utf8.firstIndex(of: 0x4A)! // 'J'
        let offsets = [
            TokenOffset(utf8Start: 0, utf8End: 2),         // "Hi"
            TokenOffset(utf8Start: 2, utf8End: 3),         // " "
            TokenOffset(utf8Start: start, utf8End: utf8.count), // "José"
        ]
        let entities = SpanBuilder.entities(
            labelIds: [0, 0, 4],
            labels: labels,
            offsets: offsets,
            text: text
        )
        #expect(entities.count == 1)
        #expect(entities.first?.text == "José")
        #expect(entities.first?.type == .person)
    }

    @Test("Multi-token span via B-I-E")
    func multiToken() throws {
        let labels = try Self.table()
        let text = "Alice Marie Smith"
        let parts = ["Alice", " Marie", " Smith"]
        var cursor = 0
        var offsets: [TokenOffset] = []
        for piece in parts {
            let len = piece.utf8.count
            offsets.append(TokenOffset(utf8Start: cursor, utf8End: cursor + len))
            cursor += len
        }
        let entities = SpanBuilder.entities(
            labelIds: [1, 2, 3],
            labels: labels,
            offsets: offsets,
            text: text
        )
        #expect(entities.count == 1)
        #expect(entities.first?.text == "Alice Marie Smith")
    }

    @Test("Outside-only sequence yields no entities")
    func noEntities() throws {
        let labels = try Self.table()
        let text = "no names here"
        let offsets = (0..<3).map { TokenOffset(utf8Start: $0, utf8End: $0 + 1) }
        let entities = SpanBuilder.entities(
            labelIds: [0, 0, 0],
            labels: labels,
            offsets: offsets,
            text: text
        )
        #expect(entities.isEmpty)
    }
}

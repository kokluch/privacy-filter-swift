import Foundation
import Testing
@testable import PrivacyFilterKit

@Suite("Label parsing")
struct LabelTests {
    @Test("Outside class parses to outside boundary, no entity")
    func outsideClass() {
        let label = Label(id: 0, raw: "O")
        #expect(label.boundary == .outside)
        #expect(label.entity == nil)
    }

    @Test("BIOES + entity parses correctly", arguments: [
        ("B-private_person", Boundary.begin, EntityType.person),
        ("I-private_person", Boundary.inside, EntityType.person),
        ("E-private_person", Boundary.end, EntityType.person),
        ("S-private_person", Boundary.single, EntityType.person),
        ("S-private_email", Boundary.single, EntityType.email),
        ("B-account_number", Boundary.begin, EntityType.accountNumber),
    ])
    func parsesEntityLabel(raw: String, expectedBoundary: Boundary, expectedEntity: EntityType) {
        let label = Label(id: 1, raw: raw)
        #expect(label.boundary == expectedBoundary)
        #expect(label.entity == expectedEntity)
    }

    @Test("Unknown raw label collapses to outside")
    func unknownRaw() {
        let label = Label(id: 2, raw: "garbage")
        #expect(label.boundary == .outside)
        #expect(label.entity == nil)
    }

    @Test("LabelTable rejects mapping with no outside class")
    func labelTableRejectsMissingOutside() {
        #expect(throws: LabelTableError.missingOutsideClass) {
            try LabelTable(idToLabel: [0: "B-private_person"])
        }
    }

    @Test("LabelTable indexes by id")
    func labelTableIndexes() throws {
        let table = try LabelTable(idToLabel: [0: "O", 1: "S-private_person"])
        #expect(table.outsideId == 0)
        #expect(table[1].entity == .person)
        #expect(table.count == 2)
    }
}

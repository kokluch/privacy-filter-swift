import Foundation
import Testing
@testable import PrivacyFilterKit

@Suite("BIOESDecoder")
struct BIOESDecoderTests {
    private static func table() throws -> LabelTable {
        try LabelTable(idToLabel: [
            0: "O",
            1: "B-private_person",
            2: "I-private_person",
            3: "E-private_person",
            4: "S-private_person",
            5: "B-private_email",
            6: "E-private_email",
        ])
    }

    private static func makeDecoder() throws -> (BIOESDecoder, LabelTable) {
        let labels = try table()
        let mask = BIOESDecoder.validityMask(labels: labels)
        return (BIOESDecoder(labels: labels, transitions: mask), labels)
    }

    /// Build a one-hot logits matrix mostly biased towards `expected`, with optional noise on others.
    private static func oneHot(_ expected: [Int], numLabels: Int, hot: Float = 5, cold: Float = 0) -> [[Float]] {
        expected.map { i in
            var row = Array(repeating: cold, count: numLabels)
            row[i] = hot
            return row
        }
    }

    @Test("Single token with S- entity decodes to that entity")
    func singleTokenSingleSpan() throws {
        let (decoder, labels) = try Self.makeDecoder()
        let logits = Self.oneHot([4], numLabels: labels.count) // S-person
        let path = decoder.decode(logits: logits)
        #expect(path == [4])
    }

    @Test("Three-token B-I-E sequence stays coherent")
    func threeTokenSpan() throws {
        let (decoder, labels) = try Self.makeDecoder()
        let logits = Self.oneHot([1, 2, 3], numLabels: labels.count)
        let path = decoder.decode(logits: logits)
        #expect(path == [1, 2, 3])
    }

    @Test("Decoder repairs an invalid greedy I- prefix into B-")
    func repairsInvalidPrefix() throws {
        let (decoder, labels) = try Self.makeDecoder()
        // Greedy argmax would emit [I-person, E-person] which is invalid
        // (can't start with I-). The constrained decoder must pick B- as first.
        let n = labels.count
        var logits: [[Float]] = []
        // Token 0: I-person slightly higher than B-person; both far above O.
        var t0 = Array(repeating: Float(0), count: n)
        t0[2] = 5  // I-person
        t0[1] = 4  // B-person
        logits.append(t0)
        // Token 1: E-person clearly highest.
        var t1 = Array(repeating: Float(0), count: n)
        t1[3] = 5
        logits.append(t1)

        let path = decoder.decode(logits: logits)
        let firstLabel = labels[path[0]]
        #expect(firstLabel.boundary == .begin)
        #expect(firstLabel.entity == .person)
    }

    @Test("Cross-entity transition is forbidden inside a span")
    func crossEntityForbidden() throws {
        let (decoder, labels) = try Self.makeDecoder()
        let n = labels.count
        // Greedy would do [B-person, E-email] which is invalid.
        var t0 = Array(repeating: Float(0), count: n)
        t0[1] = 5  // B-person
        var t1 = Array(repeating: Float(0), count: n)
        t1[6] = 5  // E-email (greedy choice)
        t1[3] = 1  // E-person (correct continuation)
        let path = decoder.decode(logits: [t0, t1])

        // Either the path is a coherent person span, or it falls back to a single-token
        // span + outside — but never a mixed B-person -> E-email crossing.
        let first = labels[path[0]]
        let second = labels[path[1]]
        #expect(!(first.boundary == .begin && second.boundary == .end && first.entity != second.entity))
    }

    @Test("Empty logits yield empty path")
    func emptyInput() throws {
        let (decoder, _) = try Self.makeDecoder()
        let path = decoder.decode(logits: [])
        #expect(path.isEmpty)
    }

    @Test("All-O input stays all-O")
    func allOutside() throws {
        let (decoder, labels) = try Self.makeDecoder()
        let logits = Self.oneHot([0, 0, 0], numLabels: labels.count)
        let path = decoder.decode(logits: logits)
        #expect(path == [0, 0, 0])
    }
}

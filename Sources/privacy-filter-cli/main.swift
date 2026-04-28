import Foundation
import PrivacyFilterKit

@main
struct PrivacyFilterCLI {
    static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())
        guard let modelDirIndex = args.firstIndex(of: "--model-dir"),
              modelDirIndex + 1 < args.count else {
            printUsage()
            exit(2)
        }
        let modelDir = URL(fileURLWithPath: args[modelDirIndex + 1])
        let textArgs = args.enumerated()
            .filter { $0.offset != modelDirIndex && $0.offset != modelDirIndex + 1 }
            .map { $0.element }

        let text = textArgs.joined(separator: " ")
        let input = text.isEmpty ? readStdin() : text

        guard !input.isEmpty else {
            FileHandle.standardError.write(Data("No input text provided.\n".utf8))
            exit(2)
        }

        do {
            let kit = try await PrivacyFilterKit(source: .directory(modelDir))
            let entities = try await kit.extractEntities(from: input)
            for entity in entities {
                let lower = input.distance(from: input.startIndex, to: entity.range.lowerBound)
                let upper = input.distance(from: input.startIndex, to: entity.range.upperBound)
                print("\(entity.type.rawValue)\t[\(lower),\(upper))\t\(entity.text)")
            }
        } catch {
            FileHandle.standardError.write(Data("Error: \(error)\n".utf8))
            exit(1)
        }
    }

    static func printUsage() {
        let msg = """
        Usage: privacy-filter-cli --model-dir <path> [text...]
            If [text...] is omitted, input is read from stdin.
        """
        FileHandle.standardError.write(Data((msg + "\n").utf8))
    }

    static func readStdin() -> String {
        let data = FileHandle.standardInput.availableData
        return String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

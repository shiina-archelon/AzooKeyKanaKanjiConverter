#if Zenzai || ZenzaiCPU
import Foundation
import KanaKanjiConverterModule
import XCTest

final class ConcurrentZenzaiTests: XCTestCase {
    func testEachPromptReceivesItsOwnCompletion() throws {
        let resources = ProcessInfo.processInfo.environment["AZOOKEY_TEST_ZENZAI_RESOURCES"]
        let directory = resources ?? "/Library/Input Methods/azooKeyMac.app/Contents/Resources"
        let model = URL(fileURLWithPath: directory).appendingPathComponent("ggml-model-Q5_K_M.gguf")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: model.path), "Zenzaiモデルが必要")
        let prompts = ["ハシヲワタル", "ネコガイル", "サブメニュー", "キョウハアメ"].map { "\u{EE00}" + $0 + "\u{EE01}" }
        let reference = try Zenz.shared(resourceURL: model)
        let expected = prompts.map { reference.pureGreedyDecoding(pureInput: $0, maxCount: 5) }
        XCTAssertEqual(Set(expected).count, prompts.count)
        DispatchQueue.concurrentPerform(iterations: prompts.count * 4) { index in
            let i = index % prompts.count
            do {
                let zenz = try Zenz.shared(resourceURL: model)
                XCTAssertEqual(zenz.pureGreedyDecoding(pureInput: prompts[i], maxCount: 5), expected[i])
            } catch {
                XCTFail(error.localizedDescription)
            }
        }
    }
}
#endif

#if Zenzai || ZenzaiCPU
import llama
#endif
import Foundation
#if canImport(OSLog)
import OSLog
#endif

/// 同期APIの呼び出し元が、先頭に並んだ時点で実行可能な読みをまとめて推論する。
final class ZenzInferenceQueue {
    struct Input {
        let tokens: [llama_token]
        let startOffset: Int
    }

    private final class Request {
        let input: Input
        var finished = false
        var logits: [Float]?

        init(_ input: Input) {
            self.input = input
        }
    }

    #if canImport(OSLog)
    private let logger = Logger(subsystem: "KanaKanjiConverterModule", category: "ZenzaiInference")
    #endif
    private let condition = NSCondition()
    private var waiting: [Request] = []
    private var running = false
    let sequenceLimit: Int
    let tokenLimit: Int

    init(sequenceLimit: Int, tokenLimit: Int) {
        self.sequenceLimit = sequenceLimit
        self.tokenLimit = tokenLimit
    }

    func evaluate(_ input: Input, decode: ([Input]) -> [[Float]?]) -> [Float]? {
        guard input.tokens.indices.contains(input.startOffset), input.tokens.count <= tokenLimit else {
            return nil
        }
        let request = Request(input)
        condition.lock()
        defer { condition.unlock() }
        waiting.append(request)
        while !request.finished {
            if running || waiting.first !== request {
                condition.wait()
                continue
            }

            var count = 0
            var tokens = 0
            for next in waiting.prefix(sequenceLimit) {
                tokens += next.input.tokens.count
                guard tokens <= tokenLimit else { break }
                count += 1
            }
            let batch = Array(waiting.prefix(count))
            waiting.removeFirst(count)
            running = true
            condition.unlock()
            #if canImport(OSLog)
            logger.debug("sequences=\(count) tokens=\(tokens)")
            #endif
            let results = decode(batch.map(\.input))
            condition.lock()
            for (item, logits) in zip(batch, results) {
                item.logits = logits
                item.finished = true
            }
            running = false
            condition.broadcast()
        }
        return request.logits
    }
}

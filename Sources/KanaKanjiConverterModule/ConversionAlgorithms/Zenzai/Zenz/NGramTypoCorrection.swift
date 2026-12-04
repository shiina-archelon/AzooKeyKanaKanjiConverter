import Collections
import EfficientNGram
import Foundation

/// 読み取り専用のn-gramモデル。検索ごとのカーソルはMarisaの検索側にある。
public final class NGramTypoCorrectionModel: @unchecked Sendable {
    private struct FileRevision: Hashable {
        let size: Int
        let modifiedAt: Date
        let fileNumber: UInt64
    }

    private struct Key: Hashable {
        let prefix: String
        let order: Int
        let discount: UInt64
        let files: [FileRevision]
    }

    private final class Repository: @unchecked Sendable {
        static let shared = Repository()

        private let lock = NSLock()
        private var latest: (key: Key, model: NGramTypoCorrectionModel)?

        func model(for key: Key) -> NGramTypoCorrectionModel {
            self.lock.withLock {
                if let latest, latest.key == key {
                    return latest.model
                }
                let model = NGramTypoCorrectionModel(key: key)
                self.latest = (key, model)
                return model
            }
        }
    }

    private static let suffixes = ["_c_abc.marisa", "_u_abx.marisa", "_u_xbc.marisa", "_r_xbx.marisa"]

    /// ファイルの世代を照合し、すべてのワーカーで同じモデルを参照する。
    public static func load(
        configuration: ExperimentalTypoCorrectionConfig.NGramLanguageModel
    ) -> NGramTypoCorrectionModel? {
        let rawPrefix = configuration.prefix.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !rawPrefix.isEmpty else { return nil }
        var trimmedPrefix = rawPrefix
        while trimmedPrefix.last == "_" {
            trimmedPrefix.removeLast()
        }
        for prefix in rawPrefix == trimmedPrefix || trimmedPrefix.isEmpty ? [rawPrefix] : [rawPrefix, trimmedPrefix] {
            let files = Self.suffixes.compactMap { suffix -> FileRevision? in
                let path = URL(fileURLWithPath: prefix + suffix).resolvingSymlinksInPath().path
                guard let attributes = try? FileManager.default.attributesOfItem(atPath: path),
                      attributes[.type] as? FileAttributeType == .typeRegular,
                      let size = attributes[.size] as? NSNumber, size.intValue > 0,
                      let modifiedAt = attributes[.modificationDate] as? Date,
                      let fileNumber = attributes[.systemFileNumber] as? NSNumber else { return nil }
                return .init(size: size.intValue, modifiedAt: modifiedAt, fileNumber: fileNumber.uint64Value)
            }
            if files.count == Self.suffixes.count {
                let key = Key(prefix: prefix, order: max(1, configuration.n), discount: configuration.d.bitPattern, files: files)
                return Repository.shared.model(for: key)
            }
        }
        return nil
    }

    let generation = UUID()
    let configuration: ExperimentalTypoCorrectionConfig.NGramLanguageModel
    private let model: EfficientNGram

    private init(key: Key) {
        let discount = Double(bitPattern: key.discount)
        self.configuration = .init(prefix: key.prefix, n: key.order, d: discount)
        self.model = EfficientNGram(baseFilename: key.prefix, n: key.order, d: discount, tokenizer: ZenzTokenizer())
    }

    func probabilities(for tokens: [Int]) -> [Double] {
        self.model.bulkPredict(tokens)
    }
}

/// 入力単位の探索状態。同じ未確定入力に対する呼び出しで再利用する。
public final class NGramTypoCorrectionSession: @unchecked Sendable {
    fileprivate let lock = NSLock()
    fileprivate let cache = ZenzaiTypoGenerationCache()
    public init() {}
}

/// 同時に実行する探索ごとに、可変のトークナイザーを保持する。
public final class NGramTypoCorrectionWorker {
    private lazy var tokenizer = ZenzTokenizer()

    public init() {}

    public func candidates(
        using model: NGramTypoCorrectionModel,
        session: NGramTypoCorrectionSession,
        leftSideContext: String,
        composingText: ComposingText,
        inputStyle: InputStyle,
        search: ExperimentalTypoCorrectionConfig
    ) -> [ZenzaiTypoCandidate] {
        var config = search
        config.languageModel = .ngram(model.configuration)
        let context = NGramContext(model: model, tokenizer: self.tokenizer)
        return session.lock.withLock {
            ZenzaiTypoCandidateGenerator.generate(
                context: context, leftSideContext: leftSideContext, composingText: composingText,
                inputStyle: inputStyle, experimentalConfig: config, cache: session.cache
            )
        }
    }
}

final class NGramLogProbabilities: Sendable {
    let values: [Float]

    init(_ values: [Float]) {
        self.values = values
    }
}

/// 分布は読み取り専用。古い登録から破棄し、ヒット時は順序を書き換えない。
final class NGramDistributionCache: @unchecked Sendable {
    static let shared = NGramDistributionCache(byteLimit: 64 * 1024 * 1024)

    struct Key: Hashable {
        let generation: UUID
        let history: [Int]
    }

    private struct Entry {
        let distribution: NGramLogProbabilities
        let bytes: Int
    }

    private let lock = NSLock()
    private let byteLimit: Int
    private var entries: [Key: Entry] = [:]
    private var registrationOrder: Deque<Key> = []
    private var bytes = 0

    private init(byteLimit: Int) {
        self.byteLimit = byteLimit
    }

    var count: Int {
        self.lock.withLock { self.entries.count }
    }

    func value(for key: Key) -> NGramLogProbabilities? {
        self.lock.withLock { self.entries[key]?.distribution }
    }

    func insert(_ distribution: NGramLogProbabilities, for key: Key) -> NGramLogProbabilities {
        let cost = distribution.values.count * MemoryLayout<Float>.stride
            + key.history.count * MemoryLayout<Int>.stride + MemoryLayout<Key>.stride + MemoryLayout<Entry>.stride
        guard cost <= self.byteLimit else { return distribution }
        return self.lock.withLock {
            if let existing = self.entries[key] {
                return existing.distribution
            }
            while self.bytes + cost > self.byteLimit, let oldest = self.registrationOrder.popFirst() {
                self.bytes -= self.entries.removeValue(forKey: oldest)?.bytes ?? 0
            }
            self.entries[key] = .init(distribution: distribution, bytes: cost)
            self.registrationOrder.append(key)
            self.bytes += cost
            return distribution
        }
    }
}

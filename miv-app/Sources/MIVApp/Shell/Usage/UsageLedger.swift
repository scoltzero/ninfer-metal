import Foundation

/// One inference request as recorded by the core (GET /v1/usage/requests).
struct UsageRecord: Codable, Identifiable, Hashable {
    let id: String          // "<epoch>-<server id>"
    let ts: Date
    let model: String
    let client: String      // API-key name; "$..." = reserved
    let harness: String
    let finish: String
    let prompt: Int
    let cached: Int
    let output: Int
    let ttftMs: Double
    let decodeTps: Double
    let durationMs: Double

    var newInput: Int { max(0, prompt - cached) }
    /// Speed is only meaningful for requests with at least 100 output tokens.
    var speedCounted: Bool { output >= 100 && decodeTps > 0 }
    var clientName: String { CoreModelClient(name: client, activeRequests: nil).displayName }
}

/// Persistent per-request usage history pulled incrementally from the core.
/// Survives core restarts (each core run has its own `epoch`).
@MainActor final class UsageLedger: ObservableObject {
    @Published private(set) var records: [UsageRecord] = []
    @Published private(set) var lastError: String?

    private struct Cursor: Codable { var epoch: String; var lastID: UInt64 }
    private struct Stored: Codable { var records: [UsageRecord]; var cursors: [String: Cursor] }

    private var cursors: [String: Cursor] = [:]
    private var known: Set<String> = []
    private var dirty = false
    private var lastSave = Date.distantPast
    private var lastPoll = Date.distantPast
    private var polling = false
    private let fileURL: URL?
    static let retention: TimeInterval = 400 * 86400
    static let maxRecords = 200_000

    init(fileURL: URL? = MIVManagement.root.appendingPathComponent("usage-ledger.json")) {
        self.fileURL = fileURL
        if let fileURL, let data = try? Data(contentsOf: fileURL),
           let stored = try? Self.decoder.decode(Stored.self, from: data) {
            records = stored.records.sorted { $0.ts < $1.ts }
            cursors = stored.cursors
            known = Set(records.map(\.id))
        }
    }

    private static let decoder: JSONDecoder = {
        let d = JSONDecoder(); d.dateDecodingStrategy = .millisecondsSince1970; return d
    }()

    /// Pull new records at most every `interval` seconds.
    func poll(service: CoreService, interval: TimeInterval = 3) async {
        guard !polling, Date().timeIntervalSince(lastPoll) >= interval, service.health != nil,
              let connection = try? service.adminConnection() else { return }
        polling = true
        lastPoll = Date()
        defer { polling = false }
        let origin = connection.base.absoluteString
        do {
            var after = cursors[origin]?.lastID ?? 0
            for _ in 0..<10 {
                let page = try await connection.usageRequests(after: after)
                if let cursor = cursors[origin], cursor.epoch != page.epoch, after != 0 {
                    after = 0   // core restarted: ids start over
                    cursors[origin] = Cursor(epoch: page.epoch, lastID: 0)
                    continue
                }
                ingest(page, origin: origin)
                guard page.records.count >= 2000 else { break }
                after = page.lastId
            }
            lastError = nil
        } catch {
            lastError = error.localizedDescription
        }
        saveIfNeeded()
    }

    func ingest(_ page: CoreUsagePage, origin: String) {
        cursors[origin] = Cursor(epoch: page.epoch, lastID: max(page.lastId, cursors[origin]?.lastID ?? 0))
        var added: [UsageRecord] = []
        for r in page.records {
            let rec = UsageRecord(id: "\(page.epoch)-\(r.id)",
                                  ts: Date(timeIntervalSince1970: Double(r.tsMs) / 1000),
                                  model: r.model, client: r.client, harness: r.harness, finish: r.finish,
                                  prompt: r.promptTokens, cached: r.cachedTokens, output: r.outputTokens,
                                  ttftMs: r.ttftMs, decodeTps: r.decodeTps, durationMs: r.durationMs)
            if known.insert(rec.id).inserted { added.append(rec) }
        }
        dirty = true
        guard !added.isEmpty else { return }
        var next = records + added
        if added.contains(where: { $0.ts < (records.last?.ts ?? .distantPast) }) {
            next.sort { $0.ts < $1.ts }
        }
        let cutoff = Date().addingTimeInterval(-Self.retention)
        if let first = next.first, first.ts < cutoff { next.removeAll { $0.ts < cutoff } }
        if next.count > Self.maxRecords { next.removeFirst(next.count - Self.maxRecords) }
        records = next
    }

    func clear() {
        records = []
        known = []
        dirty = true
        lastSave = .distantPast
        saveIfNeeded()
    }

    func saveIfNeeded(force: Bool = false) {
        guard dirty, let fileURL, force || Date().timeIntervalSince(lastSave) > 20 else { return }
        let snapshot = Stored(records: records, cursors: cursors)
        lastSave = Date()
        dirty = false
        let write: @Sendable () -> Void = {
            let encoder = JSONEncoder()
            encoder.dateEncodingStrategy = .millisecondsSince1970
            guard let data = try? encoder.encode(snapshot) else { return }
            try? FileManager.default.createDirectory(at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? data.write(to: fileURL, options: .atomic)
        }
        if force { write() } else { Task.detached(priority: .utility, operation: write) }
    }
}

struct CoreUsagePage: Decodable {
    struct Record: Decodable {
        let id: UInt64
        let tsMs: Int64
        let model, client, harness, finish: String
        let promptTokens, cachedTokens, outputTokens: Int
        let ttftMs, decodeTps, durationMs: Double
    }
    let epoch: String
    let lastId: UInt64
    let records: [Record]
}

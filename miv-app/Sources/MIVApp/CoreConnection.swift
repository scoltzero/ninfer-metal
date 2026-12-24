import Foundation

enum CoreMode: String, Codable, CaseIterable {
    case managed, external
}

struct CoreSettings: Codable, Equatable {
    var mode: CoreMode = .managed
    var endpoint = "http://127.0.0.1:8080"
    var port = 8080
    // Older preferences have no LAN flag. Absence is the loopback-only default.
    private var lanEnabled: Bool?
    var allowLAN: Bool {
        get { lanEnabled == true }
        set { lanEnabled = newValue ? true : nil }
    }
    private var ipv6Enabled: Bool?
    var allowIPv6: Bool {
        get { ipv6Enabled == true }
        set { ipv6Enabled = newValue ? true : nil }
    }
    var bindHost: String { allowLAN ? (allowIPv6 ? "::" : "0.0.0.0") : "127.0.0.1" }

    var modelDirectory = ""
    var configPath = ""
    var maxContext: Int?
    var maxConcurrency: Int?
    var kvDtype: String?
    var speculativeBackend: String?

    init() {}

    func baseURL() throws -> URL {
        if mode == .managed {
            guard (1...65535).contains(port) else { throw CoreFailure("端口须在 1 至 65535 之间。") }
            let clientHost = allowLAN && allowIPv6 ? "[::1]" : "127.0.0.1"
            return URL(string: "http://\(clientHost):\(port)")!
        }
        let text = endpoint.trimmingCharacters(in: .whitespacesAndNewlines)
        guard var parts = URLComponents(string: text),
              ["http", "https"].contains(parts.scheme?.lowercased()),
              let host = parts.host, !host.isEmpty,
              parts.user == nil, parts.password == nil, parts.query == nil, parts.fragment == nil,
              ["", "/", "/v1", "/v1/"].contains(parts.path),
              (1...65535).contains(parts.port ?? 80)
        else { throw CoreFailure("请输入完整的 HTTP 或 HTTPS 服务地址，例如 http://127.0.0.1:8080。") }
        parts.path = ""
        guard let url = parts.url else { throw CoreFailure("服务地址无效。") }
        return url
    }

    func launchArguments() throws -> [String] {
        guard mode == .managed else { throw CoreFailure("请切换到本机托管模式。") }
        _ = try baseURL()
        if let maxContext, maxContext <= 0 || maxContext > Int(Int32.max) {
            throw CoreFailure("上下文长度须为正的 32 位整数。")
        }
        if let maxConcurrency, !(1...8).contains(maxConcurrency) {
            throw CoreFailure("并发槽位须在 1 至 8 之间。")
        }
        if let kvDtype, !["bf16", "affine4_g128"].contains(kvDtype) {
            throw CoreFailure("当前核心不支持该 KV 缓存格式。")
        }
        if let speculativeBackend, !["auto", "none", "mtp", "dflash2"].contains(speculativeBackend) {
            throw CoreFailure("当前核心不支持该推测解码后端。")
        }
        var args = ["--host", bindHost, "--port", String(port)]
        if !configPath.isEmpty { args += ["--config", (configPath as NSString).expandingTildeInPath] }
        if !modelDirectory.isEmpty { args += ["--model-dir", (modelDirectory as NSString).expandingTildeInPath] }
        if let maxContext { args += ["--max-context", String(maxContext)] }
        if let maxConcurrency { args += ["--max-concurrency", String(maxConcurrency)] }
        if let kvDtype { args += ["--kv-dtype", kvDtype] }
        if let speculativeBackend { args += ["--spec-backend", speculativeBackend] }
        return args
    }
}

struct CoreModelTransition: Decodable, Identifiable, Equatable, Sendable {
    let id: String
    let alias: String?
    let state: String          // "loading" | "unloading" | "failed" | "ready" | "unloaded"
    let phase: String?         // "preparing" | "verifying" | "uploading" | "initializing" | "draft_verifying" | "draft_uploading" | "unloading"
    let bytesDone: UInt64?
    let bytesTotal: UInt64?
    let progress: Double?      // 0.0 ... 1.0
    let bytesPerSecond: Double?
    let error: String?

    var isLoading: Bool { state == "loading" }
    var isUnloading: Bool { state == "unloading" }
    var isFailed: Bool { state == "failed" }
    var isActive: Bool { isLoading || isUnloading }
}

struct CoreExternalMemoryProcess: Decodable, Equatable, Hashable, Identifiable {
    let pid: Int
    let name: String
    let physFootprintBytes: UInt64
    var id: Int { pid }
}

struct CoreSlotControlResult: Decodable, Equatable {
    let action: String
    let configuredMaxConcurrency: Int
    let readySlots: Int
    let buildingSlots: Int
    let slotsChanged: Int
    let freedBytes: UInt64
    let residentBytes: UInt64
    let memoryCapped: Bool
    let shortfallBytes: UInt64
    let warning: String?
    let recommendMmapPle: Bool?
    let topExternalProcesses: [CoreExternalMemoryProcess]?
}

struct CoreMemoryPressure: Decodable, Equatable {
    let enabled: Bool?
    let tier, level: String?
    let osPressureLevel: Int?
    let staticCeilingBytes, dynamicCeilingBytes, metalCapEffectiveBytes, effectiveBudgetBytes: UInt64?
    let abortLimitBytes, ownPhysFootprintBytes, ownGraphicsFootprintBytes, freeHeadroomBytes, releaseCreditBytes: UInt64?
    let topExternalProcesses: [CoreExternalMemoryProcess]?
}

struct CoreYieldedModel: Decodable, Identifiable, Equatable {
    let id: String
    let pinned, kvmemPersisted, autoRestoreEligible: Bool?
    let reason: String?
    let yieldedAtMs: Int64?
    let estimatedResidentBytes: UInt64?
}

struct CoreHotCache: Decodable, Equatable {
    let enabled: Bool
    let elasticEnabled: Bool
    let elasticMode: String
    let configuredBudgetBytes: Int64
    let configuredElasticMaxBytes: Int64
    let usedBytes: Int64
    let pinnedBytes: Int64
    let warmBytes: Int64
    let budgetBytes: Int64
    let elasticCeilingBytes: Int64
    let entries: Int
    let pinnedEntries: Int
}

struct CoreVisionCache: Decodable, Equatable {
    let hasVisionModel: Bool
    let usedBytes: Int64
    let budgetBytes: Int64
    let entries: Int
    let preprocessUsedBytes: Int64
    let preprocessBudgetBytes: Int64
    let preprocessEntries: Int
    let featureUsedBytes: Int64
    let featureBudgetBytes: Int64
    let featureEntries: Int
}

struct CoreHealth: Decodable {
    let status, version: String
    let model, backend: String?
    let maxConcurrency, activeRequests, memoryBudgetBytes: Int?
    let admissionPaused: Bool?
    let memoryPressure: CoreMemoryPressure?
    let models: [CoreModel]?
    let yieldedModels: [CoreYieldedModel]?
    let loadingModels: [CoreModelTransition]?
    let hotCache: CoreHotCache?
    let visionCache: CoreVisionCache?
    let ssdCachePool: CoreSsdCachePool?
}

struct CoreSsdPoolVolume: Codable, Equatable, Identifiable {
    let cacheRoot: String
    let mountPoint: String
    let priority: Int
    let enabled: Bool
    let isInternal: Bool
    let mounted: Bool
    let failureReason: String
    let isManualCap: Bool
    let quotaBytes: Int64
    let totalBytes: Int64
    let availableBytes: Int64
    let usedBytes: Int64
    let pageUsedBytes: Int64
    let sessionUsedBytes: Int64
    let activeSessions: Int
    let dormantUsedBytes: Int64
    let dormantSessions: Int
    let oldestSessionUnixMs: Int64

    var id: String { cacheRoot }
}

struct CoreSsdCachePool: Codable, Equatable {
    let mode: String
    let hotIdleDemoteSeconds: Int
    let coldTtlSeconds: Int
    let coldTtlIncludePinned: Bool
    let totalQuotaBytes: Int64
    let totalUsedBytes: Int64
    let totalDormantUsedBytes: Int64
    let totalSessions: Int
    let lastSweepUnixMs: Int64
    let cumulativeHotDemotedEntries: Int
    let cumulativeHotDedupDroppedEntries: Int
    let cumulativeColdTtlDeletedSessions: Int
    let cumulativeColdQuotaEvictedSessions: Int
    let volumes: [CoreSsdPoolVolume]
}

struct CoreStorageVolume: Codable, Equatable, Identifiable {
    let id: String
    let name: String
    let mountPoint: String
    let defaultCachePath: String
    let isInternal: Bool
    let mounted: Bool
    let writable: Bool
    let totalBytes: Int64
    let availableBytes: Int64
    let recommendedAutoGb: Double
}

struct CoreStorageVolumesResponse: Codable, Equatable {
    let volumes: [CoreStorageVolume]
    let pool: CoreSsdCachePool?
}

struct CoreCacheClearResult: Codable, Equatable {
    let freedBytes: Int64
    let hibernate: Bool?
    let scope: String?
    let includePinned: Bool?
    let hotFreedBytes: Int64?
    let hotEvictedEntries: Int?
    let coldFreedBytes: Int64?
    let coldDeletedSessions: Int?
    let visionFreedBytes: Int64?
    let visionEvictedEntries: Int?
    let shrinkIdleSlots: Bool?
    let slotsShrunk: Int?
    let slotsFreedBytes: Int64?
}

struct CoreCacheReapVolumeSummary: Codable, Equatable {
    let rootDir: String
    let mounted: Bool
    let failureReason: String
    let quotaBytes: Int64
    let usedBytes: Int64
    let pageUsedBytes: Int64
    let sessionUsedBytes: Int64
    let activeSessions: Int
    let oldestSessionUnixMs: Int64
}

struct CoreCacheReapSummary: Codable, Equatable {
    let hotDemotedEntries: Int
    let hotDemotedUmaBytes: Int64
    let hotDedupDroppedEntries: Int
    let coldTtlDeletedSessions: Int
    let coldTtlFreedBytes: Int64
    let coldQuotaEvictedSessions: Int
    let coldQuotaFreedBytes: Int64
    let coldUsedBytesAfter: Int64
    let oldestColdSessionUnixMs: Int64
    let volumes: [CoreCacheReapVolumeSummary]
}

struct CoreCacheReapResponse: Codable, Equatable {
    let reap: CoreCacheReapSummary
    let pool: CoreSsdCachePool?
}

struct CoreReasoningEffortCapabilities: Decodable, Equatable {
    let supported: Bool?
    let levels: [String]?
    let defaultLevel: String?
    enum CodingKeys: String, CodingKey {
        case supported, levels
        case defaultLevel = "default"
    }
}

struct CoreThinkingCapabilities: Decodable, Equatable {
    let supported: Bool?
    let defaultEnabled: Bool?
    let supportsThinkingBudget: Bool?
    let reasoningEffort: CoreReasoningEffortCapabilities?
}

struct CoreModelCapabilities: Decodable, Equatable {
    let thinking: CoreThinkingCapabilities?
}

struct CoreModel: Decodable, Identifiable {
    let id: String
    let maxModelLen, maxContext, maxConcurrency, activeRequests, residentMemoryBytes: Int?
    let status, backend: String?
    let pinned, kvmemPersisted: Bool?
    let yieldedReason: String?
    let providerId, backendMode, loraAdapter, loraMode, kvDtype, specBackend: String?
    let visionEnabled: Bool?
    let visionMaxPixels: Int?
    let prefillAneMode, prefillAneModeEffective, prefillAneInactiveReason: String?
    let prefillAneActive: Bool?
    let kvArchAdapter, kvAccelMode, kvAccelModeEffective, kvAccelInactiveReason: String?
    let kvAccelActive: Bool?
    let kvActivePages, kvEvictedPagesTotal, kvmemOffloadedBytes, kvmemRecalledPagesTotal, kvmemSessionRestoresTotal: UInt64?
    let ropeScalingMode: String?
    let ropeYarnFactorEffective: Double?
    let ropeYarnActive: Bool?
    let kvPhysicalPoolPages, kvLogicalMaxPages: UInt64?
    let pleResidencyEffective, pleFormat, pleArtifactFile: String?
    let pleTableBytes, pleResidentBytes, pleRowsRead, pleReadBytes: UInt64?
    let reasoningEfforts: [String]?
    let capabilities: CoreModelCapabilities?
    /// In-flight requests per API key (from /health `models[].clients`).
    let clients: [CoreModelClient]?
    let configuredMaxConcurrency: Int?
    let readySlots: Int?
    let buildingSlots: Int?
    let slotMemoryCapped: Bool?
    let slotShortfallBytes: UInt64?
    let perExtraSlotBytes: UInt64?
    let slotCapacityWarning: String?
    let slotRecommendMmapPle: Bool?
    let topExternalProcesses: [CoreExternalMemoryProcess]?
}

struct CoreActiveRequest: Decodable, Hashable, Identifiable {
    let id: String
    let harness: String?
    let phase: String?
    let processedTokens: Int?
    let totalTokens: Int?
    let cachedTokens: Int?
    let speedTps: Double?
    let etaSeconds: Double?
    let elapsedSeconds: Double?
    let outputTokens: Int?

    var isPrefill: Bool { phase == "prefill" }

    var isLongPrefill: Bool {
        guard isPrefill else { return false }
        return (totalTokens ?? 0) >= 4096 || (elapsedSeconds ?? 0.0) >= 1.5
    }

    var progressFraction: Double {
        let total = max(1, totalTokens ?? 0)
        let proc = max(0, min(total, processedTokens ?? 0))
        return Double(proc) / Double(total)
    }
}

struct CoreModelClient: Decodable, Hashable {
    let name: String
    let activeRequests: Int?
    let prefillActive: Int?
    let generatingActive: Int?
    let requests: [CoreActiveRequest]?

    init(
        name: String,
        activeRequests: Int? = nil,
        prefillActive: Int? = nil,
        generatingActive: Int? = nil,
        requests: [CoreActiveRequest]? = nil
    ) {
        self.name = name
        self.activeRequests = activeRequests
        self.prefillActive = prefillActive
        self.generatingActive = generatingActive
        self.requests = requests
    }

    /// Server reserves `$`-prefixed names for keys without a user label.
    var displayName: String {
        switch name {
        case "$master": return "主密钥"
        case "$anonymous": return "未认证"
        case "$unknown": return "未知密钥"
        case "$unnamed": return "未命名密钥"
        default: return name
        }
    }
}

struct CoreFailure: LocalizedError {
    let message: String
    let statusCode: Int?
    init(_ message: String, statusCode: Int? = nil) {
        self.message = message
        self.statusCode = statusCode
    }
    var errorDescription: String? { message }
}

private final class NoRedirects: NSObject, URLSessionTaskDelegate {
    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest,
                    completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}

struct CoreConnection {
    let base: URL
    let key: String
    var adminToken: String = ""
    var session: URLSession = CoreConnection.ephemeralSession

    private static let ephemeralSession: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 5
        config.timeoutIntervalForResource = 8
        config.httpShouldSetCookies = false
        config.httpCookieStorage = nil
        config.urlCredentialStorage = nil
        config.urlCache = nil
        return URLSession(configuration: config, delegate: NoRedirects(), delegateQueue: nil)
    }()

    private func request(_ path: String, method: String = "GET", body: Data? = nil, admin: Bool = false) async throws -> (Data, HTTPURLResponse) {
        var request = URLRequest(url: path.isEmpty ? base : base.appendingPathComponent(path))
        request.httpMethod = method
        if let body {
            request.httpBody = body
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        if admin, !adminToken.isEmpty {
            request.setValue(adminToken, forHTTPHeaderField: "X-MIV-Admin-Token")
        }
        if path.hasPrefix("v1/"), !key.isEmpty {
            request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        }
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else { throw CoreFailure("服务未返回 HTTP 响应。") }
        if path == "health" && http.statusCode == 503 { return (data, http) }
        switch http.statusCode {
        case 200, 202: return (data, http)
        case 401 where path == "v1/models", 403 where path == "v1/models":
            throw CoreFailure("模型接口认证失败，请检查 API 密钥（HTTP \(http.statusCode)）。", statusCode: http.statusCode)
        default:
            if let serverMsg = Self.extractErrorMessage(from: data) {
                throw CoreFailure(serverMsg, statusCode: http.statusCode)
            }
            throw CoreFailure("服务返回 HTTP \(http.statusCode)。", statusCode: http.statusCode)
        }
    }

    private static func extractErrorMessage(from data: Data) -> String? {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let err = obj["error"] as? [String: Any],
              let msg = err["message"] as? String, !msg.isEmpty else { return nil }
        return msg
    }

    private func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        do { return try decoder.decode(type, from: data) }
        catch { throw CoreFailure("服务返回的数据不符合 MIV 接口格式。") }
    }

    func health() async throws -> CoreHealth {
        try await decode(CoreHealth.self, from: request("health").0)
    }

    /// Per-request usage records newer than `after` (admin route).
    func usageRequests(after: UInt64, limit: Int = 2000) async throws -> CoreUsagePage {
        var parts = URLComponents(url: base.appendingPathComponent("v1/usage/requests"), resolvingAgainstBaseURL: false)!
        parts.queryItems = [URLQueryItem(name: "after", value: String(after)), URLQueryItem(name: "limit", value: String(limit))]
        var request = URLRequest(url: parts.url!)
        if !adminToken.isEmpty { request.setValue(adminToken, forHTTPHeaderField: "X-MIV-Admin-Token") }
        if !key.isEmpty { request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse, http.statusCode == 200 else {
            let code = (response as? HTTPURLResponse)?.statusCode ?? 0
            throw CoreFailure(Self.extractErrorMessage(from: data) ?? "用量接口返回 HTTP \(code)。", statusCode: code)
        }
        return try decode(CoreUsagePage.self, from: data)
    }

    func models() async throws -> [CoreModel] {
        struct ModelList: Decodable { let data: [CoreModel] }
        return try await decode(ModelList.self, from: request("v1/models").0).data
    }

    func clearCache() async throws -> Int64 {
        try await clearCache(scope: "hot", includePinned: true).freedBytes
    }

    func clearCache(scope: String, includePinned: Bool = false, shrinkIdleSlots: Bool = false) async throws -> CoreCacheClearResult {
        var payload: [String: Any] = [
            "scope": scope,
            "include_pinned": includePinned,
        ]
        if shrinkIdleSlots {
            payload["shrink_idle_slots"] = true
        }
        let body = try JSONSerialization.data(withJSONObject: payload)
        return try await decode(
            CoreCacheClearResult.self,
            from: request("v1/cache/clear", method: "POST", body: body, admin: true).0
        )
    }

    func controlModelSlots(modelID: String, action: String, targetSlots: Int? = nil) async throws -> CoreSlotControlResult {
        var payload: [String: Any] = ["action": action]
        if let targetSlots {
            payload["target_slots"] = targetSlots
        }
        let body = try JSONSerialization.data(withJSONObject: payload)
        var allowed = CharacterSet.urlPathAllowed
        allowed.remove("/")
        let encoded = modelID.addingPercentEncoding(withAllowedCharacters: allowed) ?? modelID
        return try await decode(
            CoreSlotControlResult.self,
            from: request("v1/models/\(encoded)/slots", method: "POST", body: body, admin: true).0
        )
    }

    func reapCache() async throws -> CoreCacheReapResponse {
        try await decode(
            CoreCacheReapResponse.self,
            from: request("v1/cache/reap", method: "POST", body: Data("{}".utf8), admin: true).0
        )
    }

    func storageVolumes() async throws -> CoreStorageVolumesResponse {
        try await decode(
            CoreStorageVolumesResponse.self,
            from: request("v1/storage/volumes", method: "GET", admin: true).0
        )
    }

    func loadModel(modelOverlay: [String: Any], defaults: [String: Any], replace: Bool = false) async throws -> CoreModelTransition {
        let payload: [String: Any] = [
            "model": modelOverlay,
            "defaults": defaults,
            "replace": replace,
        ]
        let body = try JSONSerialization.data(withJSONObject: payload)
        let (data, _) = try await request("v1/models/load", method: "POST", body: body, admin: true)
        return try decode(CoreModelTransition.self, from: data)
    }

    func unloadModel(id: String, force: Bool = true) async throws -> CoreModelTransition {
        let payload: [String: Any] = [
            "model": id,
            "force": force,
        ]
        let body = try JSONSerialization.data(withJSONObject: payload)
        let (data, _) = try await request("v1/models/unload", method: "POST", body: body, admin: true)
        return try decode(CoreModelTransition.self, from: data)
    }

    func setModelPinned(id: String, pinned: Bool) async throws {
        let payload: [String: Any] = [
            "model": id,
            "pinned": pinned,
        ]
        let body = try JSONSerialization.data(withJSONObject: payload)
        _ = try await request("v1/models/pin", method: "POST", body: body, admin: true)
    }

    func cancelRequest(id: String) async throws {
        let encoded = id.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? id
        _ = try await request("v1/requests/\(encoded)/cancel", method: "POST", body: Data("{}".utf8), admin: true)
    }

    func dashboardAvailable() async -> Bool {
        guard let (_, http) = try? await request("", method: "HEAD") else { return false }
        return http.mimeType == "text/html" && http.value(forHTTPHeaderField: "X-MIV-Dashboard") == "1"
    }

    func metrics() async throws -> [String: Double] {
        let (data, _) = try await request("metrics")
        return try Self.parseMetrics(data).total
    }

    typealias UsageCounters = [String: (requests: Double, output: Double)]
    typealias MetricsSnapshot = (total: [String: Double], perModel: UsageCounters)

    func metricsSnapshot() async throws -> MetricsSnapshot {
        let (data, _) = try await request("metrics")
        return try Self.parseMetrics(data)
    }

    private static func parseMetrics(_ data: Data) throws -> MetricsSnapshot {
        let text = String(decoding: data, as: UTF8.self)
        let total = aggregateMetrics(text)
        guard !total.isEmpty else { throw CoreFailure("服务未返回 MIV 性能指标。") }
        var models: UsageCounters = [:]
        for line in text.split(whereSeparator: \.isNewline) {
            let requests = line.hasPrefix("ninfer_metal_model_requests_total{")
            guard requests || line.hasPrefix("ninfer_metal_model_generated_tokens_total{"),
                  let label = line.range(of: "{model="),
                  let space = line.lastIndex(of: " "),
                  let count = Double(line[line.index(after: space)...]), count.isFinite else { continue }
            // The server emits the model label first and uses JSON-compatible escapes.
            let tail = line[label.upperBound...]
            var escaped = false
            guard tail.first == "\"" else { continue }
            for index in tail.indices.dropFirst() {
                if escaped { escaped = false; continue }
                if tail[index] == "\\" { escaped = true; continue }
                if tail[index] == "\"" {
                    guard let id = try? JSONDecoder().decode(String.self, from: Data(tail[...index].utf8)) else { break }
                    if requests { models[id, default: (0, 0)].requests = count }
                    else { models[id, default: (0, 0)].output = count }
                    break
                }
            }
        }
        return (total, models)
    }

    static func aggregateMetrics(_ text: String) -> [String: Double] {
        var result: [String: Double] = [:]
        for line in text.split(whereSeparator: \.isNewline) where line.hasPrefix("ninfer_metal_") {
            let fields = line.split(whereSeparator: \.isWhitespace)
            guard fields.count == 2, !fields[0].contains("{"),
                  let value = Double(fields[1]), value.isFinite else { continue }
            result[String(fields[0])] = value
        }
        return result
    }
}

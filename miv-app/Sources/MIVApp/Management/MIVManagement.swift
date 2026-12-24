import Darwin
import Foundation
import Metal

struct MIVManagementSettings: Codable, Equatable {
    // Server
    var autoStart = false
    var logLevel: String?
    var recordUsage = true
    var basePath = ""
    var maxAudioUploadSize = "100MB"
    var sseKeepaliveMode = "chunk"
    var serverAliases = ""

    // Network
    var httpProxy = ""
    var httpsProxy = ""
    var noProxy = ""
    var caBundle = ""

    // Performance — Scheduler
    var embeddingBatchSize = 32
    var chunkedPrefill = true
    var concurrentPriority = "balanced"
    var prefillPriority = "context"
    var prefillWorkspaceMode = "performance"

    // Performance — Memory & Lifecycle
    var memoryBudget: Double?
    var prefillMemoryGuard = true
    var memoryGuardTier = "balanced"
    var memoryGuardCustomCeilingGb: Double?
    var autoRestoreCooldownSeconds = 90
    var idleTimeoutSeconds: Int?

    // Performance — Cache
    var prefixEnabled: Bool?
    var hotCacheOnly = true
    var prefixBudget: Double?
    var hotCacheMaxSize = "4GB"
    var hotCacheElasticMaxSize = "auto"
    var ssdCacheDir = ""
    var ssdCacheMaxSize = "auto"
    var ssdCacheMode = "auto"
    var ssdCacheVolumes: [MIVSsdCacheVolume] = []
    var kvHotIdleDemoteSeconds = 900
    var kvColdTtlSeconds = 3600
    var kvColdTtlIncludePinned = false
    var initialCacheBlocks = ""

    // Integrations — Splash
    var splashPath = ""
    var splashKvFormat = "int8"
    var splashActivations = "bf16"
    var splashMaxMemoryGb = ""
    var splashSsdCacheGb = ""
    var splashMaxConcurrentRequests = ""
    var splashAnePrefill = false

    // Integrations — MarkItDown
    var markitdownEnabled = true
    var markitdownExposeModel = false
    var markitdownMaxFileSizeMb = 25
    var markitdownMaxFiles = 5
    var markitdownPdfEngine = "markitdown"

    // Integrations — Web Search
    var webSearchProvider = "ddgs"
    var webSearchAnySearchApiKey = ""
    var webSearchAnySearchBaseURL = "https://api.anysearch.com"
    var webSearchDdgsBackends = ["duckduckgo", "bing", "brave"]
    var webSearchBraveApiKey = ""
    var webSearchSearxngUrl = ""
    var webSearchMaxResults = 5
    var webSearchContentMode = "snippet"
    var webSearchContentTruncate = true
    var webSearchContentMaxChars = 20000

    // Integrations — MCP
    var mcpConfigPath = ""
    var mcpExposeTools = true

    // Updates
    var autoCheckUpdates = true
    var autoDownloadUpdates = false
    var autoNotifyUpdates = true
    var updateChannel = "stable"

    init() {}

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        autoStart = try c.decodeIfPresent(Bool.self, forKey: .autoStart) ?? false
        logLevel = try c.decodeIfPresent(String.self, forKey: .logLevel)
        recordUsage = try c.decodeIfPresent(Bool.self, forKey: .recordUsage) ?? true
        basePath = try c.decodeIfPresent(String.self, forKey: .basePath) ?? ""
        maxAudioUploadSize = try c.decodeIfPresent(String.self, forKey: .maxAudioUploadSize) ?? "100MB"
        sseKeepaliveMode = try c.decodeIfPresent(String.self, forKey: .sseKeepaliveMode) ?? "chunk"
        serverAliases = try c.decodeIfPresent(String.self, forKey: .serverAliases) ?? ""

        httpProxy = try c.decodeIfPresent(String.self, forKey: .httpProxy) ?? ""
        httpsProxy = try c.decodeIfPresent(String.self, forKey: .httpsProxy) ?? ""
        noProxy = try c.decodeIfPresent(String.self, forKey: .noProxy) ?? ""
        caBundle = try c.decodeIfPresent(String.self, forKey: .caBundle) ?? ""

        embeddingBatchSize = try c.decodeIfPresent(Int.self, forKey: .embeddingBatchSize) ?? 32
        chunkedPrefill = try c.decodeIfPresent(Bool.self, forKey: .chunkedPrefill) ?? true
        concurrentPriority = try c.decodeIfPresent(String.self, forKey: .concurrentPriority) ?? "balanced"
        prefillPriority = try c.decodeIfPresent(String.self, forKey: .prefillPriority) ?? "context"
        prefillWorkspaceMode = try c.decodeIfPresent(String.self, forKey: .prefillWorkspaceMode) ?? "performance"

        memoryBudget = try c.decodeIfPresent(Double.self, forKey: .memoryBudget)
        prefillMemoryGuard = try c.decodeIfPresent(Bool.self, forKey: .prefillMemoryGuard) ?? true
        memoryGuardTier = try c.decodeIfPresent(String.self, forKey: .memoryGuardTier) ?? "balanced"
        memoryGuardCustomCeilingGb = try c.decodeIfPresent(Double.self, forKey: .memoryGuardCustomCeilingGb)
        autoRestoreCooldownSeconds = max(0, try c.decodeIfPresent(Int.self, forKey: .autoRestoreCooldownSeconds) ?? 90)
        idleTimeoutSeconds = try c.decodeIfPresent(Int.self, forKey: .idleTimeoutSeconds)

        prefixEnabled = try c.decodeIfPresent(Bool.self, forKey: .prefixEnabled)
        hotCacheOnly = try c.decodeIfPresent(Bool.self, forKey: .hotCacheOnly) ?? true
        prefixBudget = try c.decodeIfPresent(Double.self, forKey: .prefixBudget)
        hotCacheMaxSize = try c.decodeIfPresent(String.self, forKey: .hotCacheMaxSize) ?? "4GB"
        hotCacheElasticMaxSize = try c.decodeIfPresent(String.self, forKey: .hotCacheElasticMaxSize) ?? "auto"
        ssdCacheDir = try c.decodeIfPresent(String.self, forKey: .ssdCacheDir) ?? ""
        ssdCacheMaxSize = try c.decodeIfPresent(String.self, forKey: .ssdCacheMaxSize) ?? "auto"
        ssdCacheMode = Self.normalizedSsdCacheMode(
            try c.decodeIfPresent(String.self, forKey: .ssdCacheMode) ?? "auto"
        )
        ssdCacheVolumes = try c.decodeIfPresent([MIVSsdCacheVolume].self, forKey: .ssdCacheVolumes) ?? []
        kvHotIdleDemoteSeconds = max(0, try c.decodeIfPresent(Int.self, forKey: .kvHotIdleDemoteSeconds) ?? 900)
        kvColdTtlSeconds = max(0, try c.decodeIfPresent(Int.self, forKey: .kvColdTtlSeconds) ?? 3600)
        kvColdTtlIncludePinned = try c.decodeIfPresent(Bool.self, forKey: .kvColdTtlIncludePinned) ?? false
        initialCacheBlocks = try c.decodeIfPresent(String.self, forKey: .initialCacheBlocks) ?? ""

        splashPath = try c.decodeIfPresent(String.self, forKey: .splashPath) ?? ""
        splashKvFormat = try c.decodeIfPresent(String.self, forKey: .splashKvFormat) ?? "int8"
        splashActivations = try c.decodeIfPresent(String.self, forKey: .splashActivations) ?? "bf16"
        splashMaxMemoryGb = try c.decodeIfPresent(String.self, forKey: .splashMaxMemoryGb) ?? ""
        splashSsdCacheGb = try c.decodeIfPresent(String.self, forKey: .splashSsdCacheGb) ?? ""
        splashMaxConcurrentRequests = try c.decodeIfPresent(String.self, forKey: .splashMaxConcurrentRequests) ?? ""
        splashAnePrefill = try c.decodeIfPresent(Bool.self, forKey: .splashAnePrefill) ?? false

        markitdownEnabled = try c.decodeIfPresent(Bool.self, forKey: .markitdownEnabled) ?? true
        markitdownExposeModel = try c.decodeIfPresent(Bool.self, forKey: .markitdownExposeModel) ?? false
        markitdownMaxFileSizeMb = try c.decodeIfPresent(Int.self, forKey: .markitdownMaxFileSizeMb) ?? 25
        markitdownMaxFiles = try c.decodeIfPresent(Int.self, forKey: .markitdownMaxFiles) ?? 5
        markitdownPdfEngine = try c.decodeIfPresent(String.self, forKey: .markitdownPdfEngine) ?? "markitdown"

        webSearchProvider = try c.decodeIfPresent(String.self, forKey: .webSearchProvider) ?? "ddgs"
        webSearchAnySearchApiKey = try c.decodeIfPresent(String.self, forKey: .webSearchAnySearchApiKey) ?? ""
        webSearchAnySearchBaseURL = try c.decodeIfPresent(String.self, forKey: .webSearchAnySearchBaseURL) ?? "https://api.anysearch.com"
        webSearchDdgsBackends = try c.decodeIfPresent([String].self, forKey: .webSearchDdgsBackends) ?? ["duckduckgo", "bing", "brave"]
        webSearchBraveApiKey = try c.decodeIfPresent(String.self, forKey: .webSearchBraveApiKey) ?? ""
        webSearchSearxngUrl = try c.decodeIfPresent(String.self, forKey: .webSearchSearxngUrl) ?? ""
        webSearchMaxResults = try c.decodeIfPresent(Int.self, forKey: .webSearchMaxResults) ?? 5
        webSearchContentMode = try c.decodeIfPresent(String.self, forKey: .webSearchContentMode) ?? "snippet"
        webSearchContentTruncate = try c.decodeIfPresent(Bool.self, forKey: .webSearchContentTruncate) ?? true
        webSearchContentMaxChars = try c.decodeIfPresent(Int.self, forKey: .webSearchContentMaxChars) ?? 20000

        mcpConfigPath = try c.decodeIfPresent(String.self, forKey: .mcpConfigPath) ?? ""
        mcpExposeTools = try c.decodeIfPresent(Bool.self, forKey: .mcpExposeTools) ?? true

        autoCheckUpdates = try c.decodeIfPresent(Bool.self, forKey: .autoCheckUpdates) ?? true
        autoDownloadUpdates = try c.decodeIfPresent(Bool.self, forKey: .autoDownloadUpdates) ?? false
        autoNotifyUpdates = try c.decodeIfPresent(Bool.self, forKey: .autoNotifyUpdates) ?? true
        updateChannel = try c.decodeIfPresent(String.self, forKey: .updateChannel) ?? "stable"
    }

    static func parseSizeMB(_ raw: String) -> Int? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        if trimmed.isEmpty { return nil }
        let cleaned: String
        let factor: Double
        if trimmed.hasSuffix("GIB") || trimmed.hasSuffix("GB") {
            cleaned = String(trimmed.dropLast(trimmed.hasSuffix("GIB") ? 3 : 2)); factor = 1024.0
        } else if trimmed.hasSuffix("MIB") || trimmed.hasSuffix("MB") {
            cleaned = String(trimmed.dropLast(trimmed.hasSuffix("MIB") ? 3 : 2)); factor = 1.0
        } else if trimmed.hasSuffix("M") {
            cleaned = String(trimmed.dropLast(1)); factor = 1.0
        } else if trimmed.hasSuffix("G") {
            cleaned = String(trimmed.dropLast(1)); factor = 1024.0
        } else {
            cleaned = trimmed; factor = 1.0
        }
        guard let v = Double(cleaned.trimmingCharacters(in: .whitespaces)), v.isFinite, v > 0 else { return nil }
        return max(1, Int((v * factor).rounded()))
    }

    static func parseAliases(_ raw: String) -> [String] {
        raw.components(separatedBy: CharacterSet.newlines.union(CharacterSet(charactersIn: ",")))
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty && $0 != "0.0.0.0" && $0 != "::" }
    }

    static func parseElasticMaxGB(_ raw: String) -> (valid: Bool, valueGB: Double?) {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let lower = trimmed.lowercased()
        if lower.isEmpty || lower == "auto" || lower == "-1" {
            return (true, nil)
        }
        if lower == "off" || lower == "0" {
            return (true, 0.0)
        }
        if let v = Double(trimmed), abs(v + 1.0) <= 1e-9 {
            return (true, nil)
        }
        guard let parsed = parseSizeGB(trimmed), parsed >= 0.0, parsed <= 256.0 else {
            return (false, nil)
        }
        return (true, parsed)
    }

    static func parseSizeGB(_ raw: String) -> Double? {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        if trimmed.isEmpty || trimmed == "AUTO" { return nil }
        if trimmed == "0" { return 0 }
        let cleaned: String
        let factor: Double
        if trimmed.hasSuffix("GIB") { cleaned = String(trimmed.dropLast(3)); factor = 1.0 }
        else if trimmed.hasSuffix("GB") { cleaned = String(trimmed.dropLast(2)); factor = 1.0 }
        else if trimmed.hasSuffix("G") { cleaned = String(trimmed.dropLast(1)); factor = 1.0 }
        else if trimmed.hasSuffix("MIB") { cleaned = String(trimmed.dropLast(3)); factor = 1.0 / 1024.0 }
        else if trimmed.hasSuffix("MB") { cleaned = String(trimmed.dropLast(2)); factor = 1.0 / 1024.0 }
        else { cleaned = trimmed; factor = 1.0 }
        guard let v = Double(cleaned.trimmingCharacters(in: .whitespaces)), v.isFinite, v >= 0 else { return nil }
        return v * factor
    }
}

struct MIVMemoryCeilingEstimate: Equatable {
    let staticCeilingGB: Double
    let effectiveCapGB: Double
    let softRatio: Double
    let hardRatio: Double
}

enum WiredLimitApplyOutcome: Equatable {
    case applied(actualMB: Int)
    case cancelled
}

struct MIVSubKey: Codable, Identifiable, Equatable {
    var id = UUID()
    var name: String
    var key: String
    var created = Date()
}

struct MIVAccess: Codable, Equatable {
    var master = ""
    var mode = "inherit"
    var keys: [MIVSubKey] = []
}

enum MIVManagement {
    static var defaultRoot: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("MIV", isDirectory: true)
    }

    static var root: URL {
        let custom = settings.basePath.trimmingCharacters(in: .whitespacesAndNewlines)
        if !custom.isEmpty {
            return URL(fileURLWithPath: (custom as NSString).expandingTildeInPath, isDirectory: true)
        }
        return defaultRoot
    }

    static var logsDirectory: URL {
        root.appendingPathComponent("logs", isDirectory: true)
    }

    static var currentLogFile: URL {
        logsDirectory.appendingPathComponent("server.log")
    }

    static var settings: MIVManagementSettings {
        get {
            guard let data = UserDefaults.standard.data(forKey: "management") else { return .init() }
            return (try? JSONDecoder().decode(MIVManagementSettings.self, from: data)) ?? .init()
        }
        set { UserDefaults.standard.set(try? JSONEncoder().encode(newValue), forKey: "management") }
    }

    static var physicalMemoryGB: Double {
        Double(ProcessInfo.processInfo.physicalMemory) / Double(1 << 30)
    }

    static func currentWiredLimitMB() -> Int? {
        var limitMB: Int64 = 0
        var size = MemoryLayout<Int64>.size
        if sysctlbyname("iogpu.wired_limit_mb", &limitMB, &size, nil, 0) == 0, limitMB > 0 {
            return Int(limitMB)
        }
        return nil
    }

    static func metalRecommendedMaxWorkingSetGB() -> Double {
        if let limitMB = currentWiredLimitMB() {
            return Double(limitMB) / 1024.0
        }
        if let ws = MTLCreateSystemDefaultDevice()?.recommendedMaxWorkingSetSize, ws > 0 {
            return Double(ws) / Double(1 << 30)
        }
        let total = physicalMemoryGB
        return total >= 64 ? total * 0.75 : max(4.0, total - 8.0)
    }

    static func resolvedMemoryBudgetGB(for s: MIVManagementSettings) -> Double? {
        if let explicit = s.memoryBudget, explicit > 0 { return explicit }
        return nil
    }

    static func estimatedMemoryCeiling(
        for s: MIVManagementSettings,
        totalGB: Double = physicalMemoryGB,
        metalCapGB: Double = metalRecommendedMaxWorkingSetGB()
    ) -> MIVMemoryCeilingEstimate {
        let safeTotal = max(0.0, totalGB)
        let tier = ["safe", "balanced", "aggressive", "custom"].contains(s.memoryGuardTier)
            ? s.memoryGuardTier
            : "balanced"
        let aggressiveReserve = min(safeTotal / 2.0, min(12.0, max(1.5, safeTotal * (3.0 / 128.0))))
        let balancedReserve = min(
            safeTotal / 2.0,
            max(min(13.0, max(3.0, safeTotal * 0.08)), safeTotal * 0.05)
        )
        let safeReserve = min(safeTotal / 2.0, min(32.0, max(6.0, safeTotal * 0.20)))
        let customMinReserve = min(safeTotal / 2.0, max(2.0, aggressiveReserve))

        let staticCeiling: Double
        let softRatio: Double
        let hardRatio: Double
        switch tier {
        case "safe":
            staticCeiling = max(0.0, safeTotal - safeReserve)
            softRatio = 0.85
            hardRatio = 0.95
        case "aggressive":
            staticCeiling = max(0.0, safeTotal - aggressiveReserve)
            softRatio = 0.93
            hardRatio = 0.97
        case "custom":
            let fallbackBalanced = max(0.0, safeTotal - balancedReserve)
            let raw = (s.memoryGuardCustomCeilingGb ?? 0) > 0
                ? s.memoryGuardCustomCeilingGb!
                : fallbackBalanced
            staticCeiling = min(raw, max(0.0, safeTotal - customMinReserve))
            softRatio = 0.92
            hardRatio = 0.97
        default: // "balanced"
            staticCeiling = max(0.0, safeTotal - balancedReserve)
            softRatio = 0.90
            hardRatio = 0.96
        }
        var effectiveCap = metalCapGB > 0 ? min(staticCeiling, metalCapGB) : staticCeiling
        if let explicit = s.memoryBudget, explicit > 0 {
            effectiveCap = min(effectiveCap, explicit)
        }
        return MIVMemoryCeilingEstimate(
            staticCeilingGB: staticCeiling,
            effectiveCapGB: effectiveCap,
            softRatio: softRatio,
            hardRatio: hardRatio
        )
    }

    static func wiredLimitRecommendationMB(
        for s: MIVManagementSettings,
        totalGB: Double = physicalMemoryGB,
        metalCapGB: Double = metalRecommendedMaxWorkingSetGB()
    ) -> (staticCeilingGB: Double, metalCapGB: Double, targetMB: Int)? {
        guard s.prefillMemoryGuard, metalCapGB > 0 else { return nil }
        let est = estimatedMemoryCeiling(for: s, totalGB: totalGB, metalCapGB: metalCapGB)
        guard est.staticCeilingGB > metalCapGB + 0.5 else { return nil }
        // User confirmed no extra 5% deduction: 3-Ceiling tiers already embed OS reserve + dynamic headroom.
        let targetMB = Int(ceil(est.staticCeilingGB * 1024.0))
        return (est.staticCeilingGB, metalCapGB, max(1, targetMB))
    }

    static func deepseekV41WiredLimitRecommendationMB(
        totalGB: Double = physicalMemoryGB,
        metalCapGB: Double = metalRecommendedMaxWorkingSetGB()
    ) -> (recommendedGB: Double, currentCapGB: Double, targetMB: Int)? {
        guard totalGB >= 240.0 && totalGB <= 264.0 else { return nil }
        guard metalCapGB > 0.0 && metalCapGB < 249.5 else { return nil }
        return (250.0, metalCapGB, 256000)
    }

    static func buildWiredLimitAdminAppleScript(targetMB: Int) -> String {
        let clamped = max(0, targetMB)
        return "do shell script \"/usr/sbin/sysctl -w iogpu.wired_limit_mb=\(clamped)\" with administrator privileges"
    }

    static func applyWiredLimitWithAdminPrivileges(targetMB: Int) async throws -> WiredLimitApplyOutcome {
        guard targetMB > 0 else {
            throw CoreFailure("无效的 Metal 联动内存上限值。")
        }
        let maxHostMB = Int(ceil(physicalMemoryGB * 1024.0))
        let effectiveTargetMB = maxHostMB > 0 ? min(targetMB, maxHostMB) : targetMB
        let script = buildWiredLimitAdminAppleScript(targetMB: effectiveTargetMB)

        return try await withCheckedThrowingContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                let proc = Process()
                proc.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
                proc.arguments = ["-e", script]
                let errPipe = Pipe()
                proc.standardOutput = FileHandle.nullDevice
                proc.standardError = errPipe

                do {
                    try proc.run()
                    let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
                    proc.waitUntilExit()
                    if proc.terminationStatus == 0 {
                        let actualMB = currentWiredLimitMB() ?? effectiveTargetMB
                        continuation.resume(returning: .applied(actualMB: actualMB))
                        return
                    }
                    let errMsg = (String(data: errData, encoding: .utf8) ?? "")
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    if errMsg.contains("-128")
                        || errMsg.localizedCaseInsensitiveContains("User canceled")
                        || errMsg.contains("用户已取消") {
                        continuation.resume(returning: .cancelled)
                        return
                    }
                    continuation.resume(throwing: CoreFailure(
                        errMsg.isEmpty ? "sysctl 执行失败（退出码 \(proc.terminationStatus)）" : errMsg
                    ))
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    static func workerEnvironment() -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        let s = settings
        for (name, value) in [("HTTP_PROXY", s.httpProxy), ("HTTPS_PROXY", s.httpsProxy), ("NO_PROXY", s.noProxy)] where !value.isEmpty {
            env[name] = value; env[name.lowercased()] = value
        }
        if !s.caBundle.isEmpty {
            env["SSL_CERT_FILE"] = s.caBundle; env["REQUESTS_CA_BUNDLE"] = s.caBundle
            env["CURL_CA_BUNDLE"] = s.caBundle
        }
        return env
    }

    static func launchArguments() -> [String] {
        launchArguments(for: settings)
    }

    static func launchArguments(for s: MIVManagementSettings) -> [String] {
        var args: [String] = []
        if let budget = resolvedMemoryBudgetGB(for: s) {
            args += ["--memory-budget-gb", String(format: "%.2f", budget)]
        }
        args += ["--memory-guard", s.prefillMemoryGuard ? "on" : "off"]
        if s.prefillMemoryGuard {
            let tier = ["safe", "balanced", "aggressive", "custom"].contains(s.memoryGuardTier)
                ? s.memoryGuardTier
                : "balanced"
            args += ["--memory-guard-tier", tier]
            if tier == "custom", let custom = s.memoryGuardCustomCeilingGb, custom > 0 {
                args += ["--memory-guard-custom-ceiling-gb", String(format: "%.2f", custom)]
            }
            args += ["--auto-restore-cooldown-seconds", String(max(0, s.autoRestoreCooldownSeconds))]
        }
        let effectiveHotBudget: Double? = (s.prefixEnabled == false)
            ? 0.0
            : (s.prefixBudget ?? MIVManagementSettings.parseSizeGB(s.hotCacheMaxSize))
        if let budget = effectiveHotBudget {
            if budget <= 0 {
                args += [
                    "--rolling-prefix-cache", "off",
                    "--prefix-cache-gb", "0",
                    "--prefix-cache-elastic-max-gb", "0",
                ]
            } else {
                args += [
                    "--rolling-prefix-cache", "on",
                    "--prefix-cache-gb", String(format: "%.2f", budget),
                ]
                let elastic = MIVManagementSettings.parseElasticMaxGB(s.hotCacheElasticMaxSize)
                if elastic.valid, let capGB = elastic.valueGB {
                    if capGB <= 0 {
                        args += ["--prefix-cache-elastic-max-gb", "0"]
                    } else {
                        args += ["--prefix-cache-elastic-max-gb", String(format: "%.2f", capGB)]
                    }
                } else {
                    args += ["--prefix-cache-elastic-max-gb", "auto"]
                }
            }
        } else if let enabled = s.prefixEnabled {
            args += ["--rolling-prefix-cache", enabled ? "on" : "off"]
        }
        let sse = ["chunk", "comment", "off"].contains(s.sseKeepaliveMode) ? s.sseKeepaliveMode : "chunk"
        args += ["--sse-keepalive-mode", sse]
        if let audioMB = MIVManagementSettings.parseSizeMB(s.maxAudioUploadSize) {
            args += ["--max-audio-upload-mb", String(audioMB)]
        }
        let aliases = MIVManagementSettings.parseAliases(s.serverAliases)
        if !aliases.isEmpty {
            args += ["--server-aliases", aliases.joined(separator: ",")]
        }
        args += ["--chunked-prefill", s.chunkedPrefill ? "on" : "off"]
        let prio = ["prefill", "balanced", "decode"].contains(s.concurrentPriority) ? s.concurrentPriority : "balanced"
        args += ["--concurrent-priority", prio]
        let longPrompt = ["context", "speed"].contains(s.prefillPriority) ? s.prefillPriority : "context"
        args += ["--long-prompt-handling", longPrompt]
        let workspaceMode = ["performance", "balanced", "memory"].contains(s.prefillWorkspaceMode)
            ? s.prefillWorkspaceMode
            : "performance"
        args += ["--prefill-workspace-mode", workspaceMode]
        if let idle = s.idleTimeoutSeconds, idle >= 60 {
            args += ["--idle-timeout", String(idle)]
        }
        if let blocks = Int(s.initialCacheBlocks.trimmingCharacters(in: .whitespacesAndNewlines)), blocks > 0 {
            args += ["--initial-cache-blocks", String(blocks)]
        }
        if s.embeddingBatchSize > 0 {
            args += ["--embedding-batch-size", String(s.embeddingBatchSize)]
        }
        let ssdMode = MIVManagementSettings.normalizedSsdCacheMode(s.ssdCacheMode)
        args += [
            "--ssd-cache-mode", ssdMode,
            "--kv-hot-idle-demote-seconds", String(max(0, s.kvHotIdleDemoteSeconds)),
            "--kv-cold-ttl-seconds", String(max(0, s.kvColdTtlSeconds)),
            s.kvColdTtlIncludePinned ? "--kv-cold-ttl-include-pinned" : "--no-kv-cold-ttl-include-pinned",
        ]
        if ssdMode != "off", let volsJSON = encodeSsdCacheVolumesJSON(s.ssdCacheVolumes) {
            args += ["--ssd-cache-volumes-json", volsJSON]
        }
        return args
    }

    static func recommendedAutoSsdGB(availableBytes: Int64, isInternal: Bool) -> Double {
        let gib = Double(1 << 30)
        let availGB = max(0.0, Double(availableBytes) / gib)
        let headroom = isInternal ? 32.0 : 16.0
        let ratio = isInternal ? 0.15 : 0.25
        let cap = isInternal ? 128.0 : 512.0
        let raw = min(max(0.0, min(availGB * ratio, max(0.0, availGB - headroom))), cap)
        if raw >= 2.0 {
            return floor(raw)
        }
        return max(0.0, floor(raw * 10.0) / 10.0)
    }

    static func mountPoint(for path: String, homePath: String = NSHomeDirectory()) -> String {
        let trimmed = (path as NSString).expandingTildeInPath.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("/Volumes/") {
            let comps = (trimmed as NSString).pathComponents
            if comps.count >= 3 {
                return "/Volumes/\(comps[2])"
            }
        }
        let parentURL = URL(fileURLWithPath: trimmed).deletingLastPathComponent()
        if let values = try? parentURL.resourceValues(forKeys: [.volumeURLKey]),
           let volURL = values.volume {
            return volURL.path
        }
        _ = homePath
        return "/"
    }

    static func isVolumeMounted(_ path: String) -> Bool {
        let expanded = (path as NSString).expandingTildeInPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !expanded.isEmpty else { return false }
        if expanded.hasPrefix("/Volumes/") {
            let comps = (expanded as NSString).pathComponents
            guard comps.count >= 3 else { return false }
            let mountPath = "/Volumes/\(comps[2])"
            let mounted = FileManager.default.mountedVolumeURLs(
                includingResourceValuesForKeys: nil,
                options: [.skipHiddenVolumes]
            ) ?? []
            return mounted.contains { $0.standardizedFileURL.path == mountPath }
        }
        return true
    }

    static func detectLocalVolumes(homePath: String = NSHomeDirectory()) -> [MIVDetectedVolume] {
        var out: [MIVDetectedVolume] = []
        var seenMounts = Set<String>()
        let fm = FileManager.default

        let internalCache = ((homePath as NSString).appendingPathComponent("Library/Caches/miv/kvmem"))
        let rootURL = URL(fileURLWithPath: "/")
        let rootKeys: Set<URLResourceKey> = [
            .volumeNameKey,
            .volumeTotalCapacityKey,
            .volumeAvailableCapacityForImportantUsageKey,
            .volumeAvailableCapacityKey,
        ]
        if let vals = try? rootURL.resourceValues(forKeys: rootKeys) {
            let total = Int64(vals.volumeTotalCapacity ?? 0)
            let avail = vals.volumeAvailableCapacityForImportantUsage ?? Int64(vals.volumeAvailableCapacity ?? 0)
            let name = vals.volumeName ?? "Macintosh HD"
            seenMounts.insert("/")
            out.append(MIVDetectedVolume(
                id: "/",
                name: name,
                mountPoint: "/",
                defaultCachePath: internalCache,
                isInternal: true,
                mounted: true,
                writable: true,
                totalBytes: total,
                availableBytes: max(0, avail),
                recommendedAutoGB: recommendedAutoSsdGB(availableBytes: max(0, avail), isInternal: true)
            ))
        }

        let keys: [URLResourceKey] = [
            .volumeNameKey,
            .volumeIsInternalKey,
            .volumeIsLocalKey,
            .volumeIsReadOnlyKey,
            .volumeTotalCapacityKey,
            .volumeAvailableCapacityForImportantUsageKey,
            .volumeAvailableCapacityKey,
        ]
        let mounted = fm.mountedVolumeURLs(includingResourceValuesForKeys: keys, options: [.skipHiddenVolumes]) ?? []
        for url in mounted {
            let mount = url.standardizedFileURL.path
            guard mount != "/", !seenMounts.contains(mount), !mount.hasPrefix("/System/") else { continue }
            guard let vals = try? url.resourceValues(forKeys: Set(keys)) else { continue }
            let isLocal = vals.volumeIsLocal ?? true
            let isReadOnly = vals.volumeIsReadOnly ?? false
            guard isLocal, !isReadOnly else { continue }
            let total = Int64(vals.volumeTotalCapacity ?? 0)
            guard total > 0 else { continue }
            let avail = vals.volumeAvailableCapacityForImportantUsage ?? Int64(vals.volumeAvailableCapacity ?? 0)
            let isInternal = vals.volumeIsInternal ?? false
            let name = vals.volumeName ?? URL(fileURLWithPath: mount).lastPathComponent
            seenMounts.insert(mount)
            out.append(MIVDetectedVolume(
                id: mount,
                name: name,
                mountPoint: mount,
                defaultCachePath: (mount as NSString).appendingPathComponent(".miv-kvmem"),
                isInternal: isInternal,
                mounted: true,
                writable: true,
                totalBytes: total,
                availableBytes: max(0, avail),
                recommendedAutoGB: recommendedAutoSsdGB(availableBytes: max(0, avail), isInternal: isInternal)
            ))
        }
        return out
    }

    static func effectiveSsdPoolTotalGB(
        for s: MIVManagementSettings,
        detected: [MIVDetectedVolume]? = nil
    ) -> Double? {
        let mode = MIVManagementSettings.normalizedSsdCacheMode(s.ssdCacheMode)
        if mode == "off" {
            return nil
        }
        let volumes = detected ?? detectLocalVolumes()
        if s.ssdCacheVolumes.isEmpty {
            if mode == "auto" {
                let sum = volumes.filter { $0.mounted && $0.writable }.reduce(0.0) { $0 + $1.recommendedAutoGB }
                return sum > 0 ? sum : nil
            }
            if let legacy = MIVManagementSettings.parseSizeGB(s.ssdCacheMaxSize), legacy > 0 {
                return legacy
            }
            return 0.0
        }
        var total = 0.0
        for vol in s.ssdCacheVolumes {
            guard vol.enabled, isVolumeMounted(vol.path) else { continue }
            if let cap = vol.maxGB, cap >= 0 {
                total += cap
            } else if mode == "auto" {
                let mp = mountPoint(for: vol.path)
                if let match = volumes.first(where: { $0.mountPoint == mp }) {
                    total += match.recommendedAutoGB
                } else {
                    let isInternal = !vol.path.hasPrefix("/Volumes/")
                    if let attrs = try? FileManager.default.attributesOfFileSystem(forPath: "/"),
                       let freeNum = attrs[.systemFreeSize] as? NSNumber {
                        total += recommendedAutoSsdGB(availableBytes: freeNum.int64Value, isInternal: isInternal)
                    }
                }
            }
        }
        return total
    }

    static func encodeSsdCacheVolumesJSON(_ volumes: [MIVSsdCacheVolume]) -> String? {
        guard !volumes.isEmpty else { return nil }
        struct Payload: Encodable {
            let path: String
            let priority: Int
            let enabled: Bool
            let max_gb: Double?
        }
        let items = volumes.enumerated().compactMap { idx, vol -> Payload? in
            let trimmed = vol.path.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return nil }
            let cap = (vol.maxGB != nil && vol.maxGB! >= 0) ? vol.maxGB : nil
            return Payload(path: trimmed, priority: idx, enabled: vol.enabled, max_gb: cap)
        }
        guard !items.isEmpty,
              let data = try? JSONEncoder().encode(items),
              let str = String(data: data, encoding: .utf8) else {
            return nil
        }
        return str
    }

    static func detectedServerAliases(bindHost: String) -> [String] {
        var seen = Set<String>()
        var out: [String] = []
        func add(_ v: String) {
            guard !v.isEmpty, v != "0.0.0.0", v != "::", seen.insert(v).inserted else { return }
            out.append(v)
        }
        if bindHost == "127.0.0.1" || bindHost == "localhost" || bindHost == "0.0.0.0" || bindHost == "::" || bindHost.isEmpty {
            add("localhost")
            add("127.0.0.1")
        } else {
            add(bindHost)
        }
        let hostName = ProcessInfo.processInfo.hostName
        if !hostName.isEmpty {
            add(hostName)
            if !hostName.contains(".") { add(hostName + ".local") }
        }
        if bindHost == "0.0.0.0" || bindHost == "::" {
            var ifaddr: UnsafeMutablePointer<ifaddrs>?
            if getifaddrs(&ifaddr) == 0, let first = ifaddr {
                defer { freeifaddrs(first) }
                var cur: UnsafeMutablePointer<ifaddrs>? = first
                while let p = cur {
                    defer { cur = p.pointee.ifa_next }
                    guard let sa = p.pointee.ifa_addr, sa.pointee.sa_family == UInt8(AF_INET) else { continue }
                    var buf = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
                    var addr = sa.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { $0.pointee.sin_addr }
                    if inet_ntop(AF_INET, &addr, &buf, socklen_t(INET_ADDRSTRLEN)) != nil {
                        let ip = String(cString: buf)
                        if !ip.hasPrefix("127.") && !ip.hasPrefix("169.254.") { add(ip) }
                    }
                }
            }
        }
        return out
    }

    static var logLevelURL: URL { root.appendingPathComponent("log-level") }

    static func applyLogLevel(_ level: String?) throws {
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        try (level ?? "INFO").uppercased().write(to: logLevelURL, atomically: true, encoding: .utf8)
    }

    static var securityURL: URL { root.appendingPathComponent("access.json") }

    static func access(at url: URL = securityURL) throws -> MIVAccess {
        guard FileManager.default.fileExists(atPath: url.path) else { return .init() }
        return try JSONDecoder().decode(MIVAccess.self, from: Data(contentsOf: url))
    }

    static func write(_ access: MIVAccess, at url: URL = securityURL) throws {
        if access.mode == "required" && access.master.isEmpty && access.keys.isEmpty {
            throw CoreFailure("请先设置主密钥或创建子密钥。")
        }
        let keys = ([access.master] + access.keys.map(\.key)).filter { !$0.isEmpty }
        guard Set(keys).count == keys.count, keys.allSatisfy({ k in
            k.count >= 4 && k.utf8.allSatisfy { (33...126).contains($0) }
        }) else { throw CoreFailure("密钥须为至少 4 位的可打印 ASCII 字符，不能重复或含空格。") }
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        let data = try JSONEncoder().encode(access)
        let tmp = url.deletingLastPathComponent().appendingPathComponent(".access-" + UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: tmp) }
        guard FileManager.default.createFile(atPath: tmp.path, contents: data, attributes: [.posixPermissions: 0o600]) else {
            throw CoreFailure("无法写入本机密钥文件。")
        }
        guard rename(tmp.path, url.path) == 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
    }

    static func localMasterKey() -> String { (try? access().master) ?? "" }

    static func generateKey() -> String {
        "sk-miv-" + UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
    }
}

extension CoreService {
    func managementEnvironment(for settings: CoreSettings) throws -> [String: String] {
        var env = MIVManagement.workerEnvironment()
        if !FileManager.default.fileExists(atPath: MIVManagement.securityURL.path) { try MIVManagement.write(.init()) }
        _ = try MIVManagement.access()
        try MIVManagement.applyLogLevel(MIVManagement.settings.logLevel)
        env["MIV_LOG_LEVEL_FILE"] = MIVManagement.logLevelURL.path
        env["MIV_ACCESS_FILE"] = MIVManagement.securityURL.path
        return env
    }
}


struct MIVSsdCacheVolume: Codable, Equatable, Hashable, Identifiable {
    var path: String
    var priority: Int = 0
    var enabled: Bool = true
    var maxGB: Double? = nil
    var label: String? = nil

    var id: String { path }

    init(
        path: String,
        priority: Int = 0,
        enabled: Bool = true,
        maxGB: Double? = nil,
        label: String? = nil
    ) {
        self.path = path
        self.priority = priority
        self.enabled = enabled
        self.maxGB = maxGB
        self.label = label
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        path = try c.decode(String.self, forKey: .path)
        priority = try c.decodeIfPresent(Int.self, forKey: .priority) ?? 0
        enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled) ?? true
        maxGB = try c.decodeIfPresent(Double.self, forKey: .maxGB)
        label = try c.decodeIfPresent(String.self, forKey: .label)
    }
}

struct MIVDetectedVolume: Identifiable, Equatable, Hashable {
    let id: String
    let name: String
    let mountPoint: String
    let defaultCachePath: String
    let isInternal: Bool
    let mounted: Bool
    let writable: Bool
    let totalBytes: Int64
    let availableBytes: Int64
    let recommendedAutoGB: Double
}

extension MIVManagementSettings {
    static func normalizedSsdCacheMode(_ raw: String) -> String {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "manual":
            return "manual"
        case "off", "disabled", "none":
            return "off"
        default:
            return "auto"
        }
    }
}

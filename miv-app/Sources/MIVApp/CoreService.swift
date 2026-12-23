import Combine
import Darwin
import Foundation

@MainActor
final class CoreService: ObservableObject {
    @Published private(set) var settings: CoreSettings
    @Published private(set) var health: CoreHealth?
    @Published private(set) var models: [CoreModel] = []
    @Published private(set) var yieldedModels: [CoreYieldedModel] = []
    @Published private(set) var metrics: [String: Double] = [:]
    @Published private(set) var healthError: String?
    @Published private(set) var modelsError: String?
    @Published private(set) var metricsError: String?
    @Published private(set) var serviceMessage: String?
    @Published private(set) var isRunning = false
    @Published private(set) var isStopping = false
    @Published private(set) var isRefreshing = false
    @Published private(set) var dashboardAvailable = false
    @Published private(set) var outputRate: Double?
    @Published private(set) var modelUsageCounters: CoreConnection.UsageCounters = [:]
    @Published private(set) var logText = ""
    @Published private(set) var logRevision = 0
    @Published private(set) var serverStartedAt: Date?
    @Published private(set) var hasBoundListener = false
    @Published private(set) var modelTransitions: [String: CoreModelTransition] = [:]
    @Published var modelTransitionNotice: String?
    private(set) var apiKey = ""

    @Published var hfDiscoveryEnabled: Bool
    @Published var hfCacheModels: [HFCachedModel] = []
    @Published var fallbackPolicy: MIVFallbackPolicy
    private(set) var runningRoutingFile: URL?
    @Published var modelLibrary: [MIVLibraryModel]
    @Published var globalGeneration: [String:String]
    @Published var configuredModels: [MIVConfiguredModel] = []
    @Published var scannedModelPaths: [String] = []
    @Published var modelMetadata: [String: MIVModelMetadata] = [:]
    @Published var activeRepacks: [String: MIVRepackProgress] = [:]
    @Published var libraryError: String?
    @Published var isChangingModels = false
    var libraryRevision = 0
    let auxService = AuxServiceController()
    private var runningModelOverlay: URL?
    let defaults: UserDefaults
    private let explicitExecutable: URL?
    private var process: Process?
    private var backgroundActivity: NSObjectProtocol?
    private var outputTail: ManagedOutputTail?
    private var sessionAdminToken: String?
    private var pendingLocalTransitions: [String: CoreModelTransition] = [:]
    private var stderrTransitions: [String: CoreModelTransition] = [:]
    private var serverTransitions: [String: CoreModelTransition] = [:]
    private var reportedTransitionErrors: Set<String> = []
    private var fastPollTask: Task<Void, Never>?
    private var auxWarmupTask: Task<Void, Never>?
    private var generation = 0
    private var inFlightRefresh: (version: Int, task: Task<Void, Never>)?
    private var lastSample: (time: TimeInterval, tokens: Double)?
    private static let defaultsKey = "coreSettings"
    static let kvmemAutoMigrationKey = "kvmemDiskGbMigratedToSharedPoolAutoV1"

    static func migrateLegacyKvMemDiskGbToAuto(_ models: [MIVLibraryModel], defaults: UserDefaults) -> [MIVLibraryModel] {
        guard !defaults.bool(forKey: kvmemAutoMigrationKey) else { return models }
        func isAutoKvMem(_ raw: String) -> Bool {
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty || trimmed.lowercased() == "auto" { return true }
            if let v = Double(trimmed), abs(v + 1.0) <= 1e-9 { return true }
            return false
        }

        var updatedModels = models
        var changedModels = false
        for idx in updatedModels.indices {
            if let raw = updatedModels[idx].engine["kvmem_disk_gb"], !isAutoKvMem(raw) {
                updatedModels[idx].engine["kvmem_disk_gb"] = "-1"
                changedModels = true
            }
            for pIdx in updatedModels[idx].modelProfiles.indices {
                if let raw = updatedModels[idx].modelProfiles[pIdx].engine["kvmem_disk_gb"], !isAutoKvMem(raw) {
                    updatedModels[idx].modelProfiles[pIdx].engine["kvmem_disk_gb"] = "-1"
                    changedModels = true
                }
            }
        }
        if changedModels, let encoded = try? JSONEncoder().encode(updatedModels) {
            defaults.set(encoded, forKey: "modelLibrary")
        }

        if let presetData = defaults.data(forKey: MIVModelPresetStore.defaultsKey),
           var globalPresets = try? JSONDecoder().decode([MIVCustomConfigPreset].self, from: presetData) {
            var changedPresets = false
            for idx in globalPresets.indices {
                if let raw = globalPresets[idx].engine["kvmem_disk_gb"], !isAutoKvMem(raw) {
                    globalPresets[idx].engine["kvmem_disk_gb"] = "-1"
                    changedPresets = true
                }
            }
            if changedPresets, let encodedPresets = try? JSONEncoder().encode(globalPresets) {
                defaults.set(encodedPresets, forKey: MIVModelPresetStore.defaultsKey)
            }
        }

        defaults.set(true, forKey: kvmemAutoMigrationKey)
        return updatedModels
    }

    init(defaults: UserDefaults = .standard, executable: URL? = nil) {
        self.defaults = defaults
        hfDiscoveryEnabled = defaults.object(forKey: "hfCacheDiscovery") as? Bool ?? true
        fallbackPolicy = defaults.data(forKey: "modelFallbackPolicy").flatMap {
            try? JSONDecoder().decode(MIVFallbackPolicy.self, from: $0)
        } ?? MIVFallbackPolicy()
        self.explicitExecutable = executable
        self.globalGeneration = defaults.dictionary(forKey: "globalGeneration") as? [String:String] ?? [:]
        let loadedModels = defaults.data(forKey: "modelLibrary").flatMap {
            try? JSONDecoder().decode([MIVLibraryModel].self, from: $0).map(\.migratingLegacyANE)
        } ?? []
        self.modelLibrary = Self.migrateLegacyKvMemDiskGbToAuto(loadedModels, defaults: defaults)
        settings = defaults.data(forKey: Self.defaultsKey)
            .flatMap { try? JSONDecoder().decode(CoreSettings.self, from: $0) } ?? CoreSettings()
        auxService.onCoreSync = { [weak self] reg in
            await self?.pushAuxRegistrationToCore(reg)
        }
    }

    var browserURL: URL? { try? settings.baseURL() }

    var coreExecutable: URL? {
        if let explicitExecutable { return explicitExecutable }
        let fm = FileManager.default
        let urls = [Bundle.main.resourceURL?.appendingPathComponent("Core/bin/ninfer-metal-serve"),
                    fm.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/MIV/Providers/io.ninfer.metal/current/bin/ninfer-metal-serve")]
        return urls.compactMap { $0 }.first { fm.isExecutableFile(atPath: $0.path) }
    }

    var effectiveConfigURL: URL? {
        guard settings.mode == .managed else { return nil }
        if !settings.configPath.isEmpty {
            return URL(fileURLWithPath: (settings.configPath as NSString).expandingTildeInPath)
        }
        let fm = FileManager.default
        let urls = [fm.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support/MIV/ninfer-metal.toml"),
                    coreExecutable?.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("config/ninfer-metal.toml")]
        return urls.compactMap { $0 }.first { fm.isReadableFile(atPath: $0.path) }
    }

    func apply(_ newSettings: CoreSettings, apiKey newKey: String) throws {
        guard process == nil || newSettings == settings else { throw CoreFailure("请先停止托管服务，再更改启动或连接设置。") }
        _ = try newSettings.baseURL()
        if newSettings.mode == .managed { _ = try newSettings.launchArguments() }
        guard newKey.rangeOfCharacter(from: .controlCharacters) == nil else { throw CoreFailure("API 密钥包含无效字符。") }
        let stored = try JSONEncoder().encode(newSettings)
        if settings != newSettings || apiKey != newKey {
            invalidateSnapshot()
            serviceMessage = nil
        }
        settings = newSettings
        apiKey = newKey
        defaults.set(stored, forKey: Self.defaultsKey)
    }

    private func invalidateSnapshot(preservePendingTransitions: Bool = false) {
        generation += 1
        inFlightRefresh?.task.cancel()
        inFlightRefresh = nil
        health = nil
        models = []
        yieldedModels = []
        metrics = [:]
        modelUsageCounters = [:]
        healthError = nil
        modelsError = nil
        metricsError = nil
        lastSample = nil
        outputRate = nil
        dashboardAvailable = false
        isRefreshing = false
        stderrTransitions = [:]
        serverTransitions = [:]
        if !preservePendingTransitions {
            pendingLocalTransitions = [:]
            reportedTransitionErrors = []
        }
        recomputeModelTransitions()
    }

    func adminConnection() throws -> CoreConnection {
        guard let base = browserURL else { throw CoreFailure("服务地址无效。") }
        let key = settings.mode == .managed && apiKey.isEmpty ? MIVManagement.localMasterKey() : apiKey
        return CoreConnection(base: base, key: key, adminToken: sessionAdminToken ?? "")
    }

    func clearNotices() {
        modelTransitionNotice = nil
        serviceMessage = nil
    }

    func setPendingTransition(_ transition: CoreModelTransition) {
        let prefix = transition.id + "\0"
        reportedTransitionErrors = reportedTransitionErrors.filter { !$0.hasPrefix(prefix) }
        if serverTransitions[transition.id]?.isFailed == true {
            serverTransitions.removeValue(forKey: transition.id)
        }
        if stderrTransitions[transition.id]?.isFailed == true {
            stderrTransitions.removeValue(forKey: transition.id)
        }
        modelTransitionNotice = nil
        serviceMessage = nil
        pendingLocalTransitions[transition.id] = transition
        recomputeModelTransitions()
        ensureFastTransitionPolling()
    }

    func clearPendingTransition(for id: String) {
        pendingLocalTransitions.removeValue(forKey: id)
        recomputeModelTransitions()
    }

    func acceptServerTransition(_ transition: CoreModelTransition) {
        pendingLocalTransitions.removeValue(forKey: transition.id)
        serverTransitions[transition.id] = transition
        recomputeModelTransitions()
        ensureFastTransitionPolling()
    }

    func transition(for modelID: String) -> CoreModelTransition? {
        modelTransitions[modelID]
    }

    private func recomputeModelTransitions() {
        var merged: [String: CoreModelTransition] = [:]
        for (id, t) in pendingLocalTransitions where t.isActive {
            merged[id] = t
        }
        for (id, t) in stderrTransitions {
            if t.isFailed {
                recordTransitionFailure(t)
                pendingLocalTransitions.removeValue(forKey: id)
                continue
            }
            if t.isActive {
                merged[id] = t
            } else if t.state == "ready" && !hasBoundListener {
                // Keep model visible at 100% during multi-model cold startup until HTTP listener binds.
                merged[id] = CoreModelTransition(
                    id: t.id,
                    alias: t.alias,
                    state: "loading",
                    phase: "ready",
                    bytesDone: t.bytesDone,
                    bytesTotal: t.bytesTotal,
                    progress: 1.0,
                    bytesPerSecond: nil,
                    error: nil
                )
            }
        }
        for (id, t) in serverTransitions {
            if t.isFailed {
                recordTransitionFailure(t)
                pendingLocalTransitions.removeValue(forKey: id)
                merged.removeValue(forKey: id)
                continue
            }
            if t.isActive {
                if let existing = merged[id], existing.state == t.state,
                   let ep = existing.progress, let sp = t.progress,
                   existing.phase == t.phase, ep > sp {
                    merged[id] = existing
                } else {
                    merged[id] = t
                }
            }
        }
        if modelTransitions != merged {
            modelTransitions = merged
        }
    }

    private func recordTransitionFailure(_ transition: CoreModelTransition) {
        guard let err = transition.error, !err.isEmpty else { return }
        let key = transition.id + "\0" + err
        guard reportedTransitionErrors.insert(key).inserted else { return }
        let title = libraryRows.first(where: { $0.apiID == transition.id })?.title ?? transition.id
        modelTransitionNotice = "\(title) 加载失败：\(err)"
    }

    func ensureFastTransitionPolling() {
        guard fastPollTask == nil else { return }
        fastPollTask = Task { @MainActor [weak self] in
            defer { self?.fastPollTask = nil }
            while !Task.isCancelled {
                guard let self else { return }
                let needsStartupPoll = self.settings.mode == .managed && self.isRunning && !self.isStopping && !self.hasBoundListener
                let needsTransitionPoll = !self.modelTransitions.isEmpty || !self.pendingLocalTransitions.isEmpty
                guard needsStartupPoll || needsTransitionPoll else { return }
                if self.settings.mode == .managed {
                    let wasBound = self.hasBoundListener
                    self.readLog()
                    if !wasBound && self.hasBoundListener {
                        await self.refresh()
                    } else if self.hasBoundListener {
                        await self.refresh()
                    }
                } else {
                    await self.refresh()
                }
                try? await Task.sleep(for: .milliseconds(200))
            }
        }
    }

    func refresh() async {
        if settings.mode == .managed {
            readLog()
            guard let process, process.isRunning, !isStopping, hasBoundListener else { return }
        }
        if let active = inFlightRefresh, active.version == generation {
            await active.task.value
            if settings.mode == .managed { readLog() }
            return
        }
        guard !isRefreshing, let base = browserURL else { return }
        isRefreshing = true
        let version = generation
        let task = Task { @MainActor [weak self] in
            guard let self else { return }
            defer {
                if self.inFlightRefresh?.version == version {
                    self.inFlightRefresh = nil
                }
                if self.generation == version {
                    self.isRefreshing = false
                }
            }
            let key = self.settings.mode == .managed && self.apiKey.isEmpty ? MIVManagement.localMasterKey() : self.apiKey
            let client = CoreConnection(base: base, key: key)
            async let healthResult = self.result { try await client.health() }
            async let modelsResult = self.result { try await client.models() }
            async let metricsResult = self.result { try await client.metricsSnapshot() }
            async let hasDashboard = client.dashboardAvailable()
            let (h, m, stats, dashboard) = await (healthResult, modelsResult, metricsResult, hasDashboard)
            guard !Task.isCancelled, self.generation == version else { return }
            (self.health, self.healthError) = h
            let fetchedModels = m.0 ?? []
            self.models = fetchedModels.filter { $0.status != "yielded" }
            if let explicitYielded = h.0?.yieldedModels {
                self.yieldedModels = explicitYielded
            } else {
                self.yieldedModels = fetchedModels
                    .filter { $0.status == "yielded" }
                    .map { item in
                        CoreYieldedModel(
                            id: item.id,
                            pinned: item.pinned,
                            kvmemPersisted: item.kvmemPersisted,
                            autoRestoreEligible: nil,
                            reason: item.yieldedReason,
                            yieldedAtMs: nil,
                            estimatedResidentBytes: item.residentMemoryBytes.flatMap { $0 > 0 ? UInt64($0) : nil }
                        )
                    }
            }
            self.modelsError = m.1
            if let loading = h.0?.loadingModels {
                var nextServer: [String: CoreModelTransition] = [:]
                for item in loading {
                    nextServer[item.id] = item
                    if item.isActive || item.isFailed {
                        self.pendingLocalTransitions.removeValue(forKey: item.id)
                    }
                }
                self.serverTransitions = nextServer
                // Clear completed optimistic or stderr transitions once the HTTP snapshot reflects final state.
                let liveIDs = Set(self.models.map(\.id))
                let yieldedIDs = Set(self.yieldedModels.map(\.id))
                let serverIDs = Set(nextServer.keys)
                for (id, pending) in self.pendingLocalTransitions {
                    if pending.isLoading && liveIDs.contains(id) {
                        self.pendingLocalTransitions.removeValue(forKey: id)
                    } else if pending.isUnloading && !liveIDs.contains(id) && !yieldedIDs.contains(id) && !serverIDs.contains(id) {
                        self.pendingLocalTransitions.removeValue(forKey: id)
                    }
                }
                for (id, st) in self.stderrTransitions {
                    if !serverIDs.contains(id) {
                        if (st.isLoading || st.state == "ready") && liveIDs.contains(id) {
                            self.stderrTransitions.removeValue(forKey: id)
                        } else if st.isUnloading && !liveIDs.contains(id) && !yieldedIDs.contains(id) {
                            self.stderrTransitions.removeValue(forKey: id)
                        }
                    }
                }
                self.recomputeModelTransitions()
                if !self.modelTransitions.isEmpty {
                    self.ensureFastTransitionPolling()
                }
            }
            self.metrics = stats.0?.total ?? [:]
            self.modelUsageCounters = stats.0?.perModel ?? [:]
            self.metricsError = stats.1
            let now = ProcessInfo.processInfo.systemUptime
            self.outputRate = nil
            if let tokens = self.metrics["ninfer_metal_generated_tokens_total"] {
                if let previous = self.lastSample, tokens >= previous.tokens, now > previous.time {
                    self.outputRate = (tokens - previous.tokens) / (now - previous.time)
                }
                self.lastSample = (now, tokens)
            } else {
                self.lastSample = nil
            }
            self.dashboardAvailable = dashboard
        }
        inFlightRefresh = (version, task)
        await task.value
    }

    private func result<T>(_ load: () async throws -> T) async -> (T?, String?) {
        do { return (try await load(), nil) }
        catch { return (nil, error.localizedDescription) }
    }

    func start() throws {
        guard process == nil else { throw CoreFailure("托管服务已经启动。") }
        var args = try settings.launchArguments()
        guard let binary = coreExecutable, FileManager.default.isExecutableFile(atPath: binary.path) else {
            throw CoreFailure("未找到 ninfer-metal-serve。请使用配有核心的 MIV.app。")
        }
        try Self.checkPort(settings.port, host: settings.bindHost)
        let child = Process()
        child.executableURL = binary
        if settings.configPath.isEmpty {
            args += effectiveConfigURL.map { ["--config", $0.path] } ?? ["--no-default-config"]
        }
        args.append("--explicit-providers-only")
        args.append("--allow-empty")
        args += ["--parent-pid", "\(ProcessInfo.processInfo.processIdentifier)"]
        args += MIVManagement.launchArguments()
        var childEnv = try managementEnvironment(for: settings)
        if settings.allowLAN && apiKey.isEmpty {
            let access = (try? MIVManagement.access()) ?? MIVAccess()
            if access.mode != "open" && access.master.isEmpty && access.keys.isEmpty {
                throw CoreFailure("启用局域网访问前请先在访问控制中配置 API Key 或显式选择开放访问策略。")
            }
        }
        let adminToken = UUID().uuidString.replacingOccurrences(of: "-", with: "")
            + UUID().uuidString.replacingOccurrences(of: "-", with: "")
        childEnv["MIV_ADMIN_TOKEN"] = adminToken
        if explicitExecutable == nil {
            let dirs = libraryRoots.map(\.path)
            let mgmtSettings = MIVManagement.settings
            let auxCfgURL = auxService.writeConfigFile(settings: mgmtSettings, modelDirs: dirs)
            childEnv["MIV_AUX_CONFIG_FILE"] = auxCfgURL.path
            if let rt = AuxServiceController.locateRuntime() {
                childEnv["MIV_AUX_PYTHON"] = rt.python.path
                childEnv["MIV_AUX_SCRIPT"] = rt.script.path
                childEnv["MIV_AUX_PYTHONHOME"] = rt.toolsRoot.appendingPathComponent("Python/cpython-3.11").path
                childEnv["MIV_AUX_PYTHONPATH"] = "\(rt.toolsRoot.path):\(rt.sitePackages.path)"
            }
            if auxService.isAvailable, let url = auxService.baseURL, !auxService.token.isEmpty {
                args += ["--aux-service-url", url, "--aux-service-token", auxService.token]
            }
        }
        child.environment = childEnv
        let routing = try createRoutingFile()
        defer {
            if process !== child { try? FileManager.default.removeItem(at: routing.deletingLastPathComponent()) }
        }
        child.environment?["MIV_MODEL_FALLBACK_FILE"] = routing.path
        let skippedMissingModels = disableMissingStartupModels()
        let overlay = try writeModelOverlay()
        defer {
            if process !== child, let overlay { try? FileManager.default.removeItem(at: overlay.deletingLastPathComponent()) }
        }
        if let overlay { args += ["--model-overrides", overlay.path] }
        child.arguments = args
        let logSink = explicitExecutable == nil ? MIVManagement.currentLogFile : nil
        let output = try ManagedOutputTail(host: settings.bindHost, port: settings.port, logFile: logSink)
        child.standardOutput = output.writer
        child.standardError = output.writer
        defer { try? output.writer.close() }
        child.terminationHandler = { [weak self] ended in
            Task { @MainActor in self?.finished(ended) }
        }
        try child.run()
        sessionAdminToken = adminToken
        invalidateSnapshot(preservePendingTransitions: true)
        for item in libraryRows where isModelSelected(item) {
            if pendingLocalTransitions[item.apiID] == nil {
                let meta = metadata(for: item)
                pendingLocalTransitions[item.apiID] = CoreModelTransition(
                    id: item.apiID,
                    alias: item.alias.isEmpty ? nil : item.alias,
                    state: "loading",
                    phase: "preparing",
                    bytesDone: 0,
                    bytesTotal: meta.sizeBytes > 0 ? UInt64(meta.sizeBytes) : nil,
                    progress: 0.01,
                    bytesPerSecond: nil,
                    error: nil
                )
            }
        }
        recomputeModelTransitions()
        logText = ""
        logRevision &+= 1
        serviceMessage = nil
        if !skippedMissingModels.isEmpty {
            let names = skippedMissingModels.map(\.title).joined(separator: "、")
            modelTransitionNotice = "已跳过缺失的自启模型（已关闭自启，核心正常启动）：\(names)"
        } else {
            modelTransitionNotice = nil
        }
        hasBoundListener = false
        outputTail = output
        runningRoutingFile = routing
        runningModelOverlay = overlay
        process = child
        backgroundActivity = ProcessInfo.processInfo.beginActivity(
            options: [.userInitiatedAllowingIdleSystemSleep, .latencyCritical],
            reason: "MIV local inference server active"
        )
        serverStartedAt = Date()
        isRunning = true
        isStopping = false
        ensureFastTransitionPolling()
        schedulePostBootAuxSyncIfNeeded()
    }

    func clearRuntimeCache() async throws -> Int64 {
        if settings.mode == .managed {
            return try await adminConnection().clearCache()
        }
        guard let base = browserURL else { throw CoreFailure("服务地址无效。") }
        return try await CoreConnection(base: base, key: apiKey).clearCache()
    }

    private static func checkPort(_ port: Int, host: String) throws {
        let family = host == "::" ? AF_INET6 : AF_INET
        let fd = socket(family, SOCK_STREAM, 0)
        guard fd >= 0 else { throw CoreFailure("无法检查本机端口。") }
        defer { close(fd) }
        var reuse: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout.size(ofValue: reuse)))
        let status: Int32
        if family == AF_INET6 {
            var addr = sockaddr_in6()
            addr.sin6_len = UInt8(MemoryLayout<sockaddr_in6>.size)
            addr.sin6_family = sa_family_t(AF_INET6)
            addr.sin6_port = in_port_t(port).bigEndian
            status = withUnsafePointer(to: &addr) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in6>.size))
                }
            }
        } else {
            var addr = sockaddr_in()
            addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            addr.sin_family = sa_family_t(AF_INET)
            addr.sin_port = in_port_t(port).bigEndian
            addr.sin_addr.s_addr = inet_addr(host)
            status = withUnsafePointer(to: &addr) { ptr in
                ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
                }
            }
        }
        guard status == 0 else { throw CoreFailure("无法监听本机端口 \(port)（\(String(cString: strerror(errno)))）。") }
    }

    private func readLog(final: Bool = false) {
        guard let outputTail else { return }
        let snapshot = outputTail.snapshot(final: final)
        if logText != snapshot.text {
            logText = snapshot.text
            logRevision &+= 1
        }
        hasBoundListener = snapshot.listening
        if stderrTransitions != snapshot.transitions {
            stderrTransitions = snapshot.transitions
            recomputeModelTransitions()
        }
    }

    private func finished(_ child: Process) {
        guard process === child else { return }
        readLog(final: true)
        fastPollTask?.cancel()
        fastPollTask = nil
        auxWarmupTask?.cancel()
        auxWarmupTask = nil
        sessionAdminToken = nil
        outputTail = nil
        serverStartedAt = nil
        if let url = runningRoutingFile {
            try? FileManager.default.removeItem(at: url.deletingLastPathComponent())
            runningRoutingFile = nil
        }
        if let url = runningModelOverlay {
            try? FileManager.default.removeItem(at: url.deletingLastPathComponent())
            runningModelOverlay = nil
        }
        process = nil
        if let act = backgroundActivity {
            ProcessInfo.processInfo.endActivity(act)
            backgroundActivity = nil
        }
        if !isStopping {
            if child.terminationReason == .uncaughtSignal && child.terminationStatus == SIGKILL {
                serviceMessage = "核心进程被系统强制终止（SIGKILL / 疑似系统内存不足 Jetsam）。建议调低内存防护层级或减少并发模型后再启动。"
            } else if let detail = Self.lastServerErrorDetail(in: logText) {
                serviceMessage = "核心已退出（\(child.terminationStatus)）：\(detail)"
            } else {
                serviceMessage = "核心已退出（\(child.terminationStatus)），详情见运行日志。"
            }
        }
        isRunning = false
        isStopping = false
        hasBoundListener = false
        invalidateSnapshot()
    }

    private static func lastServerErrorDetail(in log: String) -> String? {
        for rawLine in log.split(separator: "\n", omittingEmptySubsequences: true).reversed() {
            let line = String(rawLine).trimmingCharacters(in: CharacterSet(charactersIn: "\r"))
            if let range = line.range(of: " - ERROR - ") {
                let detail = String(line[range.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
                if !detail.isEmpty {
                    return detail
                }
            }
            if line.hasPrefix("ninfer-metal-serve: ") {
                let detail = String(line.dropFirst("ninfer-metal-serve: ".count)).trimmingCharacters(in: .whitespacesAndNewlines)
                if !detail.isEmpty {
                    return detail
                }
            }
        }
        return nil
    }

    func stop() {
        guard let child = process, child.isRunning, !isStopping else { return }
        fastPollTask?.cancel()
        fastPollTask = nil
        auxWarmupTask?.cancel()
        auxWarmupTask = nil
        if explicitExecutable == nil {
            auxService.stop()
        }
        isStopping = true
        invalidateSnapshot()
        child.terminate()
        Task { [weak self, weak child] in
            try? await Task.sleep(nanoseconds: 10_000_000_000)
            if let child, self?.process === child, child.isRunning {
                kill(child.processIdentifier, SIGKILL)
            }
        }
    }

    private func schedulePostBootAuxSyncIfNeeded() {
        auxWarmupTask?.cancel()
        guard explicitExecutable == nil else {
            auxWarmupTask = nil
            return
        }
        auxWarmupTask = Task { @MainActor [weak self] in
            guard let self else { return }
            let deadline = Date().addingTimeInterval(60)
            while !Task.isCancelled && self.isRunning && !self.isStopping && !self.hasBoundListener && Date() < deadline {
                try? await Task.sleep(for: .milliseconds(200))
            }
            guard !Task.isCancelled, self.isRunning, !self.isStopping, self.hasBoundListener else { return }
            let mgmt = MIVManagement.settings
            let dirs = self.libraryRoots.map(\.path)
            if AuxServiceController.hasNonEmptyMCPConfig(mgmt) {
                let rawCfg = mgmt.mcpConfigPath.trimmingCharacters(in: .whitespacesAndNewlines)
                let cfgPath = rawCfg.isEmpty ? MIVManagement.root.appendingPathComponent("mcp.json").path : rawCfg
                _ = try? await self.auxService.reloadMCP(configPath: cfgPath, settings: mgmt, modelDirs: dirs)
            } else {
                await self.auxService.notifyCoreRegistration(settings: mgmt, reloadedMCPConfigPath: nil)
            }
        }
    }

    func pushAuxRegistrationToCore(_ reg: AuxCoreRegistration) async {
        guard settings.mode != .managed || (isRunning && !isStopping && hasBoundListener) else { return }
        guard let base = browserURL else { return }
        let key = settings.mode == .managed && apiKey.isEmpty ? MIVManagement.localMasterKey() : apiKey
        let admin = sessionAdminToken ?? ""

        func postJSON(path: String, bodyObj: [String: Any]) async {
            guard let body = try? JSONSerialization.data(withJSONObject: bodyObj) else { return }
            var req = URLRequest(url: base.appendingPathComponent(path), timeoutInterval: 8)
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            if !admin.isEmpty { req.setValue(admin, forHTTPHeaderField: "X-MIV-Admin-Token") }
            if !key.isEmpty { req.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
            req.httpBody = body
            _ = try? await URLSession.shared.data(for: req)
        }

        await postJSON(path: "internal/aux/register", bodyObj: [
            "aux_service_url": reg.auxServiceURL,
            "aux_service_token": reg.auxServiceToken,
            "mcp_expose_tools": reg.mcpExposeTools,
            "markitdown_enabled": reg.markitdownEnabled,
            "markitdown_expose_model": reg.markitdownExposeModel,
            "mcp_tools": reg.mcpToolsOpenAI,
        ])

        if let mcpPath = reg.reloadedMCPConfigPath {
            await postJSON(path: "internal/mcp/reload", bodyObj: [
                "mcp_config_path": mcpPath,
            ])
        }
    }

    func syncAuxConfig() {
        guard explicitExecutable == nil else { return }
        let dirs = libraryRoots.map(\.path)
        Task { await auxService.pushConfig(settings: MIVManagement.settings, modelDirs: dirs) }
    }

    func shutdown() {
        auxWarmupTask?.cancel()
        auxWarmupTask = nil
        auxService.stop()
        guard let child = process else { return }
        stop()
        let deadline = ProcessInfo.processInfo.systemUptime + 5
        while child.isRunning && ProcessInfo.processInfo.systemUptime < deadline {
            Thread.sleep(forTimeInterval: 0.04)
        }
        if child.isRunning { kill(child.processIdentifier, SIGKILL) }
        child.waitUntilExit()
        finished(child)
    }
}

struct ServeTOMLPreviewModel: Equatable, Identifiable {
    let id: String
    let directory: String
    let maxContext: Int
    let maxConcurrency: Int
    let kvDtype: String
    let specBackend: String
    let prefixCacheGB: Double?
    let reasoningEfforts: [String]
}

struct ServeTOMLValidationResult: Equatable {
    let valid: Bool
    let errorMessage: String?
    let errorLine: Int?
    let errorField: String?
    let estimatedMemoryGB: Double?
    let models: [ServeTOMLPreviewModel]
}

extension CoreService {
    private func coreAuthorizedRequest(path: String, method: String = "GET", body: Data? = nil, contentType: String = "application/json") throws -> URLRequest {
        guard let base = browserURL else { throw CoreFailure("服务地址无效。") }
        var req = URLRequest(url: base.appendingPathComponent(path), timeoutInterval: 10)
        req.httpMethod = method
        let key = settings.mode == .managed && apiKey.isEmpty ? MIVManagement.localMasterKey() : apiKey
        if !key.isEmpty { req.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization") }
        if let admin = sessionAdminToken, !admin.isEmpty {
            req.setValue(admin, forHTTPHeaderField: "X-MIV-Admin-Token")
        }
        if let body {
            req.httpBody = body
            req.setValue(contentType, forHTTPHeaderField: "Content-Type")
        }
        return req
    }

    func validateServeTOML(_ tomlText: String, baseDirectory: String? = nil) async throws -> ServeTOMLValidationResult {
        let trimmed = tomlText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            return ServeTOMLValidationResult(
                valid: false,
                errorMessage: "TOML 内容为空。",
                errorLine: nil,
                errorField: nil,
                estimatedMemoryGB: nil,
                models: []
            )
        }

        let liveAvailable = settings.mode == .external || (isRunning && !isStopping && hasBoundListener)
        if liveAvailable {
            var payload: [String: Any] = ["toml": tomlText]
            if let baseDirectory, !baseDirectory.isEmpty {
                payload["base_dir"] = baseDirectory
            }
            if let body = try? JSONSerialization.data(withJSONObject: payload),
               let req = try? coreAuthorizedRequest(path: "v1/config/validate-toml", method: "POST", body: body),
               let (data, resp) = try? await URLSession.shared.data(for: req),
               let http = resp as? HTTPURLResponse,
               http.statusCode != 404 {
                return Self.parseTOMLValidationResponse(data: data, statusCode: http.statusCode)
            }
        }

        // Offline fallback when server is stopped (or older core binary before /v1/config/validate-toml)
        guard let executable = coreExecutable, FileManager.default.isExecutableFile(atPath: executable.path) else {
            throw CoreFailure("核心服务未运行，且未找到本地 ninfer-metal-serve 可执行文件。")
        }
        return await Task.detached(priority: .userInitiated) {
            let fm = FileManager.default
            let tmpDir = fm.temporaryDirectory.appendingPathComponent("MIV-validate-" + UUID().uuidString)
            try? fm.createDirectory(at: tmpDir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            defer { try? fm.removeItem(at: tmpDir) }
            let tmpFile = tmpDir.appendingPathComponent("ninfer-metal.toml")
            do {
                try tomlText.write(to: tmpFile, atomically: true, encoding: .utf8)
                let proc = Process()
                let outPipe = Pipe()
                let errPipe = Pipe()
                proc.executableURL = executable
                proc.arguments = ["--config", tmpFile.path, "--describe-models"]
                proc.standardOutput = outPipe
                proc.standardError = errPipe
                try proc.run()
                let outData = outPipe.fileHandleForReading.readDataToEndOfFile()
                let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
                proc.waitUntilExit()
                if proc.terminationStatus != 0 {
                    let errMsg = String(decoding: errData, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
                    return ServeTOMLValidationResult(
                        valid: false,
                        errorMessage: errMsg.isEmpty ? "TOML 语法或字段校验失败。" : errMsg,
                        errorLine: Self.extractLineNumber(from: errMsg),
                        errorField: nil,
                        estimatedMemoryGB: nil,
                        models: []
                    )
                }
                let models = Self.parseDescribeModelsArray(outData)
                return ServeTOMLValidationResult(
                    valid: true,
                    errorMessage: nil,
                    errorLine: nil,
                    errorField: nil,
                    estimatedMemoryGB: nil,
                    models: models
                )
            } catch {
                return ServeTOMLValidationResult(
                    valid: false,
                    errorMessage: error.localizedDescription,
                    errorLine: nil,
                    errorField: nil,
                    estimatedMemoryGB: nil,
                    models: []
                )
            }
        }.value
    }

    func exportServeTOML() async throws -> String {
        let liveAvailable = settings.mode == .external || (isRunning && !isStopping && hasBoundListener)
        if liveAvailable,
           let req = try? coreAuthorizedRequest(path: "v1/config/toml", method: "GET"),
           let (data, resp) = try? await URLSession.shared.data(for: req),
           let http = resp as? HTTPURLResponse,
           (200...299).contains(http.statusCode) {
            if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let toml = obj["toml"] as? String, !toml.isEmpty {
                return toml
            }
            let raw = String(decoding: data, as: UTF8.self)
            if !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                return raw
            }
        }
        if let existing = effectiveConfigURL,
           let content = try? String(contentsOf: existing, encoding: .utf8),
           !content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return content
        }
        return synthesizeFallbackServeTOML()
    }

    private func synthesizeFallbackServeTOML() -> String {
        let mgmt = MIVManagement.settings
        var lines: [String] = [
            "# Generated by MIV.app",
            "",
            "[server]",
            "host = \"\(settings.bindHost)\"",
            "port = \(settings.port)",
            "explicit_providers_only = true",
            "sse_keepalive_mode = \"\(mgmt.sseKeepaliveMode)\"",
        ]
        if let maxConc = settings.maxConcurrency {
            lines.append("max_concurrency = \(maxConc)")
        }
        lines.append("")
        lines.append("[engine]")
        if let ctx = settings.maxContext {
            lines.append("max_context = \(ctx)")
        }
        if let kv = settings.kvDtype, !kv.isEmpty {
            lines.append("kv_dtype = \"\(kv)\"")
        }
        if let budget = MIVManagement.resolvedMemoryBudgetGB(for: mgmt) {
            lines.append(String(format: "memory_budget_gb = %.2f", budget))
        }
        lines.append("memory_guard_enabled = \(mgmt.prefillMemoryGuard ? "true" : "false")")
        if mgmt.prefillMemoryGuard {
            let tier = ["safe", "balanced", "aggressive", "custom"].contains(mgmt.memoryGuardTier)
                ? mgmt.memoryGuardTier
                : "balanced"
            lines.append("memory_guard_tier = \"\(tier)\"")
            if tier == "custom", let custom = mgmt.memoryGuardCustomCeilingGb, custom > 0 {
                lines.append(String(format: "memory_guard_custom_ceiling_gb = %.2f", custom))
            }
            lines.append("auto_restore_cooldown_seconds = \(max(0, mgmt.autoRestoreCooldownSeconds))")
        }
        let effectiveHotBudget: Double? = (mgmt.prefixEnabled == false)
            ? 0.0
            : (mgmt.prefixBudget ?? MIVManagementSettings.parseSizeGB(mgmt.hotCacheMaxSize))
        if let prefixGB = effectiveHotBudget {
            if prefixGB <= 0 {
                lines.append("rolling_prefix_cache = false")
                lines.append("prefix_cache_gb = 0")
                lines.append("prefix_cache_elastic_max_gb = 0")
            } else {
                lines.append("rolling_prefix_cache = true")
                lines.append(String(format: "prefix_cache_gb = %.2f", prefixGB))
                let elastic = MIVManagementSettings.parseElasticMaxGB(mgmt.hotCacheElasticMaxSize)
                if elastic.valid {
                    if let maxGB = elastic.valueGB {
                        if maxGB == 0 {
                            lines.append("prefix_cache_elastic_max_gb = 0")
                        } else {
                            lines.append(String(format: "prefix_cache_elastic_max_gb = %.2f", maxGB))
                        }
                    } else {
                        lines.append("prefix_cache_elastic_max_gb = \"auto\"")
                    }
                }
            }
        }
        lines.append("chunked_prefill = \(mgmt.chunkedPrefill ? "true" : "false")")
        lines.append("prefill_workspace_mode = \"\(mgmt.prefillWorkspaceMode)\"")
        let ssdMode = MIVManagementSettings.normalizedSsdCacheMode(mgmt.ssdCacheMode)
        lines.append("ssd_cache_mode = \"\(ssdMode)\"")
        lines.append("")
        lines.append("[ssd_cache]")
        lines.append("mode = \"\(ssdMode)\"")
        lines.append("kv_hot_idle_demote_seconds = \(max(0, mgmt.kvHotIdleDemoteSeconds))")
        lines.append("kv_cold_ttl_seconds = \(max(0, mgmt.kvColdTtlSeconds))")
        lines.append("kv_cold_ttl_include_pinned = \(mgmt.kvColdTtlIncludePinned ? "true" : "false")")
        for (idx, vol) in mgmt.ssdCacheVolumes.enumerated() {
            let trimmed = vol.path.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let escapedPath = trimmed
                .replacingOccurrences(of: "\\", with: "\\\\")
                .replacingOccurrences(of: "\"", with: "\\\"")
            lines.append("")
            lines.append("[[ssd_cache_volumes]]")
            lines.append("path = \"\(escapedPath)\"")
            lines.append("priority = \(idx)")
            lines.append("enabled = \(vol.enabled ? "true" : "false")")
            if let cap = vol.maxGB, cap >= 0 {
                lines.append(String(format: "max_gb = %.2f", cap))
            }
        }
        if let spec = settings.speculativeBackend, !spec.isEmpty {
            lines.append("")
            lines.append("[speculative]")
            lines.append("backend = \"\(spec)\"")
        }
        let selectedModels = libraryRows.filter { isModelSelected($0) }
        for item in selectedModels {
            lines.append("")
            lines.append("[[models]]")
            lines.append("id = \"\(item.apiID)\"")
            lines.append("directory = \"\(item.directory)\"")
            if !item.alias.isEmpty {
                lines.append("alias = \"\(item.alias)\"")
            }
            if let ctx = item.engine["max_context"], let v = Int(ctx) {
                lines.append("max_context = \(v)")
            }
            if let kv = item.engine["kv_dtype"], !kv.isEmpty {
                lines.append("kv_dtype = \"\(kv)\"")
            }
            if let vp = item.engine["vision_max_pixels"], let v = Int(vp) {
                lines.append("vision_max_pixels = \(v)")
            }
            if item.pinned {
                lines.append("pinned = true")
            }
        }
        lines.append("")
        return lines.joined(separator: "\n")
    }

    private nonisolated static func extractLineNumber(from message: String) -> Int? {
        guard let r = message.range(of: #"(?:line|行)\s*[:#]?\s*([0-9]+)"#, options: [.regularExpression, .caseInsensitive]) else {
            return nil
        }
        let sub = String(message[r])
        let digits = sub.filter(\.isNumber)
        return Int(digits)
    }

    private nonisolated static func parseDescribeModelsArray(_ data: Data) -> [ServeTOMLPreviewModel] {
        guard let arr = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] else { return [] }
        return arr.compactMap { parsePreviewModelDict($0) }
    }

    private nonisolated static func parsePreviewModelDict(_ dict: [String: Any]) -> ServeTOMLPreviewModel? {
        guard let id = dict["id"] as? String, !id.isEmpty else { return nil }
        let directory = (dict["directory"] as? String) ?? (dict["model_dir"] as? String) ?? ""
        let maxCtx = (dict["max_context"] as? Int)
            ?? (dict["max_model_len"] as? Int)
            ?? (dict["context_window"] as? Int)
            ?? (dict["native_max_position_embeddings"] as? Int)
            ?? 262_144
        let maxConc = (dict["max_concurrency"] as? Int) ?? 4
        let kvDtype = (dict["kv_dtype"] as? String) ?? "bf16"
        let specBackend = (dict["spec_backend"] as? String) ?? "auto"
        let prefixGB = (dict["prefix_cache_gb"] as? Double)
            ?? (dict["prefix_cache_bytes"] as? Double).map { $0 / Double(1 << 30) }
        let efforts = (dict["reasoning_efforts"] as? [String]) ?? []
        return ServeTOMLPreviewModel(
            id: id,
            directory: directory,
            maxContext: maxCtx,
            maxConcurrency: maxConc,
            kvDtype: kvDtype,
            specBackend: specBackend,
            prefixCacheGB: prefixGB,
            reasoningEfforts: efforts
        )
    }

    private nonisolated static func parseTOMLValidationResponse(data: Data, statusCode: Int) -> ServeTOMLValidationResult {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            let raw = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
            return ServeTOMLValidationResult(
                valid: (200...299).contains(statusCode),
                errorMessage: (200...299).contains(statusCode) ? nil : (raw.isEmpty ? "HTTP \(statusCode)" : raw),
                errorLine: extractLineNumber(from: raw),
                errorField: nil,
                estimatedMemoryGB: nil,
                models: []
            )
        }
        let validFlag = (obj["valid"] as? Bool) ?? (obj["ok"] as? Bool) ?? (200...299).contains(statusCode)
        if !validFlag {
            let errDict = obj["error"] as? [String: Any]
            let msg = (errDict?["message"] as? String) ?? (obj["message"] as? String) ?? (obj["error"] as? String) ?? "TOML 校验未通过。"
            let line = (errDict?["line"] as? Int) ?? (obj["line"] as? Int) ?? extractLineNumber(from: msg)
            let field = (errDict?["field"] as? String) ?? (errDict?["param"] as? String) ?? (obj["field"] as? String)
            return ServeTOMLValidationResult(
                valid: false,
                errorMessage: msg,
                errorLine: line,
                errorField: field,
                estimatedMemoryGB: nil,
                models: []
            )
        }
        let rawModels = (obj["models"] as? [[String: Any]]) ?? []
        let parsedModels = rawModels.compactMap { parsePreviewModelDict($0) }
        let estMemGB = (obj["estimated_memory_gb"] as? Double)
            ?? (obj["memory_budget_gb"] as? Double)
            ?? (obj["estimated_memory_bytes"] as? Double).map { $0 / Double(1 << 30) }
        return ServeTOMLValidationResult(
            valid: true,
            errorMessage: nil,
            errorLine: nil,
            errorField: nil,
            estimatedMemoryGB: estMemGB,
            models: parsedModels
        )
    }
}

/// Streaming prefix filter that strips `[ninfer-metal-serve] LOAD_PROGRESS {json}\n`
/// lines out of the child's stdout/stderr pipe without buffering arbitrary binary/flood bytes.
struct LoadProgressStreamFilter {
    private static let prefix = Array("[ninfer-metal-serve] LOAD_PROGRESS ".utf8)
    private static let maxLineBytes = 4096
    private static let decoder: JSONDecoder = {
        let d = JSONDecoder()
        d.keyDecodingStrategy = .convertFromSnakeCase
        return d
    }()

    private var atLineStart = true
    private var capturingProgress = false
    private var candidate: [UInt8] = []
    private(set) var transitions: [String: CoreModelTransition] = [:]

    mutating func process(_ bytes: ArraySlice<UInt8>, emitLog: (ArraySlice<UInt8>) -> Void) {
        var idx = bytes.startIndex
        let end = bytes.endIndex
        while idx < end {
            if capturingProgress {
                let remaining = bytes[idx..<end]
                if let nl = remaining.firstIndex(of: 0x0A) {
                    candidate.append(contentsOf: bytes[idx..<nl])
                    consumeProgressLine()
                    candidate.removeAll(keepingCapacity: true)
                    capturingProgress = false
                    atLineStart = true
                    idx = bytes.index(after: nl)
                } else if candidate.count + remaining.count <= Self.maxLineBytes {
                    candidate.append(contentsOf: remaining)
                    idx = end
                } else {
                    if !candidate.isEmpty {
                        emitLog(candidate[...])
                        candidate.removeAll(keepingCapacity: true)
                    }
                    capturingProgress = false
                    atLineStart = false
                }
                continue
            }

            if atLineStart {
                let b = bytes[idx]
                if b == Self.prefix[candidate.count] {
                    candidate.append(b)
                    idx = bytes.index(after: idx)
                    if candidate.count == Self.prefix.count {
                        capturingProgress = true
                    }
                } else {
                    if !candidate.isEmpty {
                        emitLog(candidate[...])
                        candidate.removeAll(keepingCapacity: true)
                    }
                    atLineStart = false
                }
                continue
            }

            // Fast path: stream directly until next newline.
            let remaining = bytes[idx..<end]
            if let nl = remaining.firstIndex(of: 0x0A) {
                let nextIdx = bytes.index(after: nl)
                emitLog(bytes[idx..<nextIdx])
                atLineStart = true
                idx = nextIdx
            } else {
                emitLog(remaining)
                idx = end
            }
        }
    }

    mutating func flush(emitLog: (ArraySlice<UInt8>) -> Void) {
        if !candidate.isEmpty {
            if capturingProgress {
                consumeProgressLine()
            } else {
                emitLog(candidate[...])
            }
            candidate.removeAll(keepingCapacity: true)
        }
        capturingProgress = false
        atLineStart = true
    }

    private mutating func consumeProgressLine() {
        guard candidate.count > Self.prefix.count else { return }
        let jsonSlice = candidate[Self.prefix.count...]
        guard let parsed = try? Self.decoder.decode(CoreModelTransition.self, from: Data(jsonSlice)) else {
            return
        }
        if parsed.state == "unloaded" || parsed.state == "yielded" {
            transitions.removeValue(forKey: parsed.id)
        } else {
            transitions[parsed.id] = parsed
        }
    }
}

/// A single pipe preserves the ordering of the child's stdout and stderr writes.
/// A serial queue owns the fixed-size ring, independently of UI polling.
final class ManagedOutputTail {
    private static let capacity = 48 * 1024
    static let defaultMaxLogFileBytes: UInt64 = 20 * 1024 * 1024
    private let maxLogBytes: UInt64
    private var writtenLogBytes: UInt64 = 0
    let writer: FileHandle
    private let reader: FileHandle
    private let source: DispatchSourceRead
    private let queue = DispatchQueue(label: "io.ninfer.miv.core-output", qos: .utility)
    private var ring = [UInt8](repeating: 0, count: capacity)
    private var scratch = [UInt8](repeating: 0, count: 8192)
    private var cursor = 0
    private var used = 0
    private let marker: Data
    private var overlap = Data()
    private var listening = false
    private let logFileURL: URL?
    private var logFileHandle: FileHandle?
    private var lineBuffer = Data()
    private var progressFilter = LoadProgressStreamFilter()
    private static let stampFormatter: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd HH:mm:ss,SSS"
        return f
    }()

    init(host: String, port: Int, logFile: URL? = nil, maxLogBytes: UInt64 = defaultMaxLogFileBytes) throws {
        let pipe = Pipe()
        reader = pipe.fileHandleForReading
        writer = pipe.fileHandleForWriting
        marker = Data("[ninfer-metal-serve] Listening on http://\(host):\(port) (".utf8)
        self.logFileURL = logFile
        self.maxLogBytes = max(1024, maxLogBytes)
        if let logFile {
            let fm = FileManager.default
            try? fm.createDirectory(at: logFile.deletingLastPathComponent(), withIntermediateDirectories: true)
            Self.rotateIfNeeded(at: logFile, maxBytes: self.maxLogBytes)
            if !fm.fileExists(atPath: logFile.path) {
                fm.createFile(atPath: logFile.path, contents: nil, attributes: [.posixPermissions: 0o600])
            }
            if let fh = try? FileHandle(forWritingTo: logFile) {
                _ = try? fh.seekToEnd()
                let curSize = (try? fm.attributesOfItem(atPath: logFile.path)[.size] as? UInt64) ?? 0
                writtenLogBytes = curSize
                logFileHandle = fh
            }
        }
        let fd = reader.fileDescriptor
        let flags = fcntl(fd, F_GETFL)
        guard flags >= 0, fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        source = DispatchSource.makeReadSource(fileDescriptor: fd, queue: queue)
        source.setEventHandler { [weak self] in self?.drain(upTo: 64 * 1024) }
        source.setCancelHandler { [weak self, reader] in
            self?.flushLogBuffer()
            try? self?.logFileHandle?.close()
            self?.logFileHandle = nil
            try? reader.close()
        }
        source.resume()
    }

    deinit { source.cancel() }

    private static func rotateIfNeeded(at url: URL, maxBytes: UInt64 = defaultMaxLogFileBytes) {
        let fm = FileManager.default
        guard let attrs = try? fm.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? UInt64, size >= maxBytes else { return }
        for i in stride(from: 3, through: 1, by: -1) {
            let src = url.deletingPathExtension().appendingPathExtension("log.\(i)")
            let dst = url.deletingPathExtension().appendingPathExtension("log.\(i + 1)")
            if i == 3 { try? fm.removeItem(at: dst) }
            if fm.fileExists(atPath: src.path) { try? fm.moveItem(at: src, to: dst) }
        }
        let first = url.deletingPathExtension().appendingPathExtension("log.1")
        try? fm.moveItem(at: url, to: first)
    }

    private func appendToLogFile(_ bytes: ArraySlice<UInt8>) {
        guard logFileHandle != nil else { return }
        lineBuffer.append(contentsOf: bytes)
        while let nl = lineBuffer.firstIndex(of: 0x0A) {
            let rawLine = String(decoding: lineBuffer[..<nl], as: UTF8.self)
            lineBuffer.removeSubrange(...nl)
            writeFormattedLine(rawLine)
        }
    }

    private func flushLogBuffer() {
        guard logFileHandle != nil, !lineBuffer.isEmpty else { return }
        let rawLine = String(decoding: lineBuffer, as: UTF8.self)
        lineBuffer.removeAll()
        writeFormattedLine(rawLine)
    }

    private func writeFormattedLine(_ raw: String) {
        guard let fh = logFileHandle else { return }
        let trimmed = raw.trimmingCharacters(in: CharacterSet(charactersIn: "\r"))
        if trimmed.isEmpty { return }
        let stamp = Self.stampFormatter.string(from: Date())
        let formatted: String
        if trimmed.hasPrefix("["), let close = trimmed.firstIndex(of: "]") {
            let mod = String(trimmed[trimmed.index(after: trimmed.startIndex)..<close])
            var rest = String(trimmed[trimmed.index(after: close)...]).trimmingCharacters(in: .whitespaces)
            let token = rest.prefix { !$0.isWhitespace && $0 != ":" }
            let level: String
            if let parsed = LogLevel(rawValue: String(token)) {
                level = parsed.rawValue
                rest = String(rest.dropFirst(token.count)).trimmingCharacters(in: CharacterSet(charactersIn: " :"))
            } else if rest.localizedCaseInsensitiveContains("error") || rest.localizedCaseInsensitiveContains("failed") {
                level = "ERROR"
            } else if rest.localizedCaseInsensitiveContains("warn") {
                level = "WARNING"
            } else {
                level = "INFO"
            }
            formatted = "\(stamp) - \(mod) - \(level) - \(rest)\n"
        } else if trimmed.hasPrefix("ninfer-metal-serve: ") {
            let msg = String(trimmed.dropFirst("ninfer-metal-serve: ".count))
            formatted = "\(stamp) - ninfer-metal-serve - ERROR - \(msg)\n"
        } else {
            formatted = "\(stamp) - ninfer-metal-serve - INFO - \(trimmed)\n"
        }
        let data = Data(formatted.utf8)
        try? fh.write(contentsOf: data)
        writtenLogBytes += UInt64(data.count)
        if let url = logFileURL, writtenLogBytes >= maxLogBytes {
            try? fh.close()
            logFileHandle = nil
            Self.rotateIfNeeded(at: url, maxBytes: maxLogBytes)
            let fm = FileManager.default
            if !fm.fileExists(atPath: url.path) {
                fm.createFile(atPath: url.path, contents: nil, attributes: [.posixPermissions: 0o600])
            }
            if let nextHandle = try? FileHandle(forWritingTo: url) {
                logFileHandle = nextHandle
                writtenLogBytes = 0
            }
        }
    }

    func flushForTesting() {
        queue.sync {
            flushLogBuffer()
        }
    }

    func writeLineForTesting(_ raw: String) {
        queue.sync {
            writeFormattedLine(raw)
        }
    }

    private func ingestLogBytes(_ slice: ArraySlice<UInt8>) {
        guard !slice.isEmpty else { return }
        if !listening {
            overlap.append(contentsOf: slice)
            listening = overlap.range(of: marker) != nil
            // Keep a possible partial marker even when it spans two reads.
            overlap = listening ? Data() : Data(overlap.suffix(marker.count - 1))
        }
        appendToLogFile(slice)
        var offset = slice.startIndex
        while offset < slice.endIndex {
            let chunkLen = min(slice.distance(from: offset, to: slice.endIndex), Self.capacity)
            let chunkEnd = slice.index(offset, offsetBy: chunkLen)
            let chunk = slice[offset..<chunkEnd]
            let first = min(chunkLen, Self.capacity - cursor)
            let firstEnd = chunk.index(chunk.startIndex, offsetBy: first)
            ring.replaceSubrange(cursor..<(cursor + first), with: chunk[..<firstEnd])
            if first < chunkLen {
                ring.replaceSubrange(0..<(chunkLen - first), with: chunk[firstEnd...])
            }
            cursor = (cursor + chunkLen) % Self.capacity
            used = min(Self.capacity, used + chunkLen)
            offset = chunkEnd
        }
    }

    private func drain(upTo maximum: Int) {
        guard !source.isCancelled else { return }
        var remaining = maximum
        while remaining > 0 {
            let bytes = scratch.withUnsafeMutableBytes {
                Darwin.read(reader.fileDescriptor, $0.baseAddress!, min(remaining, $0.count))
            }
            if bytes < 0 && errno == EINTR { continue }
            if bytes < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) { return }
            guard bytes > 0 else {
                progressFilter.flush { self.ingestLogBytes($0) }
                source.cancel()
                return
            }

            progressFilter.process(scratch[..<bytes]) { self.ingestLogBytes($0) }
            remaining -= bytes
        }
    }

    func snapshot(final: Bool) -> (text: String, listening: Bool, transitions: [String: CoreModelTransition]) {
        queue.sync {
            if !source.isCancelled {
                // Include bytes already written even if Dispatch has not delivered
                // the next read event yet. Darwin reports queued pipe bytes in st_size.
                // At exit this also avoids waiting for helpers that inherited the writer.
                var status = stat()
                if fstat(reader.fileDescriptor, &status) == 0 {
                    drain(upTo: Int(status.st_size))
                } else if final {
                    drain(upTo: Int.max)
                }
                if final {
                    progressFilter.flush { self.ingestLogBytes($0) }
                    source.cancel()
                }
            }
            let start = (cursor + Self.capacity - used) % Self.capacity
            let first = min(used, Self.capacity - start)
            var bytes = Array(ring[start..<(start + first)])
            bytes.append(contentsOf: ring.prefix(used - first))
            let decoded = String(decoding: bytes, as: UTF8.self)
            // Malformed UTF-8 can expand during replacement. Keep the display
            // string within the same byte limit and begin at a scalar boundary.
            let suffix = decoded.utf8.suffix(Self.capacity).drop(while: { ($0 & 0xc0) == 0x80 })
            return (String(decoding: suffix, as: UTF8.self), listening, progressFilter.transitions)
        }
    }
}

extension CoreService {
    func clearRuntimeCache(scope: String, includePinned: Bool = true, shrinkIdleSlots: Bool = false) async throws -> CoreCacheClearResult {
        if settings.mode == .managed {
            return try await adminConnection().clearCache(scope: scope, includePinned: includePinned, shrinkIdleSlots: shrinkIdleSlots)
        }
        guard let base = browserURL else { throw CoreFailure("服务地址无效。") }
        return try await CoreConnection(base: base, key: apiKey).clearCache(scope: scope, includePinned: includePinned, shrinkIdleSlots: shrinkIdleSlots)
    }

    func controlModelSlots(modelID: String, action: String, targetSlots: Int? = nil) async throws -> CoreSlotControlResult {
        let result: CoreSlotControlResult
        if settings.mode == .managed {
            result = try await adminConnection().controlModelSlots(modelID: modelID, action: action, targetSlots: targetSlots)
        } else {
            guard let base = browserURL else { throw CoreFailure("服务地址无效。") }
            result = try await CoreConnection(base: base, key: apiKey).controlModelSlots(modelID: modelID, action: action, targetSlots: targetSlots)
        }
        await refresh()
        return result
    }

    func clearHotCacheAndShrinkIdleSlots(includePinned: Bool = true) async throws -> CoreCacheClearResult {
        let result = try await clearRuntimeCache(scope: "hot", includePinned: includePinned, shrinkIdleSlots: true)
        await refresh()
        return result
    }

    func reapSsdCache() async throws -> CoreCacheReapResponse {
        if settings.mode == .managed {
            return try await adminConnection().reapCache()
        }
        guard let base = browserURL else { throw CoreFailure("服务地址无效。") }
        return try await CoreConnection(base: base, key: apiKey).reapCache()
    }

    func fetchStorageVolumes() async throws -> CoreStorageVolumesResponse {
        if settings.mode == .managed {
            return try await adminConnection().storageVolumes()
        }
        guard let base = browserURL else { throw CoreFailure("服务地址无效。") }
        return try await CoreConnection(base: base, key: apiKey).storageVolumes()
    }

    func cancelActiveRequest(id: String) async throws {
        if settings.mode == .managed {
            try await adminConnection().cancelRequest(id: id)
        } else {
            guard let base = browserURL else { throw CoreFailure("服务地址无效。") }
            try await CoreConnection(base: base, key: apiKey).cancelRequest(id: id)
        }
        await refresh()
    }
}

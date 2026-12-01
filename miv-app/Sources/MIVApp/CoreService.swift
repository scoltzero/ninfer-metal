import Combine
import Darwin
import Foundation

@MainActor
final class CoreService: ObservableObject {
    @Published private(set) var settings: CoreSettings
    @Published private(set) var health: CoreHealth?
    @Published private(set) var models: [CoreModel] = []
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
    private var outputTail: ManagedOutputTail?
    private var sessionAdminToken: String?
    private var pendingLocalTransitions: [String: CoreModelTransition] = [:]
    private var stderrTransitions: [String: CoreModelTransition] = [:]
    private var serverTransitions: [String: CoreModelTransition] = [:]
    private var reportedTransitionErrors: Set<String> = []
    private var fastPollTask: Task<Void, Never>?
    private var generation = 0
    private var lastSample: (time: TimeInterval, tokens: Double)?
    private static let defaultsKey = "coreSettings"

    init(defaults: UserDefaults = .standard, executable: URL? = nil) {
        self.defaults = defaults
        hfDiscoveryEnabled = defaults.object(forKey: "hfCacheDiscovery") as? Bool ?? true
        fallbackPolicy = defaults.data(forKey: "modelFallbackPolicy").flatMap {
            try? JSONDecoder().decode(MIVFallbackPolicy.self, from: $0)
        } ?? MIVFallbackPolicy()
        self.explicitExecutable = executable
        self.globalGeneration = defaults.dictionary(forKey: "globalGeneration") as? [String:String] ?? [:]
        self.modelLibrary = defaults.data(forKey: "modelLibrary").flatMap {
            try? JSONDecoder().decode([MIVLibraryModel].self, from: $0).map(\.migratingLegacyANE)
        } ?? []
        settings = defaults.data(forKey: Self.defaultsKey)
            .flatMap { try? JSONDecoder().decode(CoreSettings.self, from: $0) } ?? CoreSettings()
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
        health = nil
        models = []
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

    func setPendingTransition(_ transition: CoreModelTransition) {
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
        guard !isRefreshing, let base = browserURL else { return }
        isRefreshing = true
        let version = generation
        let key = settings.mode == .managed && apiKey.isEmpty ? MIVManagement.localMasterKey() : apiKey
        let client = CoreConnection(base: base, key: key)
        async let healthResult = result { try await client.health() }
        async let modelsResult = result { try await client.models() }
        async let metricsResult = result { try await client.metricsSnapshot() }
        async let hasDashboard = client.dashboardAvailable()
        let (h, m, stats, dashboard) = await (healthResult, modelsResult, metricsResult, hasDashboard)
        guard generation == version else { return }
        (health, healthError) = h
        models = m.0 ?? []
        modelsError = m.1
        if let loading = h.0?.loadingModels {
            var nextServer: [String: CoreModelTransition] = [:]
            for item in loading {
                nextServer[item.id] = item
                if item.isActive || item.isFailed {
                    pendingLocalTransitions.removeValue(forKey: item.id)
                }
            }
            serverTransitions = nextServer
            // Clear completed optimistic or stderr transitions once the HTTP snapshot reflects final state.
            let liveIDs = Set(models.map(\.id))
            let serverIDs = Set(nextServer.keys)
            for (id, pending) in pendingLocalTransitions {
                if pending.isLoading && liveIDs.contains(id) {
                    pendingLocalTransitions.removeValue(forKey: id)
                } else if pending.isUnloading && !liveIDs.contains(id) && !serverIDs.contains(id) {
                    pendingLocalTransitions.removeValue(forKey: id)
                }
            }
            for (id, st) in stderrTransitions {
                if !serverIDs.contains(id) {
                    if (st.isLoading || st.state == "ready") && liveIDs.contains(id) {
                        stderrTransitions.removeValue(forKey: id)
                    } else if st.isUnloading && !liveIDs.contains(id) {
                        stderrTransitions.removeValue(forKey: id)
                    }
                }
            }
            recomputeModelTransitions()
            if !modelTransitions.isEmpty {
                ensureFastTransitionPolling()
            }
        }
        metrics = stats.0?.total ?? [:]
        modelUsageCounters = stats.0?.perModel ?? [:]
        metricsError = stats.1
        let now = ProcessInfo.processInfo.systemUptime
        outputRate = nil
        if let tokens = metrics["ninfer_metal_generated_tokens_total"] {
            if let previous = lastSample, tokens >= previous.tokens, now > previous.time {
                outputRate = (tokens - previous.tokens) / (now - previous.time)
            }
            lastSample = (now, tokens)
        } else {
            lastSample = nil
        }
        dashboardAvailable = dashboard
        isRefreshing = false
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
        args += MIVManagement.launchArguments()
        if explicitExecutable == nil {
            let dirs = libraryRoots.map(\.path)
            if let aux = auxService.ensureStarted(settings: MIVManagement.settings, modelDirs: dirs) {
                args += ["--aux-service-url", aux.url, "--aux-service-token", aux.token]
            }
        }
        child.environment = try managementEnvironment(for: settings)
        let adminToken = UUID().uuidString.replacingOccurrences(of: "-", with: "")
            + UUID().uuidString.replacingOccurrences(of: "-", with: "")
        child.environment?["MIV_ADMIN_TOKEN"] = adminToken
        let routing = try createRoutingFile()
        defer {
            if process !== child { try? FileManager.default.removeItem(at: routing.deletingLastPathComponent()) }
        }
        child.environment?["MIV_MODEL_FALLBACK_FILE"] = routing.path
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
        modelTransitionNotice = nil
        hasBoundListener = false
        outputTail = output
        runningRoutingFile = routing
        runningModelOverlay = overlay
        process = child
        serverStartedAt = Date()
        isRunning = true
        isStopping = false
        ensureFastTransitionPolling()
    }

    func clearRuntimeCache() async throws -> Int64 {
        guard let base = browserURL else { throw CoreFailure("服务地址无效。") }
        let key = settings.mode == .managed && apiKey.isEmpty ? MIVManagement.localMasterKey() : apiKey
        return try await CoreConnection(base: base, key: key).clearCache()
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
        if !isStopping {
            serviceMessage = "核心已退出（\(child.terminationStatus)），详情见运行日志。"
        }
        isRunning = false
        isStopping = false
        hasBoundListener = false
        invalidateSnapshot()
    }

    func stop() {
        guard let child = process, child.isRunning, !isStopping else { return }
        fastPollTask?.cancel()
        fastPollTask = nil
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

    func syncAuxConfig() {
        guard explicitExecutable == nil else { return }
        let dirs = libraryRoots.map(\.path)
        Task { await auxService.pushConfig(settings: MIVManagement.settings, modelDirs: dirs) }
    }

    func shutdown() {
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
        if parsed.state == "unloaded" {
            transitions.removeValue(forKey: parsed.id)
        } else {
            transitions[parsed.id] = parsed
        }
    }
}

/// A single pipe preserves the ordering of the child's stdout and stderr writes.
/// A serial queue owns the fixed-size ring, independently of UI polling.
private final class ManagedOutputTail {
    private static let capacity = 48 * 1024
    private static let maxLogFileBytes: UInt64 = 10 * 1024 * 1024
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

    init(host: String, port: Int, logFile: URL? = nil) throws {
        let pipe = Pipe()
        reader = pipe.fileHandleForReading
        writer = pipe.fileHandleForWriting
        marker = Data("[ninfer-metal-serve] Listening on http://\(host):\(port) (".utf8)
        self.logFileURL = logFile
        if let logFile {
            let fm = FileManager.default
            try? fm.createDirectory(at: logFile.deletingLastPathComponent(), withIntermediateDirectories: true)
            Self.rotateIfNeeded(at: logFile)
            if !fm.fileExists(atPath: logFile.path) {
                fm.createFile(atPath: logFile.path, contents: nil, attributes: [.posixPermissions: 0o600])
            }
            if let fh = try? FileHandle(forWritingTo: logFile) {
                _ = try? fh.seekToEnd()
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

    private static func rotateIfNeeded(at url: URL) {
        let fm = FileManager.default
        guard let attrs = try? fm.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? UInt64, size >= maxLogFileBytes else { return }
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
        try? fh.write(contentsOf: Data(formatted.utf8))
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

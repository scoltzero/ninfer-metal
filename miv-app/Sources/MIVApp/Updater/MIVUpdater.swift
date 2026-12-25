import AppKit
import Foundation

enum MIVUpdateChannel: String, CaseIterable, Identifiable, Codable {
    case stable
    case releaseCandidate = "rc"
    case dev

    var id: String { rawValue }
    var title: String {
        switch self {
        case .stable: return "稳定版"
        case .releaseCandidate: return "候选版 (RC)"
        case .dev: return "开发版 (Dev)"
        }
    }
}

struct MIVAvailableUpdate: Identifiable, Equatable {
    var id: String { version }
    let version: String
    let tagName: String
    let title: String
    let releaseNotes: String
    let htmlURL: URL
    let dmgURL: URL?
    let dmgSize: Int64?
    let publishedAt: String?
}

enum MIVUpdateState: Equatable {
    case idle(lastChecked: Date?)
    case checking
    case upToDate(lastChecked: Date)
    case available(MIVAvailableUpdate)
    case downloading(MIVAvailableUpdate, percent: Int)
    case verifying(MIVAvailableUpdate)
    case ready(MIVAvailableUpdate, stagedBundle: URL)
    case error(String)
}

enum MIVReleasesChecker {
    static let releasesAPI = URL(string: "https://api.github.com/repos/scoltzero/ninfer-metal/releases?per_page=30")!

    struct GitHubAsset: Decodable {
        let name: String
        let browser_download_url: String
        let size: Int64?
    }

    struct GitHubRelease: Decodable {
        let tag_name: String
        let name: String?
        let body: String?
        let html_url: String
        let prerelease: Bool
        let draft: Bool
        let published_at: String?
        let assets: [GitHubAsset]
    }

    static var currentVersion: String {
        if let v = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String, !v.isEmpty {
            return v
        }
        return "0.2.4"
    }

    static let minimumAppBaselineVersion = "0.1.0"

    static func normalizedVersion(fromTag tag: String) -> String? {
        let trimmed = tag.trimmingCharacters(in: .whitespacesAndNewlines)
        let lower = trimmed.lowercased()
        let raw: String
        if lower.hasPrefix("miv-v") {
            raw = String(trimmed.dropFirst(5))
        } else if lower.hasPrefix("v"), lower.dropFirst().first?.isNumber == true {
            raw = String(trimmed.dropFirst(1))
        } else {
            return nil
        }
        return normalizeLegacyTwoPartZeroPadded(raw)
    }

    /// Normalize legacy pre-0.1.0 tags like `0.03` / `0.02` / `0.01` into
    /// proper SemVer `0.0.3` / `0.0.2` / `0.0.1` so they never sort above `0.1.0`.
    private static func normalizeLegacyTwoPartZeroPadded(_ raw: String) -> String {
        let splitIdx = raw.firstIndex(where: { $0 == "-" || $0 == "_" })
        let base = splitIdx.map { String(raw[..<$0]) } ?? raw
        let suffix = splitIdx.map { String(raw[$0...]) } ?? ""
        let segs = base.split(separator: ".", omittingEmptySubsequences: false)
        if segs.count == 2,
           segs[1].count >= 2,
           segs[1].first == "0",
           let major = Int(segs[0]),
           let patch = Int(segs[1]) {
            return "\(major).0.\(patch)\(suffix)"
        }
        return raw
    }

    static func matchesChannel(_ release: GitHubRelease, version: String, channel: MIVUpdateChannel) -> Bool {
        if release.draft { return false }
        let lower = version.lowercased()
        let isDev = lower.contains("dev") || lower.contains("alpha") || lower.contains("beta")
        let isRC = lower.contains("rc")
        switch channel {
        case .stable:
            return !release.prerelease && !isDev && !isRC
        case .releaseCandidate:
            return !isDev
        case .dev:
            return true
        }
    }

    private struct ParsedVersion {
        let nums: [Int]
        let phaseRank: Int // dev:0 < alpha:1 < beta:2 < rc:3 < final:4
        let phaseNum: Int
    }

    private static func parse(_ raw: String) -> ParsedVersion {
        let stripped = raw.lowercased().replacingOccurrences(of: "miv-v", with: "").trimmingCharacters(in: CharacterSet(charactersIn: "v "))
        let clean = normalizeLegacyTwoPartZeroPadded(stripped)
        let parts = clean.split(whereSeparator: { $0 == "-" || $0 == "_" })
        let baseStr = String(parts.first ?? "")
        let nums = baseStr.split(separator: ".").map { Int($0.filter(\.isNumber)) ?? 0 }
        let suffix = parts.dropFirst().joined(separator: "-")
        let phaseRank: Int
        if suffix.isEmpty { phaseRank = 4 }
        else if suffix.contains("rc") { phaseRank = 3 }
        else if suffix.contains("beta") || suffix.hasPrefix("b") { phaseRank = 2 }
        else if suffix.contains("alpha") || suffix.hasPrefix("a") { phaseRank = 1 }
        else { phaseRank = 0 }
        let phaseNum = Int(suffix.filter(\.isNumber)) ?? 0
        return ParsedVersion(nums: nums.isEmpty ? [0] : nums, phaseRank: phaseRank, phaseNum: phaseNum)
    }

    static func isNewer(_ candidate: String, than current: String) -> Bool {
        let a = parse(candidate)
        let b = parse(current)
        let n = max(a.nums.count, b.nums.count)
        for i in 0..<n {
            let av = i < a.nums.count ? a.nums[i] : 0
            let bv = i < b.nums.count ? b.nums[i] : 0
            if av != bv { return av > bv }
        }
        if a.phaseRank != b.phaseRank { return a.phaseRank > b.phaseRank }
        return a.phaseNum > b.phaseNum
    }

    static func isAtLeastBaseline(_ version: String, baseline: String = minimumAppBaselineVersion) -> Bool {
        !isNewer(baseline, than: version)
    }

    static func selectLatestUpdate(
        from releases: [GitHubRelease],
        currentVersion: String,
        channel: MIVUpdateChannel
    ) -> MIVAvailableUpdate? {
        var best: MIVAvailableUpdate?
        for rel in releases {
            guard let ver = normalizedVersion(fromTag: rel.tag_name),
                  isAtLeastBaseline(ver),
                  matchesChannel(rel, version: ver, channel: channel),
                  isNewer(ver, than: currentVersion),
                  let dmg = matchingDMG(in: rel.assets) else { continue }
            if let existing = best, !isNewer(ver, than: existing.version) { continue }
            guard let html = URL(string: rel.html_url) else { continue }
            best = MIVAvailableUpdate(
                version: ver,
                tagName: rel.tag_name,
                title: (rel.name?.isEmpty == false ? rel.name! : rel.tag_name),
                releaseNotes: rel.body ?? "",
                htmlURL: html,
                dmgURL: URL(string: dmg.browser_download_url),
                dmgSize: dmg.size,
                publishedAt: rel.published_at
            )
        }
        return best
    }

    static func matchingDMG(in assets: [GitHubAsset]) -> GitHubAsset? {
        let dmgs = assets.filter { $0.name.lowercased().hasSuffix(".dmg") }
        guard !dmgs.isEmpty else { return nil }
        let major = ProcessInfo.processInfo.operatingSystemVersion.majorVersion
        if let exact = dmgs.first(where: { $0.name.lowercased().contains("macos\(major)") }) {
            return exact
        }
        if let mivNamed = dmgs.first(where: { $0.name.lowercased().contains("miv") }) {
            return mivNamed
        }
        return dmgs.first
    }

    static func fetchLatest(channel: MIVUpdateChannel) async throws -> MIVAvailableUpdate? {
        var req = URLRequest(url: releasesAPI, timeoutInterval: 12)
        req.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")
        req.setValue("MIV-App/\(currentVersion)", forHTTPHeaderField: "User-Agent")
        let (data, resp) = try await URLSession.shared.data(for: req)
        guard let http = resp as? HTTPURLResponse else { throw CoreFailure("无法读取更新服务器响应。") }
        if http.statusCode == 403 {
            throw CoreFailure("GitHub API 请求频率受限，请稍后再试或直接打开 Releases 页面。")
        }
        guard (200...299).contains(http.statusCode) else {
            throw CoreFailure("检查更新失败（HTTP \(http.statusCode)）。")
        }
        let releases = try JSONDecoder().decode([GitHubRelease].self, from: data)
        return selectLatestUpdate(from: releases, currentVersion: currentVersion, channel: channel)
    }
}

private final class MIVDMGDownloadDelegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private let destinationURL: URL
    private let expectedSizeHint: Int64
    private let onProgress: @Sendable (Int) -> Void
    private let lock = NSLock()
    private var lastReported = -1
    private var activeTask: URLSessionDownloadTask?
    private var continuation: CheckedContinuation<URL, Error>?

    init(destinationURL: URL, expectedSizeHint: Int64, onProgress: @escaping @Sendable (Int) -> Void) {
        self.destinationURL = destinationURL
        self.expectedSizeHint = expectedSizeHint
        self.onProgress = onProgress
    }

    func download(from url: URL) async throws -> URL {
        let session = URLSession(configuration: .default, delegate: self, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { cont in
                let task = session.downloadTask(with: url)
                lock.lock()
                if Task.isCancelled {
                    lock.unlock()
                    task.cancel()
                    cont.resume(throwing: CancellationError())
                    return
                }
                continuation = cont
                activeTask = task
                lock.unlock()
                task.resume()
            }
        } onCancel: {
            self.cancel()
        }
    }

    func cancel() {
        lock.lock()
        let task = activeTask
        activeTask = nil
        let cont = continuation
        continuation = nil
        lock.unlock()
        task?.cancel()
        cont?.resume(throwing: CancellationError())
    }

    private func resumeOnce(with result: Result<URL, Error>) {
        lock.lock()
        let cont = continuation
        continuation = nil
        activeTask = nil
        lock.unlock()
        cont?.resume(with: result)
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        let total = totalBytesExpectedToWrite > 0 ? totalBytesExpectedToWrite : expectedSizeHint
        guard total > 0 else { return }
        let pct = min(99, Int((Double(totalBytesWritten) / Double(total)) * 100.0))
        lock.lock()
        let shouldReport = pct != lastReported
        if shouldReport { lastReported = pct }
        lock.unlock()
        if shouldReport { onProgress(pct) }
    }

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        guard let http = downloadTask.response as? HTTPURLResponse, (200...299).contains(http.statusCode) else {
            resumeOnce(with: .failure(CoreFailure("下载更新包失败。")))
            return
        }
        do {
            let fm = FileManager.default
            if fm.fileExists(atPath: destinationURL.path) {
                try fm.removeItem(at: destinationURL)
            }
            try fm.moveItem(at: location, to: destinationURL)
            onProgress(100)
            resumeOnce(with: .success(destinationURL))
        } catch {
            resumeOnce(with: .failure(error))
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        if let error {
            if (error as NSError).code == NSURLErrorCancelled {
                resumeOnce(with: .failure(CancellationError()))
            } else {
                resumeOnce(with: .failure(error))
            }
        } else {
            resumeOnce(with: .failure(CoreFailure("下载更新包失败。")))
        }
    }
}

enum MIVAppUpdater {
    static var liveBundleURL: URL { Bundle.main.bundleURL }

    static var stagedBundleURL: URL {
        liveBundleURL.deletingLastPathComponent().appendingPathComponent(".MIV-update.app", isDirectory: true)
    }

    static func cleanupStaged() {
        try? FileManager.default.removeItem(at: stagedBundleURL)
    }

    /// Downloads the DMG, mounts it, stages `.MIV-update.app` beside the running bundle,
    /// strips quarantine, and verifies its code signature (allowing ad-hoc local signatures without Team ID lock).
    static func downloadAndStage(
        update: MIVAvailableUpdate,
        onProgress: @escaping @Sendable (Int) -> Void,
        onVerifying: @escaping @Sendable () -> Void = {}
    ) async throws -> URL {
        guard let dmgURL = update.dmgURL else {
            throw CoreFailure("此版本未附带 macOS DMG 安装包。")
        }
        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("miv-update-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpDir) }
        let dmgFile = tmpDir.appendingPathComponent("MIV-\(update.version).dmg")

        let delegate = MIVDMGDownloadDelegate(
            destinationURL: dmgFile,
            expectedSizeHint: update.dmgSize ?? 0,
            onProgress: onProgress
        )
        _ = try await delegate.download(from: dmgURL)
        try Task.checkCancellation()
        onVerifying()

        return try await Task.detached(priority: .utility) {
            try Task.checkCancellation()
            let mountDir = tmpDir.appendingPathComponent("mnt", isDirectory: true)
            try fm.createDirectory(at: mountDir, withIntermediateDirectories: true)
            let attach = Process()
            attach.executableURL = URL(fileURLWithPath: "/usr/bin/hdiutil")
            attach.arguments = ["attach", "-nobrowse", "-readonly", "-mountpoint", mountDir.path, dmgFile.path]
            try attach.run()
            attach.waitUntilExit()
            guard attach.terminationStatus == 0 else { throw CoreFailure("挂载 DMG 镜像失败。") }
            defer {
                let detach = Process()
                detach.executableURL = URL(fileURLWithPath: "/usr/bin/hdiutil")
                detach.arguments = ["detach", "-force", mountDir.path]
                try? detach.run()
                detach.waitUntilExit()
            }

            let contents = try fm.contentsOfDirectory(at: mountDir, includingPropertiesForKeys: nil)
            guard let appInDMG = contents.first(where: { $0.pathExtension == "app" }) else {
                throw CoreFailure("DMG 中未找到 .app 应用包。")
            }

            let targetStaged = Self.stagedBundleURL
            if Task.isCancelled {
                try? fm.removeItem(at: targetStaged)
                throw CancellationError()
            }
            try? fm.removeItem(at: targetStaged)
            let copy = Process()
            copy.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
            copy.arguments = [appInDMG.path, targetStaged.path]
            try copy.run()
            copy.waitUntilExit()
            guard copy.terminationStatus == 0 else {
                throw CoreFailure("无法将更新包复制到应用目录（请检查目录写权限）。")
            }

            if Task.isCancelled {
                try? fm.removeItem(at: targetStaged)
                throw CancellationError()
            }

            // Strip quarantine before verification/execution so Gatekeeper never blocks the update worker.
            let xattr = Process()
            xattr.executableURL = URL(fileURLWithPath: "/usr/bin/xattr")
            xattr.arguments = ["-dr", "com.apple.quarantine", targetStaged.path]
            xattr.standardOutput = FileHandle.nullDevice
            xattr.standardError = FileHandle.nullDevice
            try? xattr.run()
            xattr.waitUntilExit()

            // Verify bundle integrity (relaxed for local ad-hoc builds: checks codesign validity without Team ID lock).
            let verify = Process()
            verify.executableURL = URL(fileURLWithPath: "/usr/bin/codesign")
            verify.arguments = ["--verify", "--deep", "--strict", targetStaged.path]
            try verify.run()
            verify.waitUntilExit()
            guard verify.terminationStatus == 0 else {
                try? fm.removeItem(at: targetStaged)
                throw CoreFailure("更新包代码签名完整性校验失败。")
            }
            if Task.isCancelled {
                try? fm.removeItem(at: targetStaged)
                throw CancellationError()
            }
            return targetStaged
        }.value
    }
}

enum MIVUpdateInstaller {
    static let workerFlag = "--miv-update-worker"
    private static let agentLabel = "io.ninfer.miv.update-worker"

    private static var agentPlistURL: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/LaunchAgents/\(agentLabel).plist")
    }

    static func cleanupLaunchAgent() {
        try? FileManager.default.removeItem(at: agentPlistURL)
    }

    /// Submits a one-shot LaunchAgent that waits for this PID to exit, swaps the bundle atomically,
    /// strips quarantine, and reopens MIV.app.
    static func scheduleSwapAndRelaunch(stagedBundle: URL) throws {
        let targetBundle = MIVAppUpdater.liveBundleURL
        let workerExe = stagedBundle.appendingPathComponent("Contents/MacOS/MIVApp").path
        guard FileManager.default.isExecutableFile(atPath: workerExe) else {
            throw CoreFailure("暂存更新包缺少可执行文件。")
        }
        let pid = ProcessInfo.processInfo.processIdentifier
        let plist: [String: Any] = [
            "Label": agentLabel,
            "ProgramArguments": [workerExe, workerFlag, String(pid), targetBundle.path, stagedBundle.path],
            "RunAtLoad": true,
            "KeepAlive": false,
        ]
        let dir = agentPlistURL.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let data = try PropertyListSerialization.data(fromPropertyList: plist, format: .xml, options: 0)
        try data.write(to: agentPlistURL, options: .atomic)

        let uid = getuid()
        let bootout = Process()
        bootout.executableURL = URL(fileURLWithPath: "/bin/launchctl")
        bootout.arguments = ["bootout", "gui/\(uid)/\(agentLabel)"]
        bootout.standardOutput = FileHandle.nullDevice
        bootout.standardError = FileHandle.nullDevice
        try? bootout.run()
        bootout.waitUntilExit()

        func runBootstrap() -> Int32 {
            let launch = Process()
            launch.executableURL = URL(fileURLWithPath: "/bin/launchctl")
            launch.arguments = ["bootstrap", "gui/\(uid)", agentPlistURL.path]
            do {
                try launch.run()
                launch.waitUntilExit()
                return launch.terminationStatus
            } catch {
                return -1
            }
        }

        var status = runBootstrap()
        if status != 0 {
            Thread.sleep(forTimeInterval: 0.2)
            status = runBootstrap()
        }
        if status != 0 {
            let legacy = Process()
            legacy.executableURL = URL(fileURLWithPath: "/bin/launchctl")
            legacy.arguments = ["load", "-w", agentPlistURL.path]
            try legacy.run()
            legacy.waitUntilExit()
            guard legacy.terminationStatus == 0 else {
                throw CoreFailure("无法启动后台更新程序（launchctl 状态 \(legacy.terminationStatus)）。")
            }
        }
    }

    private static func isProcessAlive(_ pid: Int32) -> Bool {
        if kill(pid, 0) == 0 { return true }
        return errno != ESRCH
    }

    private static func waitForExit(_ pid: Int32, timeout: TimeInterval) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while isProcessAlive(pid) && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.1)
        }
        return !isProcessAlive(pid)
    }

    /// Entry point invoked when `MIVApp` is spawned with `--miv-update-worker <pid> <target> <staged>`.
    static func runWorkerIfRequested(arguments: [String]) -> Never? {
        guard let idx = arguments.firstIndex(of: workerFlag),
              idx + 3 < arguments.count,
              let parentPID = Int32(arguments[idx + 1]) else {
            return nil
        }
        let target = URL(fileURLWithPath: arguments[idx + 2])
        let staged = URL(fileURLWithPath: arguments[idx + 3])

        func cleanupAndExit(_ code: Int32) -> Never {
            cleanupLaunchAgent()
            exit(code)
        }

        // Wait up to 10s for parent app to terminate cleanly; escalate to SIGTERM (3s) then SIGKILL (2s).
        if !waitForExit(parentPID, timeout: 10.0) {
            _ = kill(parentPID, SIGTERM)
            if !waitForExit(parentPID, timeout: 3.0) {
                _ = kill(parentPID, SIGKILL)
                if !waitForExit(parentPID, timeout: 2.0) {
                    cleanupAndExit(1)
                }
            }
        }

        let fm = FileManager.default
        let backup = target.deletingLastPathComponent().appendingPathComponent(".MIV-previous.app")
        try? fm.removeItem(at: backup)
        do {
            if fm.fileExists(atPath: target.path) {
                try fm.moveItem(at: target, to: backup)
            }
            try fm.moveItem(at: staged, to: target)
            try? fm.removeItem(at: backup)
        } catch {
            if fm.fileExists(atPath: backup.path) && !fm.fileExists(atPath: target.path) {
                try? fm.moveItem(at: backup, to: target)
            }
            cleanupAndExit(1)
        }

        try? fm.setAttributes([.modificationDate: Date()], ofItemAtPath: target.path)

        let xattr = Process()
        xattr.executableURL = URL(fileURLWithPath: "/usr/bin/xattr")
        xattr.arguments = ["-dr", "com.apple.quarantine", target.path]
        xattr.standardOutput = FileHandle.nullDevice
        xattr.standardError = FileHandle.nullDevice
        try? xattr.run()
        xattr.waitUntilExit()

        cleanupLaunchAgent()

        let openNew = Process()
        openNew.executableURL = URL(fileURLWithPath: "/usr/bin/open")
        openNew.arguments = ["-n", target.path]
        try? openNew.run()
        openNew.waitUntilExit()
        if openNew.terminationStatus != 0 {
            let openFallback = Process()
            openFallback.executableURL = URL(fileURLWithPath: "/usr/bin/open")
            openFallback.arguments = [target.path]
            try? openFallback.run()
            openFallback.waitUntilExit()
        }
        exit(0)
    }
}

@MainActor
final class MIVUpdateController: ObservableObject {
    static let shared = MIVUpdateController()
    static let autoDownloadMigrationKey = "miv.updater.migratedAutoDownloadDefaultOffV1"

    @Published private(set) var state: MIVUpdateState = .idle(lastChecked: nil)
    @Published var confirmationUpdate: MIVAvailableUpdate?
    @Published var stagedForConfirmation: URL?
    @Published var installError: String?
    @Published private(set) var isInstalling = false

    private var timer: Timer?
    private var downloadTask: Task<Void, Never>?
    private let defaults: UserDefaults
    private let settingsProvider: () -> MIVManagementSettings
    private let settingsWriter: (MIVManagementSettings) -> Void
    private let fetchLatest: (MIVUpdateChannel) async throws -> MIVAvailableUpdate?
    private let downloadAndStage: (MIVAvailableUpdate, @escaping @Sendable (Int) -> Void, @escaping @Sendable () -> Void) async throws -> URL
    private let scheduleSwapAndRelaunch: (URL) throws -> Void
    private let requestAppTermination: @MainActor () -> Void
    private let lastCheckedKey = "miv.updater.lastChecked"
    private let deferredVersionKey = "miv.updater.deferredVersion"

    init(
        defaults: UserDefaults = .standard,
        settingsProvider: @escaping () -> MIVManagementSettings = { MIVManagement.settings },
        settingsWriter: @escaping (MIVManagementSettings) -> Void = { MIVManagement.settings = $0 },
        fetchLatest: @escaping (MIVUpdateChannel) async throws -> MIVAvailableUpdate? = { try await MIVReleasesChecker.fetchLatest(channel: $0) },
        downloadAndStage: @escaping (MIVAvailableUpdate, @escaping @Sendable (Int) -> Void, @escaping @Sendable () -> Void) async throws -> URL = { try await MIVAppUpdater.downloadAndStage(update: $0, onProgress: $1, onVerifying: $2) },
        scheduleSwapAndRelaunch: @escaping (URL) throws -> Void = { try MIVUpdateInstaller.scheduleSwapAndRelaunch(stagedBundle: $0) },
        requestAppTermination: @escaping @MainActor () -> Void = { MIVUpdateController.performCleanTerminationForUpdate() }
    ) {
        self.defaults = defaults
        self.settingsProvider = settingsProvider
        self.settingsWriter = settingsWriter
        self.fetchLatest = fetchLatest
        self.downloadAndStage = downloadAndStage
        self.scheduleSwapAndRelaunch = scheduleSwapAndRelaunch
        self.requestAppTermination = requestAppTermination
        migrateAutoDownloadDefaultIfNeeded()
        if let ts = defaults.object(forKey: lastCheckedKey) as? Date {
            state = .idle(lastChecked: ts)
        }
    }

    func migrateAutoDownloadDefaultIfNeeded() {
        guard !defaults.bool(forKey: Self.autoDownloadMigrationKey) else { return }
        var s = settingsProvider()
        if s.autoDownloadUpdates {
            s.autoDownloadUpdates = false
            settingsWriter(s)
        }
        defaults.set(true, forKey: Self.autoDownloadMigrationKey)
    }

    var lastCheckedDate: Date? {
        defaults.object(forKey: lastCheckedKey) as? Date
    }

    func bootstrap() {
        MIVAppUpdater.cleanupStaged()
        MIVUpdateInstaller.cleanupLaunchAgent()
        migrateAutoDownloadDefaultIfNeeded()
        scheduleTimer()
        if settingsProvider().autoCheckUpdates {
            if let last = lastCheckedDate, abs(Date().timeIntervalSince(last)) < 24 * 3600 {
                return
            }
            Task { await checkForUpdates(userInitiated: false) }
        }
    }

    func scheduleTimer() {
        timer?.invalidate()
        timer = nil
        guard settingsProvider().autoCheckUpdates else { return }
        timer = Timer.scheduledTimer(withTimeInterval: 24 * 3600, repeats: true) { [weak self] _ in
            Task { @MainActor in await self?.checkForUpdates(userInitiated: false) }
        }
    }

    func checkForUpdates(userInitiated: Bool) async {
        switch state {
        case .checking, .downloading, .verifying:
            return
        case .ready(let existing, let staged) where !userInitiated && FileManager.default.fileExists(atPath: staged.path):
            let s = settingsProvider()
            let deferred = defaults.string(forKey: deferredVersionKey)
            if s.autoNotifyUpdates && deferred != existing.version {
                stagedForConfirmation = staged
                confirmationUpdate = existing
            }
            return
        default:
            break
        }

        let previousReady: (MIVAvailableUpdate, URL)?
        if case .ready(let existing, let staged) = state,
           FileManager.default.fileExists(atPath: staged.path) {
            previousReady = (existing, staged)
        } else {
            previousReady = nil
        }

        installError = nil
        state = .checking
        let s = settingsProvider()
        let channel = MIVUpdateChannel(rawValue: s.updateChannel) ?? .stable
        do {
            let found = try await fetchLatest(channel)
            let now = Date()
            defaults.set(now, forKey: lastCheckedKey)
            guard let update = found else {
                stagedForConfirmation = nil
                state = .upToDate(lastChecked: now)
                return
            }
            let deferred = defaults.string(forKey: deferredVersionKey)
            let shouldAutoPrompt = userInitiated || (s.autoNotifyUpdates && deferred != update.version)

            if let (existing, staged) = previousReady,
               existing.version == update.version,
               FileManager.default.fileExists(atPath: staged.path) {
                state = .ready(existing, stagedBundle: staged)
                if shouldAutoPrompt {
                    stagedForConfirmation = staged
                    confirmationUpdate = existing
                }
                return
            }

            state = .available(update)
            stagedForConfirmation = nil

            if userInitiated {
                confirmationUpdate = update
                stagedForConfirmation = nil
            } else if s.autoDownloadUpdates, update.dmgURL != nil {
                await downloadUpdate(update, showPromptWhenDone: shouldAutoPrompt)
            } else if shouldAutoPrompt {
                confirmationUpdate = update
                stagedForConfirmation = nil
            }
        } catch {
            state = .error(error.localizedDescription)
        }
    }

    func startDownload(_ update: MIVAvailableUpdate) {
        switch state {
        case .downloading, .verifying:
            return
        default:
            break
        }
        installError = nil
        downloadTask = Task { @MainActor [weak self] in
            await self?.downloadUpdate(update, showPromptWhenDone: true)
        }
    }

    func cancelDownload() {
        downloadTask?.cancel()
        downloadTask = nil
        switch state {
        case .downloading(let u, _), .verifying(let u):
            state = .available(u)
            stagedForConfirmation = nil
            installError = nil
        default:
            break
        }
    }

    func dismissForBackgroundDownload() {
        confirmationUpdate = nil
    }

    func downloadUpdate(_ update: MIVAvailableUpdate, showPromptWhenDone: Bool = true) async {
        switch state {
        case .downloading, .verifying:
            return
        default:
            break
        }
        installError = nil
        stagedForConfirmation = nil
        state = .downloading(update, percent: 0)
        do {
            let staged = try await downloadAndStage(
                update,
                { [weak self] pct in
                    Task { @MainActor in
                        guard let self, case .downloading(let cur, _) = self.state, cur.version == update.version else { return }
                        self.state = .downloading(update, percent: pct)
                    }
                },
                { [weak self] in
                    Task { @MainActor in
                        guard let self, case .downloading(let cur, _) = self.state, cur.version == update.version else { return }
                        self.state = .verifying(update)
                    }
                }
            )
            if Task.isCancelled {
                try? FileManager.default.removeItem(at: staged)
                state = .available(update)
                stagedForConfirmation = nil
                downloadTask = nil
                return
            }
            state = .ready(update, stagedBundle: staged)
            stagedForConfirmation = staged
            downloadTask = nil
            if showPromptWhenDone {
                confirmationUpdate = update
            }
        } catch is CancellationError {
            state = .available(update)
            stagedForConfirmation = nil
            installError = nil
            downloadTask = nil
        } catch {
            if Task.isCancelled {
                state = .available(update)
                stagedForConfirmation = nil
                installError = nil
                downloadTask = nil
                return
            }
            state = .available(update)
            stagedForConfirmation = nil
            installError = error.localizedDescription
            downloadTask = nil
            if showPromptWhenDone {
                confirmationUpdate = update
            }
        }
    }

    func openConfirmation() {
        switch state {
        case .available(let u):
            stagedForConfirmation = nil
            confirmationUpdate = u
        case .downloading(let u, _), .verifying(let u):
            stagedForConfirmation = nil
            confirmationUpdate = u
        case .ready(let u, let staged):
            stagedForConfirmation = staged
            confirmationUpdate = u
        default:
            break
        }
    }

    func deferUpdate(_ update: MIVAvailableUpdate) {
        defaults.set(update.version, forKey: deferredVersionKey)
        confirmationUpdate = nil
    }

    func installStagedAndRestart() {
        guard !isInstalling else { return }
        let resolvedStaged: URL? = stagedForConfirmation ?? {
            if case .ready(_, let s) = state { return s }
            return nil
        }()
        guard let staged = resolvedStaged else { return }
        guard FileManager.default.fileExists(atPath: staged.path) else {
            installError = "暂存更新包已失效，请重新下载。"
            stagedForConfirmation = nil
            if case .ready(let u, _) = state {
                state = .available(u)
            } else if let u = confirmationUpdate {
                state = .available(u)
            }
            return
        }
        isInstalling = true
        installError = nil
        do {
            try scheduleSwapAndRelaunch(staged)
        } catch {
            isInstalling = false
            installError = error.localizedDescription
            return
        }
        // Dismiss the SwiftUI modal sheet BEFORE requesting app termination so AppKit never beeps.
        confirmationUpdate = nil
        requestAppTermination()
    }

    @MainActor
    static func performCleanTerminationForUpdate() {
        Task { @MainActor in
            // Allow SwiftUI to start dismissing the sheet.
            try? await Task.sleep(for: .milliseconds(50))

            if let modal = NSApp.modalWindow {
                NSApp.abortModal()
                for window in NSApp.windows {
                    if let sheet = window.attachedSheet {
                        window.endSheet(sheet)
                        sheet.orderOut(nil)
                    }
                }
                modal.orderOut(nil)
            } else {
                for window in NSApp.windows {
                    if let sheet = window.attachedSheet {
                        window.endSheet(sheet)
                        sheet.orderOut(nil)
                    }
                }
            }

            // Wait up to 400ms for all modal windows and attached sheets to close.
            for _ in 0..<16 {
                let hasModal = NSApp.modalWindow != nil
                let hasSheet = NSApp.windows.contains { $0.attachedSheet != nil }
                if !hasModal && !hasSheet { break }
                for window in NSApp.windows {
                    if let sheet = window.attachedSheet {
                        window.endSheet(sheet)
                        sheet.orderOut(nil)
                    }
                }
                if let modal = NSApp.modalWindow {
                    NSApp.abortModal()
                    modal.orderOut(nil)
                }
                try? await Task.sleep(for: .milliseconds(25))
            }

            NSApp.terminate(nil)

            // Safety fallback if AppKit still declined to exit after 500ms.
            try? await Task.sleep(for: .milliseconds(500))
            (NSApp.delegate as? AppDelegate)?.performTerminationCleanupIfNeeded()
            Foundation.exit(0)
        }
    }
}

import AppKit
import SwiftUI

extension CoreService {
    func restartManaged() async throws {
        guard settings.mode == .managed, isRunning, !isStopping else { return }
        let previous = settings
        stop()
        let deadline = Date().addingTimeInterval(10)
        while isRunning, Date() < deadline { try await Task.sleep(for: .milliseconds(100)) }
        guard !isRunning, settings == previous else { throw CoreFailure("核心仍在退出或设置已更改，请从服务器页启动。") }
        try start()
    }
}

struct MIVServerHero: View {
    @ObservedObject var service: CoreService
    var onApplyAndRestart: (() async -> Void)? = nil
    @EnvironmentObject private var navigation: NavigationState
    @Environment(\.omlxTheme) private var theme

    private var appTitle: String {
        let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? ""
        let trimmed = version.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? "MIV" : "MIV \(trimmed)"
    }

    private var pillStatus: StatusPill.Status {
        if service.isStopping { return .stopping }
        if let health = service.health {
            switch health.status {
            case "ok": return .running
            case "degraded":
                return .custom(color: theme.amberDot,
                               label: String(localized: "server.hero.pill.unresponsive", defaultValue: "Unresponsive"),
                               fillBg: true)
            case "shutting_down": return .stopping
            default: return .error
            }
        }
        if service.settings.mode == .managed {
            if service.isRunning { return .starting }
            return service.serviceMessage != nil ? .error : .stopped
        }
        return service.healthError == nil ? .starting : .error
    }

    private var subtitleText: String {
        if let msg = service.serviceMessage, !msg.isEmpty { return msg }
        if let err = service.healthError, !err.isEmpty { return err }
        if service.settings.mode == .managed {
            let host = service.settings.bindHost
            let port = String(service.settings.port)
            if service.isStopping {
                return String(localized: "server.hero.subtitle.stopping", defaultValue: "Stopping…")
            }
            if service.health != nil {
                return String(localized: "server.hero.subtitle.listening", defaultValue: "Listening on \(host):\(port)")
            }
            if service.isRunning {
                return String(localized: "server.hero.subtitle.starting", defaultValue: "Starting on \(host):\(port)…")
            }
            return String(localized: "server.hero.subtitle.not_running", defaultValue: "Not running")
        }
        return service.browserURL?.absoluteString ?? "—"
    }

    var body: some View {
        HStack(spacing: 16) {
            Image(nsImage: NSApp.applicationIconImage)
                .resizable()
                .interpolation(.high)
                .frame(width: 52, height: 52)
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 10) {
                    Text(appTitle)
                        .font(.omlxText(18, weight: .semibold))
                        .foregroundStyle(theme.text)
                    StatusPill(status: pillStatus)
                }
                Text(subtitleText)
                    .font(.omlxText(11.5))
                    .foregroundStyle(theme.textSecondary)
                    .lineLimit(2)
                    .textSelection(.enabled)
            }
            Spacer(minLength: 12)
            if service.settings.mode == .managed {
                if service.isStopping {
                    Button(String(localized: "server.hero.working", defaultValue: "Working…")) {}
                        .buttonStyle(.omlx(.normal))
                        .disabled(true)
                } else if service.isRunning {
                    HStack(spacing: 6) {
                        Button {
                            Task {
                                if let onApplyAndRestart {
                                    await onApplyAndRestart()
                                } else {
                                    do { try await service.restartManaged() }
                                    catch { navigation.notice = error.localizedDescription }
                                }
                            }
                        } label: {
                            Label(String(localized: "server.hero.restart", defaultValue: "Restart"),
                                  systemImage: "arrow.clockwise")
                                .labelStyle(.titleAndIcon)
                        }
                        .buttonStyle(.omlx(.normal))

                        Button {
                            service.stop()
                        } label: {
                            Label(String(localized: "server.hero.stop", defaultValue: "Stop"),
                                  systemImage: "stop.fill")
                                .labelStyle(.titleAndIcon)
                        }
                        .buttonStyle(.omlx(.destructive))
                    }
                } else {
                    Button {
                        do { try service.start() }
                        catch {
                            navigation.section = .server
                            navigation.notice = error.localizedDescription
                        }
                    } label: {
                        Label(String(localized: "server.hero.start", defaultValue: "Start Server"),
                              systemImage: "play.fill")
                            .labelStyle(.titleAndIcon)
                    }
                    .buttonStyle(.omlx(.primary))
                }
            } else {
                Button {
                    Task { await service.refresh() }
                } label: {
                    Label(String(localized: "common.refresh", defaultValue: "刷新"), systemImage: "arrow.clockwise")
                        .labelStyle(.titleAndIcon)
                }
                .buttonStyle(.omlx(.normal))
                .disabled(service.isRefreshing)
            }
        }
        .padding(18)
        .background(theme.groupBg)
        .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .padding(.horizontal, 14)
        .padding(.bottom, 14)
    }
}

struct MIVStatusScreen: View {
    @ObservedObject var service: CoreService
    @EnvironmentObject private var activity: DashboardActivity
    @EnvironmentObject private var navigation: NavigationState
    @Environment(\.omlxTheme) private var theme
    @AppStorage(NumberScale.storageKey) private var numberScale = NumberScale.compact.rawValue

    @ObservedObject private var updater = MIVUpdateController.shared
    @State private var scope = "session"
    @State private var showingClearStatsConfirm = false
    @State private var showingClearHotConfirm = false
    @State private var cacheNotice: String?
    @State private var autoCheckUpdates = MIVManagement.settings.autoCheckUpdates
    @State private var autoDownloadUpdates = MIVManagement.settings.autoDownloadUpdates
    @State private var autoNotifyUpdates = MIVManagement.settings.autoNotifyUpdates
    @State private var updateChannel = MIVManagement.settings.updateChannel

    private var activeModels: [CoreModel] { service.health?.models ?? [] }

    private var serverUptimeText: String {
        guard let started = service.serverStartedAt else { return "—" }
        return SystemStatsSampler.formatUptime(Date().timeIntervalSince(started))
    }

    private var thermalState: ProcessInfo.ThermalState {
        ProcessInfo.processInfo.thermalState
    }

    var body: some View {
        let total = scope == "session" ? activity.served : activity.lifetime.usage
        let rates: MetricRates? = {
            if scope == "session" {
                return activity.sessionLast ?? (service.health != nil ? MetricRates(promptTps: 0, generationTps: 0) : nil)
            } else {
                return activity.lifetime.rates ?? (service.health != nil ? MetricRates(promptTps: 0, generationTps: 0) : nil)
            }
        }()

        VStack(alignment: .leading, spacing: 0) {
            MIVServerHero(service: service)

            SectionHeader(String(localized: "status.session_stats", defaultValue: "Serving Stats")) {
                HStack(spacing: 10) {
                    Segmented(selection: $scope, options: [
                        ("session", String(localized: "status.scope.session", defaultValue: "Session")),
                        ("alltime", String(localized: "status.scope.alltime", defaultValue: "All Time")),
                    ])
                    Button {
                        showingClearStatsConfirm = true
                    } label: {
                        Image(systemName: "trash")
                            .font(.system(size: 11, weight: .semibold))
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                    .help(scope == "alltime"
                          ? String(localized: "status.clear.alltime.help", defaultValue: "Clear all-time stats")
                          : String(localized: "status.clear.session.help", defaultValue: "Clear session stats"))
                }
            }
            HStack(alignment: .top, spacing: 10) {
                StatTile(
                    label: String(localized: "status.tile.total", defaultValue: "Total Prefill Tokens"),
                    value: formatted(total.prompt)
                )
                StatTile(
                    label: String(localized: "status.tile.cached", defaultValue: "Cached Tokens"),
                    value: formatted(total.cached)
                )
                StatTile(
                    label: String(localized: "status.tile.cache_efficiency", defaultValue: "Cache Efficiency"),
                    value: formattedEfficiency(total)
                )
            }
            .padding(.horizontal, 14)

            SectionHeader(scope == "session"
                ? String(localized: "status.speed.last.section_label", defaultValue: "最近输出速度")
                : String(localized: "status.speed.cumulative.section_label", defaultValue: "累计速度"))
            HStack(alignment: .top, spacing: 10) {
                StatTile(
                    label: String(localized: "status.speed.prompt_processing.tile", defaultValue: "提示词处理（不含缓存）"),
                    value: rates?.promptTps.map(displayRate) ?? "—"
                )
                StatTile(
                    label: String(localized: "status.speed.token_generation", defaultValue: "Token 生成"),
                    value: rates?.generationTps.map(displayRate) ?? "—"
                )
            }
            .padding(.horizontal, 14)

            SectionHeader(String(localized: "status.section.active_now", defaultValue: "Active Now"))
            ListGroup {
                let extraTransitions = service.modelTransitions.values
                    .filter { t in t.isActive && !activeModels.contains(where: { m in m.id == t.id }) }
                    .sorted { $0.id.localizedStandardCompare($1.id) == .orderedAscending }
                if activeModels.isEmpty && extraTransitions.isEmpty {
                    FreeRow(isLast: true) {
                        Text(String(localized: "status.active_now.empty", defaultValue: "No active models"))
                            .font(.omlxText(DesignTokens.FontSize.callout))
                            .foregroundStyle(theme.textTertiary)
                            .frame(maxWidth: .infinity, alignment: .center)
                            .padding(.vertical, 14)
                    }
                } else {
                    let totalRows = activeModels.count + extraTransitions.count
                    ForEach(Array(activeModels.enumerated()), id: \.element.id) { idx, model in
                        let transition = service.transition(for: model.id)
                        let isLast = idx == totalRows - 1
                        if let transition, transition.isActive {
                            statusTransitionRow(transition, isLast: isLast)
                        } else {
                            Row(label: model.id,
                                sublabel: [model.backend ?? model.backendMode, model.kvDtype, model.specBackend].compactMap { $0 }.joined(separator: " · "),
                                isLast: isLast) {
                                HStack(spacing: 8) {
                                    Text("\(model.activeRequests ?? 0) / \(model.maxConcurrency ?? 0)")
                                        .font(.omlxMono(DesignTokens.FontSize.callout))
                                        .foregroundStyle(theme.textSecondary)
                                    StatusPill(status: (model.activeRequests ?? 0) > 0
                                        ? .custom(color: theme.greenDot, label: String(localized: "status.active_now.badge.generating", defaultValue: "Generating"), fillBg: true)
                                        : .custom(color: theme.textTertiary, label: String(localized: "status.active_now.badge.loaded", defaultValue: "Loaded"), fillBg: true))
                                }
                            }
                        }
                    }
                    ForEach(Array(extraTransitions.enumerated()), id: \.element.id) { idx, transition in
                        statusTransitionRow(transition, isLast: activeModels.count + idx == totalRows - 1)
                    }
                }
            }

            UsageHistory(buckets: activity.savedHours, recording: activity.recording)

            SectionHeader(String(localized: "status.section.system", defaultValue: "System"))
            ListGroup {
                Row(label: String(localized: "status.row.gpu_memory", defaultValue: "GPU Wired Memory")) {
                    Text(activity.system.gpuMemoryInUseBytes.map(SystemStatsSampler.formatBytes) ?? "—")
                        .font(.omlxMono(DesignTokens.FontSize.callout))
                }
                Row(label: String(localized: "status.row.system_ram", defaultValue: "System RAM")) {
                    Text(SystemStatsSampler.formatBytes(activity.system.memory.usedBytes) + " / " + SystemStatsSampler.formatBytes(activity.system.memory.totalBytes))
                        .font(.omlxMono(DesignTokens.FontSize.callout))
                }
                Row(label: String(localized: "status.row.gpu_utilization", defaultValue: "GPU Utilization"),
                    sublabel: String(localized: "status.row.gpu_utilization.sub", defaultValue: "Approximate · active request load")) {
                    Text(percent(activity.system.gpuUsage))
                        .font(.omlxMono(DesignTokens.FontSize.callout))
                }
                Row(label: String(localized: "status.row.thermal_state", defaultValue: "Thermal State")) {
                    thermalPill
                }
                Row(label: String(localized: "status.row.server_uptime", defaultValue: "Server Uptime")) {
                    Text(serverUptimeText)
                        .font(.omlxMono(DesignTokens.FontSize.callout))
                }
                Row(label: String(localized: "status.row.version", defaultValue: "MIV Version"), isLast: true) {
                    Text(service.health?.version ?? (Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "—"))
                        .font(.omlxMono(DesignTokens.FontSize.callout))
                        .foregroundStyle(.secondary)
                }
            }

            SectionHeader(String(localized: "status.section.runtime_cache", defaultValue: "Runtime Cache"),
                          subtitle: MIVManagement.settings.prefixEnabled == false ? "已关闭" : "UMA 统一内存热缓存")
            ListGroup {
                Row(label: String(localized: "status.runtime_cache.memory", defaultValue: "Memory Cache")) {
                    let capGB = MIVManagement.settings.prefixBudget ?? MIVManagementSettings.parseSizeGB(MIVManagement.settings.hotCacheMaxSize) ?? 4.0
                    Text(String(format: "%.1f GB 预算", capGB))
                        .font(.omlxMono(DesignTokens.FontSize.callout))
                }
                FreeRow(isLast: true) {
                    HStack(spacing: 8) {
                        if let cacheNotice {
                            Text(cacheNotice)
                                .font(.omlxText(DesignTokens.FontSize.subheadline))
                                .foregroundStyle(theme.textSecondary)
                        }
                        Spacer()
                        Button(String(localized: "status.runtime_cache.clear_hot", defaultValue: "Clear Memory Cache")) {
                            showingClearHotConfirm = true
                        }
                        .buttonStyle(.omlx(.destructive, size: .small))
                        .disabled(service.health == nil)
                    }
                }
            }

            SectionHeader(String(localized: "status.updates.title", defaultValue: "Updates"))
            ListGroup {
                FreeRow {
                    HStack(spacing: 12) {
                        Squircle(systemSymbol: "arrow.down.circle.fill",
                                 size: 32,
                                 gradient: SquircleGradient.update)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(updatePrimaryText)
                                .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                                .foregroundStyle(theme.text)
                            Text(updateSubtitleText)
                                .font(.omlxText(DesignTokens.FontSize.subheadline))
                                .foregroundStyle(theme.textSecondary)
                        }
                        Spacer(minLength: 8)
                        updateActionButton
                    }
                }
                Row(label: "更新通道", sublabel: "选择接收正式版、候选版或开发版更新") {
                    Popup(selection: Binding(get: { updateChannel }, set: { v in
                        updateChannel = v
                        var s = MIVManagement.settings; s.updateChannel = v; MIVManagement.settings = s
                    }), options: MIVUpdateChannel.allCases.map { ($0.rawValue, $0.title) })
                }
                Row(label: String(localized: "status.updates.auto_check", defaultValue: "Automatically Check"),
                    sublabel: String(localized: "status.updates.auto_check.sub", defaultValue: "Look for updates daily in the background")) {
                    RowSwitch(isOn: Binding(get: { autoCheckUpdates }, set: { v in
                        autoCheckUpdates = v
                        var s = MIVManagement.settings; s.autoCheckUpdates = v; MIVManagement.settings = s
                        updater.scheduleTimer()
                    }))
                }
                Row(label: "后台自动下载",
                    sublabel: "发现新版本时自动在后台静默下载 DMG 并暂存，就绪后可一键重启替换") {
                    RowSwitch(isOn: Binding(get: { autoDownloadUpdates }, set: { v in
                        autoDownloadUpdates = v
                        var s = MIVManagement.settings; s.autoDownloadUpdates = v; MIVManagement.settings = s
                    }))
                }
                Row(label: String(localized: "status.updates.auto_download", defaultValue: "Notify About Updates"),
                    sublabel: String(localized: "status.updates.auto_download.sub", defaultValue: "Show the release notes when an update is found"),
                    isLast: true) {
                    RowSwitch(isOn: Binding(get: { autoNotifyUpdates }, set: { v in
                        autoNotifyUpdates = v
                        var s = MIVManagement.settings; s.autoNotifyUpdates = v; MIVManagement.settings = s
                    }))
                }
            }

            FooterBar(error: service.healthError)
        }
        .confirmationDialog(
            scope == "alltime"
                ? String(localized: "status.confirm.clear_alltime", defaultValue: "Clear all-time stats? This cannot be undone.")
                : String(localized: "status.confirm.clear_session", defaultValue: "Clear session stats?"),
            isPresented: $showingClearStatsConfirm,
            titleVisibility: .visible
        ) {
            Button(String(localized: "status.confirm.clear_button", defaultValue: "Clear"), role: .destructive) {
                activity.clear(allTime: scope == "alltime")
            }
            Button(String(localized: "common.cancel", defaultValue: "Cancel"), role: .cancel) {}
        }
        .confirmationDialog(
            String(localized: "status.confirm.clear_hot", defaultValue: "Clear the in-memory KV cache for all loaded models?"),
            isPresented: $showingClearHotConfirm,
            titleVisibility: .visible
        ) {
            Button(String(localized: "status.confirm.clear_button", defaultValue: "Clear"), role: .destructive) {
                Task {
                    do {
                        let freed = try await service.clearRuntimeCache()
                        cacheNotice = "已释放内存缓存：\(SystemStatsSampler.formatBytes(UInt64(max(0, freed))))"
                    } catch {
                        cacheNotice = error.localizedDescription
                    }
                }
            }
            Button(String(localized: "common.cancel", defaultValue: "Cancel"), role: .cancel) {}
        }
    }

    @ViewBuilder
    private func statusTransitionRow(_ transition: CoreModelTransition, isLast: Bool) -> some View {
        let frac = MIVModelTransitionFormat.progressFraction(for: transition)
        let speedText = MIVModelTransitionFormat.formatSpeed(transition.bytesPerSecond)
        let byteText = MIVModelTransitionFormat.formatByteProgress(done: transition.bytesDone, total: transition.bytesTotal)
        let phaseText = MIVModelTransitionFormat.phaseLabel(for: transition)
        FreeRow(isLast: isLast, verticalPadding: 9) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Text(transition.id)
                        .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                        .foregroundStyle(theme.text)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer(minLength: 8)
                    if transition.isUnloading {
                        StatusPill(status: .custom(
                            color: theme.amberDot,
                            label: String(localized: "models.active.badge.unloading", defaultValue: "Unloading"),
                            fillBg: true
                        ))
                    } else {
                        StatusPill(status: .custom(
                            color: theme.blueDot,
                            label: String(localized: "models.active.badge.loading", defaultValue: "Loading"),
                            fillBg: true
                        ))
                        if let speedText {
                            Text(speedText)
                                .font(.omlxMono(DesignTokens.FontSize.subheadline, weight: .semibold))
                                .monospacedDigit()
                                .foregroundStyle(theme.accent)
                        }
                        Text(MIVModelTransitionFormat.percentText(for: transition))
                            .font(.omlxMono(DesignTokens.FontSize.subheadline, weight: .semibold))
                            .monospacedDigit()
                            .foregroundStyle(theme.textSecondary)
                            .frame(minWidth: 34, alignment: .trailing)
                    }
                }
                if transition.isLoading {
                    ProgressBar(progress: max(0.015, frac), colors: [theme.blueDot, theme.accent])
                }
                HStack(spacing: 6) {
                    Text(phaseText)
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textSecondary)
                        .lineLimit(1)
                    Spacer(minLength: 8)
                    if transition.isLoading, let byteText {
                        Text(byteText)
                            .font(.omlxMono(DesignTokens.FontSize.subheadline))
                            .monospacedDigit()
                            .foregroundStyle(theme.textSecondary)
                    }
                }
            }
        }
    }

    private var updatePrimaryText: String {
        switch updater.state {
        case .idle, .upToDate:
            return String(localized: "status.updates.up_to_date_primary", defaultValue: "MIV is up to date")
        case .checking:
            return "正在检查更新…"
        case .available(let u):
            return "发现新版本 MIV \(u.version)"
        case .downloading(let u, let pct):
            return "正在下载 MIV \(u.version)（\(pct)%）"
        case .ready(let u, _):
            return "MIV \(u.version) 已下载就绪"
        case .error:
            return "更新检查失败"
        }
    }

    private var updateSubtitleText: String {
        let cur = "当前版本 \(MIVReleasesChecker.currentVersion)"
        switch updater.state {
        case .idle(let d):
            if let d { return "\(cur) · 上次检查 \(d.formatted(date: .abbreviated, time: .shortened))" }
            return cur
        case .upToDate(let d):
            return "\(cur) · 刚刚检查（\(d.formatted(date: .omitted, time: .shortened))）"
        case .checking:
            return "\(cur) · 正在查询 GitHub Releases…"
        case .available(let u):
            return "\(cur) → \(u.tagName)"
        case .downloading(_, let pct):
            return "正在后台下载 DMG 安装包（\(pct)%）…"
        case .ready(let u, _):
            return "\(cur) → \(u.tagName) · 已校验签名，点击立即安装并重启"
        case .error(let msg):
            return msg
        }
    }

    @ViewBuilder
    private var updateActionButton: some View {
        switch updater.state {
        case .checking:
            Button("检查中…") {}
                .buttonStyle(.omlx(.normal, size: .small))
                .disabled(true)
        case .downloading(_, let pct):
            Button("下载中 \(pct)%") {}
                .buttonStyle(.omlx(.normal, size: .small))
                .disabled(true)
        case .available:
            Button("查看更新") { updater.openConfirmation() }
                .buttonStyle(.omlx(.primary, size: .small))
        case .ready:
            Button("安装并重启") { updater.openConfirmation() }
                .buttonStyle(.omlx(.primary, size: .small))
        case .idle, .upToDate, .error:
            Button(String(localized: "status.updates.check", defaultValue: "Check Now")) {
                Task { await updater.checkForUpdates(userInitiated: true) }
            }
            .buttonStyle(.omlx(.normal, size: .small))
        }
    }

    @ViewBuilder
    private var thermalPill: some View {
        switch thermalState {
        case .nominal:
            StatusPill(status: .custom(color: theme.greenDot, label: String(localized: "status.thermal.nominal", defaultValue: "Nominal"), fillBg: true))
        case .fair:
            StatusPill(status: .custom(color: theme.amberDot, label: String(localized: "status.thermal.fair", defaultValue: "Fair"), fillBg: true))
        case .serious:
            StatusPill(status: .custom(color: theme.amberDot, label: String(localized: "status.thermal.serious", defaultValue: "Serious"), fillBg: true))
        case .critical:
            StatusPill(status: .custom(color: theme.redDot, label: String(localized: "status.thermal.critical", defaultValue: "Critical"), fillBg: true))
        @unknown default:
            Text("—").font(.omlxMono(DesignTokens.FontSize.callout))
        }
    }

    private func formattedEfficiency(_ usage: DashboardActivity.Usage) -> String {
        if scope == "session", service.health == nil { return "—" }
        let ratio = usage.prompt > 0 ? usage.cached / usage.prompt : 0
        return ratio.formatted(.percent.precision(.fractionLength(1)))
    }

    private func percent(_ fraction: Double?) -> String {
        fraction?.formatted(.percent.precision(.fractionLength(0))) ?? "—"
    }

    private func formatted(_ value: Double) -> String {
        guard value.isFinite, let number = Int(exactly: value.rounded()) else { return "—" }
        if scope == "session", service.health == nil { return "—" }
        return numberScale == NumberScale.exact.rawValue ? number.formatted() : CountFormat.compact(number)
    }
}

private struct StatTile: View {
    enum AccentRole { case neutral, success, warning, danger }

    let label: String
    let value: String
    var sub: String?
    var accentRole: AccentRole = .neutral

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(label)
                .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .medium))
                .foregroundStyle(theme.textSecondary)
                .textCase(.uppercase)
                .kerning(0.6)
                .multilineTextAlignment(.center)
                .frame(maxWidth: .infinity)
            Text(value)
                .font(.omlxText(DesignTokens.FontSize.title1, weight: .semibold))
                .kerning(-0.5)
                .foregroundStyle(accentColor)
                .frame(maxWidth: .infinity)
            if let sub {
                Text(sub)
                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textTertiary)
                    .multilineTextAlignment(.center)
                    .frame(maxWidth: .infinity)
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, minHeight: 96, alignment: .center)
        .background(theme.groupBg)
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
    }

    private var accentColor: Color {
        switch accentRole {
        case .neutral: return theme.text
        case .success: return theme.greenDot
        case .warning: return theme.amberDot
        case .danger:  return theme.redDot
        }
    }
}

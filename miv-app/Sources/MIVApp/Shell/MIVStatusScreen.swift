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
    var showsDetails = false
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
        if let warn = service.modelTransitionNotice, !warn.isEmpty { return warn }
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

    private var detailChips: [(String, String)] {
        let appVersion = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "—"
        var chips: [(String, String)] = [("核心版本", service.health?.version ?? appVersion)]
        if let started = service.serverStartedAt, service.health != nil {
            chips.append(("已运行", SystemStatsSampler.formatUptime(Date().timeIntervalSince(started))))
        }
        if let health = service.health {
            chips.append(("并发", "\(health.activeRequests ?? 0) / \(health.maxConcurrency ?? 0)"))
        }
        chips.append(("时间", Date().formatted(date: .omitted, time: .shortened)))
        return chips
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
                if showsDetails {
                    HStack(spacing: 6) {
                        ForEach(detailChips, id: \.0) { label, value in
                            HStack(spacing: 4) {
                                Text(label).foregroundStyle(theme.textTertiary)
                                Text(value).foregroundStyle(theme.textSecondary).monospacedDigit()
                            }
                            .font(.omlxText(DesignTokens.FontSize.subheadline))
                            .padding(.horizontal, 7)
                            .padding(.vertical, 2)
                            .background(theme.controlBg, in: Capsule())
                        }
                    }
                    .padding(.top, 3)
                }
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

    @ObservedObject private var updater = MIVUpdateController.shared
    @AppStorage(LiveWindow.storageKey) private var liveWindowRaw = LiveWindow.m10.rawValue
    @AppStorage(UsageRange.storageKey) private var usageRangeRaw = UsageRange.d7.rawValue
    @AppStorage(UsageChartStyle.storageKey) private var usageStyleRaw = UsageChartStyle.bar.rawValue
    @State private var expandedMetric: LiveMetric?
    @State private var cancellingRequestIDs: Set<String> = []
    @State private var showingClearStatsConfirm = false
    @State private var showingClearHotConfirm = false
    @State private var showingClearColdConfirm = false
    @State private var showingClearVisionConfirm = false
    @State private var hotClearBusy = false
    @State private var coldClearBusy = false
    @State private var visionClearBusy = false
    @State private var slotActionBusyModelID: String?
    @State private var slotActionNotices: [String: String] = [:]
    @State private var cacheNotice: String?
    @State private var coldCacheNotice: String?
    @State private var visionCacheNotice: String?
    @State private var autoCheckUpdates = MIVManagement.settings.autoCheckUpdates
    @State private var autoDownloadUpdates = MIVManagement.settings.autoDownloadUpdates
    @State private var autoNotifyUpdates = MIVManagement.settings.autoNotifyUpdates
    @State private var updateChannel = MIVManagement.settings.updateChannel

    private var activeModels: [CoreModel] { service.health?.models ?? [] }

    private var liveWindow: Binding<LiveWindow> {
        Binding(get: { LiveWindow(rawValue: liveWindowRaw) ?? .m10 }, set: { liveWindowRaw = $0.rawValue })
    }
    private var usageRange: Binding<UsageRange> {
        Binding(get: { UsageRange(rawValue: usageRangeRaw) ?? .d7 }, set: { usageRangeRaw = $0.rawValue })
    }
    private var usageStyle: Binding<UsageChartStyle> {
        Binding(get: { UsageChartStyle(rawValue: usageStyleRaw) ?? .bar }, set: { usageStyleRaw = $0.rawValue })
    }

    var body: some View {
        let window = liveWindow.wrappedValue
        VStack(alignment: .leading, spacing: 0) {
            MIVServerHero(service: service, showsDetails: true)

            SectionHeader("实时速度") {
                Segmented(selection: liveWindow, options: LiveWindow.allCases.map { ($0, $0.label) })
                    .fixedSize()
            }
            HStack(alignment: .top, spacing: 10) {
                LiveChartCard(metric: .prefill, history: activity.history, window: window) { expandedMetric = $0 }
                LiveChartCard(metric: .decode, history: activity.history, window: window) { expandedMetric = $0 }
            }
            .padding(.horizontal, 14)

            SectionHeader("用量统计") {
                HStack(spacing: 14) {
                    Segmented(selection: usageRange, options: UsageRange.allCases.map { ($0, $0.label) })
                        .fixedSize()
                    Segmented(selection: usageStyle,
                              options: UsageChartStyle.allCases.map { ($0, $0.shortLabel) })
                        .fixedSize()
                        .help("图表样式：柱状图 / 折线图 / 热力图")
                    Button {
                        showingClearStatsConfirm = true
                    } label: {
                        Image(systemName: "trash").font(.system(size: 11, weight: .semibold))
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                    .help("清除用量历史")
                }
            }
            UsageStatsPanel(buckets: activity.savedHours, recording: activity.recording,
                            range: usageRange.wrappedValue, style: usageStyle.wrappedValue)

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
                            activeModelRow(model, isLast: isLast)
                        }
                    }
                    ForEach(Array(extraTransitions.enumerated()), id: \.element.id) { idx, transition in
                        statusTransitionRow(transition, isLast: activeModels.count + idx == totalRows - 1)
                    }
                }
            }

            SectionHeader(String(localized: "status.section.system", defaultValue: "System")) {
                Segmented(selection: liveWindow, options: LiveWindow.allCases.map { ($0, $0.label) })
                    .fixedSize()
            }
            systemMemoryCard
            HStack(alignment: .top, spacing: 10) {
                LiveChartCard(metric: .gpu, history: activity.history, window: window) { expandedMetric = $0 }
                LiveChartCard(metric: .temp, history: activity.history, window: window) { expandedMetric = $0 }
            }
            .padding(.horizontal, 14)

            SectionHeader(String(localized: "status.section.runtime_cache", defaultValue: "Runtime Cache"),
                          subtitle: "L1 统一内存热缓存 + L2 SSD 冷缓存池 + 视觉缓存")
            ListGroup {
                runtimeHotCacheRow
                runtimeColdCacheRow
                runtimeVisionCacheRow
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
                    sublabel: "关闭时（默认）发现更新先弹窗确认再下载；开启后自动静默下载并在就绪后提示重启") {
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
        .onAppear {
            let s = MIVManagement.settings
            autoCheckUpdates = s.autoCheckUpdates
            autoDownloadUpdates = s.autoDownloadUpdates
            autoNotifyUpdates = s.autoNotifyUpdates
            updateChannel = s.updateChannel
        }
        .confirmationDialog(
            String(localized: "status.confirm.clear_alltime", defaultValue: "Clear all-time stats? This cannot be undone."),
            isPresented: $showingClearStatsConfirm,
            titleVisibility: .visible
        ) {
            Button(String(localized: "status.confirm.clear_button", defaultValue: "Clear"), role: .destructive) {
                activity.clear(allTime: true)
            }
            Button(String(localized: "common.cancel", defaultValue: "Cancel"), role: .cancel) {}
        }
        .confirmationDialog(
            "清空所有已加载模型的 L1 内存热缓存（包含 SharedPinned 固定前缀）？\n不会删除 L2 SSD 冷缓存，且不会把本次清空的缓存落盘。",
            isPresented: $showingClearHotConfirm,
            titleVisibility: .visible
        ) {
            Button(String(localized: "status.confirm.clear_button", defaultValue: "Clear"), role: .destructive) {
                Task {
                    hotClearBusy = true
                    defer { hotClearBusy = false }
                    do {
                        let res = try await service.clearRuntimeCache(scope: "hot", includePinned: true)
                        let freed = UInt64(max(0, res.hotFreedBytes ?? res.freedBytes))
                        let entries = res.hotEvictedEntries ?? 0
                        cacheNotice = "已清空内存热缓存：释放 \(SystemStatsSampler.formatBytes(freed))（移除 \(entries) 条）"
                        await service.refresh()
                    } catch {
                        cacheNotice = error.localizedDescription
                    }
                }
            }
            Button(String(localized: "common.cancel", defaultValue: "Cancel"), role: .cancel) {}
        }
        .confirmationDialog(
            "清空共享 SSD 冷缓存池（包含固定会话与未加载模型目录）？\n不会影响当前内存中的 L1 热缓存。",
            isPresented: $showingClearColdConfirm,
            titleVisibility: .visible
        ) {
            Button(String(localized: "status.confirm.clear_button", defaultValue: "Clear"), role: .destructive) {
                Task {
                    coldClearBusy = true
                    defer { coldClearBusy = false }
                    do {
                        let res = try await service.clearRuntimeCache(scope: "cold", includePinned: true)
                        let freed = UInt64(max(0, res.coldFreedBytes ?? res.freedBytes))
                        let deleted = res.coldDeletedSessions ?? 0
                        coldCacheNotice = "已清空 SSD 冷缓存：释放 \(SystemStatsSampler.formatBytes(freed))（删除 \(deleted) 个会话）"
                        await service.refresh()
                    } catch {
                        coldCacheNotice = error.localizedDescription
                    }
                }
            }
            Button(String(localized: "common.cancel", defaultValue: "Cancel"), role: .cancel) {}
        }
        .confirmationDialog(
            "清空当前所有视觉缓存（图片预处理与 ViT 特征嵌入）？\n不会影响文本 L1 热缓存与 L2 SSD 冷缓存。",
            isPresented: $showingClearVisionConfirm,
            titleVisibility: .visible
        ) {
            Button(String(localized: "status.confirm.clear_button", defaultValue: "Clear"), role: .destructive) {
                Task {
                    visionClearBusy = true
                    defer { visionClearBusy = false }
                    do {
                        let res = try await service.clearRuntimeCache(scope: "vision", includePinned: true)
                        let freed = UInt64(max(0, res.visionFreedBytes ?? res.freedBytes))
                        let entries = res.visionEvictedEntries ?? 0
                        visionCacheNotice = "已清空视觉缓存：释放 \(SystemStatsSampler.formatBytes(freed))（移除 \(entries) 条）"
                        await service.refresh()
                    } catch {
                        visionCacheNotice = error.localizedDescription
                    }
                }
            }
            Button(String(localized: "common.cancel", defaultValue: "Cancel"), role: .cancel) {}
        }
        .sheet(item: $expandedMetric) { metric in
            LiveChartDetailSheet(metric: metric, activity: activity, window: window)
                .environment(\.omlxTheme, theme)
        }
    }

    // MARK: Active models

    @ViewBuilder
    private func activeModelRow(_ model: CoreModel, isLast: Bool) -> some View {
        let active = model.activeRequests ?? 0
        let clients = (model.clients ?? []).filter { ($0.activeRequests ?? 0) > 0 }
            .sorted { ($0.activeRequests ?? 0) > ($1.activeRequests ?? 0) }
        let longPrefillRequests = clients.flatMap { client in
            (client.requests ?? []).filter(\.isLongPrefill)
        }
        let hasLongPrefill = !longPrefillRequests.isEmpty
        let generatingTotal = clients.reduce(0) { sum, client in
            if let gen = client.generatingActive {
                return sum + gen
            }
            let pre = client.prefillActive ?? 0
            return sum + max(0, (client.activeRequests ?? 0) - pre)
        }
        let pillBadge: StatusPill.Status = {
            if hasLongPrefill && generatingTotal > 0 {
                return .custom(color: theme.blueDot, label: "预填充 + 生成", fillBg: true)
            }
            if hasLongPrefill {
                return .custom(color: theme.blueDot, label: "预填充中", fillBg: true)
            }
            if active > 0 {
                return .custom(color: theme.greenDot, label: String(localized: "status.active_now.badge.generating", defaultValue: "Generating"), fillBg: true)
            }
            return .custom(color: theme.textTertiary, label: String(localized: "status.active_now.badge.loaded", defaultValue: "Loaded"), fillBg: true)
        }()
        let prefillClients = clients.filter { client in
            (client.requests ?? []).contains(where: \.isLongPrefill)
        }
        let compactClients = clients.filter { client in
            !(client.requests ?? []).contains(where: \.isLongPrefill)
        }

        FreeRow(isLast: isLast, verticalPadding: 9) {
            VStack(alignment: .leading, spacing: 7) {
                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(model.id)
                            .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                            .foregroundStyle(theme.text)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Text([model.backend ?? model.backendMode, model.kvDtype, model.specBackend].compactMap { $0 }.joined(separator: " · "))
                            .font(.omlxText(DesignTokens.FontSize.subheadline))
                            .foregroundStyle(theme.textSecondary)
                            .lineLimit(1)
                    }
                    Spacer(minLength: 8)
                    let cfgConc = model.configuredMaxConcurrency ?? model.maxConcurrency ?? 0
                    let readySlots = model.readySlots ?? cfgConc
                    let buildingSlots = model.buildingSlots ?? 0
                    let capped = model.slotMemoryCapped ?? false
                    HStack(spacing: 5) {
                        Text(readySlots < cfgConc ? "\(active) / \(readySlots) (\(cfgConc))" : "\(active) / \(cfgConc)")
                            .font(.omlxMono(DesignTokens.FontSize.callout))
                            .foregroundStyle(theme.textSecondary)
                            .help(String(localized: "status.slots.counter.help", defaultValue: "Active / ready (configured) concurrency slots"))
                        if buildingSlots > 0 {
                            Text(String(localized: "status.slots.expanding", defaultValue: "Expanding…"))
                                .font(.omlxText(DesignTokens.FontSize.caption, weight: .medium))
                                .foregroundStyle(theme.blueDot)
                        } else if capped {
                            Text(String(localized: "status.slots.memory_capped", defaultValue: "Memory-capped"))
                                .font(.omlxText(DesignTokens.FontSize.caption, weight: .medium))
                                .foregroundStyle(theme.amberDot)
                        }
                    }
                    StatusPill(status: pillBadge)
                }

                if (model.slotMemoryCapped == true) || !(model.slotCapacityWarning ?? "").isEmpty {
                    slotMemoryAdvisoryCard(model)
                }

                // Inline merged Key + Long Prefill progress cards (zero duplication with Key capsules).
                ForEach(prefillClients, id: \.self) { client in
                    mergedPrefillClientCard(client)
                }

                if !compactClients.isEmpty {
                    FlowLayout(spacing: 6, lineSpacing: 6) {
                        ForEach(compactClients, id: \.self) { client in
                            HStack(spacing: 5) {
                                Image(systemName: "key.fill")
                                    .font(.system(size: 9, weight: .semibold))
                                    .foregroundStyle(theme.accent)
                                Text(client.displayName)
                                    .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .medium))
                                    .foregroundStyle(theme.text)
                                Text("\(client.activeRequests ?? 0) 并发")
                                    .font(.omlxMono(DesignTokens.FontSize.caption, weight: .semibold))
                                    .foregroundStyle(theme.greenDot)
                            }
                            .padding(.horizontal, 8)
                            .padding(.vertical, 3)
                            .background(theme.controlBg, in: Capsule())
                        }
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func slotMemoryAdvisoryCard(_ model: CoreModel) -> some View {
        let isBusy = slotActionBusyModelID == model.id
        let topProcs = model.topExternalProcesses ?? []
        let warningText = (model.slotCapacityWarning?.isEmpty == false)
            ? (model.slotCapacityWarning ?? "")
            : String(localized: "status.slots.memory_capped_banner", defaultValue: "Slot expansion paused to protect UMA headroom.")
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .top, spacing: 6) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(theme.amberDot)
                VStack(alignment: .leading, spacing: 2) {
                    Text(warningText)
                        .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .medium))
                        .foregroundStyle(theme.text)
                    if model.slotRecommendMmapPle == true {
                        Text(String(localized: "status.slots.recommend_mmap_ple", defaultValue: "Tip: switching PLE residency to mmap frees RAM for additional concurrency slots."))
                            .font(.omlxText(DesignTokens.FontSize.caption))
                            .foregroundStyle(theme.textSecondary)
                    }
                }
            }
            if !topProcs.isEmpty {
                VStack(alignment: .leading, spacing: 2) {
                    Text(String(localized: "status.slots.top_external_title", defaultValue: "Top external memory consumers (read-only):"))
                        .font(.omlxText(DesignTokens.FontSize.caption, weight: .medium))
                        .foregroundStyle(theme.textSecondary)
                    ForEach(topProcs) { proc in
                        HStack(spacing: 6) {
                            Text("\(proc.name) (PID \(proc.pid))")
                                .font(.omlxMono(DesignTokens.FontSize.caption))
                                .foregroundStyle(theme.textSecondary)
                            Spacer(minLength: 4)
                            Text(SystemStatsSampler.formatBytes(proc.physFootprintBytes))
                                .font(.omlxMono(DesignTokens.FontSize.caption))
                                .foregroundStyle(theme.textTertiary)
                        }
                    }
                }
            }
            if let notice = slotActionNotices[model.id], !notice.isEmpty {
                Text(notice)
                    .font(.omlxText(DesignTokens.FontSize.caption))
                    .foregroundStyle(theme.textSecondary)
            }
            HStack(spacing: 8) {
                Button(String(localized: "status.slots.action.reprobe_expand", defaultValue: "Recheck & Expand Slots")) {
                    slotActionBusyModelID = model.id
                    Task {
                        defer { slotActionBusyModelID = nil }
                        do {
                            let res = try await service.controlModelSlots(modelID: model.id, action: "expand")
                            if res.memoryCapped {
                                slotActionNotices[model.id] = res.warning ?? String(localized: "status.slots.memory_capped", defaultValue: "Memory-capped")
                            } else {
                                slotActionNotices[model.id] = String(format: String(localized: "status.slots.expand_started_fmt", defaultValue: "Expanding slots (%lld ready, %lld building)."), Int64(res.readySlots), Int64(res.buildingSlots))
                            }
                        } catch {
                            slotActionNotices[model.id] = error.localizedDescription
                        }
                    }
                }
                .buttonStyle(.omlx(.normal, size: .small))
                .disabled(isBusy)

                Button(String(localized: "status.slots.action.shrink_and_clear", defaultValue: "Release Idle Slots & Cache")) {
                    slotActionBusyModelID = model.id
                    Task {
                        defer { slotActionBusyModelID = nil }
                        do {
                            let res = try await service.clearHotCacheAndShrinkIdleSlots(includePinned: true)
                            let freed = UInt64(max(0, res.freedBytes))
                            let shrunk = res.slotsShrunk ?? 0
                            slotActionNotices[model.id] = String(format: String(localized: "status.slots.shrink_done_fmt", defaultValue: "Released %lld idle slots & cache (%@ freed)."), Int64(shrunk), SystemStatsSampler.formatBytes(freed))
                        } catch {
                            slotActionNotices[model.id] = error.localizedDescription
                        }
                    }
                }
                .buttonStyle(.omlx(.destructive, size: .small))
                .disabled(isBusy)
            }
        }
        .padding(9)
        .background(theme.amberDot.opacity(0.09), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .strokeBorder(theme.amberDot.opacity(0.28), lineWidth: 0.75)
        )
    }

    @ViewBuilder
    private func mergedPrefillClientCard(_ client: CoreModelClient) -> some View {
        let longReqs = (client.requests ?? []).filter(\.isLongPrefill)
        let otherActive = max(0, (client.activeRequests ?? 0) - longReqs.count)
        VStack(alignment: .leading, spacing: 6) {
            ForEach(longReqs) { req in
                let pct = Int((req.progressFraction * 100.0).rounded())
                let proc = Self.formatTokenCount(req.processedTokens ?? 0)
                let tot = Self.formatTokenCount(req.totalTokens ?? 0)
                let cached = req.cachedTokens ?? 0
                let harnessLabel: String = {
                    let h = (req.harness ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                    if h.isEmpty || h == "未知" { return client.displayName }
                    return "\(h) · \(client.displayName)"
                }()
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 6) {
                        Image(systemName: "key.fill")
                            .font(.system(size: 9, weight: .semibold))
                            .foregroundStyle(theme.accent)
                        Text(harnessLabel)
                            .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .medium))
                            .foregroundStyle(theme.text)
                            .lineLimit(1)
                        if otherActive > 0 && req.id == longReqs.first?.id {
                            Text("+\(otherActive) 生成中")
                                .font(.omlxMono(DesignTokens.FontSize.caption, weight: .semibold))
                                .foregroundStyle(theme.greenDot)
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1)
                                .background(theme.greenDot.opacity(0.12), in: Capsule())
                        }
                        Spacer(minLength: 4)
                        Text("Prefill \(pct)%")
                            .font(.omlxMono(DesignTokens.FontSize.caption, weight: .semibold))
                            .foregroundStyle(theme.blueDot)
                        Text(cached > 0 ? "\(proc) / \(tot)（命中 \(Self.formatTokenCount(cached))）" : "\(proc) / \(tot)")
                            .font(.omlxMono(DesignTokens.FontSize.caption))
                            .monospacedDigit()
                            .foregroundStyle(theme.textSecondary)
                        Button {
                            guard !cancellingRequestIDs.contains(req.id) else { return }
                            cancellingRequestIDs.insert(req.id)
                            Task {
                                defer { cancellingRequestIDs.remove(req.id) }
                                do {
                                    try await service.cancelActiveRequest(id: req.id)
                                } catch {
                                    navigation.notice = error.localizedDescription
                                }
                            }
                        } label: {
                            Image(systemName: "xmark")
                                .font(.system(size: 9, weight: .bold))
                                .foregroundStyle(theme.textSecondary)
                                .frame(width: 16, height: 16)
                                .background(theme.textTertiary.opacity(0.16), in: Circle())
                        }
                        .buttonStyle(.plain)
                        .disabled(cancellingRequestIDs.contains(req.id))
                        .help("取消此长预填充请求")
                    }
                    ProgressBar(progress: max(0.015, req.progressFraction), colors: [theme.blueDot, theme.accent])
                    HStack(spacing: 8) {
                        if let spd = req.speedTps, spd > 0 {
                            Text(String(format: "%.0f tok/s", spd))
                                .font(.omlxMono(DesignTokens.FontSize.caption, weight: .medium))
                                .foregroundStyle(theme.accent)
                                .monospacedDigit()
                        } else {
                            Text("计算中…")
                                .font(.omlxText(DesignTokens.FontSize.caption))
                                .foregroundStyle(theme.textTertiary)
                        }
                        Spacer()
                        if let eta = req.etaSeconds, eta > 0 {
                            Text("剩余约 \(Self.formatEtaSeconds(eta))")
                                .font(.omlxMono(DesignTokens.FontSize.caption))
                                .foregroundStyle(theme.textSecondary)
                                .monospacedDigit()
                        }
                    }
                }
            }
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 7)
        .background(theme.controlBg, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
    }

    private static func formatTokenCount(_ count: Int) -> String {
        if count >= 100_000 {
            return String(format: "%.0fK", Double(count) / 1000.0)
        }
        if count >= 10_000 {
            return String(format: "%.1fK", Double(count) / 1000.0)
        }
        if count >= 1_000 {
            return String(format: "%.1fK", Double(count) / 1000.0)
        }
        return "\(count)"
    }

    private static func formatEtaSeconds(_ seconds: Double) -> String {
        let s = max(1, Int(seconds.rounded()))
        if s >= 60 {
            return "\(s / 60)m \(s % 60)s"
        }
        return "\(s)s"
    }

    // MARK: System memory

    private var systemMemoryCard: some View {
        let mem = activity.system.memory
        var weights: UInt64 = 0
        var runtime: UInt64 = 0
        var kvOffloaded: UInt64 = 0
        var kvOffloadedModels = 0
        let library = activeModels.isEmpty ? [] : service.libraryRows
        for model in activeModels {
            let resident = UInt64(max(0, model.residentMemoryBytes ?? 0))
            let disk = library.first(where: { $0.apiID == model.id })
                .map { UInt64(max(0, service.metadata(for: $0).sizeBytes)) } ?? 0
            let w = disk > 0 ? min(resident, disk) : resident
            weights += w
            runtime += resident - w
            if let offloaded = model.kvmemOffloadedBytes, offloaded > 0 {
                kvOffloaded += offloaded
                kvOffloadedModels += 1
            }
        }
        let miv = weights + runtime
        let other = mem.usedBytes > miv ? mem.usedBytes - miv : 0
        let free = mem.totalBytes > miv + other ? mem.totalBytes - miv - other : 0
        let segments = [
            MemorySegment(id: "weights", label: "模型权重", bytes: weights, color: theme.blueDot),
            MemorySegment(id: "kv", label: "KV 缓存 / 运行时", bytes: runtime, color: Color.teal),
            MemorySegment(id: "other", label: "系统与其他", bytes: other, color: theme.amberDot),
            MemorySegment(id: "free", label: "空闲", bytes: free, color: theme.textTertiary.opacity(0.22)),
        ]
        return VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .firstTextBaseline) {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Text("统一内存")
                        .font(.omlxText(DesignTokens.FontSize.callout, weight: .medium))
                        .foregroundStyle(theme.text)
                    Text("UMA")
                        .font(.omlxMono(DesignTokens.FontSize.caption, weight: .medium))
                        .foregroundStyle(theme.textTertiary)
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(theme.controlBg, in: RoundedRectangle(cornerRadius: 4, style: .continuous))
                }
                Spacer()
                Text("已用 \(SystemStatsSampler.formatBytes(mem.totalBytes - free)) / \(SystemStatsSampler.formatTotalBytes(mem.totalBytes))")
                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textSecondary)
                    .monospacedDigit()
            }
            MemoryBar(segments: segments, totalBytes: mem.totalBytes)

            Divider().overlay(theme.separator)

            HStack(alignment: .top, spacing: 14) {
                VStack(alignment: .leading, spacing: 5) {
                    HStack(spacing: 6) {
                        Image(systemName: "internaldrive")
                            .font(.system(size: 10, weight: .medium))
                            .foregroundStyle(mem.swapUsedBytes > 0 ? Color.indigo : theme.textTertiary)
                        Text("系统 SSD Swap")
                            .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .medium))
                            .foregroundStyle(theme.textSecondary)
                        Spacer(minLength: 4)
                        Text(mem.swapTotalBytes > 0
                             ? "\(SystemStatsSampler.formatBytes(mem.swapUsedBytes)) / \(SystemStatsSampler.formatBytes(mem.swapTotalBytes))"
                             : "0 MB")
                            .font(.omlxMono(DesignTokens.FontSize.subheadline, weight: .medium))
                            .foregroundStyle(mem.swapTotalBytes > 0 ? theme.text : theme.textTertiary)
                            .monospacedDigit()
                    }
                    Group {
                        if mem.swapTotalBytes > 0 {
                            let ratio = min(1, max(0, Double(mem.swapUsedBytes) / Double(mem.swapTotalBytes)))
                            GeometryReader { geo in
                                ZStack(alignment: .leading) {
                                    RoundedRectangle(cornerRadius: 3, style: .continuous)
                                        .fill(theme.textTertiary.opacity(0.18))
                                    if mem.swapUsedBytes > 0 {
                                        RoundedRectangle(cornerRadius: 3, style: .continuous)
                                            .fill(Color.indigo)
                                            .frame(width: max(3, geo.size.width * CGFloat(ratio)))
                                    }
                                }
                            }
                            .frame(height: 6)
                            .help("系统 SSD 交换空间 · 独立于上方物理 UMA")
                        } else {
                            Text("未占用磁盘交换 · 独立于 UMA")
                                .font(.omlxText(DesignTokens.FontSize.caption))
                                .foregroundStyle(theme.textTertiary)
                        }
                    }
                    .frame(height: 14, alignment: .leading)
                }
                .frame(maxWidth: .infinity, alignment: .leading)

                Rectangle()
                    .fill(theme.separator)
                    .frame(width: 1, height: 32)

                VStack(alignment: .leading, spacing: 5) {
                    HStack(spacing: 6) {
                        Image(systemName: "internaldrive")
                            .font(.system(size: 10, weight: .medium))
                            .foregroundStyle(kvOffloaded > 0 ? Color.teal : theme.textTertiary)
                        Text("KV 磁盘卸载")
                            .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .medium))
                            .foregroundStyle(theme.textSecondary)
                        Spacer(minLength: 4)
                        Text(SystemStatsSampler.formatBytes(kvOffloaded))
                            .font(.omlxMono(DesignTokens.FontSize.subheadline, weight: .medium))
                            .foregroundStyle(kvOffloaded > 0 ? theme.text : theme.textTertiary)
                            .monospacedDigit()
                    }
                    Group {
                        if kvOffloaded > 0 {
                            Text("来自 \(kvOffloadedModels) 个活跃模型 · 独立于 UMA")
                        } else {
                            Text("当前无 KV 卸载 · 独立于 UMA")
                        }
                    }
                    .font(.omlxText(DesignTokens.FontSize.caption))
                    .foregroundStyle(theme.textTertiary)
                    .frame(height: 14, alignment: .leading)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(14)
        .background(theme.groupBg)
        .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .padding(.horizontal, 14)
        .padding(.bottom, 10)
    }

    // MARK: Runtime cache (L1 + L2)

    @ViewBuilder
    private var runtimeHotCacheRow: some View {
        let hot = service.health?.hotCache
        let fallbackBudgetGB = MIVManagement.settings.prefixBudget
            ?? MIVManagementSettings.parseSizeGB(MIVManagement.settings.hotCacheMaxSize)
            ?? 4.0
        let fallbackEnabled = (MIVManagement.settings.prefixEnabled != false) && fallbackBudgetGB > 0
        let fallbackElastic = MIVManagementSettings.parseElasticMaxGB(MIVManagement.settings.hotCacheElasticMaxSize)
        let pill: StatusPill.Status = {
            if let hot {
                if !hot.enabled {
                    return .custom(color: theme.textTertiary, label: "已关闭", fillBg: true)
                }
                if hot.elasticEnabled {
                    let isManual = hot.elasticMode == "manual"
                    return .custom(color: theme.blueDot, label: isManual ? "弹性 · 手动" : "弹性 · 自动", fillBg: true)
                }
                return .custom(color: theme.greenDot, label: "固定上限", fillBg: true)
            }
            if !fallbackEnabled {
                return .custom(color: theme.textTertiary, label: "已关闭", fillBg: true)
            }
            if fallbackElastic.valid && fallbackElastic.valueGB == 0 {
                return .custom(color: theme.greenDot, label: "固定上限", fillBg: true)
            }
            return .custom(color: theme.blueDot, label: fallbackElastic.valueGB == nil ? "弹性 · 自动" : "弹性 · 手动", fillBg: true)
        }()

        FreeRow(verticalPadding: 10) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Text("内存热缓存 (L1 UMA)")
                        .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                        .foregroundStyle(theme.text)
                    StatusPill(status: pill)
                    Spacer(minLength: 8)
                    if let hot {
                        if !hot.enabled {
                            Text("已关闭")
                                .font(.omlxMono(DesignTokens.FontSize.callout))
                                .foregroundStyle(theme.textTertiary)
                        } else {
                            let usedTxt = SystemStatsSampler.formatBytes(UInt64(max(0, hot.usedBytes)))
                            let budgetTxt = SystemStatsSampler.formatBytes(UInt64(max(0, hot.budgetBytes)))
                            let baseTxt = "\(usedTxt) / \(budgetTxt) 保底"
                            let fullTxt = (hot.elasticEnabled && hot.elasticCeilingBytes > hot.budgetBytes)
                                ? "\(baseTxt) · 弹性上限 \(SystemStatsSampler.formatBytes(UInt64(hot.elasticCeilingBytes)))"
                                : baseTxt
                            Text(fullTxt)
                                .font(.omlxMono(DesignTokens.FontSize.callout))
                                .foregroundStyle(theme.text)
                                .monospacedDigit()
                        }
                    } else if fallbackEnabled {
                        Text(String(format: "%.1f GB 保底", fallbackBudgetGB))
                            .font(.omlxMono(DesignTokens.FontSize.callout))
                            .foregroundStyle(theme.textSecondary)
                            .monospacedDigit()
                    } else {
                        Text("已关闭")
                            .font(.omlxMono(DesignTokens.FontSize.callout))
                            .foregroundStyle(theme.textTertiary)
                    }
                }

                if let hot, hot.enabled {
                    let pinnedTxt = SystemStatsSampler.formatBytes(UInt64(max(0, hot.pinnedBytes)))
                    let warmTxt = SystemStatsSampler.formatBytes(UInt64(max(0, hot.warmBytes)))
                    Text("\(hot.entries) 条前缀缓存 · 含 \(hot.pinnedEntries) 条固定前缀（\(pinnedTxt)）· 热温区 \(warmTxt)")
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textSecondary)
                } else if service.health == nil {
                    Text("服务未连接，连接后显示实时内存热缓存占用")
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textTertiary)
                }

                HStack(spacing: 8) {
                    if let cacheNotice {
                        Text(cacheNotice)
                            .font(.omlxText(DesignTokens.FontSize.subheadline))
                            .foregroundStyle(theme.textSecondary)
                            .lineLimit(2)
                    }
                    Spacer()
                    if activeModels.contains(where: { ($0.readySlots ?? 1) > 1 }) {
                        Button(String(localized: "status.slots.action.shrink_idle", defaultValue: "Release Idle Slots")) {
                            hotClearBusy = true
                            Task {
                                defer { hotClearBusy = false }
                                do {
                                    let res = try await service.clearHotCacheAndShrinkIdleSlots(includePinned: false)
                                    let freed = UInt64(max(0, res.slotsFreedBytes ?? res.freedBytes))
                                    let shrunk = res.slotsShrunk ?? 0
                                    cacheNotice = String(format: String(localized: "status.slots.shrink_done_fmt", defaultValue: "Released %lld idle slots & cache (%@ freed)."), Int64(shrunk), SystemStatsSampler.formatBytes(freed))
                                } catch {
                                    cacheNotice = error.localizedDescription
                                }
                            }
                        }
                        .buttonStyle(.omlx(.normal, size: .small))
                        .disabled(service.health == nil || hotClearBusy)
                    }
                    Button(hotClearBusy ? "清空中…" : "清空内存缓存") {
                        showingClearHotConfirm = true
                    }
                    .buttonStyle(.omlx(.destructive, size: .small))
                    .disabled(service.health == nil || hotClearBusy || (hot?.enabled == false))
                }
            }
        }
    }

    @ViewBuilder
    private var runtimeColdCacheRow: some View {
        let pool = service.health?.ssdCachePool
        let modeRaw = (pool?.mode ?? MIVManagementSettings.normalizedSsdCacheMode(MIVManagement.settings.ssdCacheMode)).lowercased()
        let pill: StatusPill.Status = {
            switch modeRaw {
            case "off":
                return .custom(color: theme.textTertiary, label: "已关闭", fillBg: true)
            case "manual":
                return .custom(color: Color.teal, label: "手动", fillBg: true)
            default:
                return .custom(color: Color.teal, label: "自动", fillBg: true)
            }
        }()

        FreeRow(isLast: false, verticalPadding: 10) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Text("SSD 冷缓存池 (L2 NVMe)")
                        .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                        .foregroundStyle(theme.text)
                    StatusPill(status: pill)
                    Spacer(minLength: 8)
                    if let pool {
                        if pool.mode.lowercased() == "off" {
                            Text("已关闭")
                                .font(.omlxMono(DesignTokens.FontSize.callout))
                                .foregroundStyle(theme.textTertiary)
                        } else {
                            let usedTxt = SystemStatsSampler.formatBytes(UInt64(max(0, pool.totalUsedBytes)))
                            let quotaTxt = SystemStatsSampler.formatBytes(UInt64(max(0, pool.totalQuotaBytes)))
                            Text("\(usedTxt) / \(quotaTxt)")
                                .font(.omlxMono(DesignTokens.FontSize.callout))
                                .foregroundStyle(theme.text)
                                .monospacedDigit()
                        }
                    } else {
                        Text("—")
                            .font(.omlxMono(DesignTokens.FontSize.callout))
                            .foregroundStyle(theme.textTertiary)
                    }
                }

                if let pool, pool.mode.lowercased() != "off" {
                    let mountedCount = pool.volumes.filter(\.mounted).count
                    let enabledCount = pool.volumes.filter(\.enabled).count
                    let dormantSuffix = pool.totalDormantUsedBytes > 0
                        ? " · 未加载模型暂存 \(SystemStatsSampler.formatBytes(UInt64(pool.totalDormantUsedBytes)))"
                        : ""
                    Text("\(pool.totalSessions) 个冷会话 · \(mountedCount)/\(max(1, enabledCount)) 磁盘卷就绪 · 累计降冷 \(pool.cumulativeHotDemotedEntries) / 过期清理 \(pool.cumulativeColdTtlDeletedSessions)\(dormantSuffix)")
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textSecondary)
                } else if modeRaw == "off" {
                    Text("全局共享 SSD 冷缓存池已关闭，可在「性能 → SSD 冷缓存池」开启")
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textTertiary)
                } else {
                    Text("服务未连接，连接后显示共享 SSD 冷缓存池实时占用")
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textTertiary)
                }

                HStack(spacing: 8) {
                    if let coldCacheNotice {
                        Text(coldCacheNotice)
                            .font(.omlxText(DesignTokens.FontSize.subheadline))
                            .foregroundStyle(theme.textSecondary)
                            .lineLimit(2)
                    }
                    Spacer()
                    Button("清理过期") {
                        Task {
                            coldClearBusy = true
                            defer { coldClearBusy = false }
                            do {
                                let res = try await service.reapSsdCache()
                                let r = res.reap
                                coldCacheNotice = "清理过期完成：降冷 \(r.hotDemotedEntries) 条，删除过期会话 \(r.coldTtlDeletedSessions) 个"
                                await service.refresh()
                            } catch {
                                coldCacheNotice = error.localizedDescription
                            }
                        }
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .disabled(service.health == nil || coldClearBusy || modeRaw == "off")

                    Button(coldClearBusy ? "清空中…" : "清空 SSD 冷缓存") {
                        showingClearColdConfirm = true
                    }
                    .buttonStyle(.omlx(.destructive, size: .small))
                    .disabled(service.health == nil || coldClearBusy || modeRaw == "off")
                }
            }
        }
    }

    @ViewBuilder
    private var runtimeVisionCacheRow: some View {
        let vision = service.health?.visionCache
        let isActive = (vision?.hasVisionModel == true) || ((vision?.usedBytes ?? 0) > 0)
        let pill: StatusPill.Status = isActive
            ? .custom(color: theme.blueDot, label: "就绪", fillBg: true)
            : .custom(color: theme.textTertiary, label: "待机", fillBg: true)

        FreeRow(isLast: true, verticalPadding: 10) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 8) {
                    Text("视觉缓存 (VLM)")
                        .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                        .foregroundStyle(theme.text)
                    StatusPill(status: pill)
                    Spacer(minLength: 8)
                    if let vision {
                        let usedTxt = SystemStatsSampler.formatBytes(UInt64(max(0, vision.usedBytes)))
                        let budgetTxt = SystemStatsSampler.formatBytes(UInt64(max(0, vision.budgetBytes)))
                        Text("\(usedTxt) / \(budgetTxt)")
                            .font(.omlxMono(DesignTokens.FontSize.callout))
                            .foregroundStyle(vision.usedBytes > 0 ? theme.text : theme.textSecondary)
                            .monospacedDigit()
                    } else {
                        Text("—")
                            .font(.omlxMono(DesignTokens.FontSize.callout))
                            .foregroundStyle(theme.textTertiary)
                    }
                }

                if let vision {
                    let preUsed = SystemStatsSampler.formatBytes(UInt64(max(0, vision.preprocessUsedBytes)))
                    let preBudget = SystemStatsSampler.formatBytes(UInt64(max(0, vision.preprocessBudgetBytes)))
                    let featUsed = SystemStatsSampler.formatBytes(UInt64(max(0, vision.featureUsedBytes)))
                    let featBudget = SystemStatsSampler.formatBytes(UInt64(max(0, vision.featureBudgetBytes)))
                    let modelHint = (!vision.hasVisionModel && vision.entries == 0) ? " · 当前未加载视觉模型" : ""
                    Text("图片预处理 \(vision.preprocessEntries) 条（\(preUsed) / \(preBudget)）· ViT 特征 \(vision.featureEntries) 条（\(featUsed) / \(featBudget)）\(modelHint)")
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textSecondary)
                } else {
                    Text("服务未连接，连接后显示图片预处理与 ViT 特征实时缓存")
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textTertiary)
                }

                HStack(spacing: 8) {
                    if let visionCacheNotice {
                        Text(visionCacheNotice)
                            .font(.omlxText(DesignTokens.FontSize.subheadline))
                            .foregroundStyle(theme.textSecondary)
                            .lineLimit(2)
                    }
                    Spacer()
                    Button(visionClearBusy ? "清空中…" : "清空视觉缓存") {
                        showingClearVisionConfirm = true
                    }
                    .buttonStyle(.omlx(.destructive, size: .small))
                    .disabled(service.health == nil || visionClearBusy)
                }
            }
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
        case .verifying(let u):
            return "正在校验 MIV \(u.version)…"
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
        case .verifying:
            return "正在解压并校验更新包签名…"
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
            Button("查看进度 \(pct)%") { updater.openConfirmation() }
                .buttonStyle(.omlx(.normal, size: .small))
        case .verifying:
            Button("校验中…") { updater.openConfirmation() }
                .buttonStyle(.omlx(.normal, size: .small))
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

}

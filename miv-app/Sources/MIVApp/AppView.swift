import AppKit
import SwiftUI

@MainActor final class NavigationState: ObservableObject {
    @Published var section: AppSection = .status
    @Published var notice: String?
    @Published var pendingModelPage: String?
    @Published var pendingQuantizeModelPath: String?
    @Published var selectedModel: MIVLibraryModel?
    @Published var inspectedModelID: String?
    @Published var initialModelPage: String?
    @Published var detailTitle: String?
    @Published var detailSubtitle: String?

    var modelDetailActive: Bool {
        selectedModel != nil || inspectedModelID != nil
    }

    func openModelDetail(_ model: MIVLibraryModel, page: String? = nil) {
        inspectedModelID = nil
        initialModelPage = page
        selectedModel = model
        detailTitle = model.title
        detailSubtitle = nil
    }

    func openInspectedModel(_ id: String) {
        selectedModel = nil
        initialModelPage = nil
        inspectedModelID = id
        detailTitle = id
        detailSubtitle = nil
    }

    func clearModelDetail() {
        selectedModel = nil
        inspectedModelID = nil
        initialModelPage = nil
        detailTitle = nil
        detailSubtitle = nil
    }
}

extension CoreService {
    var chatURL: URL? {
        guard let url = browserURL, var parts = URLComponents(url: url, resolvingAgainstBaseURL: false) else { return nil }
        parts.fragment = "chat"
        return parts.url
    }

    var statusText: String {
        if isStopping { return "正在停止" }
        if let health {
            switch health.status {
            case "ok": return "运行中"
            case "degraded": return "部分可用"
            case "unhealthy": return "异常"
            case "shutting_down": return "正在停止"
            default: return health.status
            }
        }
        if settings.mode == .managed { return isRunning ? "等待核心就绪" : "已停止" }
        return healthError == nil ? "正在连接" : "无法连接"
    }
}

func displayRate(_ value: Double) -> String {
    value.formatted(.number.precision(.fractionLength(1))) + " tok/s"
}

// MIV uses oMLX 0.8.4's five sidebar groups, sidebar search bar, SF symbols,
// and toolbar title, with fluid horizontal resizing across all screens.
struct AppView: View {
    @ObservedObject var service: CoreService
    @ObservedObject var navigation: NavigationState
    @ObservedObject private var updater = MIVUpdateController.shared
    @Environment(\.colorScheme) private var scheme
    @AppStorage(EnhancedReadability.enabledKey) private var enhancedReadability = false

    @State private var settingsQuery = ""
    @State private var highlightedSettingID: String?
    @FocusState private var settingsSearchFocused: Bool
    @FocusState private var settingsResultsFocused: Bool

    var body: some View {
        let theme = OMLXTheme.resolved(for: scheme, enhancedReadability: enhancedReadability)
        let searchResults = SettingsSearch.results(for: settingsQuery)

        NavigationSplitView(columnVisibility: .constant(.all)) {
            Group {
                if settingsQuery.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    SettingsSidebar(selection: Binding(
                        get: { navigation.section },
                        set: { newValue in
                            if let page = newValue {
                                if page != .models {
                                    navigation.clearModelDetail()
                                }
                                navigation.section = page
                            }
                        }
                    ))
                } else {
                    SettingsSearchResults(results: searchResults, selection: $highlightedSettingID, activate: openSetting)
                        .focused($settingsResultsFocused)
                }
            }
            .toolbar(removing: .sidebarToggle)
            .navigationSplitViewColumnWidth(min: 180, ideal: 200, max: 240)
        } detail: {
            Group {
                if navigation.section.fillsContentArea {
                    page.frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                        .padding(.horizontal, 6)
                        .padding(.bottom, 18)
                } else if navigation.section == .models && navigation.modelDetailActive {
                    page.frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
                } else {
                    ScrollViewReader { proxy in
                        ScrollView {
                            VStack(spacing: 0) {
                                Color.clear.frame(height: 0).id("detailTop")
                                page.frame(maxWidth: 1200, alignment: .topLeading)
                                    .frame(maxWidth: .infinity, alignment: .top)
                                    .padding(.horizontal, 6)
                                    .padding(.bottom, 36)
                            }
                        }
                        .onReceive(NotificationCenter.default.publisher(for: .init("MIVScrollToTop"))) { _ in
                            Task { @MainActor in
                                await Task.yield()
                                proxy.scrollTo("detailTop", anchor: .top)
                            }
                        }
                    }.id(navigation.section)
                }
            }
            .navigationTitle(navigation.detailTitle ?? navigation.section.title)
            .navigationSubtitle(navigation.detailSubtitle ?? "")
            .modifier(ToolbarHeightKeeper())
            .background(theme.windowBg)
        }
        .onChange(of: navigation.section) { _, newSection in
            if newSection != .models {
                navigation.clearModelDetail()
            }
        }
        .searchable(text: $settingsQuery, placement: .sidebar,
                    prompt: Text(String(localized: "settings.search.prompt", defaultValue: "搜索设置")))
        .searchFocused($settingsSearchFocused)
        .onSubmit(of: .search) {
            openHighlightedSetting()
        }
        .onKeyPress(.return) {
            guard settingsSearchFocused || settingsResultsFocused else { return .ignored }
            openHighlightedSetting()
            return .handled
        }
        .onChange(of: settingsQuery) { _, _ in
            highlightedSettingID = nil
        }
        .navigationSplitViewStyle(.balanced)
        .background(theme.windowBg)
        .environment(\.omlxTheme, theme)
        .environmentObject(navigation)
        .alert("服务操作失败", isPresented: Binding(get: { navigation.notice != nil }, set: { if !$0 { navigation.notice = nil } })) {
            Button("好") { navigation.notice = nil }
        } message: { Text(navigation.notice ?? "") }
        .sheet(item: $updater.confirmationUpdate) { update in
            MIVUpdateSheet(update: update, updater: updater)
                .environment(\.omlxTheme, theme)
        }
    }

    private func openHighlightedSetting() {
        let results = SettingsSearch.results(for: settingsQuery)
        if let entry = results.first(where: { $0.id == highlightedSettingID }) ?? results.first {
            openSetting(entry)
        }
    }

    private func openSetting(_ entry: SettingsSearchEntry) {
        highlightedSettingID = entry.id
        navigation.pendingModelPage = entry.modelPage
        navigation.section = entry.section
    }

    @ViewBuilder private var page: some View {
        switch navigation.section {
        case .status: MIVStatusScreen(service: service)
        case .usage: MIVUsageScreen()
        case .appearance: AppearanceScreen()
        case .about: MIVAboutScreen(service: service)
        case .logs: LogsScreen(service: service)
        case .models: MIVModelsScreen(service: service)
        case .downloads: MIVDownloadsScreen(service: service)
        case .quantization: MIVQuantizationScreen(service: service)
        case .integrations: MIVIntegrationsScreen(service: service)
        case .throughputBench, .accuracyBench, .contextBench: BenchmarksPage(section: navigation.section, service: service)
        case .server, .network, .performance, .security: ServerManagementPage(section: navigation.section, service: service)
        }
    }
}


private struct SettingsSidebar: View {
    @Binding var selection: AppSection?

    var body: some View {
        List(selection: $selection) {
            Section {
                SidebarRow(section: .status)
                SidebarRow(section: .usage)
                SidebarRow(section: .server)
                SidebarRow(section: .network)
                SidebarRow(section: .performance)
                SidebarRow(section: .logs)
            } header: {
                Text(String(localized: "sidebar.group.server",
                            defaultValue: "Server",
                            comment: "Sidebar group heading for server-related screens"))
            }
            Section {
                SidebarRow(section: .appearance)
            } header: {
                Text(String(localized: "sidebar.group.app",
                            defaultValue: "App",
                            comment: "Sidebar group heading for settings stored by the Mac app itself"))
            }
            Section {
                SidebarRow(section: .models)
                SidebarRow(section: .downloads)
                SidebarRow(section: .integrations)
                SidebarRow(section: .quantization)
            } header: {
                Text(String(localized: "sidebar.group.models",
                            defaultValue: "Models",
                            comment: "Sidebar group heading for models/downloads/quant screens"))
            }
            Section {
                SidebarRow(section: .throughputBench)
                SidebarRow(section: .accuracyBench)
                SidebarRow(section: .contextBench)
            } header: {
                Text(String(localized: "sidebar.group.benchmark",
                            defaultValue: "Benchmark",
                            comment: "Sidebar group heading for accuracy + throughput bench screens"))
            }
            Section {
                SidebarRow(section: .security)
                SidebarRow(section: .about)
            } header: {
                Text(String(localized: "sidebar.group.general",
                            defaultValue: "General",
                            comment: "Sidebar group heading for the about/integrations/logs screens"))
            }
        }
        .listStyle(.sidebar)
    }
}

private struct SettingsSearchResults: View {
    let results: [SettingsSearchEntry]
    @Binding var selection: String?
    let activate: (SettingsSearchEntry) -> Void

    var body: some View {
        List(selection: $selection) {
            ForEach(results) { entry in
                Button {
                    activate(entry)
                } label: {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(entry.title())
                            .font(.body)
                        Text(entry.breadcrumb())
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.vertical, 3)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .tag(entry.id)
                .help("\(entry.title()) — \(entry.breadcrumb())")
                .accessibilityLabel("\(entry.title()), \(entry.breadcrumb())")
                .accessibilityIdentifier("settings-search-result-\(entry.id)")
            }
        }
        .listStyle(.sidebar)
        .overlay {
            if results.isEmpty {
                Text(String(localized: "settings.search.empty", defaultValue: "No settings found",
                            comment: "Empty state for global settings search results"))
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .padding()
            }
        }
    }
}

private struct SidebarRow: View {
    let section: AppSection

    var body: some View {
        NavigationLink(value: section) {
            Label(section.title, systemImage: section.symbol)
        }
    }
}

private struct MIVUpdateSheet: View {
    let update: MIVAvailableUpdate
    @ObservedObject var updater: MIVUpdateController
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 12) {
                Squircle(systemSymbol: "arrow.down.circle.fill", size: 40, gradient: SquircleGradient.update)
                VStack(alignment: .leading, spacing: 2) {
                    Text("发现新版本 MIV \(update.version)")
                        .font(.omlxText(DesignTokens.FontSize.title3, weight: .semibold))
                        .foregroundStyle(theme.text)
                    Text("当前版本 \(MIVReleasesChecker.currentVersion) → \(update.tagName)")
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textSecondary)
                }
                Spacer()
            }
            ScrollView {
                Text(update.releaseNotes.isEmpty ? "此版本未附带更新说明。" : update.releaseNotes)
                    .font(.omlxText(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.text)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(minHeight: 160, maxHeight: 280)
            .padding(12)
            .background(theme.groupBg)
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).stroke(theme.rowSep, lineWidth: 1))

            if let err = updater.installError {
                Text(err)
                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.redDot)
            }

            HStack {
                Button("稍后提醒") { updater.deferUpdate(update) }
                    .buttonStyle(.omlx(.normal, size: .regular))
                Button("打开 Releases 页面") {
                    NSWorkspace.shared.open(update.htmlURL)
                }
                .buttonStyle(.omlx(.normal, size: .regular))
                Spacer()
                if updater.stagedForConfirmation != nil {
                    Button("立即安装并重启") { updater.installStagedAndRestart() }
                        .buttonStyle(.omlx(.primary, size: .regular))
                } else if update.dmgURL != nil {
                    Button("下载并安装") {
                        Task { await updater.downloadUpdate(update, showPromptWhenDone: true) }
                    }
                    .buttonStyle(.omlx(.primary, size: .regular))
                }
            }
        }
        .padding(20)
        .frame(width: 500)
        .background(theme.windowBg)
    }
}

private struct ToolbarHeightKeeper: ViewModifier {
    func body(content: Content) -> some View {
        if #available(macOS 26.0, *) {
            content.toolbar {
                ToolbarItem {
                    Color.clear.frame(width: 1, height: 1)
                }
                .sharedBackgroundVisibility(.hidden)
            }
        } else {
            content.toolbar {
                ToolbarItem {
                    Color.clear.frame(width: 1, height: 1)
                }
            }
        }
    }
}

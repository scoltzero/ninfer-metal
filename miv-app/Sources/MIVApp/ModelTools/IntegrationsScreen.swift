import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct IntegrationModelMeta: Encodable {
    var id: String
    var modelType: String
    var maxContextWindow: Int
    var maxTokens: Int
    var reasoningLevels: [String]
    var reasoning: Bool
}

struct IntegrationTarget: Encodable {
    var tool: String
    var model: String
    var address: String
    var apiKey: String
    var contextWindow: Int?
    var maxTokens: Int?
    var modelType: String?
    var reasoning: Bool?
    var reasoningLevels: [String]?
    var toolsProfile: String?
    var catalog: [String]
    var modelsMetadata: [IntegrationModelMeta]?
    var opusModel: String?
    var sonnetModel: String?
    var haikuModel: String?
    var extraArgs: [String]?
}

struct IntegrationProfile: Decodable { var profile: String }
struct ClientAvailability: Decodable { let installed: Bool; let hint: String }

struct MIVIntegrationsScreen: View {
    @ObservedObject var service: CoreService
    @Environment(\.omlxTheme) private var theme

    // MarkItDown
    @State private var markitdownEnabled: Bool
    @State private var markitdownExposeModel: Bool
    @State private var markitdownMaxFileSizeText: String
    @State private var markitdownMaxFilesText: String
    @State private var markitdownPdfEngine: String

    // Web Search
    @State private var webSearchProvider: String
    @State private var webSearchAnySearchApiKey: String
    @State private var webSearchAnySearchBaseURL: String
    @State private var webSearchDdgsBackends: Set<String>
    @State private var webSearchBraveApiKey: String
    @State private var webSearchSearxngUrl: String
    @State private var webSearchMaxResultsText: String
    @State private var webSearchContentMode: String
    @State private var webSearchContentTruncate: Bool
    @State private var webSearchContentMaxCharsText: String
    @State private var webSearchTesting = false
    @State private var webSearchTestMessage: String?
    @State private var webSearchTestResults: [MIVWebSearchTestResult.ResultItem] = []

    // Applications
    @State private var selected: IntegrationTool?
    @AppStorage("miv.integration.models") private var savedModels = Data()
    @AppStorage("miv.integration.efforts") private var savedEfforts = Data()
    @AppStorage("miv.integration.tools") private var toolsProfile = "coding"
    @AppStorage("miv.integration.claude.mode") private var claudeMode = "local"
    @AppStorage("miv.integration.claude.desktop") private var desktopEnabled = false
    @State private var availability: [String: ClientAvailability] = [:]
    @State private var commands: [String: Command] = [:]
    @State private var showConfigPreview = false
    @State private var actionNotice: String?

    // MCP
    @State private var mcpConfigPath: String
    @State private var mcpExposeTools: Bool
    @State private var mcpReloading = false
    @State private var mcpServers: [MIVMCPServerStatus] = []
    @State private var mcpTools: [MIVMCPToolItem] = []
    @State private var mcpStatusMessage: String?

    @State private var result = ""

    private struct Command {
        var text: String
        var profile: String
        var bundle: HarnessGeneratedBundle?
    }

    private static let ddgsBackends = ["duckduckgo", "bing", "brave", "google", "wikipedia", "yahoo", "yandex", "mojeek"]

    init(service: CoreService) {
        self.service = service
        let s = MIVManagement.settings

        _markitdownEnabled = State(initialValue: s.markitdownEnabled)
        _markitdownExposeModel = State(initialValue: s.markitdownExposeModel)
        _markitdownMaxFileSizeText = State(initialValue: String(s.markitdownMaxFileSizeMb))
        _markitdownMaxFilesText = State(initialValue: String(s.markitdownMaxFiles))
        _markitdownPdfEngine = State(initialValue: s.markitdownPdfEngine)

        _webSearchProvider = State(initialValue: s.webSearchProvider)
        _webSearchAnySearchApiKey = State(initialValue: s.webSearchAnySearchApiKey)
        _webSearchAnySearchBaseURL = State(initialValue: s.webSearchAnySearchBaseURL)
        _webSearchDdgsBackends = State(initialValue: Set(s.webSearchDdgsBackends))
        _webSearchBraveApiKey = State(initialValue: s.webSearchBraveApiKey)
        _webSearchSearxngUrl = State(initialValue: s.webSearchSearxngUrl)
        _webSearchMaxResultsText = State(initialValue: String(s.webSearchMaxResults))
        _webSearchContentMode = State(initialValue: s.webSearchContentMode)
        _webSearchContentTruncate = State(initialValue: s.webSearchContentTruncate)
        _webSearchContentMaxCharsText = State(initialValue: String(s.webSearchContentMaxChars))

        _mcpConfigPath = State(initialValue: s.mcpConfigPath.isEmpty
            ? MIVManagement.root.appendingPathComponent("mcp.json").path
            : s.mcpConfigPath)
        _mcpExposeTools = State(initialValue: s.mcpExposeTools)
    }

    private var modelSpecs: [HarnessModelSpec] { HarnessConfigGenerator.resolveModels(from: service) }
    private var models: [(String, String)] { modelSpecs.map { ($0.id, $0.id) } }
    private var saved: [String: String] { (try? JSONDecoder().decode([String: String].self, from: savedModels)) ?? [:] }
    private var effortMap: [String: String] { (try? JSONDecoder().decode([String: String].self, from: savedEfforts)) ?? [:] }
    private var client: ModelToolsClient { ModelToolsClient(root: service.libraryRoot, roots: service.libraryRoots) }

    private func selection(_ key: String, defaultFallback: String? = nil) -> Binding<String> {
        Binding(get: {
            if let preferred = saved[key], modelSpecs.contains(where: { $0.id == preferred }) { return preferred }
            if let defaultFallback, !defaultFallback.isEmpty, modelSpecs.contains(where: { $0.id == defaultFallback }) {
                return defaultFallback
            }
            return modelSpecs.first?.id ?? ""
        }, set: { id in
            var prefs = saved
            prefs[key] = id
            if let data = try? JSONEncoder().encode(prefs) { savedModels = data }
        })
    }

    private func effortSelection(for tool: IntegrationTool, spec: HarnessModelSpec?) -> Binding<String> {
        let validEfforts = spec?.effectiveEfforts ?? []
        let fallback = spec?.defaultEffort ?? validEfforts.last ?? ""
        return Binding(get: {
            if let stored = effortMap[tool.rawValue],
               stored == "none" || validEfforts.contains(stored) {
                return stored
            }
            return fallback
        }, set: { next in
            var nextMap = effortMap
            nextMap[tool.rawValue] = next
            if let data = try? JSONEncoder().encode(nextMap) { savedEfforts = data }
        })
    }

    private var variants: [String] {
        guard let selected else { return [] }
        if selected == .codex { return ["codex", "codex_app"] }
        if selected == .claude && desktopEnabled && claudeMode == "local" { return ["claude", "claude_desktop"] }
        return [selected.rawValue]
    }

    private var requestIdentity: [String] {
        [selected?.rawValue ?? "", toolsProfile, claudeMode, String(desktopEnabled),
         service.browserURL?.absoluteString ?? "", service.apiKey,
         service.fallbackPolicy.fastModel,
         savedModels.base64EncodedString(),
         savedEfforts.base64EncodedString()] + modelSpecs.map { "\($0.id):\($0.maxContext):\($0.effectiveEfforts.joined(separator: ","))" }
    }

    private var installedProviders: [(id: String, path: String, active: Bool)] {
        var list: [(String, String, Bool)] = []
        if let core = service.coreExecutable {
            list.append(("io.ninfer.metal (内置 Metal 4 / NAX)", core.path, true))
        }
        let fm = FileManager.default
        let providersRoot = MIVManagement.root.appendingPathComponent("Providers", isDirectory: true)
        if let items = try? fm.contentsOfDirectory(at: providersRoot, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles]) {
            for dir in items {
                let manifest = dir.appendingPathComponent("current/provider.json")
                if fm.isReadableFile(atPath: manifest.path) {
                    list.append((dir.lastPathComponent, dir.path, false))
                }
            }
        }
        return list
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            externalEnginesSection
            markItDownSection
            webSearchSection
            applicationsSection
            mcpSection
            FooterBar(hint: actionNotice, error: result.isEmpty ? nil : result)
        }
        .task(id: service.libraryRoot) {
            do { availability = try await client.get("/integrations/availability") }
            catch { if !Task.isCancelled { result = error.localizedDescription } }
            await refreshMCPStatus()
        }
        .task(id: requestIdentity) { await prepareCommands() }
    }

    // MARK: - 1. Microkernels

    @ViewBuilder
    private var externalEnginesSection: some View {
        SectionHeader(
            "微内核与推理后端",
            subtitle: "内置 Apple Silicon Metal 4 / NAX 核心与 Path B SPI v2 扩展提供方。"
        )
        ListGroup {
            ForEach(Array(installedProviders.enumerated()), id: \.offset) { idx, provider in
                Row(
                    label: provider.id,
                    sublabel: provider.path,
                    isLast: idx == installedProviders.count - 1
                ) {
                    StatusPill(status: .custom(
                        color: provider.active ? theme.greenDot : theme.textSecondary,
                        label: provider.active ? "已启用" : "已安装",
                        fillBg: true
                    ))
                }
            }
        }
    }

    // MARK: - 2. MarkItDown

    @ViewBuilder
    private var markItDownSection: some View {
        SectionHeader(String(localized: "integrations.section.markitdown", defaultValue: "MarkItDown"))
        ListGroup {
            Row(label: String(localized: "integrations.markitdown.enabled", defaultValue: "Enable MarkItDown"),
                sublabel: String(localized: "integrations.markitdown.enabled.sub",
                                 defaultValue: "Preprocess supported file attachments before LLM requests.")) {
                RowSwitch(isOn: Binding(get: { markitdownEnabled }, set: { markitdownEnabled = $0; saveMarkItDown() }))
            }
            Row(label: String(localized: "integrations.markitdown.expose_model", defaultValue: "Show as model"),
                sublabel: String(localized: "integrations.markitdown.expose_model.sub",
                                 defaultValue: "Expose MarkItDown in model lists for direct Markdown conversion requests.")) {
                RowSwitch(isOn: Binding(get: { markitdownExposeModel }, set: { markitdownExposeModel = $0; saveMarkItDown() }))
                    .disabled(!markitdownEnabled)
            }
            Row(label: String(localized: "integrations.markitdown.max_file_size", defaultValue: "Max file size"),
                sublabel: String(localized: "integrations.markitdown.max_file_size.sub",
                                 defaultValue: "Reject larger document attachments before conversion.")) {
                TextInput(text: $markitdownMaxFileSizeText, suffix: "MB", width: .controlNarrow)
                    .onSubmit { saveMarkItDown() }
            }
            Row(label: String(localized: "integrations.markitdown.max_files", defaultValue: "Max files per request"),
                sublabel: String(localized: "integrations.markitdown.max_files.sub",
                                 defaultValue: "Limit document attachments converted in one request.")) {
                TextInput(text: $markitdownMaxFilesText, width: .controlNarrow)
                    .onSubmit { saveMarkItDown() }
            }
            Row(label: String(localized: "integrations.markitdown.pdf_processing_engine", defaultValue: "PDF processing engine"),
                sublabel: String(localized: "integrations.markitdown.pdf_processing_engine.sub",
                                 defaultValue: "Select whether PDF document requests are processed by MarkItDown itself or by an OCR engine."),
                isLast: true) {
                Popup(selection: Binding(get: { markitdownPdfEngine }, set: { markitdownPdfEngine = $0; saveMarkItDown() }),
                      width: .controlMedium,
                      options: [("markitdown", "MarkItDown")] + models.map { ($0.0, "OCR · \($0.1)") })
            }
        }
    }

    // MARK: - 3. Web Search

    @ViewBuilder
    private var webSearchSection: some View {
        SectionHeader(String(localized: "integrations.websearch.section_label", defaultValue: "Web Search"))
        ListGroup {
            Row(label: String(localized: "integrations.websearch.provider", defaultValue: "Search provider"),
                sublabel: String(localized: "integrations.websearch.provider_hint",
                                 defaultValue: "Backend used by the chat web search tool. DDGS Total queries every available engine and needs no key.")) {
                Popup(selection: Binding(get: { webSearchProvider }, set: { webSearchProvider = $0; saveWebSearch() }),
                      width: .controlMedium,
                      options: [
                        ("anysearch", "AnySearch"),
                        ("ddgs", String(localized: "integrations.websearch.provider_ddgs_total", defaultValue: "DDGS Total")),
                        ("ddgs_custom", String(localized: "integrations.websearch.provider_ddgs_custom", defaultValue: "DDGS Custom")),
                        ("duckduckgo", String(localized: "integrations.websearch.provider_duckduckgo", defaultValue: "DuckDuckGo")),
                        ("brave", String(localized: "integrations.websearch.provider_brave", defaultValue: "Brave Search")),
                        ("searxng", String(localized: "integrations.websearch.provider_searxng", defaultValue: "SearXNG")),
                      ])
            }
            if webSearchProvider == "anysearch" {
                Row(label: "AnySearch API Key",
                    sublabel: "可选：留空可匿名搜索（限频较低），填写或配置 ANYSEARCH_API_KEY 可享更高配额。") {
                    TextInput(text: $webSearchAnySearchApiKey, placeholder: "可选（留空自动匿名或读取环境变量）", isSecure: true, width: .controlMedium)
                        .onSubmit { saveWebSearch() }
                }
                Row(label: "AnySearch API 地址",
                    sublabel: "默认 https://api.anysearch.com，支持全文正文提取与实时检索。") {
                    TextInput(text: $webSearchAnySearchBaseURL, placeholder: "https://api.anysearch.com", mono: true, width: .controlMedium)
                        .onSubmit { saveWebSearch() }
                }
            }
            if webSearchProvider == "ddgs_custom" {
                FreeRow {
                    VStack(alignment: .leading, spacing: 8) {
                        Text(String(localized: "integrations.websearch.ddgs_backends", defaultValue: "Search engines"))
                            .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                            .foregroundStyle(theme.text)
                        LazyVGrid(columns: [GridItem(.adaptive(minimum: 130), alignment: .leading)], alignment: .leading) {
                            ForEach(Self.ddgsBackends, id: \.self) { backend in
                                Toggle(backend, isOn: Binding(
                                    get: { webSearchDdgsBackends.contains(backend) },
                                    set: { on in
                                        if on { webSearchDdgsBackends.insert(backend) } else { webSearchDdgsBackends.remove(backend) }
                                        saveWebSearch()
                                    }
                                ))
                                .toggleStyle(.checkbox)
                            }
                        }
                    }
                }
            }
            if webSearchProvider == "brave" {
                Row(label: String(localized: "integrations.websearch.brave_api_key", defaultValue: "Brave API key"),
                    sublabel: String(localized: "integrations.websearch.brave_api_key_hint", defaultValue: "Subscription token from the Brave Search API dashboard.")) {
                    TextInput(text: $webSearchBraveApiKey, isSecure: true, width: .controlMedium)
                        .onSubmit { saveWebSearch() }
                }
            }
            if webSearchProvider == "searxng" {
                Row(label: String(localized: "integrations.websearch.searxng_url", defaultValue: "SearXNG instance URL"),
                    sublabel: String(localized: "integrations.websearch.searxng_url_hint", defaultValue: "Base URL of a SearXNG instance with JSON output enabled.")) {
                    TextInput(text: $webSearchSearxngUrl, placeholder: "http://localhost:8888", mono: true, width: .controlMedium)
                        .onSubmit { saveWebSearch() }
                }
            }
            Row(label: String(localized: "integrations.websearch.max_results", defaultValue: "Results per search"),
                sublabel: String(localized: "integrations.websearch.max_results_hint", defaultValue: "How many sources one web_search call returns (1-10).")) {
                TextInput(text: $webSearchMaxResultsText, mono: true, width: .controlNarrow)
                    .onSubmit { saveWebSearch() }
            }
            Row(label: String(localized: "integrations.websearch.content_mode", defaultValue: "Result content"),
                sublabel: String(localized: "integrations.websearch.content_mode_hint",
                                 defaultValue: "Snippets keep the prompt small. Full page content fetches and inlines each result page.")) {
                Popup(selection: Binding(get: { webSearchContentMode }, set: { webSearchContentMode = $0; saveWebSearch() }),
                      width: .controlMedium,
                      options: [
                        ("snippet", String(localized: "integrations.websearch.content_mode_snippet", defaultValue: "Snippets only")),
                        ("full", String(localized: "integrations.websearch.content_mode_full", defaultValue: "Full page content")),
                      ])
            }
            if webSearchContentMode == "full" {
                Row(label: String(localized: "integrations.websearch.content_truncate", defaultValue: "Truncate page content"),
                    sublabel: String(localized: "integrations.websearch.content_truncate_hint", defaultValue: "Cut each fetched page at the limit below.")) {
                    RowSwitch(isOn: Binding(get: { webSearchContentTruncate }, set: { webSearchContentTruncate = $0; saveWebSearch() }))
                }
                if webSearchContentTruncate {
                    Row(label: String(localized: "integrations.websearch.content_max_chars", defaultValue: "Content limit"),
                        sublabel: String(localized: "integrations.websearch.content_max_chars_hint", defaultValue: "Maximum characters kept per fetched page.")) {
                        TextInput(text: $webSearchContentMaxCharsText,
                                  suffix: String(localized: "integrations.websearch.chars_suffix", defaultValue: "chars"),
                                  width: .controlCompact)
                            .onSubmit { saveWebSearch() }
                    }
                }
            }
            FreeRow(isLast: true) {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 12) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(String(localized: "integrations.websearch.test_label", defaultValue: "Run a test search with the settings above"))
                                .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                                .foregroundStyle(theme.text)
                            if let webSearchTestMessage {
                                Text(webSearchTestMessage)
                                    .font(.omlxText(11.5))
                                    .foregroundStyle(theme.textSecondary)
                            }
                        }
                        Spacer(minLength: 0)
                        Button(webSearchTesting ? "测试中…" : String(localized: "integrations.websearch.test_button", defaultValue: "Test search")) {
                            saveWebSearch()
                            Task { await runWebSearchTest() }
                        }
                        .buttonStyle(.omlx(.normal, size: .small))
                        .disabled(webSearchTesting)
                    }
                    if !webSearchTestResults.isEmpty {
                        VStack(alignment: .leading, spacing: 6) {
                            ForEach(webSearchTestResults.prefix(3)) { item in
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(item.title.isEmpty ? item.url : item.title)
                                        .font(.omlxText(12, weight: .medium))
                                        .foregroundStyle(theme.text)
                                        .lineLimit(1)
                                    Text(item.url)
                                        .font(.omlxMono(10.5))
                                        .foregroundStyle(theme.textTertiary)
                                        .lineLimit(1)
                                }
                            }
                        }
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(theme.windowBg)
                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                    }
                }
            }
        }
    }

    // MARK: - 4. Applications

    @ViewBuilder
    private var applicationsSection: some View {
        SectionHeader(
            String(localized: "integrations.section.applications", defaultValue: "Applications"),
            subtitle: "直连 ninfer-metal-serve 固定端口（零中继损耗），自动写入真实上下文窗口、思考档位与有状态 /v1/responses 配置。"
        )
        ListGroup {
            FreeRow(verticalPadding: 12) {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 108, maximum: 140), spacing: 8)],
                          alignment: .leading, spacing: 8) {
                    ForEach(IntegrationTool.allCases) { tool in
                        ApplicationTile(tool: tool, isSelected: selected == tool) {
                            actionNotice = nil
                            selected = selected == tool ? nil : tool
                        }
                    }
                }
            }
            if let selected {
                panel(selected)
            } else {
                FreeRow(isLast: true, verticalPadding: 8) {
                    Text("选择应用以查看能力徽章、一键写入配置或启动客户端。")
                        .font(.omlxText(11.5))
                        .foregroundStyle(theme.textTertiary)
                }
            }
        }
    }

    // MARK: - 5. MCP Servers

    @ViewBuilder
    private var mcpSection: some View {
        SectionHeader(
            String(localized: "integrations.section.mcp", defaultValue: "MCP Servers"),
            subtitle: "支持标准 mcp.json / mcp.yaml（servers 或 mcpServers 结构），按需懒启动并同步缓存至 C++ 零 RPC 热路径。"
        )
        ListGroup {
            Row(label: String(localized: "integrations.mcp.config_path", defaultValue: "Config file"),
                sublabel: "自动加载并连接已启用的 MCP 服务器，工具暴露在 /v1/mcp/tools 并自动注入推理请求。") {
                HStack(spacing: 6) {
                    TextInput(text: $mcpConfigPath, placeholder: "mcp.json", mono: true, width: .controlWide)
                        .onSubmit { saveAndReloadMCP() }
                    Button {
                        if let url = ServerManagementPage.choose(directory: false) {
                            mcpConfigPath = url.path
                            saveAndReloadMCP()
                        }
                    } label: {
                        Image(systemName: "folder")
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                    Button(mcpReloading ? "加载中…" : "保存并重载") {
                        saveAndReloadMCP()
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .disabled(mcpReloading)
                }
            }
            Row(label: "自动向模型暴露 MCP 工具",
                sublabel: "开启后在 /v1/chat/completions、/v1/messages 与 /v1/responses 中自动合并内存态 MCP 工具定义。",
                isLast: mcpServers.isEmpty && mcpStatusMessage == nil) {
                RowSwitch(isOn: Binding(get: { mcpExposeTools }, set: { mcpExposeTools = $0; saveMCP() }))
            }
            if !mcpServers.isEmpty || mcpStatusMessage != nil {
                FreeRow(isLast: true) {
                    VStack(alignment: .leading, spacing: 6) {
                        if let mcpStatusMessage {
                            Text(mcpStatusMessage)
                                .font(.omlxText(11.5))
                                .foregroundStyle(theme.textSecondary)
                        }
                        ForEach(mcpServers) { srv in
                            HStack(spacing: 8) {
                                Text(srv.name)
                                    .font(.omlxMono(12, weight: .medium))
                                    .foregroundStyle(theme.text)
                                if let tr = srv.transport {
                                    Text(tr)
                                        .font(.omlxMono(10.5))
                                        .foregroundStyle(theme.textTertiary)
                                }
                                Spacer()
                                if srv.status == "connected" {
                                    StatusPill(status: .custom(color: theme.greenDot, label: "已连接 · \(srv.toolCount) 个工具", fillBg: true))
                                } else if srv.status == "disabled" {
                                    StatusPill(status: .custom(color: theme.textTertiary, label: "已禁用", fillBg: true))
                                } else {
                                    StatusPill(status: .custom(color: theme.redDot, label: srv.error ?? "连接失败", fillBg: true))
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - Persistence & Aux Sync helpers

    private func saveMarkItDown() {
        var s = MIVManagement.settings
        s.markitdownEnabled = markitdownEnabled
        s.markitdownExposeModel = markitdownExposeModel
        if let sz = Int(markitdownMaxFileSizeText), sz > 0 { s.markitdownMaxFileSizeMb = sz }
        if let mf = Int(markitdownMaxFilesText), mf > 0 { s.markitdownMaxFiles = mf }
        s.markitdownPdfEngine = markitdownPdfEngine
        MIVManagement.settings = s
        service.syncAuxConfig()
    }

    private func saveWebSearch() {
        var s = MIVManagement.settings
        s.webSearchProvider = webSearchProvider
        s.webSearchAnySearchApiKey = webSearchAnySearchApiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        s.webSearchAnySearchBaseURL = webSearchAnySearchBaseURL.trimmingCharacters(in: .whitespacesAndNewlines)
        s.webSearchDdgsBackends = webSearchDdgsBackends.sorted()
        s.webSearchBraveApiKey = webSearchBraveApiKey
        s.webSearchSearxngUrl = webSearchSearxngUrl.trimmingCharacters(in: .whitespaces)
        if let mr = Int(webSearchMaxResultsText), (1...10).contains(mr) { s.webSearchMaxResults = mr }
        s.webSearchContentMode = webSearchContentMode
        s.webSearchContentTruncate = webSearchContentTruncate
        if let mc = Int(webSearchContentMaxCharsText), mc > 0 { s.webSearchContentMaxChars = mc }
        MIVManagement.settings = s
        service.syncAuxConfig()
    }

    private func runWebSearchTest() async {
        webSearchTesting = true
        webSearchTestMessage = nil
        webSearchTestResults = []
        defer { webSearchTesting = false }
        let dirs = service.libraryRoots.map(\.path)
        let overrides: [String: Any] = [
            "web_search_provider": webSearchProvider,
            "web_search_anysearch_api_key": webSearchAnySearchApiKey.trimmingCharacters(in: .whitespacesAndNewlines),
            "web_search_anysearch_base_url": webSearchAnySearchBaseURL.trimmingCharacters(in: .whitespacesAndNewlines),
            "web_search_brave_api_key": webSearchBraveApiKey,
            "web_search_searxng_url": webSearchSearxngUrl.trimmingCharacters(in: .whitespaces),
            "web_search_ddgs_backends": webSearchDdgsBackends.sorted(),
            "web_search_max_results": Int(webSearchMaxResultsText) ?? 3,
        ]
        do {
            let res = try await service.auxService.testWebSearch(
                query: "Apple Silicon M5",
                overrides: overrides,
                settings: MIVManagement.settings,
                modelDirs: dirs
            )
            if res.ok {
                webSearchTestResults = res.results ?? []
                webSearchTestMessage = "测试成功（提供方：\(res.provider ?? webSearchProvider)，返回 \(webSearchTestResults.count) 条结果）。"
            } else {
                webSearchTestMessage = "测试失败：\(res.error?.message ?? "未知错误")"
            }
        } catch {
            webSearchTestMessage = "测试失败：\(error.localizedDescription)"
        }
    }

    private func saveMCP() {
        var s = MIVManagement.settings
        s.mcpConfigPath = mcpConfigPath.trimmingCharacters(in: .whitespacesAndNewlines)
        s.mcpExposeTools = mcpExposeTools
        MIVManagement.settings = s
        service.syncAuxConfig()
    }

    private func saveAndReloadMCP() {
        saveMCP()
        Task {
            mcpReloading = true
            defer { mcpReloading = false }
            do {
                let snap = try await service.auxService.reloadMCP(
                    configPath: mcpConfigPath.trimmingCharacters(in: .whitespacesAndNewlines),
                    settings: MIVManagement.settings,
                    modelDirs: service.libraryRoots.map(\.path)
                )
                mcpServers = snap.servers
                mcpTools = snap.tools
                mcpStatusMessage = snap.servers.isEmpty
                    ? "配置文件未启用任何 MCP 服务器。"
                    : "已加载 \(snap.servers.count) 个 MCP 服务器，共 \(snap.tools.count) 个工具。"
            } catch {
                mcpStatusMessage = "重载 MCP 失败：\(error.localizedDescription)"
            }
        }
    }

    private func refreshMCPStatus() async {
        let settings = MIVManagement.settings
        guard service.auxService.isAvailable || AuxServiceController.hasNonEmptyMCPConfig(settings) else { return }
        if let snap = try? await service.auxService.fetchMCPStatus(
            settings: settings,
            modelDirs: service.libraryRoots.map(\.path),
            wakeIfNeeded: false
        ) {
            mcpServers = snap.servers
            mcpTools = snap.tools
        }
    }

    // MARK: - Application launch & native config panels

    @ViewBuilder private func panel(_ tool: IntegrationTool) -> some View {
        let currentModelID = selection(tool.rawValue).wrappedValue
        let currentSpec = modelSpecs.first(where: { $0.id == currentModelID }) ?? modelSpecs.first

        FreeRow {
            HStack(spacing: 10) {
                ApplicationPanelHead(tool: tool)
                if let spec = currentSpec, (tool != .claude || claudeMode == "local") {
                    capabilityBadges(for: spec, tool: tool)
                }
            }
        }
        if tool == .claude {
            Row(label: "运行模式") {
                Popup(selection: $claudeMode, width: .controlMedium, options: [("local", "本地模型"), ("cloud", "Claude 云端")])
            }
        }
        if tool != .claude || claudeMode == "local" {
            modelRow("默认模型", key: tool.rawValue)
            if let spec = currentSpec, !spec.effectiveEfforts.isEmpty {
                Row(label: "默认思考档位", sublabel: "自动写入客户端配置或预算合成档位（切换档位零前缀缓存失效）。") {
                    let opts = spec.effectiveEfforts.map { ($0, $0) } + [("none", "关闭思考 (none)")]
                    Popup(selection: effortSelection(for: tool, spec: spec), width: .controlMedium, options: opts)
                }
            }
            if tool == .claude {
                modelRow("Opus", key: "claude.Opus")
                modelRow("Sonnet", key: "claude.Sonnet")
                Row(label: "Haiku / Subagent",
                    sublabel: service.fallbackPolicy.fastModel.isEmpty
                        ? "可在「性能 → 快速辅助模型」绑定常驻小模型分流轻量任务。"
                        : "默认绑定常驻快模型 \(service.fallbackPolicy.fastModel)。") {
                    HStack(spacing: 6) {
                        Popup(
                            selection: selection("claude.Haiku", defaultFallback: service.fallbackPolicy.fastModel),
                            width: .controlMedium,
                            options: models.isEmpty ? [("", "暂无可用模型")] : models
                        )
                        .disabled(models.isEmpty)
                        if !service.fallbackPolicy.fastModel.isEmpty,
                           selection("claude.Haiku", defaultFallback: service.fallbackPolicy.fastModel).wrappedValue != service.fallbackPolicy.fastModel {
                            Button("绑定快模型") {
                                selection("claude.Haiku").wrappedValue = service.fallbackPolicy.fastModel
                            }
                            .buttonStyle(.omlx(.plain, size: .small))
                        }
                    }
                }
                Row(label: String(localized: "integrations.claude.desktop", defaultValue: "Claude Desktop"),
                    sublabel: "直连 ninfer-metal-serve 本地服务端口。") {
                    RowSwitch(isOn: $desktopEnabled)
                }
            }
            if tool == .openclaw {
                Row(label: "工具配置") {
                    Popup(selection: $toolsProfile, width: .controlMedium,
                          options: ["minimal", "coding", "messaging", "full"].map { ($0, $0) })
                }
            }
        }
        ForEach(variants, id: \.self) { variant in
            FreeRow(isLast: variant == variants.last) {
                VStack(alignment: .leading, spacing: 8) {
                    if let command = commands[variant] {
                        CommandBlock(command: command.text, caption: label(variant))
                        if let bundle = command.bundle, showConfigPreview {
                            CommandBlock(command: bundle.primaryPreview, caption: bundle.primaryCaption)
                        }
                    } else {
                        Text(modelSpecs.isEmpty ? "服务就绪并加载（或配置）模型后可生成接入配置与启动命令。" : "正在准备配置与启动命令…")
                            .font(.omlxText(11.5)).foregroundStyle(theme.textTertiary)
                    }
                    HStack(spacing: 8) {
                        if let status = availability[variant] {
                            Text(status.installed ? "已安装" : "未检测到客户端。" + status.hint)
                                .font(.omlxText(11)).foregroundStyle(theme.textSecondary).textSelection(.enabled)
                        }
                        Spacer()
                        if let bundle = commands[variant]?.bundle {
                            Button(showConfigPreview ? "隐藏配置" : "预览配置") {
                                showConfigPreview.toggle()
                            }
                            .buttonStyle(.omlx(.plain, size: .small))

                            Button("复制配置") {
                                NSPasteboard.general.clearContents()
                                NSPasteboard.general.setString(bundle.primaryPreview, forType: .string)
                                actionNotice = "已复制 \(bundle.primaryCaption) 到剪贴板。"
                            }
                            .buttonStyle(.omlx(.normal, size: .small))

                            Button("导出配置…") {
                                exportBundleFile(bundle)
                            }
                            .buttonStyle(.omlx(.normal, size: .small))

                            Button("一键写入配置") {
                                applyBundleToDisk(bundle)
                            }
                            .buttonStyle(.omlx(.normal, size: .small))
                        }
                        Button(commands[variant]?.bundle != nil ? "一键写入并启动" : "在终端启动") {
                            Task { await applyAndOpen(variant) }
                        }
                        .buttonStyle(.omlx(.primary, size: .small))
                        .disabled(commands[variant] == nil || (availability[variant]?.installed == false && tool != .crush))
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func capabilityBadges(for spec: HarnessModelSpec, tool: IntegrationTool) -> some View {
        HStack(spacing: 6) {
            StatusPill(status: .custom(
                color: theme.accent,
                label: "Context: \(spec.formattedContextLabel)",
                fillBg: true
            ))
            let effortsLabel = spec.effectiveEfforts.isEmpty
                ? "Thinking: Off"
                : "Thinking: \(spec.effectiveEfforts.joined(separator: "/"))"
            StatusPill(status: .custom(
                color: spec.effectiveEfforts.isEmpty ? theme.textTertiary : theme.accent,
                label: effortsLabel,
                fillBg: true
            ))
            if spec.statefulResponses && (tool == .codex || tool == .dsh) {
                StatusPill(status: .custom(
                    color: theme.greenDot,
                    label: "Responses Stateful",
                    fillBg: true
                ))
            }
        }
    }

    private func modelRow(_ title: String, key: String) -> some View {
        Row(label: title) {
            Popup(selection: selection(key), width: .controlMedium, options: models.isEmpty ? [("", "暂无可用模型")] : models)
                .disabled(models.isEmpty).accessibilityLabel(title)
        }
    }

    private func label(_ id: String) -> String {
        switch id {
        case "codex_app": "Codex App"
        case "claude_desktop": "Claude Desktop"
        default: selected?.title ?? id
        }
    }

    private func applyBundleToDisk(_ bundle: HarnessGeneratedBundle) {
        do {
            let written = try HarnessConfigGenerator.applyToDisk(bundle)
            result = ""
            actionNotice = "已写入配置：\(written.joined(separator: "、"))"
        } catch {
            result = error.localizedDescription
        }
    }

    private func exportBundleFile(_ bundle: HarnessGeneratedBundle) {
        guard let primary = bundle.files.last ?? bundle.files.first else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = primary.targetURL.lastPathComponent
        panel.canCreateDirectories = true
        if panel.runModal() == .OK, let dest = panel.url {
            do {
                try Data(bundle.primaryPreview.utf8).write(to: dest, options: .atomic)
                result = ""
                actionNotice = "已导出配置至 \(dest.path)"
            } catch {
                result = error.localizedDescription
            }
        }
    }

    private func prepareCommands() async {
        commands = [:]; result = ""
        guard let tool = selected else { return }
        if tool == .claude && claudeMode == "cloud" {
            let env = "env -u ANTHROPIC_BASE_URL -u ANTHROPIC_AUTH_TOKEN -u ANTHROPIC_DEFAULT_OPUS_MODEL -u ANTHROPIC_DEFAULT_SONNET_MODEL -u ANTHROPIC_DEFAULT_HAIKU_MODEL -u ANTHROPIC_MODEL -u API_TIMEOUT_MS -u CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC claude"
            commands["claude"] = .init(text: env, profile: "", bundle: nil)
            return
        }
        guard let address = service.browserURL?.absoluteString else { return }
        let specs = modelSpecs
        let modelID = selection(tool.rawValue).wrappedValue
        guard !modelID.isEmpty, let spec = specs.first(where: { $0.id == modelID }) ?? specs.first else { return }
        let key = service.settings.mode == .managed && service.apiKey.isEmpty ? MIVManagement.localMasterKey() : service.apiKey
        let chosenEffort = effortSelection(for: tool, spec: spec).wrappedValue

        let opus = tool == .claude ? selection("claude.Opus").wrappedValue : nil
        let sonnet = tool == .claude ? selection("claude.Sonnet").wrappedValue : nil
        let haiku = tool == .claude ? selection("claude.Haiku", defaultFallback: service.fallbackPolicy.fastModel).wrappedValue : nil

        let nativeSupported: Set<IntegrationTool> = [.codex, .claude, .dsh, .opencode, .crush]
        let metaList: [IntegrationModelMeta] = specs.map {
            IntegrationModelMeta(
                id: $0.id,
                modelType: $0.modelType,
                maxContextWindow: $0.maxContext,
                maxTokens: $0.maxOutputTokens,
                reasoningLevels: $0.effectiveEfforts,
                reasoning: $0.thinkingSupported
            )
        }

        for variant in variants {
            let bundle: HarnessGeneratedBundle? = nativeSupported.contains(tool)
                ? HarnessConfigGenerator.generate(
                    client: variant,
                    baseEndpoint: address,
                    apiKey: key,
                    selectedModel: spec,
                    allModels: specs,
                    selectedEffort: chosenEffort,
                    opusModel: opus,
                    sonnetModel: sonnet,
                    haikuModel: haiku,
                    fastModel: service.fallbackPolicy.fastModel
                )
                : nil

            if tool == .crush, let bundle {
                commands[variant] = .init(text: bundle.launchCommand, profile: "", bundle: bundle)
                continue
            }

            do {
                let launcher = try ModelToolsRuntime.bundled().resources.appendingPathComponent("miv-launch").path
                var extraArgs: [String] = []
                if (variant == "codex" || variant == "codex_app"), !chosenEffort.isEmpty, chosenEffort != "none" {
                    extraArgs += ["-c", "model_reasoning_effort=\"\(chosenEffort)\""]
                }
                let target = IntegrationTarget(
                    tool: variant,
                    model: spec.id,
                    address: address,
                    apiKey: key,
                    contextWindow: spec.maxContext,
                    maxTokens: spec.maxOutputTokens,
                    modelType: spec.modelType,
                    reasoning: spec.thinkingSupported,
                    reasoningLevels: spec.effectiveEfforts,
                    toolsProfile: tool == .openclaw ? toolsProfile : nil,
                    catalog: specs.map(\.id),
                    modelsMetadata: metaList,
                    opusModel: opus,
                    sonnetModel: sonnet,
                    haikuModel: haiku,
                    extraArgs: extraArgs.isEmpty ? nil : extraArgs
                )
                let profile: IntegrationProfile = try await client.post("/integrations/prepare", body: target)
                try Task.checkCancellation()
                let cmd = [launcher, profile.profile].map { "'" + $0.replacingOccurrences(of: "'", with: "'\\''") + "'" }.joined(separator: " ")
                commands[variant] = .init(text: cmd, profile: profile.profile, bundle: bundle)
            } catch {
                if let bundle {
                    commands[variant] = .init(text: bundle.launchCommand, profile: "", bundle: bundle)
                } else if !Task.isCancelled {
                    result = error.localizedDescription
                }
            }
        }
    }

    private func applyAndOpen(_ variant: String) async {
        guard let command = commands[variant] else { return }
        if let bundle = command.bundle {
            do {
                let written = try HarnessConfigGenerator.applyToDisk(bundle)
                actionNotice = "已写入配置：\(written.joined(separator: "、"))"
            } catch {
                result = error.localizedDescription
                return
            }
        }
        await open(variant)
    }

    private func open(_ variant: String) async {
        guard let command = commands[variant] else { return }
        do {
            let url: URL
            if command.profile.isEmpty {
                let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
                try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
                url = dir.appendingPathComponent("MIVLaunch.command")
            } else {
                url = URL(fileURLWithPath: command.profile).deletingPathExtension().appendingPathExtension("command")
            }
            let cleanup = command.profile.isEmpty ? "rm -f -- \"$0\"\nrmdir -- \"$(dirname \"$0\")\"\n" : ""
            try ("#!/bin/bash\n" + cleanup + "exec " + command.text + "\n").write(to: url, atomically: true, encoding: .utf8)
            try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: url.path)
            guard let terminal = NSWorkspace.shared.urlForApplication(withBundleIdentifier: "com.apple.Terminal") else {
                throw ModelToolError(message: "找不到 macOS 终端。")
            }
            _ = try await NSWorkspace.shared.open([url], withApplicationAt: terminal, configuration: .init())
        } catch { result = error.localizedDescription }
    }
}

private enum IntegrationTool: String, CaseIterable, Identifiable {
    case claude, codex, dsh, opencode, crush, openclaw, hermes, pi, vibe, copilot

    var id: String { rawValue }

    var assetName: String {
        switch self {
        case .claude: return "IntegrationClaude"
        case .codex: return "IntegrationCodex"
        case .dsh: return "IntegrationDsh"
        case .opencode: return "IntegrationOpenCode"
        case .crush: return "IntegrationOpenCode"
        case .openclaw: return "IntegrationOpenClaw"
        case .hermes: return "IntegrationHermes"
        case .pi: return "IntegrationPi"
        case .vibe: return "IntegrationVibe"
        case .copilot: return "IntegrationCopilot"
        }
    }

    var title: String {
        switch self {
        case .claude: return String(localized: "integrations.tool.claude", defaultValue: "Claude Code")
        case .codex: return String(localized: "integrations.tool.codex", defaultValue: "Codex")
        case .dsh: return String(localized: "integrations.tool.dsh", defaultValue: "DeepSeek Harness")
        case .opencode: return String(localized: "integrations.tool.opencode", defaultValue: "OpenCode")
        case .crush: return "Crush"
        case .openclaw: return String(localized: "integrations.tool.openclaw", defaultValue: "OpenClaw")
        case .hermes: return String(localized: "integrations.tool.hermes", defaultValue: "Hermes Agent")
        case .pi: return String(localized: "integrations.tool.pi", defaultValue: "Pi")
        case .vibe: return String(localized: "integrations.tool.vibe", defaultValue: "Mistral Vibe")
        case .copilot: return String(localized: "integrations.tool.copilot", defaultValue: "Copilot CLI")
        }
    }
}

private struct ApplicationTile: View {
    let tool: IntegrationTool
    let isSelected: Bool
    let action: () -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        Button(action: action) {
            VStack(spacing: 6) {
                IntegrationIcon(asset: tool.assetName, size: 40)
                Text(tool.title)
                    .font(.omlxText(11.5, weight: .medium))
                    .foregroundStyle(isSelected ? theme.text : theme.textSecondary)
                    .multilineTextAlignment(.center)
                    .lineLimit(2, reservesSpace: true)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity)
            }
            .padding(.vertical, 8)
            .padding(.horizontal, 6)
            .frame(maxWidth: .infinity)
            .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(isSelected ? theme.selBg : Color.clear))
            .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous).strokeBorder(isSelected ? theme.accent.opacity(0.55) : Color.clear, lineWidth: 1))
            .contentShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        }
        .buttonStyle(.plain)
        .help(tool.title)
    }
}

private struct IntegrationIcon: View {
    let asset: String
    var size: CGFloat = 40

    @Environment(\.omlxTheme) private var theme

    private var chipBackground: Color {
        theme.isDark ? Color(red: 29 / 255, green: 29 / 255, blue: 32 / 255) : .white
    }

    private var cornerRadius: CGFloat { size * 8 / 36 }

    var body: some View {
        let filename = asset + (theme.isDark ? "-dark" : "-light")
        let path = Bundle.main.resourceURL?.appendingPathComponent("ModelTools/Icons/").appendingPathComponent(filename + ".png")
        if let icon = path.flatMap({ NSImage(contentsOf: $0) }) {
            Image(nsImage: icon)
                .resizable()
                .interpolation(.high)
                .scaledToFill()
                .frame(width: size, height: size)
                .background(chipBackground)
                .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous).strokeBorder(theme.groupBorder, lineWidth: 0.5))
                .accessibilityHidden(true)
        } else {
            Image(systemName: "terminal.fill")
                .font(.system(size: size * 0.44, weight: .semibold))
                .foregroundStyle(theme.accent)
                .frame(width: size, height: size)
                .background(chipBackground)
                .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
                .overlay(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous).strokeBorder(theme.groupBorder, lineWidth: 0.5))
                .accessibilityHidden(true)
        }
    }
}

private struct ApplicationPanelHead: View {
    let tool: IntegrationTool
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        HStack(spacing: 10) {
            IntegrationIcon(asset: tool.assetName, size: 28)
            Text(tool.title)
                .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                .foregroundStyle(theme.text)
            Spacer(minLength: 0)
        }
    }
}

private struct CommandBlock: View {
    let command: String
    var copyLoader: (() async throws -> String)? = nil
    var caption: String? = nil
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            VStack(alignment: .leading, spacing: 4) {
                Text(caption ?? String(localized: "integrations.command.terminal_caption", defaultValue: "$ Terminal"))
                    .font(.omlxText(DesignTokens.FontSize.caption, weight: .semibold))
                    .foregroundStyle(theme.textTertiary)
                    .textCase(.uppercase)
                    .kerning(0.6)
                Text(command)
                    .font(.omlxMono(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.text)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            CopyIconButton(
                value: command,
                valueLoader: copyLoader,
                helpText: String(localized: "integrations.command.copy", defaultValue: "Copy command")
            )
        }
        .padding(12)
        .background(theme.codeBg)
        .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous).strokeBorder(theme.groupBorder, lineWidth: 0.5))
    }
}

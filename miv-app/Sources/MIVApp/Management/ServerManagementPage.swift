import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct ServerManagementPage: View {
    let section: AppSection
    @ObservedObject var service: CoreService

    var body: some View {
        switch section {
        case .server: MIVServerScreen(service: service)
        case .network: MIVNetworkScreen(service: service)
        case .performance: MIVPerformanceScreen(service: service)
        case .security: MIVSecurityPage(service: service)
        default: EmptyView()
        }
    }

    static func choose(directory: Bool) -> URL? {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = directory
        panel.canChooseFiles = !directory
        return panel.runModal() == .OK ? panel.url : nil
    }
}

// MARK: - 1:1 Server Screen

struct MIVServerScreen: View {
    @ObservedObject var service: CoreService
    @Environment(\.omlxTheme) private var theme

    @State private var startup: CoreSettings
    @State private var prefs: MIVManagementSettings
    @State private var hostChoice: String
    @State private var portText: String
    @State private var clientKey: String

    // Default Profile
    @State private var samplingContextText: String
    @State private var samplingMaxTokensText: String
    @State private var samplingTopPText: String
    @State private var samplingTopKText: String
    @State private var samplingRepetitionPenaltyText: String
    @State private var profileExpanded = false

    // Storage
    @State private var basePathText: String
    @State private var modelDirTexts: [String]
    @State private var hfCacheEnabled: Bool

    // Advanced
    @State private var advancedExpanded = false
    @State private var maxAudioUploadSizeText: String
    @State private var sseKeepaliveMode: String
    @State private var serverAliasesText: String
    @State private var selectedEndpointHost = ""

    // Status
    @State private var lastError: String?
    @State private var isSaving = false
    @State private var showResetNotice = false

    // TOML Import / Validate / Export
    @State private var importedTOMLPath = ""
    @State private var importedTOMLText = ""
    @State private var tomlValidation: ServeTOMLValidationResult?
    @State private var isValidatingTOML = false
    @State private var isExportingTOML = false
    @State private var isDropTargeted = false
    @State private var tomlNotice: String?

    init(service: CoreService) {
        self.service = service
        let s = service.settings
        let p = MIVManagement.settings
        let gen = service.globalGeneration
        _startup = State(initialValue: s)
        _prefs = State(initialValue: p)
        _hostChoice = State(initialValue: s.allowLAN ? (s.allowIPv6 ? "::" : "0.0.0.0") : "127.0.0.1")
        _portText = State(initialValue: String(s.port))
        _clientKey = State(initialValue: service.apiKey)

        _samplingContextText = State(initialValue: s.maxContext.map(String.init) ?? "")
        _samplingMaxTokensText = State(initialValue: gen["max_tokens"] ?? "")
        _samplingTopPText = State(initialValue: gen["top_p"] ?? "")
        _samplingTopKText = State(initialValue: gen["top_k"] ?? "")
        _samplingRepetitionPenaltyText = State(initialValue: gen["repetition_penalty"] ?? "")

        _basePathText = State(initialValue: p.basePath.isEmpty ? MIVManagement.defaultRoot.path : p.basePath)
        _modelDirTexts = State(initialValue: service.libraryRoots.map(\.path))
        _hfCacheEnabled = State(initialValue: service.hfDiscoveryEnabled)

        _maxAudioUploadSizeText = State(initialValue: p.maxAudioUploadSize)
        _sseKeepaliveMode = State(initialValue: p.sseKeepaliveMode)
        _serverAliasesText = State(initialValue: p.serverAliases)
    }

    private var availableAliases: [String] {
        let custom = MIVManagementSettings.parseAliases(serverAliasesText)
        return custom.isEmpty ? MIVManagement.detectedServerAliases(bindHost: hostChoice) : custom
    }

    private var effectiveHost: String {
        if startup.mode == .external, let url = try? startup.baseURL(), let h = url.host { return h }
        if !selectedEndpointHost.isEmpty && availableAliases.contains(selectedEndpointHost) {
            return selectedEndpointHost
        }
        return hostChoice == "0.0.0.0" || hostChoice == "::" ? "127.0.0.1" : hostChoice
    }

    private var effectivePort: Int {
        if startup.mode == .external, let url = try? startup.baseURL() { return url.port ?? (url.scheme == "https" ? 443 : 80) }
        return Int(portText) ?? service.settings.port
    }

    private var effectiveBaseEndpoint: String {
        if startup.mode == .external, let url = try? startup.baseURL() {
            return url.absoluteString.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        }
        let h = effectiveHost.contains(":") ? "[\(effectiveHost)]" : effectiveHost
        return "http://\(h):\(effectivePort)"
    }

    private var hasPendingChanges: Bool {
        let curPort = Int(portText.trimmingCharacters(in: .whitespaces)) ?? -1
        let curHostAllowLAN = hostChoice == "0.0.0.0" || hostChoice == "::"
        let curHostAllowIPv6 = hostChoice == "::"
        if startup.mode != service.settings.mode { return true }
        if startup.mode == .managed {
            if curPort != service.settings.port { return true }
            if curHostAllowLAN != service.settings.allowLAN || curHostAllowIPv6 != service.settings.allowIPv6 { return true }
            if startup.configPath != service.settings.configPath { return true }
            if (Int(samplingContextText.trimmingCharacters(in: .whitespaces))) != service.settings.maxContext { return true }
            let gen = service.globalGeneration
            if samplingMaxTokensText.trimmingCharacters(in: .whitespaces) != (gen["max_tokens"] ?? "") { return true }
            if samplingTopPText.trimmingCharacters(in: .whitespaces) != (gen["top_p"] ?? "") { return true }
            if samplingTopKText.trimmingCharacters(in: .whitespaces) != (gen["top_k"] ?? "") { return true }
            if samplingRepetitionPenaltyText.trimmingCharacters(in: .whitespaces) != (gen["repetition_penalty"] ?? "") { return true }
            let storedBase = prefs.basePath.isEmpty ? MIVManagement.defaultRoot.path : prefs.basePath
            if basePathText.trimmingCharacters(in: .whitespaces) != storedBase { return true }
            let cleanedDirs = modelDirTexts.map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
            if cleanedDirs != service.libraryRoots.map(\.path) { return true }
            if hfCacheEnabled != service.hfDiscoveryEnabled { return true }
            if maxAudioUploadSizeText.trimmingCharacters(in: .whitespaces) != prefs.maxAudioUploadSize { return true }
            if serverAliasesText.trimmingCharacters(in: .whitespaces) != prefs.serverAliases { return true }
        } else {
            if startup.endpoint != service.settings.endpoint { return true }
            if clientKey != service.apiKey { return true }
        }
        return false
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            MIVServerHero(service: service, onApplyAndRestart: {
                if hasPendingChanges { await applySettings() }
                else { try? await service.restartManaged() }
            })

            // MARK: Network
            SectionHeader(String(localized: "server.section.network", defaultValue: "Network"))
            ListGroup {
                Row(label: String(localized: "server.row.mode", defaultValue: "Run Mode"),
                    sublabel: String(localized: "server.row.mode.sub", defaultValue: "Managed launches the bundled core automatically; Attach connects to an existing ninfer-metal-serve process.")) {
                    Popup(selection: $startup.mode, width: .controlMedium, options: [
                        (CoreMode.managed, String(localized: "server.mode.managed", defaultValue: "Managed Locally")),
                        (CoreMode.external, String(localized: "server.mode.external", defaultValue: "Attach Existing Server")),
                    ])
                }

                if startup.mode == .managed {
                    Row(label: String(localized: "server.row.listen_address", defaultValue: "Listen Address")) {
                        Popup(
                            selection: Binding(
                                get: { hostChoice },
                                set: { next in
                                    hostChoice = next
                                    startup.allowLAN = next == "0.0.0.0" || next == "::"
                                    startup.allowIPv6 = next == "::"
                                }
                            ),
                            width: .controlMedium,
                            options: [
                                ("127.0.0.1", String(localized: "server.host.local_only", defaultValue: "127.0.0.1 (Local only)")),
                                ("0.0.0.0", String(localized: "server.host.ipv4_only", defaultValue: "0.0.0.0 (IPv4 only)")),
                                ("::", String(localized: "server.host.all_networks", defaultValue: "0.0.0.0 & :: (All Networks)")),
                                ("localhost", String(localized: "server.host.localhost", defaultValue: "localhost")),
                            ]
                        )
                    }
                    Row(
                        label: String(localized: "server.row.port", defaultValue: "Port"),
                        sublabel: String(localized: "server.row.port.sub", defaultValue: "Default 8080. Server restarts on save."),
                        isLast: true
                    ) {
                        TextInput(text: $portText, placeholder: "8080", mono: true, width: .controlNarrow)
                    }
                } else {
                    Row(label: String(localized: "server.row.endpoint", defaultValue: "Server URL"),
                        sublabel: String(localized: "server.row.endpoint.sub", defaultValue: "HTTP or HTTPS URL of an existing ninfer-metal-serve instance.")) {
                        TextInput(text: $startup.endpoint, placeholder: "http://127.0.0.1:8080", mono: true, width: .controlWide)
                    }
                    Row(label: String(localized: "server.row.connection_key", defaultValue: "Connection Key"),
                        sublabel: String(localized: "server.row.connection_key.sub", defaultValue: "Must match --api-key, $MIV_API_KEY, or server.api_key in TOML; leave blank if authentication is off.")) {
                        TextInput(text: $clientKey, placeholder: "sk-miv-…", isSecure: true, mono: true, width: .controlWide)
                    }
                    Row(label: String(localized: "server.row.cli_command", defaultValue: "CLI Example"),
                        sublabel: String(localized: "server.row.cli_command.sub", defaultValue: "Use these flags when starting ninfer-metal-serve from a terminal."),
                        isLast: true) {
                        let keyPart = clientKey.isEmpty ? "" : " --api-key \(clientKey)"
                        CodeChip(value: "ninfer-metal-serve --host 127.0.0.1 --port \(effectivePort)\(keyPart)", maxWidth: 340)
                    }
                }
            }

            // MARK: API Endpoints
            SectionHeader(String(localized: "server.section.endpoints", defaultValue: "API Endpoints")) {
                if startup.mode == .managed && availableAliases.count > 1 {
                    Popup(
                        selection: Binding(
                            get: { availableAliases.contains(selectedEndpointHost) ? selectedEndpointHost : (availableAliases.first ?? effectiveHost) },
                            set: { selectedEndpointHost = $0 }
                        ),
                        width: .controlMedium,
                        options: availableAliases.map { ($0, $0) }
                    )
                }
            }
            ListGroup {
                Row(label: String(localized: "server.endpoint.openai", defaultValue: "OpenAI-compatible")) {
                    CodeChip(value: effectiveBaseEndpoint + "/v1")
                }
                Row(label: String(localized: "server.endpoint.anthropic", defaultValue: "Anthropic / Claude Code")) {
                    CodeChip(value: effectiveBaseEndpoint)
                }
                Row(label: String(localized: "server.endpoint.health", defaultValue: "Health probe")) {
                    CodeChip(value: effectiveBaseEndpoint + "/health")
                }
                Row(label: String(localized: "server.endpoint.metrics", defaultValue: "Metrics (Prometheus)"), isLast: true) {
                    CodeChip(value: effectiveBaseEndpoint + "/metrics")
                }
            }

            // MARK: TOML Configuration Import / Validate / Export
            tomlManagementSection

            if startup.mode == .managed {
                // MARK: Default Profile
                SectionHeader(
                    String(localized: "server.section.default_profile", defaultValue: "Default Profile"),
                    subtitle: String(localized: "server.section.default_profile.sub",
                                     defaultValue: "Fallback values used when a model has no profile, or when a profile leaves a field empty")
                )
                defaultProfileEditor

                // MARK: Server Startup
                SectionHeader(String(localized: "server.section.startup", defaultValue: "Server Startup"))
                ListGroup {
                    Row(
                        label: String(localized: "server.row.auto_start_on_launch", defaultValue: "Automatically start server on launch"),
                        sublabel: String(localized: "server.row.auto_start_on_launch.sub",
                                         defaultValue: "When disabled, the menu bar app opens without starting the server."),
                        isLast: true
                    ) {
                        RowSwitch(isOn: Binding(get: { prefs.autoStart }, set: { v in
                            prefs.autoStart = v
                            var s = MIVManagement.settings; s.autoStart = v; MIVManagement.settings = s
                        }))
                    }
                }

                // MARK: Logging
                SectionHeader(String(localized: "server.section.logging", defaultValue: "Logging"))
                ListGroup {
                    Row(label: String(localized: "server.row.log_level", defaultValue: "Log Level"), isLast: true) {
                        Popup(
                            selection: Binding(
                                get: { (prefs.logLevel ?? "info").lowercased() },
                                set: { next in
                                    prefs.logLevel = next.uppercased()
                                    var s = MIVManagement.settings; s.logLevel = next.uppercased(); MIVManagement.settings = s
                                    try? MIVManagement.applyLogLevel(next.uppercased())
                                }
                            ),
                            width: .controlCompact,
                            options: [
                                ("error", String(localized: "server.log_level.error", defaultValue: "Error")),
                                ("warning", String(localized: "server.log_level.warning", defaultValue: "Warning")),
                                ("info", String(localized: "server.log_level.info", defaultValue: "Info")),
                                ("debug", String(localized: "server.log_level.debug", defaultValue: "Debug")),
                                ("trace", String(localized: "server.log_level.trace", defaultValue: "Trace")),
                            ]
                        )
                    }
                }

                // MARK: Usage History
                SectionHeader(String(localized: "server.section.usage", defaultValue: "Usage History"))
                ListGroup {
                    Row(
                        label: String(localized: "server.row.usage_history", defaultValue: "Record usage history"),
                        sublabel: String(localized: "server.row.usage_history.sub",
                                         defaultValue: "Stores hourly per-model token totals locally. Turning this off keeps existing history."),
                        isLast: true
                    ) {
                        RowSwitch(isOn: Binding(get: { prefs.recordUsage }, set: { v in
                            prefs.recordUsage = v
                            var s = MIVManagement.settings; s.recordUsage = v; MIVManagement.settings = s
                        }))
                    }
                }

                // MARK: Storage (1:1 oMLX)
                SectionHeader(
                    String(localized: "server.section.storage", defaultValue: "Storage"),
                    subtitle: String(localized: "server.section.storage.sub",
                                     defaultValue: "Where models, settings, logs, and the SSD cache live.")
                )
                ListGroup {
                    Row(
                        label: String(localized: "server.row.base_path", defaultValue: "Base Path"),
                        sublabel: String(localized: "server.row.base_path.sub",
                                         defaultValue: "MIV base directory for models, settings, logs, and cache.")
                    ) {
                        HStack(spacing: 6) {
                            TextInput(text: $basePathText, mono: true, width: .controlWide)
                            Button {
                                if let url = ServerManagementPage.choose(directory: true) {
                                    basePathText = url.path
                                }
                            } label: {
                                Image(systemName: "folder")
                            }
                            .buttonStyle(.omlx(.plain, size: .small))
                            .help(String(localized: "server.model_dirs.browse.help", defaultValue: "Choose folder"))
                        }
                    }

                    FreeRow {
                        modelDirectoriesEditor
                    }

                    Row(
                        label: String(localized: "server.row.hf_cache", defaultValue: "Use Hugging Face local cache"),
                        sublabel: String(localized: "server.row.hf_cache.sub",
                                         defaultValue: "Discover compatible models from the standard Hugging Face Hub cache."),
                        isLast: true
                    ) {
                        RowSwitch(isOn: $hfCacheEnabled)
                    }
                }

                // MARK: Advanced (1:1 oMLX collapsible disclosure)
                serverAdvancedSection
            }

            // MARK: FooterBar
            FooterBar(
                hint: String(localized: "server.footer.hint",
                             defaultValue: "Log Level and SSE Keep-Alive Mode apply immediately. The rest (port, default profile, storage, aliases) commits when you click Apply."),
                error: lastError
            ) {
                Button(String(localized: "settings.button.reset_defaults", defaultValue: "Reset Defaults")) {
                    resetToDefaults()
                    showResetNotice = true
                }
                .buttonStyle(.omlx(.normal))
                .disabled(isSaving)
                .help(String(localized: "settings.reset_defaults.help",
                             defaultValue: "Restore default values. Paths and API keys are kept. Click Apply to save."))

                Button(String(localized: "server.button.apply", defaultValue: "Apply")) {
                    Task { await applySettings() }
                }
                .buttonStyle(.omlx(.primary))
                .disabled(!hasPendingChanges || isSaving)
            }
        }
        .alert(String(localized: "settings.reset_defaults.title", defaultValue: "Settings Reset"),
               isPresented: $showResetNotice) {
            Button(String(localized: "common.ok", defaultValue: "OK")) {}
        } message: {
            Text(String(localized: "settings.reset_defaults.message",
                        defaultValue: "Settings have been reset to defaults. Click Apply to save the changes."))
        }
    }

    // MARK: - Default Profile Editor

    private var defaultProfileEditor: some View {
        VStack(alignment: .leading, spacing: 0) {
            ListGroup {
                Row(label: String(localized: "server.profile.context_window", defaultValue: "Context Window"),
                    sublabel: String(localized: "server.profile.context_window.sub", defaultValue: "Maximum prompt + completion tokens.")) {
                    TextInput(text: $samplingContextText, mono: true, suffix: "tk", width: .controlCompact)
                }
                Row(label: String(localized: "server.profile.max_tokens", defaultValue: "Max Tokens"),
                    sublabel: String(localized: "server.profile.max_tokens.sub", defaultValue: "Server-wide cap on generated tokens."),
                    mivSetting: true) {
                    TextInput(text: $samplingMaxTokensText, mono: true, suffix: "tk", width: .controlCompact)
                }
                Row(label: String(localized: "server.profile.top_p", defaultValue: "Top P"),
                    sublabel: String(localized: "server.profile.top_p.sub", defaultValue: "Nucleus sampling cutoff (0–1)."),
                    mivSetting: true) {
                    TextInput(text: $samplingTopPText, mono: true, width: .controlNarrow)
                }
                Row(label: String(localized: "server.profile.top_k", defaultValue: "Top K"),
                    sublabel: String(localized: "server.profile.top_k.sub", defaultValue: "Limit candidates to top K. 0 = disabled."),
                    mivSetting: true) {
                    TextInput(text: $samplingTopKText, mono: true, width: .controlNarrow)
                }
                Row(label: String(localized: "server.profile.repetition_penalty", defaultValue: "Repetition Penalty"),
                    sublabel: String(localized: "server.profile.repetition_penalty.sub", defaultValue: "Penalize repeated tokens."),
                    isLast: !profileExpanded) {
                    TextInput(text: $samplingRepetitionPenaltyText, mono: true, width: .controlNarrow)
                }
                if profileExpanded {
                    perModelOnlyRow(label: String(localized: "server.profile.min_p", defaultValue: "Min P"),
                                    note: String(localized: "server.profile.min_p.note", defaultValue: "Set on a model profile."))
                    perModelOnlyRow(label: String(localized: "server.profile.presence_penalty", defaultValue: "Presence Penalty"),
                                    note: String(localized: "server.profile.presence_penalty.note", defaultValue: "Per-model only."))
                    perModelOnlyRow(label: String(localized: "server.profile.ttl", defaultValue: "TTL"),
                                    note: String(localized: "server.profile.ttl.note", defaultValue: "Per-model only — see Models → [model] → Basic."))
                    perModelOnlyRow(label: String(localized: "server.profile.enable_thinking", defaultValue: "Enable Thinking"),
                                    note: String(localized: "server.profile.enable_thinking.note", defaultValue: "Per-model only — set on a profile."))
                    perModelOnlyRow(label: String(localized: "server.profile.limit_tool_output", defaultValue: "Limit Tool Output"),
                                    note: String(localized: "server.profile.limit_tool_output.note", defaultValue: "Per-model only."))
                    perModelOnlyRow(label: String(localized: "server.profile.force_sampling", defaultValue: "Force Sampling"),
                                    note: String(localized: "server.profile.force_sampling.note", defaultValue: "Per-model only."))
                    perModelOnlyRow(label: String(localized: "server.profile.pin_in_memory", defaultValue: "Pin in memory"),
                                    note: String(localized: "server.profile.pin_in_memory.note", defaultValue: "Per-model only - see Models > [model] > Advanced."))
                    perModelOnlyRow(label: String(localized: "server.profile.speculative_decoding", defaultValue: "Speculative decoding"),
                                    note: String(localized: "server.profile.speculative_decoding.note", defaultValue: "Per-model only — see Models → [model] → Advanced."),
                                    isLast: true)
                }
            }
            HStack {
                Spacer()
                Button {
                    profileExpanded.toggle()
                } label: {
                    Text(profileExpanded
                         ? String(localized: "server.profile.show_fewer", defaultValue: "Show fewer")
                         : String(localized: "server.profile.show_all", defaultValue: "Show all fields…"))
                        .font(.omlxText(11.5, weight: .medium))
                }
                .buttonStyle(.omlx(.plain, size: .small))
                .padding(.horizontal, 14)
                .padding(.top, 4)
                .padding(.bottom, 10)
            }
        }
    }

    @ViewBuilder
    private func perModelOnlyRow(label: String, note: String, isLast: Bool = false) -> some View {
        Row(label: label, sublabel: note, isLast: isLast) {
            Text(String(localized: "server.profile.per_model_only", defaultValue: "Per-model only"))
                .font(.omlxText(10.5, weight: .heavy))
                .kerning(0.6)
                .textCase(.uppercase)
                .foregroundStyle(theme.textTertiary)
                .padding(.horizontal, 8)
                .frame(height: 22)
                .background(Capsule().fill(theme.codeBg))
                .overlay(Capsule().strokeBorder(theme.inputBorder, lineWidth: 0.5))
        }
    }

    // MARK: - Model Directories Editor (1:1 oMLX)

    private var modelDirectoriesEditor: some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(String(localized: "server.row.models_directories", defaultValue: "Model Directories"))
                        .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                        .foregroundStyle(theme.text)
                    Text(String(localized: "server.row.models_directories.sub",
                                defaultValue: "The first path is the download target. All paths are scanned for local models."))
                        .font(.omlxText(11.5))
                        .foregroundStyle(theme.textSecondary)
                }
                Spacer(minLength: 12)
                Button {
                    if let url = ServerManagementPage.choose(directory: true) {
                        if !modelDirTexts.contains(url.path) { modelDirTexts.append(url.path) }
                    } else {
                        modelDirTexts.append("")
                    }
                } label: {
                    Image(systemName: "plus")
                }
                .buttonStyle(.omlx(.normal, size: .small))
                .help(String(localized: "server.model_dirs.add.help", defaultValue: "Add model directory"))
            }

            VStack(spacing: 7) {
                ForEach(Array(modelDirTexts.indices), id: \.self) { index in
                    HStack(spacing: 7) {
                        Text(index == 0
                             ? String(localized: "server.model_dirs.primary", defaultValue: "Primary")
                             : String(format: "#%d", index + 1))
                            .font(.omlxMono(DesignTokens.FontSize.caption, weight: .semibold))
                            .foregroundStyle(index == 0 ? theme.accent : theme.textSecondary)
                            .frame(width: 52, alignment: .leading)

                        TextInput(text: Binding(
                            get: { index < modelDirTexts.count ? modelDirTexts[index] : "" },
                            set: { if index < modelDirTexts.count { modelDirTexts[index] = $0 } }
                        ), mono: true, width: .controlWide)

                        Button {
                            if let url = ServerManagementPage.choose(directory: true), index < modelDirTexts.count {
                                modelDirTexts[index] = url.path
                            }
                        } label: {
                            Image(systemName: "folder")
                        }
                        .buttonStyle(.omlx(.plain, size: .small))
                        .help(String(localized: "server.model_dirs.browse.help", defaultValue: "Choose folder"))

                        Button {
                            if modelDirTexts.count > 1, index < modelDirTexts.count {
                                modelDirTexts.remove(at: index)
                            }
                        } label: {
                            Image(systemName: "trash")
                        }
                        .buttonStyle(.omlx(.plain, size: .small))
                        .disabled(modelDirTexts.count <= 1)
                        .help(String(localized: "server.model_dirs.remove.help", defaultValue: "Remove model directory"))
                    }
                }
            }
        }
    }

    // MARK: - Server Advanced Disclosure (1:1 oMLX)

    private var serverAdvancedSection: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                advancedExpanded.toggle()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: "chevron.right")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(theme.textSecondary)
                        .rotationEffect(.degrees(advancedExpanded ? 90 : 0))
                        .animation(.easeOut(duration: 0.12), value: advancedExpanded)
                    Text(String(localized: "server.section.advanced", defaultValue: "Advanced"))
                        .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .semibold))
                        .foregroundStyle(theme.textSecondary)
                        .textCase(.uppercase)
                        .kerning(0.6)
                    Spacer()
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .padding(.horizontal, 28)
            .padding(.top, 22)
            .padding(.bottom, 8)

            if advancedExpanded {
                ListGroup {
                    Row(
                        label: String(localized: "server.advanced.max_audio_upload_size", defaultValue: "Maximum Audio Upload Size"),
                        sublabel: String(localized: "server.advanced.max_audio_upload_size.sub",
                                         defaultValue: "Maximum file size accepted by audio transcription and processing endpoints.")
                    ) {
                        TextInput(text: $maxAudioUploadSizeText, placeholder: "100MB", mono: true, width: .controlCompact)
                    }
                    Row(
                        label: String(localized: "server.advanced.sse_keepalive", defaultValue: "SSE Keep-Alive Mode"),
                        sublabel: String(localized: "server.advanced.sse_keepalive.sub",
                                         defaultValue: "How the server keeps long-lived SSE streams open. \"chunk\" emits an empty data line, \"comment\" emits `: ping`, \"off\" disables.")
                    ) {
                        Popup(
                            selection: Binding(get: { sseKeepaliveMode }, set: { next in
                                sseKeepaliveMode = next
                                prefs.sseKeepaliveMode = next
                                var s = MIVManagement.settings; s.sseKeepaliveMode = next; MIVManagement.settings = s
                            }),
                            width: .controlCompact,
                            options: [
                                ("chunk", String(localized: "server.advanced.sse_keepalive.chunk", defaultValue: "Chunk")),
                                ("comment", String(localized: "server.advanced.sse_keepalive.comment", defaultValue: "Comment")),
                                ("off", String(localized: "server.advanced.sse_keepalive.off", defaultValue: "Off")),
                            ]
                        )
                    }
                    Row(
                        label: String(localized: "server.advanced.aliases", defaultValue: "Server Aliases"),
                        sublabel: serverAliasesText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                            ? "自动检测：\(MIVManagement.detectedServerAliases(bindHost: hostChoice).joined(separator: ", "))"
                            : String(localized: "server.advanced.aliases.sub",
                                     defaultValue: "Extra host names the server identifies as. Comma-separated.")
                    ) {
                        TextInput(text: $serverAliasesText, placeholder: "留空自动检测，或逗号分隔", mono: true, width: .controlWide)
                    }
                    Row(
                        label: String(localized: "server.row.config_path", defaultValue: "Core Config File"),
                        sublabel: String(localized: "server.row.config_path.sub",
                                         defaultValue: "Optional custom ninfer-metal.toml override; leave empty for the bundled default."),
                        isLast: true
                    ) {
                        HStack(spacing: 6) {
                            TextInput(text: $startup.configPath, placeholder: "ninfer-metal.toml", mono: true, width: .controlMedium)
                            Button {
                                if let url = ServerManagementPage.choose(directory: false) { startup.configPath = url.path }
                            } label: {
                                Image(systemName: "folder")
                            }
                            .buttonStyle(.omlx(.plain, size: .small))
                            if let active = service.effectiveConfigURL {
                                Button {
                                    NSWorkspace.shared.activateFileViewerSelecting([active])
                                } label: {
                                    Image(systemName: "arrow.up.forward.square")
                                }
                                .buttonStyle(.omlx(.plain, size: .small))
                                .help("在访达中显示生效配置")
                            }
                        }
                    }
                }
            }
        }
    }

    // MARK: - TOML Import / Validate / Export Card

    @ViewBuilder
    private var tomlManagementSection: some View {
        SectionHeader(
            "TOML 配置管理",
            subtitle: "拖拽或选择 .toml 在线校验模型窗口与 UMA 预算（/v1/config/validate-toml），或一键导出当前 ninfer-metal.toml。"
        )
        ListGroup {
            Row(
                label: "导入并校验 TOML",
                sublabel: importedTOMLPath.isEmpty
                    ? "支持拖拽 .toml 文件至此卡片，或点击浏览选择文件进行无副作用预检。"
                    : importedTOMLPath
            ) {
                HStack(spacing: 6) {
                    Button(isValidatingTOML ? "校验中…" : "选择 .toml…") {
                        chooseAndValidateTOMLFile()
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .disabled(isValidatingTOML)

                    if let v = tomlValidation, v.valid, startup.mode == .managed {
                        Button("确认应用") {
                            Task { await applyValidatedTOML() }
                        }
                        .buttonStyle(.omlx(.primary, size: .small))
                        .disabled(isSaving)
                    }
                }
            }

            Row(
                label: "导出当前生效配置",
                sublabel: "从 /v1/config/toml 导出完整 [server]、[engine]、[speculative] 与 [[models]] 配置。",
                isLast: tomlValidation == nil && tomlNotice == nil
            ) {
                HStack(spacing: 6) {
                    Button("复制 TOML") {
                        Task { await copyCurrentTOML() }
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .disabled(isExportingTOML)

                    Button(isExportingTOML ? "导出中…" : "导出 ninfer-metal.toml…") {
                        Task { await saveCurrentTOMLToFile() }
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .disabled(isExportingTOML)
                }
            }

            if tomlValidation != nil || tomlNotice != nil {
                FreeRow(isLast: true) {
                    VStack(alignment: .leading, spacing: 8) {
                        if let tomlNotice {
                            Text(tomlNotice)
                                .font(.omlxText(11.5))
                                .foregroundStyle(theme.textSecondary)
                        }
                        if let v = tomlValidation {
                            if v.valid {
                                HStack(spacing: 8) {
                                    StatusPill(status: .custom(color: theme.greenDot, label: "校验通过 · \(v.models.count) 个模型", fillBg: true))
                                    if let estGB = v.estimatedMemoryGB, estGB > 0 {
                                        StatusPill(status: .custom(
                                            color: theme.accent,
                                            label: String(format: "UMA 预算预估 %.1f GB", estGB),
                                            fillBg: true
                                        ))
                                    }
                                    Spacer()
                                }
                                ForEach(v.models) { m in
                                    HStack(spacing: 8) {
                                        Text(m.id)
                                            .font(.omlxMono(12, weight: .medium))
                                            .foregroundStyle(theme.text)
                                        Text("ctx \(HarnessConfigGenerator.formatContextTokens(m.maxContext)) · \(m.kvDtype) · conc \(m.maxConcurrency)")
                                            .font(.omlxMono(11))
                                            .foregroundStyle(theme.textSecondary)
                                        if !m.reasoningEfforts.isEmpty {
                                            Text("thinking: \(m.reasoningEfforts.joined(separator: "/"))")
                                                .font(.omlxMono(10.5))
                                                .foregroundStyle(theme.accent)
                                        }
                                        Spacer()
                                    }
                                }
                            } else {
                                let locInfo: String = {
                                    var parts: [String] = []
                                    if let line = v.errorLine { parts.append("第 \(line) 行") }
                                    if let field = v.errorField, !field.isEmpty { parts.append("字段 \(field)") }
                                    return parts.isEmpty ? "" : "（\(parts.joined(separator: " · "))）"
                                }()
                                HStack(alignment: .top, spacing: 8) {
                                    Image(systemName: "xmark.octagon.fill")
                                        .foregroundStyle(theme.redDot)
                                    Text("TOML 校验失败\(locInfo)：\(v.errorMessage ?? "未知语法错误")")
                                        .font(.omlxText(11.5))
                                        .foregroundStyle(theme.redDot)
                                        .textSelection(.enabled)
                                }
                            }
                        }
                    }
                }
            }
        }
        .overlay(
            RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous)
                .strokeBorder(isDropTargeted ? theme.accent : Color.clear, lineWidth: 1.5)
        )
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            guard let first = providers.first else { return false }
            _ = first.loadObject(ofClass: URL.self) { url, _ in
                guard let url, url.pathExtension.lowercased() == "toml" else { return }
                Task { @MainActor in
                    await loadAndValidateTOML(at: url)
                }
            }
            return true
        }
    }

    private func chooseAndValidateTOMLFile() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowedContentTypes = [UTType(filenameExtension: "toml") ?? .plainText]
        if panel.runModal() == .OK, let url = panel.url {
            Task { await loadAndValidateTOML(at: url) }
        }
    }

    private func loadAndValidateTOML(at url: URL) async {
        isValidatingTOML = true
        tomlNotice = nil
        defer { isValidatingTOML = false }
        do {
            let content = try String(contentsOf: url, encoding: .utf8)
            importedTOMLPath = url.path
            importedTOMLText = content
            tomlValidation = try await service.validateServeTOML(
                content,
                baseDirectory: url.deletingLastPathComponent().path
            )
        } catch {
            tomlValidation = ServeTOMLValidationResult(
                valid: false,
                errorMessage: error.localizedDescription,
                errorLine: nil,
                errorField: nil,
                estimatedMemoryGB: nil,
                models: []
            )
        }
    }

    private func applyValidatedTOML() async {
        guard !importedTOMLPath.isEmpty, tomlValidation?.valid == true else { return }
        startup.configPath = importedTOMLPath
        await applySettings()
        if lastError == nil {
            tomlNotice = "已应用 TOML 配置文件：\(importedTOMLPath)"
        }
    }

    private func copyCurrentTOML() async {
        isExportingTOML = true
        defer { isExportingTOML = false }
        do {
            let text = try await service.exportServeTOML()
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(text, forType: .string)
            tomlNotice = "已将当前 ninfer-metal.toml 复制到剪贴板。"
        } catch {
            lastError = error.localizedDescription
        }
    }

    private func saveCurrentTOMLToFile() async {
        isExportingTOML = true
        defer { isExportingTOML = false }
        do {
            let text = try await service.exportServeTOML()
            let panel = NSSavePanel()
            panel.nameFieldStringValue = "ninfer-metal.toml"
            panel.canCreateDirectories = true
            if panel.runModal() == .OK, let dest = panel.url {
                try Data(text.utf8).write(to: dest, options: .atomic)
                tomlNotice = "已导出配置文件至 \(dest.path)"
            }
        } catch {
            lastError = error.localizedDescription
        }
    }

    private func resetToDefaults() {
        hostChoice = "127.0.0.1"
        startup.allowLAN = false
        startup.allowIPv6 = false
        portText = "8080"
        samplingContextText = ""
        samplingMaxTokensText = ""
        samplingTopPText = ""
        samplingTopKText = ""
        samplingRepetitionPenaltyText = ""
        maxAudioUploadSizeText = "100MB"
        sseKeepaliveMode = "chunk"
        serverAliasesText = ""
        prefs.autoStart = false
        prefs.recordUsage = true
        prefs.logLevel = "INFO"
    }

    private func applySettings() async {
        isSaving = true
        defer { isSaving = false }
        do {
            var nextSettings = startup
            var nextPrefs = MIVManagement.settings

            if nextSettings.mode == .managed {
                guard let p = Int(portText.trimmingCharacters(in: .whitespaces)), (1...65535).contains(p) else {
                    throw CoreFailure("端口须为 1–65535。")
                }
                nextSettings.port = p
                nextSettings.allowLAN = hostChoice == "0.0.0.0" || hostChoice == "::"
                nextSettings.allowIPv6 = hostChoice == "::"
                let ctxStr = samplingContextText.trimmingCharacters(in: .whitespaces)
                if !ctxStr.isEmpty {
                    guard let ctxVal = Int(ctxStr), ctxVal > 0 else { throw CoreFailure("上下文窗口须为正整数。") }
                    nextSettings.maxContext = ctxVal
                } else {
                    nextSettings.maxContext = nil
                }
                _ = try nextSettings.launchArguments()

                var gen = service.globalGeneration
                gen.removeValue(forKey: "temperature")
                gen["max_tokens"] = samplingMaxTokensText.trimmingCharacters(in: .whitespaces)
                gen["top_p"] = samplingTopPText.trimmingCharacters(in: .whitespaces)
                gen["top_k"] = samplingTopKText.trimmingCharacters(in: .whitespaces)
                gen["repetition_penalty"] = samplingRepetitionPenaltyText.trimmingCharacters(in: .whitespaces)
                try service.setGlobalGeneration(gen)

                let trimmedBase = basePathText.trimmingCharacters(in: .whitespacesAndNewlines)
                nextPrefs.basePath = (trimmedBase == MIVManagement.defaultRoot.path) ? "" : trimmedBase
                nextPrefs.maxAudioUploadSize = maxAudioUploadSizeText.trimmingCharacters(in: .whitespaces).isEmpty ? "100MB" : maxAudioUploadSizeText.trimmingCharacters(in: .whitespaces)
                nextPrefs.sseKeepaliveMode = sseKeepaliveMode
                nextPrefs.serverAliases = serverAliasesText.trimmingCharacters(in: .whitespaces)
                nextPrefs.autoStart = prefs.autoStart
                nextPrefs.recordUsage = prefs.recordUsage
                nextPrefs.logLevel = prefs.logLevel

                try service.setLibraryRoots(modelDirTexts)
                if hfCacheEnabled != service.hfDiscoveryEnabled {
                    service.setHFDiscovery(hfCacheEnabled)
                }
            } else {
                _ = try nextSettings.baseURL()
            }

            let oldPrefs = MIVManagement.settings
            let serverCorePrefsChanged =
                nextPrefs.maxAudioUploadSize != oldPrefs.maxAudioUploadSize ||
                nextPrefs.sseKeepaliveMode != oldPrefs.sseKeepaliveMode ||
                nextPrefs.serverAliases != oldPrefs.serverAliases
            let needRestart = service.isRunning && nextSettings.mode == .managed &&
                (nextSettings != service.settings || serverCorePrefsChanged)
            if needRestart {
                service.stop()
                while service.isStopping { try await Task.sleep(for: .milliseconds(100)) }
            }
            MIVManagement.settings = nextPrefs
            prefs = nextPrefs
            try service.apply(nextSettings, apiKey: nextSettings.mode == .external ? clientKey : service.apiKey)
            if needRestart && nextSettings.mode == .managed {
                try service.start()
            } else {
                service.syncAuxConfig()
            }
            await service.refresh()
            lastError = nil
        } catch {
            lastError = error.localizedDescription
        }
    }
}

// MARK: - 1:1 Network Screen

struct MIVNetworkScreen: View {
    @ObservedObject var service: CoreService
    @State private var httpProxy: String
    @State private var httpsProxy: String
    @State private var noProxy: String
    @State private var caBundle: String
    @State private var lastError: String?
    @State private var isSaving = false
    @State private var showResetNotice = false

    init(service: CoreService) {
        self.service = service
        let s = MIVManagement.settings
        _httpProxy = State(initialValue: s.httpProxy)
        _httpsProxy = State(initialValue: s.httpsProxy)
        _noProxy = State(initialValue: s.noProxy)
        _caBundle = State(initialValue: s.caBundle)
    }

    private var hasPendingChanges: Bool {
        let s = MIVManagement.settings
        return httpProxy.trimmingCharacters(in: .whitespaces) != s.httpProxy
            || httpsProxy.trimmingCharacters(in: .whitespaces) != s.httpsProxy
            || noProxy.trimmingCharacters(in: .whitespaces) != s.noProxy
            || caBundle.trimmingCharacters(in: .whitespaces) != s.caBundle
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            SectionHeader(
                String(localized: "network.section.proxies.title", defaultValue: "Proxies"),
                subtitle: String(localized: "network.section.proxies.subtitle",
                                 defaultValue: "Outbound HTTP routing. Empty = no proxy. Applied via HTTP_PROXY / HTTPS_PROXY / NO_PROXY env vars.")
            )
            ListGroup {
                Row(label: String(localized: "network.row.http_proxy.label", defaultValue: "HTTP proxy")) {
                    TextInput(text: $httpProxy, placeholder: "http://proxy.local:8080", mono: true, width: .controlWide)
                }
                Row(label: String(localized: "network.row.https_proxy.label", defaultValue: "HTTPS proxy")) {
                    TextInput(text: $httpsProxy, placeholder: "http://proxy.local:8080", mono: true, width: .controlWide)
                }
                Row(
                    label: String(localized: "network.row.no_proxy.label", defaultValue: "No proxy"),
                    sublabel: String(localized: "network.row.no_proxy.sub",
                                     defaultValue: "Comma-separated host/CIDR list to bypass the proxy."),
                    isLast: true
                ) {
                    TextInput(text: $noProxy, placeholder: "localhost,127.0.0.1,*.internal", mono: true, width: .controlWide)
                }
            }

            SectionHeader(
                String(localized: "network.section.tls.title", defaultValue: "TLS"),
                subtitle: String(localized: "network.section.tls.subtitle",
                                 defaultValue: "Custom root CA for environments with TLS-inspecting proxies.")
            )
            ListGroup {
                Row(
                    label: String(localized: "network.row.ca_bundle.label", defaultValue: "CA bundle"),
                    sublabel: String(localized: "network.row.ca_bundle.sub",
                                     defaultValue: "Absolute path to a PEM-encoded CA bundle. Empty = system trust store."),
                    isLast: true
                ) {
                    HStack(spacing: 6) {
                        TextInput(text: $caBundle, placeholder: "/etc/ssl/certs/ca-bundle.pem", mono: true, width: .controlWide)
                        Button {
                            if let url = ServerManagementPage.choose(directory: false) { caBundle = url.path }
                        } label: {
                            Image(systemName: "folder")
                        }
                        .buttonStyle(.omlx(.plain, size: .small))
                    }
                }
            }

            FooterBar(error: lastError) {
                Button(String(localized: "settings.button.reset_defaults", defaultValue: "Reset Defaults")) {
                    httpProxy = ""
                    httpsProxy = ""
                    noProxy = ""
                    caBundle = ""
                    showResetNotice = true
                }
                .buttonStyle(.omlx(.normal))
                .disabled(isSaving)
                .help(String(localized: "settings.reset_defaults.help",
                             defaultValue: "Restore default values. Paths and API keys are kept. Click Apply to save."))

                Button(String(localized: "network.button.apply", defaultValue: "Apply")) {
                    save()
                }
                .buttonStyle(.omlx(.primary))
                .disabled(!hasPendingChanges || isSaving)
            }
        }
        .alert(String(localized: "settings.reset_defaults.title", defaultValue: "Settings Reset"),
               isPresented: $showResetNotice) {
            Button(String(localized: "common.ok", defaultValue: "OK")) {}
        } message: {
            Text(String(localized: "settings.reset_defaults.message",
                        defaultValue: "Settings have been reset to defaults. Click Apply to save the changes."))
        }
    }

    private func save() {
        isSaving = true
        defer { isSaving = false }
        let hp = httpProxy.trimmingCharacters(in: .whitespaces)
        let hsp = httpsProxy.trimmingCharacters(in: .whitespaces)
        let np = noProxy.trimmingCharacters(in: .whitespaces)
        let ca = caBundle.trimmingCharacters(in: .whitespaces)
        for proxy in [hp, hsp] where !proxy.isEmpty {
            guard let u = URLComponents(string: proxy), let scheme = u.scheme,
                  ["http", "https", "socks5", "socks5h"].contains(scheme.lowercased()), u.host != nil else {
                lastError = "代理地址格式无效。"
                return
            }
        }
        if !ca.isEmpty && !FileManager.default.isReadableFile(atPath: ca) {
            lastError = "无法读取指定的 CA 证书文件。"
            return
        }
        var s = MIVManagement.settings
        s.httpProxy = hp
        s.httpsProxy = hsp
        s.noProxy = np
        s.caBundle = ca
        MIVManagement.settings = s
        service.syncAuxConfig()
        lastError = nil
    }
}

// MARK: - 1:1 Performance Screen

struct MIVPerformanceScreen: View {
    @ObservedObject var service: CoreService
    @Environment(\.omlxTheme) private var theme

    // Scheduler
    @State private var maxConcurrentText: String
    @State private var embeddingBatchSizeText: String
    @State private var chunkedPrefill: Bool
    @State private var concurrentPriority: String
    @State private var prefillPriority: String
    @State private var prefillWorkspaceMode: String

    // Memory & Lifecycle
    @State private var prefillMemoryGuard: Bool
    @State private var memoryGuardTier: String
    @State private var memoryGuardCustomCeilingText: String
    @State private var autoRestoreCooldownText: String
    @State private var idleTimeoutText: String
    @State private var modelFallback: Bool
    @State private var fastModelChoice: String

    // Cache
    @State private var hotCacheMaxSize: String
    @State private var hotCacheElasticMaxSize: String
    @State private var initialCacheBlocksText: String
    @State private var ssdCacheMode: String
    @State private var hotIdleMinutesText: String
    @State private var coldTtlMinutesText: String
    @State private var coldTtlIncludePinned: Bool
    @State private var detectedVolumes: [MIVDetectedVolume]
    @State private var volumeDrafts: [SsdVolumeDraft]
    @State private var baselineDrafts: [SsdVolumeDraft]
    @State private var livePoolSnapshot: CoreSsdCachePool?
    @State private var cacheActionBusy = false
    @State private var cacheActionMessage: String?

    @State private var lastError: String?
    @State private var isSaving = false
    @State private var showResetNotice = false
    @State private var liveMetalCapGB: Double = MIVManagement.metalRecommendedMaxWorkingSetGB()
    @State private var applyingWiredLimit = false
    @State private var wiredLimitStatusMessage: String?
    @State private var wiredLimitStatusIsError = false

    fileprivate struct SsdVolumeDraft: Equatable, Identifiable {
        let id = UUID()
        var path: String
        var label: String
        var enabled: Bool
        var capText: String

        static func == (lhs: Self, rhs: Self) -> Bool {
            lhs.path.trimmingCharacters(in: .whitespacesAndNewlines) == rhs.path.trimmingCharacters(in: .whitespacesAndNewlines)
                && lhs.enabled == rhs.enabled
                && lhs.capText.trimmingCharacters(in: .whitespacesAndNewlines) == rhs.capText.trimmingCharacters(in: .whitespacesAndNewlines)
        }
    }

    init(service: CoreService) {
        self.service = service
        let s = MIVManagement.settings
        _maxConcurrentText = State(initialValue: String(service.settings.maxConcurrency ?? 4))
        _embeddingBatchSizeText = State(initialValue: String(s.embeddingBatchSize))
        _chunkedPrefill = State(initialValue: s.chunkedPrefill)
        _concurrentPriority = State(initialValue: s.concurrentPriority)
        _prefillPriority = State(initialValue: s.prefillPriority)
        _prefillWorkspaceMode = State(initialValue: s.prefillWorkspaceMode)

        _prefillMemoryGuard = State(initialValue: s.prefillMemoryGuard)
        _memoryGuardTier = State(initialValue: s.memoryGuardTier)
        _memoryGuardCustomCeilingText = State(initialValue: s.memoryGuardCustomCeilingGb.map { String(format: "%.0f", $0) } ?? "")
        _autoRestoreCooldownText = State(initialValue: String(s.autoRestoreCooldownSeconds))
        _idleTimeoutText = State(initialValue: s.idleTimeoutSeconds.map(String.init) ?? "")
        _modelFallback = State(initialValue: service.fallbackPolicy.enabled)
        _fastModelChoice = State(initialValue: service.fallbackPolicy.fastModel)

        let effectiveInitialHot = (s.prefixEnabled == false) ? "0" : s.hotCacheMaxSize
        _hotCacheMaxSize = State(initialValue: effectiveInitialHot)
        _hotCacheElasticMaxSize = State(initialValue: s.hotCacheElasticMaxSize)
        _initialCacheBlocksText = State(initialValue: s.initialCacheBlocks)

        let detected = MIVManagement.detectLocalVolumes()
        let initialDrafts = Self.makeVolumeDrafts(saved: s.ssdCacheVolumes, detected: detected)
        _ssdCacheMode = State(initialValue: MIVManagementSettings.normalizedSsdCacheMode(s.ssdCacheMode))
        _hotIdleMinutesText = State(initialValue: String(max(0, s.kvHotIdleDemoteSeconds) / 60))
        _coldTtlMinutesText = State(initialValue: String(max(0, s.kvColdTtlSeconds) / 60))
        _coldTtlIncludePinned = State(initialValue: s.kvColdTtlIncludePinned)
        _detectedVolumes = State(initialValue: detected)
        _volumeDrafts = State(initialValue: initialDrafts)
        _baselineDrafts = State(initialValue: initialDrafts)
        _livePoolSnapshot = State(initialValue: service.health?.ssdCachePool)
    }

    private static func makeVolumeDrafts(
        saved: [MIVSsdCacheVolume],
        detected: [MIVDetectedVolume]
    ) -> [SsdVolumeDraft] {
        if saved.isEmpty {
            return detected.map { vol in
                SsdVolumeDraft(
                    path: vol.defaultCachePath,
                    label: vol.name,
                    enabled: vol.mounted && vol.writable,
                    capText: ""
                )
            }
        }
        return saved.sorted { $0.priority < $1.priority }.map { vol in
            let mp = MIVManagement.mountPoint(for: vol.path)
            let matched = detected.first { $0.mountPoint == mp }
            let label = (vol.label?.isEmpty == false ? vol.label : nil)
                ?? matched?.name
                ?? (mp == "/" ? "Macintosh HD" : URL(fileURLWithPath: mp).lastPathComponent)
            let capText: String
            if let maxGB = vol.maxGB, maxGB >= 0 {
                capText = maxGB.truncatingRemainder(dividingBy: 1) == 0
                    ? String(format: "%.0f", maxGB)
                    : String(format: "%.1f", maxGB)
            } else {
                capText = ""
            }
            return SsdVolumeDraft(path: vol.path, label: label, enabled: vol.enabled, capText: capText)
        }
    }

    private var prefillWorkspaceModeDescription: String {
        switch prefillWorkspaceMode {
        case "balanced":
            return String(
                localized: "performance.scheduler.prefill_workspace_mode.balanced.desc",
                defaultValue: "Balanced: Dense 1024 / MoE 2048 workspace rows (~50% lower transient prefill RAM; ideal for 36–64 GB Macs)."
            )
        case "memory":
            return String(
                localized: "performance.scheduler.prefill_workspace_mode.memory.desc",
                defaultValue: "Memory Saver: Dense 512 / MoE 1024 workspace rows to minimize transient prefill RAM on 16–36 GB Macs."
            )
        default:
            return String(
                localized: "performance.scheduler.prefill_workspace_mode.performance.desc",
                defaultValue: "Performance First (default): Dense 2048 / MoE 4096 workspace rows for maximum prefill throughput."
            )
        }
    }

    private var previewGuardSettings: MIVManagementSettings {
        var s = MIVManagementSettings()
        s.prefillMemoryGuard = prefillMemoryGuard
        s.memoryGuardTier = memoryGuardTier
        s.memoryGuardCustomCeilingGb = Double(memoryGuardCustomCeilingText.trimmingCharacters(in: .whitespaces))
        return s
    }

    private var memoryGuardTierDescription: String {
        switch memoryGuardTier {
        case "safe": return String(localized: "performance.memory.guard_tier.safe.desc", defaultValue: "Safe: reserves 6–32 GB (20%) for OS & other apps; triggers Soft KV hibernation at 85% and Hard yield at 95% of live budget.")
        case "aggressive": return String(localized: "performance.memory.guard_tier.aggressive.desc", defaultValue: "Aggressive: reserves 1.5–12 GB (up to 250 GB on 256 GB) and aligns with system Metal wired limit; Soft at 93%, Hard at 97%.")
        case "custom": return String(localized: "performance.memory.guard_tier.custom.desc", defaultValue: "Custom: cap static ceiling in GB below (up to RAM minus OS safety reserve) while enforcing dynamic host headroom and Metal wired limit.")
        default: return String(localized: "performance.memory.guard_tier.balanced.desc", defaultValue: "Balanced (default): reserves 3–13 GB (≥5%, within system Metal wired limit) and tracks live 3-ceiling UMA headroom; Soft at 90%, Hard at 96%.")
        }
    }

    private var memoryBreakdownText: String {
        let total = MIVManagement.physicalMemoryGB
        let metalCap = liveMetalCapGB
        let est = MIVManagement.estimatedMemoryCeiling(
            for: previewGuardSettings,
            totalGB: total,
            metalCapGB: metalCap
        )
        return String(
            format: "系统内存 %.0f GB · Metal 联动上限 %.1f GB · 档位静态上限 %.1f GB · 有效上限 %.1f GB（Soft %.0f%% / Hard %.0f%%）",
            total, metalCap, est.staticCeilingGB, est.effectiveCapGB,
            est.softRatio * 100.0, est.hardRatio * 100.0
        )
    }

    private var wiredLimitRecommendation: (message: String, targetMB: Int)? {
        guard let rec = MIVManagement.wiredLimitRecommendationMB(
            for: previewGuardSettings,
            metalCapGB: liveMetalCapGB
        ) else {
            return nil
        }
        let msg = String(
            format: "当前档位静态上限（%.1f GB）高于系统 Metal 联动内存上限（%.1f GB），实际有效上限将被系统卡在 %.1f GB。如需放开限制，可在终端执行：",
            rec.staticCeilingGB, rec.metalCapGB, rec.metalCapGB
        )
        return (msg, rec.targetMB)
    }

    private var hasPendingChanges: Bool {
        let s = MIVManagement.settings
        let curConc = Int(maxConcurrentText.trimmingCharacters(in: .whitespaces)) ?? 4
        if curConc != (service.settings.maxConcurrency ?? 4) { return true }
        if (Int(embeddingBatchSizeText.trimmingCharacters(in: .whitespaces)) ?? 32) != s.embeddingBatchSize { return true }
        if chunkedPrefill != s.chunkedPrefill { return true }
        if concurrentPriority != s.concurrentPriority { return true }
        if prefillPriority != s.prefillPriority { return true }
        if prefillWorkspaceMode != s.prefillWorkspaceMode { return true }
        if prefillMemoryGuard != s.prefillMemoryGuard { return true }
        if memoryGuardTier != s.memoryGuardTier { return true }
        let customVal = Double(memoryGuardCustomCeilingText.trimmingCharacters(in: .whitespaces))
        if customVal != s.memoryGuardCustomCeilingGb { return true }
        let cooldownTrim = autoRestoreCooldownText.trimmingCharacters(in: .whitespaces)
        let cooldownVal = cooldownTrim.isEmpty ? 90 : (Int(cooldownTrim) ?? -1)
        if cooldownVal != s.autoRestoreCooldownSeconds { return true }
        let idleVal = Int(idleTimeoutText.trimmingCharacters(in: .whitespaces))
        if (idleVal == 0 ? nil : idleVal) != s.idleTimeoutSeconds { return true }
        if modelFallback != service.fallbackPolicy.enabled { return true }
        if fastModelChoice != service.fallbackPolicy.fastModel { return true }
        let baselineHot = (s.prefixEnabled == false) ? "0" : s.hotCacheMaxSize
        if hotCacheMaxSize.trimmingCharacters(in: .whitespaces) != baselineHot { return true }
        if hotCacheElasticMaxSize.trimmingCharacters(in: .whitespaces) != s.hotCacheElasticMaxSize { return true }
        if initialCacheBlocksText.trimmingCharacters(in: .whitespaces) != s.initialCacheBlocks { return true }
        if ssdCacheMode != MIVManagementSettings.normalizedSsdCacheMode(s.ssdCacheMode) { return true }
        let hotMinVal = max(0, Int(hotIdleMinutesText.trimmingCharacters(in: .whitespaces)) ?? (s.kvHotIdleDemoteSeconds / 60))
        if hotMinVal != max(0, s.kvHotIdleDemoteSeconds) / 60 { return true }
        let coldMinVal = max(0, Int(coldTtlMinutesText.trimmingCharacters(in: .whitespaces)) ?? (s.kvColdTtlSeconds / 60))
        if coldMinVal != max(0, s.kvColdTtlSeconds) / 60 { return true }
        if coldTtlIncludePinned != s.kvColdTtlIncludePinned { return true }
        if volumeDrafts != baselineDrafts { return true }
        return false
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // MARK: Scheduler
            SectionHeader(
                String(localized: "performance.section.scheduler", defaultValue: "Scheduler"),
                subtitle: String(localized: "performance.section.scheduler.sub",
                                 defaultValue: "How many requests run at once and how the engine batches them.")
            )
            ListGroup {
                Row(
                    label: String(localized: "performance.scheduler.max_concurrent", defaultValue: "Max Concurrent Requests"),
                    sublabel: String(localized: "performance.scheduler.max_concurrent.sub", defaultValue: "Cap on simultaneous /v1 requests (1–8)."),
                    mivSetting: true
                ) {
                    TextInput(text: $maxConcurrentText, placeholder: "4", mono: true, width: .controlNarrow)
                }
                Row(
                    label: String(localized: "performance.scheduler.embedding_batch_size", defaultValue: "Embedding Batch Size"),
                    sublabel: String(localized: "performance.scheduler.embedding_batch_size.sub", defaultValue: "Max input texts per embedding forward pass.")
                ) {
                    TextInput(text: $embeddingBatchSizeText, placeholder: "32", mono: true, width: .controlNarrow)
                }
                Row(
                    label: String(localized: "performance.scheduler.chunked_prefill", defaultValue: "Chunked Prefill"),
                    sublabel: String(localized: "performance.scheduler.chunked_prefill.sub",
                                     defaultValue: "Split long prompts across scheduler ticks so other requests can interleave.")
                ) {
                    RowSwitch(isOn: $chunkedPrefill)
                }
                Row(
                    label: String(localized: "performance.scheduler.concurrent_priority", defaultValue: "Concurrent Request Priority"),
                    sublabel: String(localized: "performance.scheduler.concurrent_priority.sub",
                                     defaultValue: "What runs first when a new prompt arrives while other responses are generating.")
                ) {
                    Popup(selection: $concurrentPriority, width: .controlMedium, options: [
                        ("prefill", String(localized: "concurrent_priority.option.prefill", defaultValue: "Prefill First")),
                        ("balanced", String(localized: "concurrent_priority.option.balanced", defaultValue: "Balanced")),
                        ("decode", String(localized: "concurrent_priority.option.decode", defaultValue: "Decode First")),
                    ])
                }
                Row(
                    label: String(localized: "performance.scheduler.prefill_priority", defaultValue: "Long Prompt Handling"),
                    sublabel: String(localized: "performance.scheduler.prefill_priority.sub",
                                     defaultValue: "Under memory pressure, Max Context accepts longer prompts at a slower prefill speed. Full Speed keeps prefill at full speed.")
                ) {
                    Segmented(
                        selection: $prefillPriority,
                        options: [
                            (value: "context", label: String(localized: "prefill_priority.option.max_context", defaultValue: "Max Context")),
                            (value: "speed", label: String(localized: "prefill_priority.option.speed", defaultValue: "Full Speed")),
                        ],
                        icons: ["arrow.up.left.and.arrow.down.right", "speedometer"]
                    )
                }
                Row(
                    label: String(localized: "performance.scheduler.prefill_workspace_mode", defaultValue: "Prefill Workspace Mode"),
                    sublabel: prefillWorkspaceModeDescription,
                    isLast: true
                ) {
                    Segmented(
                        selection: $prefillWorkspaceMode,
                        options: [
                            (value: "performance", label: String(localized: "prefill_workspace_mode.option.performance", defaultValue: "Performance")),
                            (value: "balanced", label: String(localized: "prefill_workspace_mode.option.balanced", defaultValue: "Balanced")),
                            (value: "memory", label: String(localized: "prefill_workspace_mode.option.memory", defaultValue: "Memory Saver")),
                        ],
                        icons: ["bolt.fill", "scale.3d", "memorychip"]
                    )
                }
            }

            // MARK: Memory & Lifecycle
            SectionHeader(
                String(localized: "performance.section.memory", defaultValue: "Memory & Lifecycle"),
                subtitle: String(localized: "performance.section.memory.sub",
                                 defaultValue: "Memory admission control and auto-unload behavior.")
            )
            ListGroup {
                Row(
                    label: String(localized: "performance.memory.prefill_guard", defaultValue: "Prefill Memory Guard"),
                    sublabel: String(localized: "performance.memory.prefill_guard.sub",
                                     defaultValue: "Preflight prefill memory before kicking the engine and defer generation scheduling near the ceiling.")
                ) {
                    RowSwitch(isOn: $prefillMemoryGuard)
                }
                Row(
                    label: String(localized: "performance.memory.guard_tier", defaultValue: "Memory Guard Tier"),
                    sublabel: memoryGuardTierDescription
                ) {
                    Popup(selection: $memoryGuardTier, width: .controlMedium, options: [
                        ("safe", String(localized: "performance.memory.guard_tier.safe", defaultValue: "Safe")),
                        ("balanced", String(localized: "performance.memory.guard_tier.balanced", defaultValue: "Balanced")),
                        ("aggressive", String(localized: "performance.memory.guard_tier.aggressive", defaultValue: "Aggressive")),
                        ("custom", String(localized: "performance.memory.guard_tier.custom", defaultValue: "Custom")),
                    ])
                    .disabled(!prefillMemoryGuard)
                }
                if prefillMemoryGuard && memoryGuardTier == "custom" {
                    Row(
                        label: String(localized: "performance.memory.custom_ceiling", defaultValue: "Custom Ceiling"),
                        sublabel: String(localized: "performance.memory.custom_ceiling.sub",
                                         defaultValue: "Fixed process memory ceiling in GB. Used only with the Custom tier.")
                    ) {
                        TextInput(text: $memoryGuardCustomCeilingText,
                                  placeholder: String(localized: "performance.memory.custom_ceiling.placeholder", defaultValue: "GB"),
                                  mono: true, suffix: "GB", width: .controlCompact)
                    }
                }
                if prefillMemoryGuard {
                    FreeRow {
                        VStack(alignment: .leading, spacing: 8) {
                            Text(memoryBreakdownText)
                                .font(.omlxText(11.5))
                                .foregroundStyle(theme.textSecondary)
                                .fixedSize(horizontal: false, vertical: true)
                            if let rec = wiredLimitRecommendation {
                                HStack(alignment: .top, spacing: 8) {
                                    Image(systemName: "exclamationmark.triangle.fill")
                                        .font(.system(size: 12))
                                        .foregroundStyle(theme.warningText)
                                    VStack(alignment: .leading, spacing: 6) {
                                        Text(rec.message)
                                            .font(.omlxText(DesignTokens.FontSize.subheadline))
                                            .foregroundStyle(theme.text)
                                            .fixedSize(horizontal: false, vertical: true)
                                        HStack(spacing: 8) {
                                            CodeChip(value: "sudo sysctl iogpu.wired_limit_mb=\(rec.targetMB)")
                                            Button {
                                                Task { await applyWiredLimit(targetMB: rec.targetMB) }
                                            } label: {
                                                HStack(spacing: 5) {
                                                    if applyingWiredLimit {
                                                        ProgressView()
                                                            .controlSize(.mini)
                                                    }
                                                    Text(String(localized: "performance.memory.wired_limit.apply",
                                                                defaultValue: "一键应用（需管理员授权）"))
                                                }
                                            }
                                            .buttonStyle(.omlx(.normal, size: .small))
                                            .disabled(applyingWiredLimit)
                                        }
                                        Text(String(localized: "performance.memory.wired_limit.ephemeral_note",
                                                    defaultValue: "仅本次开机有效，重启自动恢复默认。"))
                                            .font(.omlxText(10.5))
                                            .foregroundStyle(theme.textSecondary)
                                    }
                                    Spacer(minLength: 0)
                                }
                                .padding(.horizontal, 10)
                                .padding(.vertical, 8)
                                .background(theme.warningBg)
                                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                                .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(theme.warningText.opacity(0.25), lineWidth: 0.5))
                            }
                            if let statusMsg = wiredLimitStatusMessage {
                                Text(statusMsg)
                                    .font(.omlxText(11))
                                    .foregroundStyle(wiredLimitStatusIsError ? theme.redDot : theme.successText)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                    }
                    Row(
                        label: "固定模型自动恢复冷却",
                        sublabel: "标记「固定在内存中」的模型若因极端紧急压力避让卸载，在系统可用内存连续恢复健康 N 秒后自动后台拉起（0 = 仅按需惰性唤醒）。"
                    ) {
                        TextInput(text: $autoRestoreCooldownText, placeholder: "90", mono: true, suffix: "s", width: .controlCompact)
                    }
                }
                Row(
                    label: String(localized: "performance.memory.idle_timeout", defaultValue: "Idle Timeout"),
                    sublabel: String(localized: "performance.memory.idle_timeout.sub",
                                     defaultValue: "Server-wide auto-unload after N seconds idle. Empty or 0 = disabled. Minimum 60.")
                ) {
                    TextInput(text: $idleTimeoutText,
                              placeholder: String(localized: "performance.memory.idle_timeout.placeholder", defaultValue: "off"),
                              mono: true, suffix: "s", width: .controlCompact)
                }
                Row(
                    label: String(localized: "performance.memory.model_fallback", defaultValue: "Model Fallback"),
                    sublabel: String(localized: "performance.memory.model_fallback.sub",
                                     defaultValue: "When the requested model isn't loaded, route to any loaded model instead of 404.")
                ) {
                    RowSwitch(isOn: $modelFallback)
                }
                Row(
                    label: "快速辅助模型（Haiku / Mini / Fast 分流）",
                    sublabel: "同时加载主模型与小模型时，模型名含 haiku / mini / fast / small 的辅助请求自动路由至该快模型并享 Interactive 优先级。",
                    isLast: true
                ) {
                    let candidateIDs = Set(
                        service.partitionedLibraryRows().mainModels.map(\.apiID)
                        + service.models.map(\.id)
                        + [fastModelChoice]
                    ).subtracting([""]).sorted()
                    Popup(
                        selection: $fastModelChoice,
                        width: .controlMedium,
                        options: [("", "不单独分流")] + candidateIDs.map { ($0, $0) }
                    )
                }
            }

            // MARK: Cache (UMA Hot Cache only)
            SectionHeader(
                String(localized: "performance.section.cache", defaultValue: "Cache"),
                subtitle: "Apple Silicon 统一内存（UMA）热前缀缓存配置。"
            )
            ListGroup {
                let l1FloorZero = MIVManagementSettings.parseSizeGB(hotCacheMaxSize) == 0.0
                Row(
                    label: "L1 内存保底空间",
                    sublabel: "统一内存（UMA）热前缀缓存的保底基线（共享固定前缀上限为其一半）；填 0 将彻底关闭 L1 前缀缓存。"
                ) {
                    TextInput(text: $hotCacheMaxSize, placeholder: "4GB", mono: true, width: .controlCompact)
                }
                Row(
                    label: "L1 弹性空间上限",
                    sublabel: "内存充裕时可借用空闲 UMA 弹性扩容（全为可回收条目，遇压力或加载新模型自动让位）；auto 最多借安全余量的 50% 并收敛封顶 24~40 GiB。"
                ) {
                    HStack(spacing: 6) {
                        Button("自动 (auto)") { hotCacheElasticMaxSize = "auto" }
                            .buttonStyle(.omlx(
                                MIVManagementSettings.parseElasticMaxGB(hotCacheElasticMaxSize).valid
                                    && MIVManagementSettings.parseElasticMaxGB(hotCacheElasticMaxSize).valueGB == nil
                                    ? .primary : .normal,
                                size: .small
                            ))
                        Button("关闭弹性") { hotCacheElasticMaxSize = "0" }
                            .buttonStyle(.omlx(
                                MIVManagementSettings.parseElasticMaxGB(hotCacheElasticMaxSize).valueGB == 0
                                    ? .primary : .normal,
                                size: .small
                            ))
                        TextInput(text: $hotCacheElasticMaxSize, placeholder: "auto", mono: true, width: .controlCompact)
                    }
                    .disabled(l1FloorZero)
                }
                Row(
                    label: String(localized: "performance.cache.initial_blocks", defaultValue: "Initial Cache Blocks"),
                    sublabel: String(localized: "performance.cache.initial_blocks.sub",
                                     defaultValue: "Pre-allocated cache blocks at server start. Requires restart to apply."),
                    isLast: true
                ) {
                    TextInput(text: $initialCacheBlocksText,
                              placeholder: String(localized: "performance.memory.placeholder_auto", defaultValue: "auto"),
                              mono: true, width: .controlCompact)
                        .disabled(l1FloorZero)
                }
            }

            ssdColdPoolSection

            FooterBar(error: lastError) {
                Button(String(localized: "settings.button.reset_defaults", defaultValue: "Reset Defaults")) {
                    resetDefaults()
                    showResetNotice = true
                }
                .buttonStyle(.omlx(.normal))
                .disabled(isSaving)
                .help(String(localized: "settings.reset_defaults.help",
                             defaultValue: "Restore default values. Paths and API keys are kept. Click Apply to save."))

                Button(String(localized: "performance.button.apply", defaultValue: "Apply")) {
                    Task { await apply() }
                }
                .buttonStyle(.omlx(.primary))
                .disabled(!hasPendingChanges || isSaving)
            }
        }
        .alert(String(localized: "settings.reset_defaults.title", defaultValue: "Settings Reset"),
               isPresented: $showResetNotice) {
            Button(String(localized: "common.ok", defaultValue: "OK")) {}
        } message: {
            Text(String(localized: "settings.reset_defaults.message",
                        defaultValue: "Settings have been reset to defaults. Click Apply to save the changes."))
        }
        .onAppear {
            liveMetalCapGB = MIVManagement.metalRecommendedMaxWorkingSetGB()
        }
        .onChange(of: memoryGuardTier) { _, _ in
            liveMetalCapGB = MIVManagement.metalRecommendedMaxWorkingSetGB()
            wiredLimitStatusMessage = nil
        }
    }

    private func applyWiredLimit(targetMB: Int) async {
        applyingWiredLimit = true
        wiredLimitStatusMessage = nil
        defer { applyingWiredLimit = false }
        do {
            let outcome = try await MIVManagement.applyWiredLimitWithAdminPrivileges(targetMB: targetMB)
            switch outcome {
            case .applied(let actualMB):
                liveMetalCapGB = MIVManagement.metalRecommendedMaxWorkingSetGB()
                wiredLimitStatusIsError = false
                let actualGB = Double(actualMB) / 1024.0
                if actualMB >= targetMB - 16 {
                    wiredLimitStatusMessage = String(
                        format: "已将系统 Metal 联动内存上限调整为 %.1f GB（%d MB），实时生效；仅本次开机有效，重启自动恢复默认。",
                        actualGB, actualMB
                    )
                } else {
                    wiredLimitStatusMessage = String(
                        format: "管理员命令已执行，但系统当前实际生效上限为 %.1f GB（%d MB，低于请求的 %d MB）。仅本次开机有效，重启自动恢复默认。",
                        actualGB, actualMB, targetMB
                    )
                }
            case .cancelled:
                wiredLimitStatusMessage = nil
            }
        } catch {
            wiredLimitStatusIsError = true
            wiredLimitStatusMessage = error.localizedDescription
        }
    }

    private func resetDefaults() {
        maxConcurrentText = "4"
        embeddingBatchSizeText = "32"
        chunkedPrefill = true
        concurrentPriority = "balanced"
        prefillPriority = "context"
        prefillWorkspaceMode = "performance"
        prefillMemoryGuard = true
        memoryGuardTier = "balanced"
        memoryGuardCustomCeilingText = ""
        autoRestoreCooldownText = "90"
        idleTimeoutText = ""
        modelFallback = false
        fastModelChoice = ""
        hotCacheMaxSize = "4GB"
        hotCacheElasticMaxSize = "auto"
        initialCacheBlocksText = ""
        ssdCacheMode = "auto"
        hotIdleMinutesText = "15"
        coldTtlMinutesText = "60"
        coldTtlIncludePinned = false
        let detected = MIVManagement.detectLocalVolumes()
        detectedVolumes = detected
        volumeDrafts = Self.makeVolumeDrafts(saved: [], detected: detected)
    }

    private func apply() async {
        isSaving = true
        defer { isSaving = false }
        do {
            guard let conc = Int(maxConcurrentText.trimmingCharacters(in: .whitespaces)), (1...8).contains(conc) else {
                throw CoreFailure("最大并发请求数须在 1 至 8 之间。")
            }
            guard let embBatch = Int(embeddingBatchSizeText.trimmingCharacters(in: .whitespaces)), embBatch > 0 else {
                throw CoreFailure("嵌入批处理大小须为正整数。")
            }
            var customCeiling: Double?
            if memoryGuardTier == "custom" {
                let raw = memoryGuardCustomCeilingText.trimmingCharacters(in: .whitespaces)
                if !raw.isEmpty {
                    guard let v = Double(raw), v.isFinite, v > 0 else { throw CoreFailure("自定义内存上限须为正数。") }
                    customCeiling = v
                }
            }
            let cooldownTrim = autoRestoreCooldownText.trimmingCharacters(in: .whitespaces)
            let cooldownSeconds: Int
            if cooldownTrim.isEmpty {
                cooldownSeconds = 90
            } else {
                guard let v = Int(cooldownTrim), v >= 0 else {
                    throw CoreFailure("自动恢复冷却时间须为不小于 0 的整数秒。")
                }
                cooldownSeconds = v
            }
            var idleSecs: Int?
            let idleTrim = idleTimeoutText.trimmingCharacters(in: .whitespaces)
            if !idleTrim.isEmpty && idleTrim != "0" {
                guard let v = Int(idleTrim), v >= 60 else { throw CoreFailure("空闲超时须为空、0 或至少 60 秒。") }
                idleSecs = v
            }
            let hotTrim = hotCacheMaxSize.trimmingCharacters(in: .whitespaces)
            let parsedHot = MIVManagementSettings.parseSizeGB(hotTrim)
            if !hotTrim.isEmpty && parsedHot == nil {
                throw CoreFailure("热缓存大小格式无效，例如 4GB、8GB 或 0。")
            }
            let elasticTrim = hotCacheElasticMaxSize.trimmingCharacters(in: .whitespaces)
            let parsedElastic = MIVManagementSettings.parseElasticMaxGB(elasticTrim)
            guard parsedElastic.valid else {
                throw CoreFailure("L1 弹性上限格式无效，可填 auto、0（关闭）或 1GB~256GB。")
            }
            if let floorGB = parsedHot, let capGB = parsedElastic.valueGB, capGB > 0, capGB < floorGB {
                throw CoreFailure("L1 弹性上限（\(elasticTrim)）不能小于 L1 保底空间（\(hotTrim)）；如需关闭弹性请填 0。")
            }

            var nextPrefs = MIVManagement.settings
            nextPrefs.embeddingBatchSize = embBatch
            nextPrefs.chunkedPrefill = chunkedPrefill
            nextPrefs.concurrentPriority = concurrentPriority
            nextPrefs.prefillPriority = prefillPriority
            nextPrefs.prefillWorkspaceMode = prefillWorkspaceMode
            nextPrefs.prefillMemoryGuard = prefillMemoryGuard
            nextPrefs.memoryGuardTier = memoryGuardTier
            nextPrefs.memoryGuardCustomCeilingGb = customCeiling
            nextPrefs.autoRestoreCooldownSeconds = cooldownSeconds
            nextPrefs.memoryBudget = nil
            nextPrefs.idleTimeoutSeconds = idleSecs
            let hotMins = try parseNonNegativeInt(hotIdleMinutesText, fallback: 15, field: "热转冷空闲时间")
            let coldMins = try parseNonNegativeInt(coldTtlMinutesText, fallback: 60, field: "冷缓存过期删除时间")
            let normalizedMode = MIVManagementSettings.normalizedSsdCacheMode(ssdCacheMode)
            let builtVolumes = try buildSsdVolumesForSave(mode: normalizedMode)

            let l1Enabled = (parsedHot ?? 0.0) > 0.0
            nextPrefs.prefixEnabled = l1Enabled
            nextPrefs.hotCacheOnly = (normalizedMode == "off")
            nextPrefs.hotCacheMaxSize = hotTrim.isEmpty ? "0" : hotTrim
            nextPrefs.hotCacheElasticMaxSize = elasticTrim.isEmpty ? "auto" : elasticTrim
            nextPrefs.prefixBudget = parsedHot
            nextPrefs.initialCacheBlocks = initialCacheBlocksText.trimmingCharacters(in: .whitespaces)
            nextPrefs.ssdCacheMode = normalizedMode
            nextPrefs.kvHotIdleDemoteSeconds = hotMins * 60
            nextPrefs.kvColdTtlSeconds = coldMins * 60
            nextPrefs.kvColdTtlIncludePinned = coldTtlIncludePinned
            nextPrefs.ssdCacheVolumes = builtVolumes
            baselineDrafts = volumeDrafts

            try service.setFallbackPolicy(.init(
                enabled: modelFallback,
                preferred: service.fallbackPolicy.preferred,
                fastModel: fastModelChoice
            ))

            var nextCore = service.settings
            nextCore.maxConcurrency = conc

            let prevPrefs = MIVManagement.settings
            let coreArgsChanged = nextCore != service.settings ||
                MIVManagement.launchArguments(for: nextPrefs) != MIVManagement.launchArguments(for: prevPrefs)

            let needRestart = service.isRunning && service.settings.mode == .managed && coreArgsChanged
            if needRestart {
                service.stop()
                while service.isStopping { try await Task.sleep(for: .milliseconds(100)) }
            }
            MIVManagement.settings = nextPrefs
            if service.settings.mode == .managed {
                try service.apply(nextCore, apiKey: service.apiKey)
            }
            if needRestart {
                try service.start()
            } else {
                service.syncAuxConfig()
            }
            await service.refresh()
            lastError = nil
        } catch {
            lastError = error.localizedDescription
        }
    }
}


private extension MIVPerformanceScreen {
    var activePoolSnapshot: CoreSsdCachePool? {
        livePoolSnapshot ?? service.health?.ssdCachePool
    }

    var totalPlannedPoolGB: Double {
        let mode = MIVManagementSettings.normalizedSsdCacheMode(ssdCacheMode)
        if mode == "off" { return 0 }
        var sum = 0.0
        for draft in volumeDrafts {
            guard draft.enabled, MIVManagement.isVolumeMounted(draft.path) else { continue }
            if let explicit = Double(draft.capText.trimmingCharacters(in: .whitespaces)), explicit >= 0 {
                sum += explicit
            } else if mode == "auto" {
                sum += recommendedAutoGB(forPath: draft.path)
            }
        }
        return sum
    }

    func recommendedAutoGB(forPath path: String) -> Double {
        let mp = MIVManagement.mountPoint(for: path)
        if let matched = detectedVolumes.first(where: { $0.mountPoint == mp }) {
            return matched.recommendedAutoGB
        }
        let isInternal = !path.trimmingCharacters(in: .whitespacesAndNewlines).hasPrefix("/Volumes/")
        if let attrs = try? FileManager.default.attributesOfFileSystem(forPath: "/"),
           let freeNum = attrs[.systemFreeSize] as? NSNumber {
            return MIVManagement.recommendedAutoSsdGB(availableBytes: freeNum.int64Value, isInternal: isInternal)
        }
        return 0
    }

    func formatGB(_ gb: Double) -> String {
        gb.truncatingRemainder(dividingBy: 1) == 0 ? String(format: "%.0f", gb) : String(format: "%.1f", gb)
    }

    func formatBytes(_ bytes: Int64) -> String {
        let gib = Double(bytes) / Double(1 << 30)
        if gib >= 1.0 {
            return String(format: "%.1f GiB", gib)
        }
        let mib = Double(bytes) / Double(1 << 20)
        return String(format: "%.0f MiB", max(0, mib))
    }

    @ViewBuilder
    var ssdColdPoolSection: some View {
        let mode = MIVManagementSettings.normalizedSsdCacheMode(ssdCacheMode)
        let poolSubtitle: String = {
            if mode == "off" {
                return "已关闭 SSD 冷缓存池；单模型将不允许配置 SSD 冷归档空间。"
            }
            return "公用总池上限 \(formatGB(totalPlannedPoolGB)) GiB · 按磁盘优先级依次写入，写满后自动溢出下一块；闲置先转冷再到期自动清理。"
        }()

        SectionHeader("SSD 冷缓存池 & 自动清理", subtitle: poolSubtitle)
            .padding(.top, 22)

        ListGroup {
            Row(
                label: "SSD 缓存池模式",
                sublabel: mode == "auto"
                    ? "自动检测本机及已挂载外置 SSD 空间，按推荐比例分配每块盘上限（仍可手动勾选、排序及覆盖单盘上限）。"
                    : (mode == "manual"
                        ? "由用户显式固定挂载目录、优先级顺序与每块磁盘的最大缓存容量（GiB）。"
                        : "仅保留统一内存热缓存，不使用公用 SSD 冷缓存池。")
            ) {
                Segmented(
                    selection: $ssdCacheMode,
                    options: [
                        ("auto", "自动 (推荐)"),
                        ("manual", "手动指定"),
                        ("off", "关闭"),
                    ]
                )
                .frame(width: 240)
            }
            .onChange(of: ssdCacheMode) { _, newMode in
                if newMode == "manual" {
                    for idx in volumeDrafts.indices where volumeDrafts[idx].enabled && volumeDrafts[idx].capText.trimmingCharacters(in: .whitespaces).isEmpty {
                        let rec = recommendedAutoGB(forPath: volumeDrafts[idx].path)
                        if rec > 0 {
                            volumeDrafts[idx].capText = formatGB(rec)
                        }
                    }
                }
            }

            if mode != "off" {
                Row(
                    label: "热转冷空闲时间（分钟）",
                    sublabel: "会话空闲超过此时间后，从统一内存热缓存迁入 SSD 冷缓存；填 0 表示不主动降级。"
                ) {
                    HStack(spacing: 6) {
                        quickMinuteChip("5m", target: "5", binding: $hotIdleMinutesText)
                        quickMinuteChip("15m", target: "15", binding: $hotIdleMinutesText)
                        quickMinuteChip("30m", target: "30", binding: $hotIdleMinutesText)
                        quickMinuteChip("关闭", target: "0", binding: $hotIdleMinutesText)
                        TextInput(text: $hotIdleMinutesText, placeholder: "15", mono: true, suffix: "分钟", width: .controlCompact)
                    }
                }

                Row(
                    label: "冷缓存过期删除 TTL（分钟）",
                    sublabel: "SSD 冷缓存会话空闲超过此时间后自动删除以释放磁盘空间；填 0 表示仅按容量淘汰。"
                ) {
                    HStack(spacing: 6) {
                        quickMinuteChip("30m", target: "30", binding: $coldTtlMinutesText)
                        quickMinuteChip("1h", target: "60", binding: $coldTtlMinutesText)
                        quickMinuteChip("6h", target: "360", binding: $coldTtlMinutesText)
                        quickMinuteChip("24h", target: "1440", binding: $coldTtlMinutesText)
                        quickMinuteChip("不限", target: "0", binding: $coldTtlMinutesText)
                        TextInput(text: $coldTtlMinutesText, placeholder: "60", mono: true, suffix: "分钟", width: .controlCompact)
                    }
                }

                Row(
                    label: "过期删除包含 Pinned 共享前缀",
                    sublabel: "关闭时（默认），标记为 SharedPinned 的固定共享前缀缓存不会被冷缓存 TTL 自动删除。"
                ) {
                    RowSwitch(isOn: $coldTtlIncludePinned)
                }

                FreeRow {
                    VStack(alignment: .leading, spacing: 10) {
                        HStack(alignment: .center, spacing: 8) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text("存储磁盘与优先级顺序")
                                    .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                                    .foregroundStyle(theme.text)
                                Text("优先级 #1 优先写入，写满后依次溢出到下一块启用的已挂载磁盘。")
                                    .font(.omlxText(11.5))
                                    .foregroundStyle(theme.textSecondary)
                            }
                            Spacer()
                            Button("扫描磁盘") {
                                Task { await scanStorageVolumes(mergeNew: true) }
                            }
                            .buttonStyle(.omlx(.normal, size: .small))

                            Button("添加目录...") {
                                if let chosen = pickCacheDirectory(initialPath: NSHomeDirectory()) {
                                    let clean = chosen.path
                                    if !volumeDrafts.contains(where: { $0.path == clean }) {
                                        let label = URL(fileURLWithPath: clean).lastPathComponent
                                        let rec = recommendedAutoGB(forPath: clean)
                                        let defaultCap = mode == "manual" && rec > 0 ? formatGB(rec) : ""
                                        volumeDrafts.append(SsdVolumeDraft(path: clean, label: label, enabled: true, capText: defaultCap))
                                    }
                                }
                            }
                            .buttonStyle(.omlx(.normal, size: .small))
                        }

                        if volumeDrafts.isEmpty {
                            Text("尚未配置 SSD 缓存路径，点击“扫描磁盘”或“添加目录...”添加。")
                                .font(.omlxText(11.5))
                                .foregroundStyle(theme.textSecondary)
                        } else {
                            VStack(spacing: 8) {
                                ForEach(Array(volumeDrafts.enumerated()), id: \.element.id) { index, draft in
                                    ssdVolumeCard(index: index, draft: draft, mode: mode)
                                }
                            }
                        }
                    }
                }

                FreeRow(isLast: true) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack(alignment: .center, spacing: 10) {
                            VStack(alignment: .leading, spacing: 2) {
                                if let snap = activePoolSnapshot {
                                    Text("实时用量：\(formatBytes(snap.totalUsedBytes)) / \(formatBytes(snap.totalQuotaBytes)) · \(snap.totalSessions) 个冷会话 · 累计降级 \(snap.cumulativeHotDemotedEntries) · 过期删除 \(snap.cumulativeColdTtlDeletedSessions)")
                                        .font(.omlxText(11.5))
                                        .foregroundStyle(theme.textSecondary)
                                } else {
                                    Text("后端服务未运行时显示预计配置；点击“应用更改”后立即启用定时清理。")
                                        .font(.omlxText(11.5))
                                        .foregroundStyle(theme.textSecondary)
                                }
                                if let msg = cacheActionMessage, !msg.isEmpty {
                                    Text(msg)
                                        .font(.omlxText(11.5))
                                        .foregroundStyle(theme.greenDot)
                                }
                            }
                            Spacer()
                            Button("立即清理过期缓存") {
                                Task { await runReapNow() }
                            }
                            .buttonStyle(.omlx(.normal, size: .small))
                            .disabled(service.health == nil || cacheActionBusy)

                            Button("清空 SSD 冷缓存") {
                                Task { await clearColdCacheNow() }
                            }
                            .buttonStyle(.omlx(.destructive, size: .small))
                            .disabled(service.health == nil || cacheActionBusy)
                        }
                    }
                }
            } else {
                Row(
                    label: "SSD 冷缓存状态",
                    sublabel: "当前已关闭公用 SSD 缓存池，如需启用请切换到“自动”或“手动指定”。",
                    isLast: true
                ) {
                    StatusPill(status: .custom(color: theme.textSecondary, label: "已关闭", fillBg: true))
                }
            }
        }
        .task {
            await scanStorageVolumes(mergeNew: false)
        }
        .onChange(of: service.health?.ssdCachePool) { _, newSnap in
            if let newSnap {
                livePoolSnapshot = newSnap
            }
        }
    }

    @ViewBuilder
    func quickMinuteChip(_ title: String, target: String, binding: Binding<String>) -> some View {
        let isSelected = binding.wrappedValue.trimmingCharacters(in: .whitespaces) == target
        Button(title) {
            binding.wrappedValue = target
        }
        .buttonStyle(.omlx(isSelected ? .primary : .normal, size: .small))
    }

    @ViewBuilder
    func ssdVolumeCard(index: Int, draft: SsdVolumeDraft, mode: String) -> some View {
        let mounted = MIVManagement.isVolumeMounted(draft.path)
        let mp = MIVManagement.mountPoint(for: draft.path)
        let matched = detectedVolumes.first { $0.mountPoint == mp }
        let recGB = recommendedAutoGB(forPath: draft.path)
        let liveVol = activePoolSnapshot?.volumes.first {
            $0.cacheRoot == draft.path || $0.mountPoint == mp
        }
        let isInternal = !(draft.path.trimmingCharacters(in: .whitespaces).hasPrefix("/Volumes/"))

        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .center, spacing: 8) {
                Toggle("", isOn: Binding(
                    get: { volumeDrafts[index].enabled },
                    set: { volumeDrafts[index].enabled = $0 }
                ))
                .labelsHidden()
                .toggleStyle(.checkbox)

                Text("#\(index + 1)")
                    .font(.omlxMono(11.5, weight: .semibold))
                    .foregroundStyle(theme.textSecondary)
                    .frame(width: 24, alignment: .leading)

                Text(draft.label)
                    .font(.omlxText(12.5, weight: .semibold))
                    .foregroundStyle(theme.text)

                StatusPill(status: .custom(
                    color: mounted ? (isInternal ? theme.textSecondary : theme.greenDot) : theme.amberDot,
                    label: mounted ? (isInternal ? "内置磁盘" : "外置磁盘") : "未挂载",
                    fillBg: true
                ))

                if let matched {
                    Text("可用 \(formatBytes(matched.availableBytes)) / 共 \(formatBytes(matched.totalBytes))")
                        .font(.omlxText(11))
                        .foregroundStyle(theme.textSecondary)
                }

                Spacer(minLength: 8)

                TextInput(
                    text: Binding(
                        get: { volumeDrafts[index].capText },
                        set: { volumeDrafts[index].capText = $0 }
                    ),
                    placeholder: mode == "auto" ? "自动 (\(formatGB(recGB)))" : "必填",
                    mono: true,
                    suffix: "GiB",
                    width: .controlCompact
                )
                .disabled(!volumeDrafts[index].enabled)

                Button {
                    guard index > 0 else { return }
                    volumeDrafts.swapAt(index, index - 1)
                } label: {
                    Image(systemName: "arrow.up")
                }
                .buttonStyle(.omlx(.plain, size: .small))
                .disabled(index == 0)
                .help("提高优先级")

                Button {
                    guard index + 1 < volumeDrafts.count else { return }
                    volumeDrafts.swapAt(index, index + 1)
                } label: {
                    Image(systemName: "arrow.down")
                }
                .buttonStyle(.omlx(.plain, size: .small))
                .disabled(index + 1 >= volumeDrafts.count)
                .help("降低优先级")

                Button("目录...") {
                    if let picked = pickCacheDirectory(initialPath: draft.path) {
                        volumeDrafts[index].path = picked.path
                        let pickedMp = MIVManagement.mountPoint(for: picked.path)
                        if let m = detectedVolumes.first(where: { $0.mountPoint == pickedMp }) {
                            volumeDrafts[index].label = m.name
                        }
                    }
                }
                .buttonStyle(.omlx(.normal, size: .small))

                if volumeDrafts.count > 1 {
                    Button {
                        volumeDrafts.remove(at: index)
                    } label: {
                        Image(systemName: "trash")
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                    .help("移除此位置")
                }
            }

            HStack(spacing: 8) {
                Text(draft.path)
                    .font(.omlxMono(11))
                    .foregroundStyle(theme.textSecondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Spacer()
                if let liveVol {
                    Text("已用 \(formatBytes(liveVol.usedBytes)) / 配额 \(formatBytes(liveVol.quotaBytes)) · \(liveVol.activeSessions) 会话")
                        .font(.omlxMono(11))
                        .foregroundStyle(theme.textSecondary)
                }
            }

            if let liveVol, liveVol.quotaBytes > 0 {
                let ratio = min(1.0, max(0.0, Double(liveVol.usedBytes) / Double(liveVol.quotaBytes)))
                ProgressBar(progress: ratio, tint: ratio > 0.85 ? theme.amberDot : nil)
            }
        }
        .padding(10)
        .background(
            RoundedRectangle(cornerRadius: 8, style: .continuous)
                .fill(theme.codeBg.opacity(0.55))
        )
    }

    func pickCacheDirectory(initialPath: String) -> URL? {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        let expanded = (initialPath as NSString).expandingTildeInPath
        if FileManager.default.fileExists(atPath: expanded) {
            panel.directoryURL = URL(fileURLWithPath: expanded)
        }
        return panel.runModal() == .OK ? panel.url : nil
    }

    func parseNonNegativeInt(_ raw: String, fallback: Int, field: String) throws -> Int {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return fallback }
        guard let v = Int(trimmed), v >= 0 else {
            throw CoreFailure("\(field) 必须为非负整数（分钟）。")
        }
        return v
    }

    func buildSsdVolumesForSave(mode: String) throws -> [MIVSsdCacheVolume] {
        var result: [MIVSsdCacheVolume] = []
        for (idx, draft) in volumeDrafts.enumerated() {
            let trimmedPath = draft.path.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmedPath.isEmpty else { continue }
            let capTrim = draft.capText.trimmingCharacters(in: .whitespacesAndNewlines)
            var capGB: Double? = nil
            if !capTrim.isEmpty {
                guard let parsed = Double(capTrim), parsed.isFinite, parsed >= 0 else {
                    throw CoreFailure("磁盘「\(draft.label)」上限容量必须为非负数字（GiB）。")
                }
                capGB = parsed
            } else if mode == "manual", draft.enabled {
                throw CoreFailure("手动模式下，启用的磁盘「\(draft.label)」必须填写上限空间（GiB）。")
            }
            result.append(MIVSsdCacheVolume(
                path: trimmedPath,
                priority: idx,
                enabled: draft.enabled,
                maxGB: capGB,
                label: draft.label
            ))
        }
        return result
    }

    func scanStorageVolumes(mergeNew: Bool) async {
        var detected = MIVManagement.detectLocalVolumes()
        if service.health != nil, let resp = try? await service.fetchStorageVolumes() {
            let mapped = resp.volumes.map {
                MIVDetectedVolume(
                    id: $0.id,
                    name: $0.name,
                    mountPoint: $0.mountPoint,
                    defaultCachePath: $0.defaultCachePath,
                    isInternal: $0.isInternal,
                    mounted: $0.mounted,
                    writable: $0.writable,
                    totalBytes: $0.totalBytes,
                    availableBytes: $0.availableBytes,
                    recommendedAutoGB: $0.recommendedAutoGb
                )
            }
            if !mapped.isEmpty {
                detected = mapped
            }
            if let snap = resp.pool {
                livePoolSnapshot = snap
            }
        }
        detectedVolumes = detected
        if mergeNew {
            let existingMounts = Set(volumeDrafts.map { MIVManagement.mountPoint(for: $0.path) })
            for vol in detected where !existingMounts.contains(vol.mountPoint) {
                let defaultCap = MIVManagementSettings.normalizedSsdCacheMode(ssdCacheMode) == "manual"
                    ? formatGB(vol.recommendedAutoGB)
                    : ""
                volumeDrafts.append(SsdVolumeDraft(
                    path: vol.defaultCachePath,
                    label: vol.name,
                    enabled: vol.mounted && vol.writable,
                    capText: defaultCap
                ))
            }
        }
    }

    func runReapNow() async {
        cacheActionBusy = true
        defer { cacheActionBusy = false }
        do {
            let resp = try await service.reapSsdCache()
            if let pool = resp.pool {
                livePoolSnapshot = pool
            }
            cacheActionMessage = "已清理：热转冷 \(resp.reap.hotDemotedEntries) 条，过期删除 \(resp.reap.coldTtlDeletedSessions) 个会话（释放 \(formatBytes(resp.reap.coldTtlFreedBytes + resp.reap.coldQuotaFreedBytes))）。"
        } catch {
            lastError = error.localizedDescription
        }
    }

    func clearColdCacheNow() async {
        cacheActionBusy = true
        defer { cacheActionBusy = false }
        do {
            let res = try await service.clearRuntimeCache(scope: "cold", includePinned: true)
            if let resp = try? await service.fetchStorageVolumes(), let pool = resp.pool {
                livePoolSnapshot = pool
            }
            await service.refresh()
            cacheActionMessage = "已清空冷缓存：删除 \(res.coldDeletedSessions ?? 0) 个会话，释放 \(formatBytes(res.coldFreedBytes ?? res.freedBytes))。"
        } catch {
            lastError = error.localizedDescription
        }
    }
}

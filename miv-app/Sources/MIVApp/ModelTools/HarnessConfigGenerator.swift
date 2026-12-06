import Foundation

struct HarnessModelSpec: Equatable, Identifiable, Sendable {
    let id: String
    let maxContext: Int
    let maxOutputTokens: Int
    let reasoningEfforts: [String]
    let defaultEffort: String?
    let thinkingSupported: Bool
    let statefulResponses: Bool
    let modelType: String

    var formattedContextLabel: String {
        HarnessConfigGenerator.formatContextTokens(maxContext)
    }

    var effectiveEfforts: [String] {
        if !reasoningEfforts.isEmpty {
            return reasoningEfforts
        }
        return thinkingSupported ? ["low", "medium", "high", "xhigh"] : []
    }
}

struct HarnessConfigFileArtifact: Equatable, Identifiable, Sendable {
    var id: String { targetURL.path }
    let targetURL: URL
    let displayPath: String
    let content: String
    let isSecret: Bool
    let validationError: String?

    init(
        targetURL: URL,
        displayPath: String,
        content: String,
        isSecret: Bool,
        validationError: String? = nil
    ) {
        self.targetURL = targetURL
        self.displayPath = displayPath
        self.content = content
        self.isSecret = isSecret
        self.validationError = validationError
    }
}

struct HarnessGeneratedBundle: Equatable, Sendable {
    let client: String
    let primaryPreview: String
    let primaryCaption: String
    let launchCommand: String
    let files: [HarnessConfigFileArtifact]
}

enum HarnessConfigGenerator {
    static let codexBaseInstructions = """
    You are a coding agent running in the Codex CLI on the user's machine. A local model served by MIV powers you.

    Keep working until the user's request is fully handled, using the tools available to you. Look at the relevant files before you change anything, and do not guess at facts you can check.

    AGENTS.md files give instructions for the directory tree that contains them. Follow every AGENTS.md whose tree covers a file you change. A deeper AGENTS.md overrides a higher one, and direct instructions from the user override both.

    To edit files, run apply_patch through the shell tool with the patch in a heredoc:

    apply_patch <<'EOF'
    *** Begin Patch
    *** Update File: src/greeting.py
    @@ def greet(name):
    -    return "hi"
    +    return f"Hello, {name}!"
    *** End Patch
    EOF

    In an Update File section, each @@ line names the code the change sits in. Lines starting with a space are unchanged context, "-" removes a line, and "+" adds one. Use "*** Add File: <path>" with every line starting with "+" to create a file, and "*** Delete File: <path>" to remove one. One patch can hold several file sections.

    Guidelines:
    - Fix the root cause. Leave unrelated bugs and failing tests alone, and mention them instead.
    - Keep changes small and in the style of the surrounding code.
    - Do not commit, create branches, or add license headers unless the user asks.
    - If the project has tests, run the most specific relevant ones first.
    - Before a group of tool calls, tell the user in one short sentence what you are about to do.

    When you finish, reply briefly (about 10 lines unless the task needs more detail). Refer to files as `path` or `path:line` so the user can open them. Use short "-" bullets only when they help, and do not print ANSI escape codes.
    """

    static let claudeDesktopProfileID = "00000000-0000-4000-8000-0000000000aa"
    static let claudeDesktopProfileName = "MIV"
    private static let claudeDesktopPreviousAppliedIDKey = "_mivP...Id"
    private static let claudeDesktopPreviousDeploymentModeKey = "_mivP...ode"

    private static let dshProviderRoute = "miv"
    private static let dshProviderDisplayName = "MIV"
    private static let dshApiKeyRef = "MIV_API_KEY"
    private static let dshLlmPiAiEntryID = "llm-pi-ai"
    private static let dshLlmPiAiEntryName = "@deepseek-ai/dsh-llm-pi-ai"
    private static let dshAgentDefaultEntryID = "agent-default-model"
    private static let dshAgentDefaultEntryName = "@deepseek-ai/dsh-agent-default-model"
    private static let dshLaunchEnvScrub = [
        "DSH_HOME",
        "DSH_PROFILE",
        "DSH_PROFILE_DIR",
        "DSH_SESSION_ID",
        "DSH_SESSION_JSONL",
        "DSH_SHELL",
    ]
    private static let dshPatchHeaderLines = [
        "# Your patch layer for this dsh profile, applied after every bundle layer:",
        "# a top-level YAML array of loader patch entries (id-targeted config",
        "# overrides, disables, and insert lists; `!!js` expressions allowed).",
    ]

    static func formatContextTokens(_ tokens: Int) -> String {
        guard tokens > 0 else { return "—" }
        if tokens % 1_048_576 == 0 {
            return "\(tokens / 1_048_576)M"
        }
        if tokens % 1024 == 0 {
            return "\(tokens / 1024)K"
        }
        if tokens >= 1_000_000 {
            return String(format: "%.1fM", Double(tokens) / 1_000_000.0)
        }
        if tokens >= 1_000 {
            return "\(tokens / 1_000)K"
        }
        return "\(tokens)"
    }

    @MainActor
    static func resolveModels(from service: CoreService) -> [HarnessModelSpec] {
        let configuredMaxTokens = service.globalGeneration["max_tokens"].flatMap(Int.init)
        var specs: [HarnessModelSpec] = []
        var seen = Set<String>()

        for m in service.models {
            guard seen.insert(m.id).inserted else { continue }
            let ctx = m.maxContext ?? m.maxModelLen ?? 262_144
            let defaultOut = min(32_768, max(4_096, ctx / 2))
            let maxOut: Int
            if let cfgOut = configuredMaxTokens, cfgOut > 0 {
                maxOut = min(cfgOut, max(1_024, ctx / 2))
            } else {
                maxOut = defaultOut
            }

            let rawLevels = (m.reasoningEfforts ?? m.capabilities?.thinking?.reasoningEffort?.levels ?? [])
                .filter { !$0.isEmpty && $0 != "on" && $0 != "off" }
            let thinkingCap = m.capabilities?.thinking
            let thinkingSupported = thinkingCap?.supported
                ?? thinkingCap?.supportsThinkingBudget
                ?? !rawLevels.isEmpty
            let levels: [String]
            if !rawLevels.isEmpty {
                levels = rawLevels
            } else if thinkingSupported {
                levels = ["low", "medium", "high", "xhigh"]
            } else {
                levels = []
            }
            let defaultEffort = thinkingCap?.reasoningEffort?.defaultLevel
                ?? (levels.contains("xhigh") ? "xhigh" : levels.last)

            let libMeta = service.libraryRows.first(where: { $0.apiID == m.id || $0.alias == m.id })
                .map { service.metadata(for: $0) }
            specs.append(
                HarnessModelSpec(
                    id: m.id,
                    maxContext: ctx,
                    maxOutputTokens: maxOut,
                    reasoningEfforts: levels,
                    defaultEffort: defaultEffort,
                    thinkingSupported: thinkingSupported,
                    statefulResponses: true,
                    modelType: libMeta?.modelType == "vlm" ? "vlm" : "llm"
                )
            )
        }

        if specs.isEmpty {
            for cfg in service.configuredModels where seen.insert(cfg.id).inserted {
                let ctx = cfg.max_context > 0 ? cfg.max_context : 262_144
                let maxOut = min(32_768, max(4_096, ctx / 2))
                specs.append(
                    HarnessModelSpec(
                        id: cfg.id,
                        maxContext: ctx,
                        maxOutputTokens: maxOut,
                        reasoningEfforts: ["low", "medium", "high", "xhigh"],
                        defaultEffort: "xhigh",
                        thinkingSupported: true,
                        statefulResponses: true,
                        modelType: "llm"
                    )
                )
            }
        }

        return specs
    }

    static func generate(
        client: String,
        baseEndpoint: String,
        apiKey: String,
        selectedModel: HarnessModelSpec,
        allModels: [HarnessModelSpec],
        selectedEffort: String?,
        opusModel: String? = nil,
        sonnetModel: String? = nil,
        haikuModel: String? = nil,
        fastModel: String = "",
        homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser
    ) -> HarnessGeneratedBundle {
        let cleanBase = baseEndpoint.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let openAIBase = cleanBase + "/v1"
        let trimmedKey = apiKey.trimmingCharacters(in: .whitespacesAndNewlines)
        let effectiveKey = trimmedKey.isEmpty ? "miv" : trimmedKey
        let catalog = allModels.isEmpty ? [selectedModel] : allModels
        let effort = (selectedEffort?.isEmpty == false && selectedEffort != "none") ? selectedEffort : nil

        switch client {
        case "codex", "codex_app":
            return generateCodex(
                variant: client,
                openAIBase: openAIBase,
                effectiveKey: effectiveKey,
                selectedModel: selectedModel,
                catalog: catalog,
                effort: effort,
                home: homeDirectory
            )
        case "claude":
            return generateClaudeCode(
                baseEndpoint: cleanBase,
                effectiveKey: effectiveKey,
                selectedModel: selectedModel,
                effort: effort,
                opusModel: opusModel,
                sonnetModel: sonnetModel,
                haikuModel: haikuModel,
                fastModel: fastModel,
                home: homeDirectory
            )
        case "claude_desktop":
            return generateClaudeDesktop(
                baseEndpoint: cleanBase,
                effectiveKey: effectiveKey,
                home: homeDirectory
            )
        case "dsh":
            return generateDSH(
                openAIBase: openAIBase,
                effectiveKey: effectiveKey,
                selectedModel: selectedModel,
                catalog: catalog,
                home: homeDirectory
            )
        case "crush":
            return generateCrush(
                openAIBase: openAIBase,
                apiKey: apiKey,
                selectedModel: selectedModel,
                catalog: catalog,
                home: homeDirectory
            )
        default: // "opencode" and other OpenAI-compatible clients
            return generateOpenCode(
                client: client,
                openAIBase: openAIBase,
                apiKey: apiKey,
                selectedModel: selectedModel,
                catalog: catalog,
                home: homeDirectory
            )
        }
    }

    // MARK: - 1. OpenAI Codex (~/.codex/config.toml + ~/.codex/miv-models.json)

    private static func generateCodex(
        variant: String,
        openAIBase: String,
        effectiveKey: String,
        selectedModel: HarnessModelSpec,
        catalog: [HarnessModelSpec],
        effort: String?,
        home: URL
    ) -> HarnessGeneratedBundle {
        let codexDir = home.appendingPathComponent(".codex", isDirectory: true)
        let configURL = codexDir.appendingPathComponent("config.toml")
        let catalogURL = codexDir.appendingPathComponent("miv-models.json")
        let autoCompactLimit = Int(Double(selectedModel.maxContext) * 0.85)

        let existingTOML = (try? String(contentsOf: configURL, encoding: .utf8)) ?? ""
        let tomlText = buildCodexConfigTOML(
            existingContent: existingTOML,
            modelID: selectedModel.id,
            effort: effort,
            contextWindow: selectedModel.maxContext,
            autoCompactLimit: autoCompactLimit,
            catalogPath: catalogURL.path,
            openAIBase: openAIBase
        )

        let catalogEntries: [[String: Any]] = catalog.enumerated().map { idx, m in
            let levels = m.effectiveEfforts.map { lvl in
                ["effort": lvl, "description": "\(lvl) reasoning effort"]
            }
            return [
                "slug": m.id,
                "display_name": m.id,
                "description": "Local model served by MIV (Metal 4 / NAX).",
                "visibility": "list",
                "supported_in_api": true,
                "priority": idx,
                "base_instructions": codexBaseInstructions,
                "shell_type": "shell_command",
                "context_window": m.maxContext,
                "auto_compact_token_limit": Int(Double(m.maxContext) * 0.85),
                "supported_reasoning_levels": levels,
                "support_verbosity": false,
                "apply_patch_tool_type": NSNull(),
                "truncation_policy": ["mode": "bytes", "limit": 10_000],
                "experimental_supported_tools": [] as [String],
                "include_apps_usage_instructions": false,
                "input_modalities": m.modelType == "vlm" ? ["text", "image"] : ["text"],
            ]
        }
        let catalogJSON = prettyJSON(["models": catalogEntries])

        let effortArg = effort.map { " -c model_reasoning_effort=\(tomlQuote($0))" } ?? ""
        let launchCmd: String
        if variant == "codex_app" {
            launchCmd = "MIV_API_KEY=\(shellQuote(effectiveKey)) open -a Codex"
        } else {
            launchCmd = "MIV_API_KEY=\(shellQuote(effectiveKey)) codex -m \(shellQuote(selectedModel.id))\(effortArg)"
        }

        return HarnessGeneratedBundle(
            client: variant,
            primaryPreview: tomlText,
            primaryCaption: "~/.codex/config.toml (wire_api = \"responses\")",
            launchCommand: launchCmd,
            files: [
                HarnessConfigFileArtifact(
                    targetURL: catalogURL,
                    displayPath: "~/.codex/miv-models.json",
                    content: catalogJSON,
                    isSecret: false
                ),
                HarnessConfigFileArtifact(
                    targetURL: configURL,
                    displayPath: "~/.codex/config.toml",
                    content: tomlText,
                    isSecret: false
                ),
            ]
        )
    }

    static func buildCodexConfigTOML(
        existingContent: String,
        modelID: String,
        effort: String?,
        contextWindow: Int,
        autoCompactLimit: Int,
        catalogPath: String,
        openAIBase: String
    ) -> String {
        let managedTopKeys: Set<String> = [
            "model",
            "model_provider",
            "model_reasoning_effort",
            "model_context_window",
            "model_auto_compact_token_limit",
            "model_catalog_json",
        ]

        var preservedTopLines: [String] = []
        var preservedTableLines: [String] = []
        var inAnyTable = false
        var inMivTable = false

        for line in existingContent.components(separatedBy: .newlines) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("[") && trimmed.hasSuffix("]") {
                inAnyTable = true
                inMivTable = (trimmed == "[model_providers.miv]")
            }
            if !inAnyTable {
                if let eq = trimmed.firstIndex(of: "="), !trimmed.hasPrefix("#") {
                    let key = trimmed[..<eq].trimmingCharacters(in: .whitespaces)
                    if managedTopKeys.contains(key) {
                        continue
                    }
                }
                preservedTopLines.append(line)
            } else if !inMivTable {
                preservedTableLines.append(line)
            }
        }

        // Top-level keys MUST appear strictly before any [table] section in TOML.
        var topBlock: [String] = [
            "model = \(tomlQuote(modelID))",
            "model_provider = \"miv\"",
        ]
        if let effort, !effort.isEmpty {
            topBlock.append("model_reasoning_effort = \(tomlQuote(effort))")
        }
        topBlock.append("model_context_window = \(contextWindow)")
        topBlock.append("model_auto_compact_token_limit = \(autoCompactLimit)")
        topBlock.append("model_catalog_json = \(tomlQuote(catalogPath))")

        let cleanedPreservedTop = preservedTopLines
            .drop(while: { $0.trimmingCharacters(in: .whitespaces).isEmpty })
        if !cleanedPreservedTop.isEmpty {
            topBlock.append(contentsOf: cleanedPreservedTop)
        }

        let mivSection: [String] = [
            "[model_providers.miv]",
            "name = \"MIV (Metal 4 / NAX)\"",
            "base_url = \(tomlQuote(openAIBase))",
            "wire_api = \"responses\"",
            "env_key = \"MIV_API_KEY\"",
            "stream_idle_timeout_ms = 300000",
        ]

        var combined = topBlock
        if combined.last?.trimmingCharacters(in: .whitespaces).isEmpty == false {
            combined.append("")
        }
        let cleanedTables = preservedTableLines
            .drop(while: { $0.trimmingCharacters(in: .whitespaces).isEmpty })
        if !cleanedTables.isEmpty {
            combined.append(contentsOf: cleanedTables)
            if combined.last?.trimmingCharacters(in: .whitespaces).isEmpty == false {
                combined.append("")
            }
        }
        combined.append(contentsOf: mivSection)
        return combined.joined(separator: "\n") + "\n"
    }

    // MARK: - 2. Claude Code (~/.claude/settings.json) & Claude Desktop (3p Gateway)

    private static func generateClaudeCode(
        baseEndpoint: String,
        effectiveKey: String,
        selectedModel: HarnessModelSpec,
        effort: String?,
        opusModel: String?,
        sonnetModel: String?,
        haikuModel: String?,
        fastModel: String,
        home: URL
    ) -> HarnessGeneratedBundle {
        let settingsURL = home.appendingPathComponent(".claude/settings.json")
        var rootObj = readJSONObject(at: settingsURL)

        let resolvedOpus = (opusModel?.isEmpty == false) ? opusModel! : selectedModel.id
        let resolvedSonnet = (sonnetModel?.isEmpty == false) ? sonnetModel! : selectedModel.id
        let resolvedHaiku: String = {
            if let h = haikuModel, !h.isEmpty { return h }
            if !fastModel.isEmpty { return fastModel }
            return selectedModel.id
        }()

        var envDict = (rootObj["env"] as? [String: Any]) ?? [:]
        envDict["ANTHROPIC_BASE_URL"] = baseEndpoint
        envDict["ANTHROPIC_AUTH_TOKEN"] = effectiveKey
        envDict["ANTHROPIC_API_KEY"] = ""
        envDict["ANTHROPIC_MODEL"] = selectedModel.id
        envDict["ANTHROPIC_DEFAULT_OPUS_MODEL"] = resolvedOpus
        envDict["ANTHROPIC_DEFAULT_SONNET_MODEL"] = resolvedSonnet
        envDict["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = resolvedHaiku
        envDict["CLAUDE_CODE_SUBAGENT_MODEL"] = resolvedHaiku
        envDict["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = String(selectedModel.maxContext)
        envDict["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = String(selectedModel.maxOutputTokens)
        if selectedModel.maxContext >= 100_000 {
            let compactWindow = min(1_000_000, max(100_000, Int(Double(selectedModel.maxContext) * 0.90)))
            envDict["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = String(compactWindow)
        } else {
            envDict.removeValue(forKey: "CLAUDE_CODE_AUTO_COMPACT_WINDOW")
        }
        envDict["API_TIMEOUT_MS"] = "3000000"
        envDict["CLAUDE_CODE_ATTRIBUTION_HEADER"] = "0"
        envDict["CLAUDE_CODE_AUTO_MODE_SERVER"] = "0"
        envDict["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        rootObj["env"] = envDict
        rootObj["useAutoModeDuringPlan"] = false

        if let effort, !effort.isEmpty {
            rootObj["effortLevel"] = effort
        }

        let jsonText = prettyJSON(rootObj)
        let compactPart = selectedModel.maxContext >= 100_000
            ? " CLAUDE_CODE_AUTO_COMPACT_WINDOW=\(min(1_000_000, max(100_000, Int(Double(selectedModel.maxContext) * 0.90))))"
            : ""
        let launchCmd = "ANTHROPIC_BASE_URL=\(shellQuote(baseEndpoint)) ANTHROPIC_AUTH_TOKEN=\(shellQuote(effectiveKey)) ANTHROPIC_API_KEY='' ANTHROPIC_MODEL=\(shellQuote(selectedModel.id)) ANTHROPIC_DEFAULT_OPUS_MODEL=\(shellQuote(resolvedOpus)) ANTHROPIC_DEFAULT_SONNET_MODEL=\(shellQuote(resolvedSonnet)) ANTHROPIC_DEFAULT_HAIKU_MODEL=\(shellQuote(resolvedHaiku)) CLAUDE_CODE_SUBAGENT_MODEL=\(shellQuote(resolvedHaiku)) CLAUDE_CODE_MAX_CONTEXT_TOKENS=\(selectedModel.maxContext) CLAUDE_CODE_MAX_OUTPUT_TOKENS=\(selectedModel.maxOutputTokens)\(compactPart) API_TIMEOUT_MS=3000000 CLAUDE_CODE_ATTRIBUTION_HEADER=0 CLAUDE_CODE_AUTO_MODE_SERVER=0 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 claude --disallowedTools LSP --settings '{\"useAutoModeDuringPlan\":false}'"

        return HarnessGeneratedBundle(
            client: "claude",
            primaryPreview: jsonText,
            primaryCaption: "~/.claude/settings.json",
            launchCommand: launchCmd,
            files: [
                HarnessConfigFileArtifact(
                    targetURL: settingsURL,
                    displayPath: "~/.claude/settings.json",
                    content: jsonText,
                    isSecret: true
                ),
            ]
        )
    }

    private static func generateClaudeDesktop(
        baseEndpoint: String,
        effectiveKey: String,
        home: URL
    ) -> HarnessGeneratedBundle {
        let appSupport = home.appendingPathComponent("Library/Application Support", isDirectory: true)
        let claudeDir = appSupport.appendingPathComponent("Claude", isDirectory: true)
        let claude3pDir = appSupport.appendingPathComponent("Claude-3p", isDirectory: true)
        let libraryDir = claude3pDir.appendingPathComponent("configLibrary", isDirectory: true)

        let claudeConfigURL = claudeDir.appendingPathComponent("claude_desktop_config.json")
        let claude3pConfigURL = claude3pDir.appendingPathComponent("claude_desktop_config.json")
        let metaURL = libraryDir.appendingPathComponent("_meta.json")
        let profileURL = libraryDir.appendingPathComponent("\(claudeDesktopProfileID).json")

        var claudeConfig = readJSONObject(at: claudeConfigURL)
        let priorDeploymentMode = claudeConfig["deploymentMode"]
        claudeConfig["deploymentMode"] = "3p"

        var claude3pConfig = readJSONObject(at: claude3pConfigURL)
        claude3pConfig["deploymentMode"] = "3p"

        var meta = readJSONObject(at: metaURL)
        let previousAppliedID = meta["appliedId"] as? String
        var entries = ((meta["entries"] as? [[String: Any]]) ?? []).filter {
            ($0["id"] as? String) != claudeDesktopProfileID
        }
        entries.append(["id": claudeDesktopProfileID, "name": claudeDesktopProfileName])
        meta["entries"] = entries
        meta["appliedId"] = claudeDesktopProfileID

        var profile = readJSONObject(at: profileURL)
        if !profile.keys.contains(claudeDesktopPreviousDeploymentModeKey) {
            profile[claudeDesktopPreviousDeploymentModeKey] = priorDeploymentMode ?? NSNull()
        }
        if let prev = previousAppliedID, !prev.isEmpty, prev != claudeDesktopProfileID {
            profile[claudeDesktopPreviousAppliedIDKey] = prev
        }
        profile["inferenceProvider"] = "gateway"
        profile["inferenceGatewayBaseUrl"] = baseEndpoint
        profile["inferenceGatewayApiKey"] = effectiveKey
        profile["inferenceGatewayAuthScheme"] = "bearer"
        profile["disableDeploymentModeChooser"] = true
        profile["chatTabEnabled"] = true

        let claudeConfigJSON = prettyJSON(claudeConfig)
        let claude3pConfigJSON = prettyJSON(claude3pConfig)
        let metaJSON = prettyJSON(meta)
        let profileJSON = prettyJSON(profile)
        let profileDisplayPath = "~/Library/Application Support/Claude-3p/configLibrary/\(claudeDesktopProfileID).json"

        return HarnessGeneratedBundle(
            client: "claude_desktop",
            primaryPreview: profileJSON,
            primaryCaption: profileDisplayPath,
            launchCommand: "open -a Claude",
            files: [
                HarnessConfigFileArtifact(
                    targetURL: claudeConfigURL,
                    displayPath: "~/Library/Application Support/Claude/claude_desktop_config.json",
                    content: claudeConfigJSON,
                    isSecret: false
                ),
                HarnessConfigFileArtifact(
                    targetURL: claude3pConfigURL,
                    displayPath: "~/Library/Application Support/Claude-3p/claude_desktop_config.json",
                    content: claude3pConfigJSON,
                    isSecret: false
                ),
                HarnessConfigFileArtifact(
                    targetURL: metaURL,
                    displayPath: "~/Library/Application Support/Claude-3p/configLibrary/_meta.json",
                    content: metaJSON,
                    isSecret: false
                ),
                HarnessConfigFileArtifact(
                    targetURL: profileURL,
                    displayPath: profileDisplayPath,
                    content: profileJSON,
                    isSecret: true
                ),
            ]
        )
    }

    // MARK: - 3. DeepSeek Harness (~/.dsh/profiles/{desktop,web}/cordis.patch.yml + ~/.dsh/.credentials.yaml)

    private static func generateDSH(
        openAIBase: String,
        effectiveKey: String,
        selectedModel: HarnessModelSpec,
        catalog: [HarnessModelSpec],
        home: URL
    ) -> HarnessGeneratedBundle {
        let dshRoot = home.appendingPathComponent(".dsh", isDirectory: true)
        let desktopPatchURL = dshRoot.appendingPathComponent("profiles/desktop/cordis.patch.yml")
        let webPatchURL = dshRoot.appendingPathComponent("profiles/web/cordis.patch.yml")
        let credsURL = dshRoot.appendingPathComponent(".credentials.yaml")

        let existingDesktop = (try? String(contentsOf: desktopPatchURL, encoding: .utf8)) ?? ""
        let existingWeb = (try? String(contentsOf: webPatchURL, encoding: .utf8)) ?? ""
        let existingCreds = (try? String(contentsOf: credsURL, encoding: .utf8)) ?? ""

        let desktopPatchResult = buildDSHArtifact(
            url: desktopPatchURL,
            displayPath: "~/.dsh/profiles/desktop/cordis.patch.yml",
            existingContent: existingDesktop,
            isSecret: false
        ) {
            try buildDSHPatchYAML(
                existingContent: existingDesktop,
                openAIBase: openAIBase,
                selectedModel: selectedModel,
                catalog: catalog
            )
        }

        let webPatchResult = buildDSHArtifact(
            url: webPatchURL,
            displayPath: "~/.dsh/profiles/web/cordis.patch.yml",
            existingContent: existingWeb,
            isSecret: false
        ) {
            try buildDSHPatchYAML(
                existingContent: existingWeb,
                openAIBase: openAIBase,
                selectedModel: selectedModel,
                catalog: catalog
            )
        }

        let credsArtifact = buildDSHArtifact(
            url: credsURL,
            displayPath: "~/.dsh/.credentials.yaml",
            existingContent: existingCreds,
            isSecret: true
        ) {
            try buildDSHCredentialsYAML(existingContent: existingCreds, apiKey: effectiveKey)
        }

        let scrubArgs = dshLaunchEnvScrub.map { "-u \($0)" }.joined(separator: " ")
        let launchCmd = "env \(scrubArgs) sh -c \"open -a 'DeepSeek Harness' || exec dsh\""

        return HarnessGeneratedBundle(
            client: "dsh",
            primaryPreview: desktopPatchResult.content,
            primaryCaption: "~/.dsh/profiles/{desktop,web}/cordis.patch.yml",
            launchCommand: launchCmd,
            files: [
                credsArtifact,
                desktopPatchResult,
                webPatchResult,
            ]
        )
    }

    private static func buildDSHArtifact(
        url: URL,
        displayPath: String,
        existingContent: String,
        isSecret: Bool,
        render: () throws -> String
    ) -> HarnessConfigFileArtifact {
        do {
            let content = try render()
            return HarnessConfigFileArtifact(
                targetURL: url,
                displayPath: displayPath,
                content: content,
                isSecret: isSecret
            )
        } catch {
            return HarnessConfigFileArtifact(
                targetURL: url,
                displayPath: displayPath,
                content: existingContent,
                isSecret: isSecret,
                validationError: "\(displayPath): \(error.localizedDescription)"
            )
        }
    }

    static func buildDSHPatchYAML(
        existingContent: String,
        openAIBase: String,
        selectedModel: HarnessModelSpec,
        catalog: [HarnessModelSpec]
    ) throws -> String {
        var lines: [String]
        if existingContent.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            lines = dshPatchHeaderLines
        } else {
            lines = splitLines(existingContent)
            let contentLines = lines.filter {
                let t = $0.trimmingCharacters(in: .whitespaces)
                return !t.isEmpty && !t.hasPrefix("#")
            }
            if contentLines.count == 1 && contentLines[0].trimmingCharacters(in: .whitespaces) == "[]" {
                lines.removeAll { $0.trimmingCharacters(in: .whitespaces) == "[]" }
            }
        }

        lines = try upsertDSHLlmPiAi(lines: lines, openAIBase: openAIBase, catalog: catalog)
        lines = try upsertDSHAgentDefault(lines: lines, modelID: selectedModel.id)
        return lines.joined(separator: "\n") + "\n"
    }

    static func buildDSHCredentialsYAML(existingContent: String, apiKey: String) throws -> String {
        let entry = "\(dshApiKeyRef): \(yamlQuote(apiKey))"
        if existingContent.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return [
                "version: 1",
                "records: {}",
                "refs:",
                "  \(entry)",
            ].joined(separator: "\n") + "\n"
        }

        var lines = splitLines(existingContent)
        var missingHeader: [String] = []
        if findKeyLine(lines, key: "version", start: 0, end: lines.count)?.indent != 0 {
            missingHeader.append("version: 1")
        }
        if findKeyLine(lines, key: "records", start: 0, end: lines.count)?.indent != 0 {
            missingHeader.append("records: {}")
        }
        if !missingHeader.isEmpty {
            let insertAt = lines.firstIndex(where: {
                let t = $0.trimmingCharacters(in: .whitespaces)
                return !t.isEmpty && !t.hasPrefix("#")
            }) ?? lines.count
            lines.insert(contentsOf: missingHeader, at: insertAt)
        }

        let refsBlock = ["refs:", "  \(entry)"]
        if let refs = findKeyLine(lines, key: "refs", start: 0, end: lines.count), refs.indent == 0 {
            if !inlineValue(lines[refs.index]).isEmpty {
                lines = try upsertBlock(
                    lines: lines,
                    start: refs.index,
                    end: refs.index + 1,
                    key: "refs",
                    block: refsBlock,
                    allowInline: false
                )
            } else {
                let refsEnd = blockContentEnd(lines, keyIdx: refs.index, keyIndent: refs.indent)
                let childPad = String(repeating: " ", count: refs.indent + 2)
                lines = try upsertBlock(
                    lines: lines,
                    start: refs.index + 1,
                    end: refsEnd,
                    key: dshApiKeyRef,
                    block: ["\(childPad)\(entry)"],
                    allowInline: true
                )
            }
        } else {
            lines = try upsertBlock(
                lines: lines,
                start: lines.count,
                end: lines.count,
                key: "refs",
                block: refsBlock,
                allowInline: false
            )
        }

        return lines.joined(separator: "\n") + "\n"
    }

    // MARK: - Surgical YAML Helpers (DSH)

    private static func dshProviderRouteLines(
        openAIBase: String,
        catalog: [HarnessModelSpec],
        indent: Int
    ) -> [String] {
        let pad = String(repeating: " ", count: indent)
        var out: [String] = [
            "\(pad)\(dshProviderRoute):",
            "\(pad)  displayName: \(dshProviderDisplayName)",
            "\(pad)  api: openai-responses",
            "\(pad)  baseURL: \(yamlQuote(openAIBase))",
            "\(pad)  apiKeyEnv: \(dshApiKeyRef)",
            "\(pad)  models:",
        ]
        for m in catalog {
            out.append("\(pad)    - id: \(yamlQuote(m.id))")
            out.append("\(pad)      name: \(yamlQuote(m.id))")
            if m.maxContext > 0 {
                out.append("\(pad)      contextWindow: \(m.maxContext)")
            }
            if m.maxOutputTokens > 0 {
                out.append("\(pad)      maxTokens: \(m.maxOutputTokens)")
            }
            let modalities = m.modelType == "vlm" ? ["text", "image"] : ["text"]
            out.append("\(pad)      input:")
            for modality in modalities {
                out.append("\(pad)        - \(modality)")
            }
            let efforts = m.effectiveEfforts
            if !efforts.isEmpty {
                out.append("\(pad)      reasoningEfforts:")
                for effort in efforts {
                    out.append("\(pad)        \(effort): \(effort)")
                }
            }
        }
        return out
    }

    private static func upsertDSHLlmPiAi(
        lines: [String],
        openAIBase: String,
        catalog: [HarnessModelSpec]
    ) throws -> [String] {
        let (lines1, cfgIdx, cfgIndent, cfgEnd) = try upsertEntry(
            lines: lines,
            entryID: dshLlmPiAiEntryID,
            entryName: dshLlmPiAiEntryName,
            comment: "# MIV provider route, managed by MIV."
        ) { indent in
            [String(repeating: " ", count: indent + 2) + "providers:"]
                + dshProviderRouteLines(openAIBase: openAIBase, catalog: catalog, indent: indent + 4)
        }

        let (lines2, provIdx, provIndent, provEnd) = try ensureBlock(
            lines: lines1,
            start: cfgIdx + 1,
            end: cfgEnd,
            key: "providers",
            indent: cfgIndent + 2
        ) { indent in
            dshProviderRouteLines(openAIBase: openAIBase, catalog: catalog, indent: indent + 2)
        }

        return try upsertBlock(
            lines: lines2,
            start: provIdx + 1,
            end: provEnd,
            key: dshProviderRoute,
            block: dshProviderRouteLines(openAIBase: openAIBase, catalog: catalog, indent: provIndent + 2),
            allowInline: true
        )
    }

    private static func upsertDSHAgentDefault(lines: [String], modelID: String) throws -> [String] {
        let (lines1, cfgIdx, cfgIndent, cfgEnd) = try upsertEntry(
            lines: lines,
            entryID: dshAgentDefaultEntryID,
            entryName: dshAgentDefaultEntryName,
            comment: "# Default model for new sessions, managed by MIV."
        ) { indent in
            let pad = String(repeating: " ", count: indent + 2)
            return [
                "\(pad)provider: \(dshProviderRoute)",
                "\(pad)model: \(yamlQuote(modelID))",
            ]
        }

        let pad = String(repeating: " ", count: cfgIndent + 2)
        let desiredOrder = ["provider", "model"]
        var remaining: [String: String] = [
            "provider": "\(pad)provider: \(dshProviderRoute)",
            "model": "\(pad)model: \(yamlQuote(modelID))",
        ]
        var body: [String] = []
        if cfgIdx + 1 < cfgEnd {
            for line in lines1[(cfgIdx + 1)..<cfgEnd] {
                var matchedKey: String?
                for key in desiredOrder where remaining[key] != nil {
                    let prefix = "\(pad)\(key):"
                    if line.hasPrefix(prefix) {
                        let after = line.dropFirst(prefix.count)
                        if after.isEmpty || after.first == " " || after.first == "\t" {
                            matchedKey = key
                            break
                        }
                    }
                }
                if let key = matchedKey, let replacement = remaining.removeValue(forKey: key) {
                    body.append(replacement)
                } else {
                    body.append(line)
                }
            }
        }
        for key in desiredOrder {
            if let replacement = remaining.removeValue(forKey: key) {
                body.append(replacement)
            }
        }
        return Array(lines1[..<(cfgIdx + 1)]) + body + Array(lines1[cfgEnd...])
    }

    private static func upsertEntry(
        lines: [String],
        entryID: String,
        entryName: String,
        comment: String,
        renderBody: (Int) -> [String]
    ) throws -> (lines: [String], idx: Int, indent: Int, end: Int) {
        if let bounds = findEntryBounds(lines: lines, entryID: entryID, entryName: entryName) {
            let contentEnd = lastContentLine(lines, start: bounds.start + 1, end: bounds.end)
            return try ensureBlock(
                lines: lines,
                start: bounds.start,
                end: contentEnd,
                key: "config",
                indent: 2,
                renderBody: renderBody
            )
        }
        let header = [comment, "- id: \(entryID)", "  name: \"\(entryName)\"", "  config:"]
        let body = renderBody(2)
        let updated = appendEntry(lines, entry: header + body)
        return (updated, updated.count - body.count - 1, 2, updated.count)
    }

    private static func findEntryBounds(
        lines: [String],
        entryID: String,
        entryName: String
    ) -> (start: Int, end: Int)? {
        let starts = lines.indices.filter { idx in
            let line = lines[idx]
            return line.hasPrefix("- ") || (line.first == "-" && line.trimmingCharacters(in: .whitespaces) == "-")
        }
        for (pos, entryStart) in starts.enumerated() {
            let entryEnd = (pos + 1 < starts.count) ? starts[pos + 1] : lines.count
            let startLine = lines[entryStart]
            let afterDash = startLine.dropFirst(1)
            let afterDashTrimmed = afterDash.trimmingCharacters(in: .whitespaces)
            let hasInlineContent = !afterDashTrimmed.isEmpty && !afterDashTrimmed.hasPrefix("#")

            let fieldIndent: Int
            if hasInlineContent {
                fieldIndent = 1 + afterDash.prefix(while: { $0 == " " }).count
            } else {
                var detected = 2
                if entryStart + 1 < entryEnd {
                    for i in (entryStart + 1)..<entryEnd {
                        let t = lines[i].trimmingCharacters(in: .whitespaces)
                        if !t.isEmpty && !t.hasPrefix("#") {
                            detected = leadingIndent(lines[i])
                            break
                        }
                    }
                }
                fieldIndent = detected
            }

            for i in entryStart..<entryEnd {
                let line = lines[i]
                let candidate: Substring
                if i == entryStart {
                    guard hasInlineContent else { continue }
                    candidate = afterDash.drop(while: { $0 == " " })
                } else {
                    let indent = leadingIndent(line)
                    guard indent == fieldIndent else { continue }
                    candidate = line.dropFirst(indent)
                }
                if candidate.hasPrefix("#") || candidate.hasPrefix("-") { continue }
                if let (key, value) = parseEntryScalarField(candidate) {
                    if (key == "id" && value == entryID) || (key == "name" && value == entryName) {
                        return (entryStart, entryEnd)
                    }
                }
            }
        }
        return nil
    }

    private static func parseEntryScalarField(_ text: Substring) -> (key: String, value: String)? {
        guard let colon = text.firstIndex(of: ":") else { return nil }
        let key = String(text[..<colon])
        guard key == "id" || key == "name" else { return nil }
        let raw = String(text[text.index(after: colon)...])
        let withoutComment = raw.components(separatedBy: " #").first ?? raw
        var value = withoutComment.trimmingCharacters(in: .whitespaces)
        if value.count >= 2,
           ((value.first == "\"" && value.last == "\"") || (value.first == "'" && value.last == "'")) {
            value = String(value.dropFirst().dropLast())
        }
        return value.isEmpty ? nil : (key, value)
    }

    private static func findKeyLine(
        _ lines: [String],
        key: String,
        start: Int,
        end: Int
    ) -> (index: Int, indent: Int)? {
        let limit = min(end, lines.count)
        guard start < limit else { return nil }
        var best: (index: Int, indent: Int)?
        let keyWithColon = key + ":"
        for i in start..<limit {
            let line = lines[i]
            let indent = leadingIndent(line)
            let rest = line.dropFirst(indent)
            if rest.isEmpty || rest.hasPrefix("#") { continue }
            guard rest.hasPrefix(keyWithColon) else { continue }
            let after = rest.dropFirst(keyWithColon.count)
            guard after.isEmpty || after.first == " " || after.first == "\t" else { continue }
            if best == nil || indent < best!.indent {
                best = (i, indent)
                if indent == 0 { break }
            }
        }
        return best
    }

    private static func inlineValue(_ line: String) -> String {
        guard let colon = line.firstIndex(of: ":") else { return "" }
        let rest = String(line[line.index(after: colon)...])
        let withoutComment = rest.components(separatedBy: " #").first ?? rest
        return withoutComment.trimmingCharacters(in: .whitespaces)
    }

    private static func lastContentLine(_ lines: [String], start: Int, end: Int) -> Int {
        var last = start
        let limit = min(end, lines.count)
        if start < limit {
            for i in start..<limit {
                let trimmed = lines[i].trimmingCharacters(in: .whitespaces)
                if !trimmed.isEmpty && !trimmed.hasPrefix("#") {
                    last = i + 1
                }
            }
        }
        return last
    }

    private static func blockContentEnd(_ lines: [String], keyIdx: Int, keyIndent: Int) -> Int {
        var end = keyIdx + 1
        while end < lines.count {
            let line = lines[end]
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if !trimmed.isEmpty && leadingIndent(line) <= keyIndent {
                break
            }
            end += 1
        }
        return lastContentLine(lines, start: keyIdx + 1, end: end)
    }

    @discardableResult
    private static func refuseInlineValue(
        _ lines: [String],
        keyIdx: Int,
        key: String,
        allowInline: Bool
    ) throws -> Bool {
        let inline = inlineValue(lines[keyIdx])
        if !inline.isEmpty && inline != "{}" && inline != "[]" && !allowInline {
            throw CoreFailure(
                "`\(key)` uses inline flow style (\(lines[keyIdx].trimmingCharacters(in: .whitespaces))); convert it to block style first"
            )
        }
        return !inline.isEmpty
    }

    private static func upsertBlock(
        lines: [String],
        start: Int,
        end: Int,
        key: String,
        block: [String],
        allowInline: Bool
    ) throws -> [String] {
        guard let found = findKeyLine(lines, key: key, start: start, end: end) else {
            return Array(lines[..<end]) + block + Array(lines[end...])
        }
        try refuseInlineValue(lines, keyIdx: found.index, key: key, allowInline: allowInline)
        let contentEnd = blockContentEnd(lines, keyIdx: found.index, keyIndent: found.indent)
        return Array(lines[..<found.index]) + block + Array(lines[contentEnd...])
    }

    private static func ensureBlock(
        lines: [String],
        start: Int,
        end: Int,
        key: String,
        indent: Int,
        renderBody: (Int) -> [String]
    ) throws -> (lines: [String], idx: Int, indent: Int, end: Int) {
        guard let found = findKeyLine(lines, key: key, start: start, end: end) else {
            let block = [String(repeating: " ", count: indent) + "\(key):"] + renderBody(indent)
            let updated = Array(lines[..<end]) + block + Array(lines[end...])
            return (updated, end, indent, end + block.count)
        }
        if try refuseInlineValue(lines, keyIdx: found.index, key: key, allowInline: false) {
            let block = [String(repeating: " ", count: found.indent) + "\(key):"] + renderBody(found.indent)
            let updated = Array(lines[..<found.index]) + block + Array(lines[(found.index + 1)...])
            return (updated, found.index, found.indent, found.index + block.count)
        }
        let contentEnd = blockContentEnd(lines, keyIdx: found.index, keyIndent: found.indent)
        return (lines, found.index, found.indent, contentEnd)
    }

    private static func appendEntry(_ lines: [String], entry: [String]) -> [String] {
        var out = lines
        if let last = out.last, !last.trimmingCharacters(in: .whitespaces).isEmpty {
            out.append("")
        }
        out.append(contentsOf: entry)
        return out
    }

    private static func leadingIndent(_ line: String) -> Int {
        line.prefix(while: { $0 == " " || $0 == "\t" }).count
    }

    private static func splitLines(_ text: String) -> [String] {
        guard !text.isEmpty else { return [] }
        var normalized = text
            .replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
        if normalized.hasSuffix("\n") {
            normalized.removeLast()
        }
        guard !normalized.isEmpty else { return [""] }
        return normalized.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
    }

    // MARK: - 4. OpenCode & Crush

    private static func generateOpenCode(
        client: String,
        openAIBase: String,
        apiKey: String,
        selectedModel: HarnessModelSpec,
        catalog: [HarnessModelSpec],
        home: URL
    ) -> HarnessGeneratedBundle {
        let configURL = home.appendingPathComponent(".config/opencode/opencode.json")
        var rootObj: [String: Any] = [:]
        if let existing = try? Data(contentsOf: configURL),
           let parsed = try? JSONSerialization.jsonObject(with: existing) as? [String: Any] {
            rootObj = parsed
        }
        var providers = (rootObj["provider"] as? [String: Any]) ?? [:]
        var options: [String: Any] = ["baseURL": openAIBase]
        if !apiKey.isEmpty { options["apiKey"] = apiKey }

        var modelsDict: [String: Any] = [:]
        for m in catalog {
            var entry: [String: Any] = [
                "name": m.id,
                "tool_call": true,
                "reasoning": m.thinkingSupported,
                "modalities": [
                    "input": m.modelType == "vlm" ? ["text", "image"] : ["text"],
                    "output": ["text"],
                ],
                "limit": [
                    "context": m.maxContext,
                    "output": m.maxOutputTokens,
                ],
            ]
            if m.modelType == "vlm" { entry["attachment"] = true }
            modelsDict[m.id] = entry
        }

        providers["miv"] = [
            "npm": "@ai-sdk/openai-compatible",
            "name": "MIV",
            "options": options,
            "models": modelsDict,
        ]
        rootObj["provider"] = providers
        rootObj["model"] = "miv/\(selectedModel.id)"

        let jsonText = prettyJSON(rootObj)
        return HarnessGeneratedBundle(
            client: client,
            primaryPreview: jsonText,
            primaryCaption: "~/.config/opencode/opencode.json",
            launchCommand: client == "opencode" ? "opencode" : "\(client)",
            files: [
                HarnessConfigFileArtifact(
                    targetURL: configURL,
                    displayPath: "~/.config/opencode/opencode.json",
                    content: jsonText,
                    isSecret: !apiKey.isEmpty
                ),
            ]
        )
    }

    private static func generateCrush(
        openAIBase: String,
        apiKey: String,
        selectedModel: HarnessModelSpec,
        catalog: [HarnessModelSpec],
        home: URL
    ) -> HarnessGeneratedBundle {
        let configURL = home.appendingPathComponent(".config/crush/crush.json")
        var rootObj: [String: Any] = [:]
        if let existing = try? Data(contentsOf: configURL),
           let parsed = try? JSONSerialization.jsonObject(with: existing) as? [String: Any] {
            rootObj = parsed
        }
        var providers = (rootObj["providers"] as? [String: Any]) ?? [:]
        let modelsArr: [[String: Any]] = catalog.map { m in
            [
                "id": m.id,
                "name": m.id,
                "context_window": m.maxContext,
                "default_max_tokens": m.maxOutputTokens,
                "can_reason": m.thinkingSupported,
                "tool_call": true,
                "limit": [
                    "context": m.maxContext,
                    "output": m.maxOutputTokens,
                ],
            ]
        }
        var mivProvider: [String: Any] = [
            "name": "MIV",
            "type": "openai",
            "base_url": openAIBase,
            "models": modelsArr,
        ]
        if !apiKey.isEmpty {
            mivProvider["api_key"] = apiKey
        }
        providers["miv"] = mivProvider
        rootObj["providers"] = providers

        let jsonText = prettyJSON(rootObj)
        return HarnessGeneratedBundle(
            client: "crush",
            primaryPreview: jsonText,
            primaryCaption: "~/.config/crush/crush.json",
            launchCommand: "crush",
            files: [
                HarnessConfigFileArtifact(
                    targetURL: configURL,
                    displayPath: "~/.config/crush/crush.json",
                    content: jsonText,
                    isSecret: !apiKey.isEmpty
                ),
            ]
        )
    }

    // MARK: - Atomic Disk Writer with Backup

    @discardableResult
    static func applyToDisk(_ bundle: HarnessGeneratedBundle) throws -> [String] {
        for file in bundle.files {
            if let validationError = file.validationError {
                throw CoreFailure(validationError)
            }
        }
        let fm = FileManager.default
        var written: [String] = []
        for file in bundle.files {
            let parent = file.targetURL.deletingLastPathComponent()
            try fm.createDirectory(
                at: parent,
                withIntermediateDirectories: true,
                attributes: file.isSecret ? [.posixPermissions: 0o700] : nil
            )
            if fm.fileExists(atPath: file.targetURL.path) {
                let bakURL = file.targetURL.appendingPathExtension("miv-bak")
                if !fm.fileExists(atPath: bakURL.path) {
                    try? fm.copyItem(at: file.targetURL, to: bakURL)
                    if file.isSecret {
                        try? fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: bakURL.path)
                    }
                }
            }
            let tmpURL = parent.appendingPathComponent(".\(file.targetURL.lastPathComponent).\(UUID().uuidString).tmp")
            defer { try? fm.removeItem(at: tmpURL) }
            let perms: Int = file.isSecret ? 0o600 : 0o644
            guard fm.createFile(
                atPath: tmpURL.path,
                contents: Data(file.content.utf8),
                attributes: [.posixPermissions: perms]
            ) else {
                throw CoreFailure("无法写入配置文件：\(file.displayPath)")
            }
            if fm.fileExists(atPath: file.targetURL.path) {
                _ = try fm.replaceItemAt(file.targetURL, withItemAt: tmpURL)
            } else {
                try fm.moveItem(at: tmpURL, to: file.targetURL)
            }
            if file.isSecret {
                try fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.targetURL.path)
            }
            written.append(file.displayPath)
        }
        return written
    }

    // MARK: - Escaping & JSON Helpers

    private static func readJSONObject(at url: URL) -> [String: Any] {
        guard let existing = try? Data(contentsOf: url),
              let parsed = try? JSONSerialization.jsonObject(with: existing) as? [String: Any] else {
            return [:]
        }
        return parsed
    }

    private static func tomlQuote(_ value: String) -> String {
        let escaped = value
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
        return "\"\(escaped)\""
    }

    private static func yamlQuote(_ value: String) -> String {
        var escaped = ""
        escaped.reserveCapacity(value.count)
        for ch in value {
            switch ch {
            case "\\": escaped += "\\\\"
            case "\"": escaped += "\\\""
            case "\n": escaped += "\\n"
            case "\r": escaped += "\\r"
            case "\t": escaped += "\\t"
            default: escaped.append(ch)
            }
        }
        return "\"\(escaped)\""
    }

    private static func shellQuote(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    private static func prettyJSON(_ obj: [String: Any]) -> String {
        guard let data = try? JSONSerialization.data(
            withJSONObject: obj,
            options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        ),
              let str = String(data: data, encoding: .utf8) else {
            return "{}\n"
        }
        return str + "\n"
    }
}

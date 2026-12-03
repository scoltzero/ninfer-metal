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
    """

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
        let effectiveKey = apiKey.isEmpty ? "miv" : apiKey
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
        case "claude", "claude_desktop":
            return generateClaude(
                variant: client,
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

    // MARK: - 2. Claude Code (~/.claude/settings.json)

    private static func generateClaude(
        variant: String,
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
        var rootObj: [String: Any] = [:]
        if let existingData = try? Data(contentsOf: settingsURL),
           let parsed = try? JSONSerialization.jsonObject(with: existingData) as? [String: Any] {
            rootObj = parsed
        }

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
        envDict["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        rootObj["env"] = envDict

        if let effort, !effort.isEmpty {
            rootObj["effortLevel"] = effort
        }

        let jsonText = prettyJSON(rootObj)
        let compactPart = selectedModel.maxContext >= 100_000
            ? " CLAUDE_CODE_AUTO_COMPACT_WINDOW=\(min(1_000_000, max(100_000, Int(Double(selectedModel.maxContext) * 0.90))))"
            : ""
        let launchCmd = "ANTHROPIC_BASE_URL=\(shellQuote(baseEndpoint)) ANTHROPIC_AUTH_TOKEN=\(shellQuote(effectiveKey)) ANTHROPIC_API_KEY='' ANTHROPIC_MODEL=\(shellQuote(selectedModel.id)) ANTHROPIC_DEFAULT_OPUS_MODEL=\(shellQuote(resolvedOpus)) ANTHROPIC_DEFAULT_SONNET_MODEL=\(shellQuote(resolvedSonnet)) ANTHROPIC_DEFAULT_HAIKU_MODEL=\(shellQuote(resolvedHaiku)) CLAUDE_CODE_SUBAGENT_MODEL=\(shellQuote(resolvedHaiku)) CLAUDE_CODE_MAX_CONTEXT_TOKENS=\(selectedModel.maxContext) CLAUDE_CODE_MAX_OUTPUT_TOKENS=\(selectedModel.maxOutputTokens)\(compactPart) claude --disallowedTools LSP"

        return HarnessGeneratedBundle(
            client: variant,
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

        var yamlLines: [String] = [
            "# MIV provider route (Metal 4 / NAX, stateful /v1/responses)",
            "- id: llm-pi-ai",
            "  name: \"@deepseek-ai/dsh-llm-pi-ai\"",
            "  config:",
            "    providers:",
            "      miv:",
            "        displayName: MIV",
            "        api: openai-responses",
            "        transport: sse",
            "        baseURL: \(tomlQuote(openAIBase))",
            "        apiKeyEnv: MIV_API_KEY",
            "        models:",
        ]
        for m in catalog {
            yamlLines.append("          - id: \(tomlQuote(m.id))")
            yamlLines.append("            name: \(tomlQuote("\(m.id) (\(m.formattedContextLabel))"))")
            yamlLines.append("            contextWindow: \(m.maxContext)")
            yamlLines.append("            maxTokens: \(m.maxOutputTokens)")
            let efforts = m.effectiveEfforts
            if !efforts.isEmpty {
                let mapping = efforts.map { "\($0): \($0)" }.joined(separator: ", ")
                yamlLines.append("            reasoningEfforts: {\(mapping)}")
            }
            let modalities = m.modelType == "vlm" ? "[text, image]" : "[text]"
            yamlLines.append("            input: \(modalities)")
        }
        yamlLines.append("- id: agent-default-model")
        yamlLines.append("  name: \"@deepseek-ai/dsh-agent-default-model\"")
        yamlLines.append("  config:")
        yamlLines.append("    provider: miv")
        yamlLines.append("    model: \(tomlQuote(selectedModel.id))")
        let patchYAML = yamlLines.joined(separator: "\n") + "\n"

        let credsYAML = buildDSHCredentialsYAML(
            existingContent: (try? String(contentsOf: credsURL, encoding: .utf8)) ?? "",
            apiKey: effectiveKey
        )

        return HarnessGeneratedBundle(
            client: "dsh",
            primaryPreview: patchYAML,
            primaryCaption: "~/.dsh/profiles/{desktop,web}/cordis.patch.yml",
            launchCommand: "open -a 'DeepSeek Harness' || dsh",
            files: [
                HarnessConfigFileArtifact(
                    targetURL: credsURL,
                    displayPath: "~/.dsh/.credentials.yaml",
                    content: credsYAML,
                    isSecret: true
                ),
                HarnessConfigFileArtifact(
                    targetURL: desktopPatchURL,
                    displayPath: "~/.dsh/profiles/desktop/cordis.patch.yml",
                    content: patchYAML,
                    isSecret: false
                ),
                HarnessConfigFileArtifact(
                    targetURL: webPatchURL,
                    displayPath: "~/.dsh/profiles/web/cordis.patch.yml",
                    content: patchYAML,
                    isSecret: false
                ),
            ]
        )
    }

    private static func buildDSHCredentialsYAML(existingContent: String, apiKey: String) -> String {
        let trimmed = existingContent.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            return "refs:\n  MIV_API_KEY: \(tomlQuote(apiKey))\n"
        }
        var lines = existingContent.components(separatedBy: .newlines)
        var foundRefs = false
        var replaced = false
        var i = 0
        while i < lines.count {
            let stripped = lines[i].trimmingCharacters(in: .whitespaces)
            if stripped == "refs:" || stripped.hasPrefix("refs: ") {
                foundRefs = true
            } else if foundRefs, stripped.hasPrefix("MIV_API_KEY:") {
                let indent = lines[i].prefix { $0 == " " }
                lines[i] = "\(indent)MIV_API_KEY: \(tomlQuote(apiKey))"
                replaced = true
                break
            }
            i += 1
        }
        if foundRefs && !replaced {
            if let refsIdx = lines.firstIndex(where: { $0.trimmingCharacters(in: .whitespaces).hasPrefix("refs:") }) {
                lines.insert("  MIV_API_KEY: \(tomlQuote(apiKey))", at: refsIdx + 1)
            }
        } else if !foundRefs {
            lines.append("refs:")
            lines.append("  MIV_API_KEY: \(tomlQuote(apiKey))")
        }
        return lines.joined(separator: "\n").trimmingCharacters(in: .newlines) + "\n"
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
            written.append(file.displayPath)
        }
        return written
    }

    // MARK: - Escaping Helpers

    private static func tomlQuote(_ value: String) -> String {
        let escaped = value
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
        return "\"\(escaped)\""
    }

    private static func shellQuote(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    private static func prettyJSON(_ obj: [String: Any]) -> String {
        guard let data = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys]),
              let str = String(data: data, encoding: .utf8) else {
            return "{}\n"
        }
        return str + "\n"
    }
}

import CryptoKit
import Foundation

enum MIVModelCapabilityStatus: String, Sendable, Equatable {
    case ready          // Already has native .miv / .omlxm5
    case needsRepack    // oQ (g64/128), MXFP4, NVFP4, BF16, FP16, DFlash2 draft — one-click lossless repack + run
    case needsQuantize  // FP8 or unquantized MoE — must quantize to MIVFP4/e first
    case unsupported    // GGUF, AWQ, GPTQ, unsupported arch
}

struct MIVRepackProgress: Equatable, Sendable {
    var taskId: String
    var progress: Double // 0...100
    var phase: String
    var error: String?
}

struct MIVEngramArtifactCandidate: Equatable, Sendable, Identifiable {
    var path: String
    var fileName: String
    var sizeBytes: Int64
    var isDefault: Bool
    var precisionTag: String? = nil
    var isRowInterleaved: Bool = false
    var id: String { path }

    var shortLabel: String {
        precisionTag ?? fileName
    }

    var buttonLabel: String {
        let sizeText = MIVModelTransitionFormat.formatBytes(sizeBytes)
        let base = precisionTag ?? fileName
        return isDefault ? "\(base) · 默认 (\(sizeText))" : "\(base) (\(sizeText))"
    }

    var menuLabel: String {
        let sizeText = MIVModelTransitionFormat.formatBytes(sizeBytes)
        let prefix = precisionTag.map { "\($0) · \(fileName)" } ?? fileName
        return isDefault ? "\(prefix) (默认 · \(sizeText))" : "\(prefix) (\(sizeText))"
    }
}

struct MIVModelLibraryPartition {
    let mainModels: [MIVLibraryModel]
    let draftModels: [MIVLibraryModel]
    let hiddenBF16Count: Int
}

struct MIVModelIdentity: Equatable, Sendable {
    var configModelType: String = ""
    var architectures: [String] = []
    var numHiddenLayers: Int? = nil
    var hiddenSize: Int? = nil
    var numExperts: Int? = nil
    var dflashTargetLayerIDs: [Int] = []
    var packQuantFormat: String = ""
    var packDFlash2Quant: String = ""
    var requiresExternalEngram: Bool = false
    var hasWeightSafetensors: Bool = false
    var conversionArtifactSHA256: String = ""
    var conversionSourceModel: String = ""
    var mivManifestSHA16: String = ""
    var safetensorsHeaderSHA16: String = ""
    var readmeHeading: String = ""
    var readmeHasSelfDistilled: Bool = false
    var isDerivativeVariant: Bool = false
    var derivativeFamily: String = ""
    var derivativeTrialID: Int? = nil
    var sourceRepoID: String = ""
}

struct MIVModelMetadata: Equatable, Sendable {
    var sizeBytes: Int64 = 0
    var modelType: String = "llm" // llm, vlm, embedding, audio, draft
    var weightFormat: String = "" // .miv, MIVFP4e, MIVFP4, oQ4 (g64), MXFP4, NVFP4, FP8, BF16, FP16, GGUF
    var hasNativeMIV: Bool = false
    var canConvertMIV: Bool = false
    var isInHFCache: Bool = false
    var nativeContextLength: Int? = nil
    var hasEmbeddedMTP: Bool = false
    var hasEngramPLE: Bool = false
    var engramArtifacts: [MIVEngramArtifactCandidate] = []
    var capability: MIVModelCapabilityStatus = .unsupported
    var isDraft: Bool = false
    var canQuantize: Bool = false
    var canRepack: Bool = false
    var capabilityReason: String = ""
    var isIncomplete: Bool = false
    var missingFiles: [String] = []
    var identity: MIVModelIdentity = MIVModelIdentity()

    var formattedSize: String {
        let b = Double(max(0, sizeBytes))
        if b >= 1024 * 1024 * 1024 { return String(format: "%.1f GB", b / (1024 * 1024 * 1024)) }
        if b >= 1024 * 1024 { return String(format: "%.0f MB", b / (1024 * 1024)) }
        if b >= 1024 { return String(format: "%.0f KB", b / 1024) }
        return sizeBytes > 0 ? "\(sizeBytes) B" : "—"
    }

    var systemSymbol: String {
        ModelIconTile.symbol(for: modelType)
    }
}

struct MIVLibraryModel: Codable, Equatable, Identifiable {
    var directory: String
    var sourceID: String?
    var alias = ""
    var displayName = ""
    var favorite = false
    var pinned = false
    var enabled: Bool?
    var engine: [String: String] = [:]
    var generation: [String: String] = [:]
    var profiles: [String: [String: String]] = [:]
    var modelProfiles: [MIVCustomConfigPreset] = []
    var activeProfile: MIVActiveProfileRef? = nil
    var id: String { directory + "\0" + (sourceID ?? "") }
    var apiID: String { sourceID ?? URL(fileURLWithPath: directory).lastPathComponent }
    var title: String { displayName.isEmpty ? apiID : displayName }

    enum CodingKeys: String, CodingKey {
        case directory, sourceID, alias, displayName, favorite, pinned, enabled, engine, generation, profiles, modelProfiles, activeProfile
    }

    init(directory: String, sourceID: String? = nil) {
        self.directory = directory
        self.sourceID = sourceID
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        directory = try c.decode(String.self, forKey: .directory)
        sourceID = try c.decodeIfPresent(String.self, forKey: .sourceID)
        alias = try c.decodeIfPresent(String.self, forKey: .alias) ?? ""
        displayName = try c.decodeIfPresent(String.self, forKey: .displayName) ?? ""
        favorite = try c.decodeIfPresent(Bool.self, forKey: .favorite) ?? false
        pinned = try c.decodeIfPresent(Bool.self, forKey: .pinned) ?? false
        enabled = try c.decodeIfPresent(Bool.self, forKey: .enabled)
        engine = try c.decodeIfPresent([String: String].self, forKey: .engine) ?? [:]
        generation = try c.decodeIfPresent([String: String].self, forKey: .generation) ?? [:]
        profiles = try c.decodeIfPresent([String: [String: String]].self, forKey: .profiles) ?? [:]
        modelProfiles = try c.decodeIfPresent([MIVCustomConfigPreset].self, forKey: .modelProfiles) ?? []
        activeProfile = try c.decodeIfPresent(MIVActiveProfileRef.self, forKey: .activeProfile)
    }

    mutating func resetToDefaults() {
        alias = ""
        displayName = ""
        favorite = false
        pinned = false
        engine = [:]
        generation = [:]
        activeProfile = nil
    }

    var migratingLegacyANE: Self {
        let needsANE = engine[MIVANEMode.legacyKey] != nil || engine[MIVANEMode.key]?.isEmpty == true
        let needsSpec = engine[MIVSpecBackend.key] == "auto"
        let retiredEngineKeys = ["artifact", "metallib_dir", "batch_mode", "sampling_contract"]
        let hasRetiredEngine = retiredEngineKeys.contains { engine[$0] != nil }
        let hasLegacyTemp = generation["temperature"] != nil
        let hasLegacyRoutes =
            MIVPhaseTemperature.legacyRouteKeys.contains { generation[$0] != nil } ||
            modelProfiles.contains { preset in MIVPhaseTemperature.legacyRouteKeys.contains { preset.generation[$0] != nil } } ||
            profiles.values.contains { dict in MIVPhaseTemperature.legacyRouteKeys.contains { dict[$0] != nil } }
        let hasLegacyPreset16KBudget =
            engine["actkv_budget_tokens"] == "16384" &&
            engine["actkv_reserve_tokens"] == "2048" &&
            engine["actkv_sink_pages"] == "2" &&
            engine["actkv_adaptive_budget"] == "true" &&
            engine["actkv_lrfu_decay"] == "0.95" &&
            engine[MIVRopeScalingMode.key] == MIVRopeScalingMode.dynamicYarn.rawValue &&
            (engine["max_context"] == "524288" || engine["max_context"] == "1048576")
        guard needsANE || needsSpec || hasRetiredEngine || hasLegacyTemp || hasLegacyRoutes || hasLegacyPreset16KBudget else { return self }
        var model = self
        if needsANE {
            model.engine[MIVANEMode.key] = MIVANEMode.selection(in: engine)
            model.engine.removeValue(forKey: MIVANEMode.legacyKey)
        }
        if needsSpec {
            model.engine.removeValue(forKey: MIVSpecBackend.key)
        }
        if hasLegacyPreset16KBudget {
            model.engine["actkv_budget_tokens"] = "0"
        }
        for key in retiredEngineKeys {
            model.engine.removeValue(forKey: key)
        }
        model.generation.removeValue(forKey: "temperature")
        if hasLegacyRoutes {
            MIVPhaseTemperature.migrateLegacyRoutes(in: &model.generation)
            for idx in model.modelProfiles.indices {
                MIVPhaseTemperature.migrateLegacyRoutes(in: &model.modelProfiles[idx].generation)
            }
            for key in Array(model.profiles.keys) {
                if var dict = model.profiles[key], MIVPhaseTemperature.migrateLegacyRoutes(in: &dict) {
                    model.profiles[key] = dict
                }
            }
        }
        return model
    }

    /// Returns a transient copy with companion `draft_dir` (and `spec_backend = dflash2` when
    /// unset/`auto`) injected for overlay emission without mutating persisted config.
    /// Explicit `spec_backend = none`/`mtp`, explicit `draft_dir`/`draft_artifact`, or draft
    /// models themselves are left untouched.
    func resolvingCompanionDraft(preferredDraftDir: String?,
                                 preferredV1DraftDir: String? = nil,
                                 preferredV2DraftDir: String? = nil,
                                 isDraft: Bool) -> MIVLibraryModel {
        guard !isDraft else { return self }
        let rawSpec = (engine[MIVSpecBackend.key] ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        if rawSpec == MIVSpecBackend.none.rawValue || rawSpec == MIVSpecBackend.mtp.rawValue {
            return self
        }
        let hasDraftDir = !(engine["draft_dir"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let hasDraftArtifact = !(engine["draft_artifact"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        if hasDraftDir || hasDraftArtifact {
            return self
        }
        let isQwen4_35B = MIVPresetModelFamily.detect(modelID: apiID, directory: directory) == .qwen4_35b_a3b
        if isQwen4_35B {
            let v1 = preferredV1DraftDir?.trimmingCharacters(in: .whitespacesAndNewlines)
            let v2 = preferredV2DraftDir?.trimmingCharacters(in: .whitespacesAndNewlines)
            let cleanV1 = (v1?.isEmpty == false) ? v1 : nil
            let cleanV2 = (v2?.isEmpty == false) ? v2 : nil
            if cleanV1 != nil || cleanV2 != nil {
                var copy = self
                let policy = MIVQwen4DraftPolicy.resolved(from: engine[MIVQwen4DraftPolicy.key])
                copy.engine[MIVQwen4DraftPolicy.key] = policy.rawValue
                switch policy {
                case .auto:
                    if let cleanV1, let cleanV2 {
                        copy.engine["draft_dir_v1"] = cleanV1
                        copy.engine["draft_dir_v2"] = cleanV2
                        copy.engine["draft_dir"] = cleanV1
                    } else if let cleanV1 {
                        copy.engine["draft_dir_v1"] = cleanV1
                        copy.engine["draft_dir"] = cleanV1
                    } else if let cleanV2 {
                        copy.engine["draft_dir_v2"] = cleanV2
                        copy.engine["draft_dir"] = cleanV2
                    }
                case .v1:
                    if let chosen = cleanV1 ?? preferredDraftDir?.trimmingCharacters(in: .whitespacesAndNewlines),
                       !chosen.isEmpty {
                        copy.engine["draft_dir"] = chosen
                        if let cleanV1 { copy.engine["draft_dir_v1"] = cleanV1 }
                    }
                case .v2:
                    if let chosen = cleanV2 ?? preferredDraftDir?.trimmingCharacters(in: .whitespacesAndNewlines),
                       !chosen.isEmpty {
                        copy.engine["draft_dir"] = chosen
                        if let cleanV2 { copy.engine["draft_dir_v2"] = cleanV2 }
                    }
                }
                if rawSpec.isEmpty || rawSpec == "auto" {
                    copy.engine[MIVSpecBackend.key] = MIVSpecBackend.dflash2.rawValue
                }
                return copy
            }
        }
        guard let dir = preferredDraftDir?.trimmingCharacters(in: .whitespacesAndNewlines),
              !dir.isEmpty else {
            return self
        }
        var copy = self
        copy.engine["draft_dir"] = dir
        if rawSpec.isEmpty || rawSpec == "auto" {
            copy.engine[MIVSpecBackend.key] = MIVSpecBackend.dflash2.rawValue
        }
        return copy
    }

    func overlay() throws -> [String: Any] {
        let cleaned = migratingLegacyANE
        var record: [String: Any] = ["directory": directory,
                                      "engine": try ModelField.typed(cleaned.engine, fields: ModelField.engine),
                                      "generation": try ModelField.typed(cleaned.generation, fields: ModelField.generationAll)]
        if let sourceID { record["source_id"] = sourceID }
        if let enabled { record["enabled"] = enabled }
        if !alias.isEmpty { record["alias"] = alias }
        record["pinned"] = cleaned.pinned
        return record
    }
}

struct MIVConfiguredModel: Codable {
    let id, directory: String
    let max_context, max_concurrency: Int
    let kv_dtype, spec_backend: String
    let engine: [String: String]?
}

extension CoreService {
    var libraryRoot: URL {
        if let custom = defaults.string(forKey: "modelLibraryRoot"), !custom.isEmpty {
            return URL(fileURLWithPath: (custom as NSString).expandingTildeInPath)
        }
        return MIVManagement.root.appendingPathComponent("Models", isDirectory: true)
    }

    var libraryRoots: [URL] {
        let additional = defaults.stringArray(forKey: "additionalModelRoots") ?? []
        let primary = libraryRoot
        var seen = Set([Self.normalPath(primary.path)])
        var result = [primary]
        for raw in additional where !raw.isEmpty {
            let expanded = (raw as NSString).expandingTildeInPath
            let norm = Self.normalPath(expanded)
            if seen.insert(norm).inserted {
                result.append(URL(fileURLWithPath: expanded, isDirectory: true))
            }
        }
        return result
    }

    func setLibraryRoots(_ rawPaths: [String]) throws {
        let cleaned = rawPaths
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        var unique: [String] = []
        var seen = Set<String>()
        for raw in cleaned {
            let norm = Self.normalPath(raw)
            if seen.insert(norm).inserted { unique.append(norm) }
        }
        if unique.isEmpty {
            defaults.removeObject(forKey: "modelLibraryRoot")
            defaults.set([String](), forKey: "additionalModelRoots")
        } else {
            defaults.set(unique[0], forKey: "modelLibraryRoot")
            defaults.set(Array(unique.dropFirst()), forKey: "additionalModelRoots")
        }
        Task { await refreshModelLibrary() }
    }

    func addLibraryRoot(_ url: URL) throws {
        let path = Self.normalPath(url.path)
        var directory = ObjCBool(false)
        guard FileManager.default.fileExists(atPath: path, isDirectory: &directory), directory.boolValue else {
            throw CoreFailure("请选择已有的模型库目录。")
        }
        if !libraryRoots.contains(where: { Self.normalPath($0.path) == path }) {
            defaults.set(Array(libraryRoots.dropFirst().map(\.path)) + [path], forKey: "additionalModelRoots")
        }
        Task { await refreshModelLibrary() }
    }

    func removeLibraryRoot(_ url: URL) {
        var paths = libraryRoots.map(\.path).filter { Self.normalPath($0) != Self.normalPath(url.path) }
        if !paths.isEmpty { defaults.set(paths.removeFirst(), forKey: "modelLibraryRoot") }
        else { defaults.removeObject(forKey: "modelLibraryRoot") }
        defaults.set(paths, forKey: "additionalModelRoots")
        Task { await refreshModelLibrary() }
    }

    func setLibraryRoot(_ url: URL) throws {
        var directory = ObjCBool(false)
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &directory), directory.boolValue else {
            throw CoreFailure("请选择已有的模型库目录。")
        }
        let path = Self.normalPath(url.path)
        let others = libraryRoots.map(\.path).filter { Self.normalPath($0) != path }
        defaults.set(path, forKey: "modelLibraryRoot")
        defaults.set(others, forKey: "additionalModelRoots")
        Task { await refreshModelLibrary() }
    }

    nonisolated static func normalPath(_ path: String) -> String {
        URL(fileURLWithPath: (path as NSString).expandingTildeInPath).resolvingSymlinksInPath().standardizedFileURL.path
    }

    func registerModel(directory url: URL) throws {
        let path = Self.normalPath(url.path)
        var isDirectory = ObjCBool(false)
        guard FileManager.default.fileExists(atPath: path, isDirectory: &isDirectory), isDirectory.boolValue else {
            throw CoreFailure("未找到可用的模型目录。")
        }
        // If user picks a parent folder containing multiple models rather than a single model dir,
        // add it as a scanned model directory instead of displaying the container folder as a model!
        if !Self.isModelDirectory(URL(fileURLWithPath: path)) {
            try addLibraryRoot(URL(fileURLWithPath: path))
            return
        }
        if !modelLibrary.contains(where: { $0.directory == path }) {
            let matching = configuredModels.filter { Self.normalPath($0.directory) == path }
            if matching.isEmpty {
                let cached = hfCacheModels.first { $0.directory == path }
                var added = MIVLibraryModel(directory: path, sourceID: cached?.routeID)
                added.displayName = cached?.repoID ?? ""
                try saveModel(added)
            } else {
                for item in matching { try saveModel(MIVLibraryModel(directory: path, sourceID: item.id)) }
            }
        }
    }

    func setGlobalGeneration(_ values: [String: String]) throws {
        var sanitized = values
        sanitized.removeValue(forKey: "temperature")
        MIVPhaseTemperature.migrateLegacyRoutes(in: &sanitized)
        _ = try ModelField.typed(sanitized, fields: ModelField.generationAll)
        let cleaned = sanitized.filter { !$0.value.isEmpty }
        defaults.set(cleaned, forKey: "globalGeneration")
        globalGeneration = cleaned
    }

    func saveModel(_ edited: MIVLibraryModel) throws {
        let model = edited.migratingLegacyANE
        _ = try model.overlay()
        let previousPinned = modelLibrary.first(where: {
            $0.id == model.id || ($0.directory == model.directory && $0.sourceID == model.sourceID)
        })?.pinned
        var records = modelLibrary.filter {
            $0.id != model.id && !(model.sourceID != nil && $0.sourceID == nil && $0.directory == model.directory)
        }
        records.append(model)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(records)
        if defaults.data(forKey: "modelLibrary") != data {
            defaults.set(data, forKey: "modelLibrary")
        }
        modelLibrary = records
        if (previousPinned ?? false) != model.pinned,
           settings.mode == .managed, isRunning, hasBoundListener,
           models.contains(where: { $0.id == model.apiID }) || yieldedModels.contains(where: { $0.id == model.apiID }) {
            let modelID = model.apiID
            let pinned = model.pinned
            Task { @MainActor [weak self] in
                guard let self, let conn = try? self.adminConnection() else { return }
                try? await conn.setModelPinned(id: modelID, pinned: pinned)
                await self.refresh()
            }
        }
    }

    func removeModelRecord(_ model: MIVLibraryModel) {
        let records = modelLibrary.filter { $0.id != model.id }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        if let data = try? encoder.encode(records), defaults.data(forKey: "modelLibrary") != data {
            defaults.set(data, forKey: "modelLibrary")
        }
        modelLibrary = records
    }

    func deleteModelFromDisk(_ model: MIVLibraryModel) async throws {
        if models.contains(where: { $0.id == model.apiID }) || yieldedModels.contains(where: { $0.id == model.apiID }) {
            try await setModelLoaded(model, loaded: false)
            let deadline = Date().addingTimeInterval(15)
            while (modelTransitions[model.apiID] != nil ||
                   models.contains(where: { $0.id == model.apiID }) ||
                   yieldedModels.contains(where: { $0.id == model.apiID })) && Date() < deadline {
                try await Task.sleep(for: .milliseconds(150))
            }
        }
        let target = URL(fileURLWithPath: model.directory)
        let fm = FileManager.default
        if fm.fileExists(atPath: target.path) {
            try fm.removeItem(at: target)
        }
        removeModelRecord(model)
        await refreshModelLibrary()
    }

    func applyMeasuredContext(_ length: Int, modelID: String) throws {
        guard settings.mode == .managed else { throw CoreFailure("只能为本机托管的模型应用上下文设置。") }
        guard var model = libraryRows.first(where: { $0.apiID == modelID || $0.alias == modelID }) else {
            throw CoreFailure("请先在模型库中登记这个模型的目录。")
        }
        model.engine["max_context"] = String(length)
        try saveModel(model)
    }

    var libraryRows: [MIVLibraryModel] {
        // Strictly reflect models discovered in Server → Model Directories (+ HF cache when enabled) and configured models.
        let allowedDirs = Set(
            scannedModelPaths
            + hfCacheModels.map(\.directory)
            + configuredModels.map { Self.normalPath($0.directory) }
        )
        var rows = modelLibrary.filter { entry in
            allowedDirs.contains(entry.directory)
                && (Self.isModelDirectory(URL(fileURLWithPath: entry.directory))
                    || configuredModels.contains(where: { c in Self.normalPath(c.directory) == entry.directory }))
        }
        for item in configuredModels {
            let directory = Self.normalPath(item.directory)
            if let index = rows.firstIndex(where: { $0.directory == directory && $0.sourceID == nil }) {
                rows[index].sourceID = item.id
            }
            let candidate = MIVLibraryModel(directory: directory, sourceID: item.id)
            if !rows.contains(where: { $0.id == candidate.id }) { rows.append(candidate) }
        }
        for cached in hfCacheModels where !rows.contains(where: { $0.directory == cached.directory }) {
            var item = MIVLibraryModel(directory: cached.directory, sourceID: cached.routeID)
            item.displayName = cached.repoID
            rows.append(item)
        }
        for path in scannedModelPaths where !rows.contains(where: { $0.directory == path }) {
            rows.append(MIVLibraryModel(directory: path))
        }
        return rows.sorted {
            if $0.favorite != $1.favorite { return $0.favorite }
            return $0.title.localizedStandardCompare($1.title) == .orderedAscending
        }
    }

    func metadata(for model: MIVLibraryModel) -> MIVModelMetadata {
        modelMetadata[model.directory] ?? MIVModelMetadata()
    }

    func needsPreparedHFWeights(_ model: MIVLibraryModel) -> Bool {
        let meta = metadata(for: model)
        if meta.hasNativeMIV || !(model.engine["artifact"] ?? "").isEmpty { return false }
        return meta.capability != .ready &&
            !configuredModels.contains { Self.normalPath($0.directory) == model.directory }
    }

    /// Runs lossless NAX pre-tile repack (fwht64=false, zero weight alteration) with live progress,
    /// then automatically loads non-draft models once `.miv` is generated.
    func repackAndLoad(_ model: MIVLibraryModel, autoLoadAfter: Bool = true) async throws {
        guard settings.mode == .managed else { throw CoreFailure("仅本机托管模式支持自动重排打包。") }
        if activeRepacks[model.directory] != nil { return }
        let meta = metadata(for: model)
        guard meta.capability == .needsRepack || meta.canRepack else {
            throw CoreFailure(meta.capabilityReason.isEmpty ? "此模型不支持直接重排运行。" : meta.capabilityReason)
        }

        let client = ModelToolsClient(root: libraryRoot, roots: libraryRoots)
        activeRepacks[model.directory] = MIVRepackProgress(
            taskId: "",
            progress: 2.0,
            phase: meta.isDraft ? "正在准备草稿模型无损重排…" : "正在准备 NAX 无损重排打包…",
            error: nil
        )
        do {
            let startResp = try await client.startMIVPack(
                MIVPackStartRequest(
                    modelPath: model.directory,
                    targetFormat: "nax_pretile",
                    dflash2Quant: meta.isDraft ? "bf16" : nil
                )
            )
            guard let task = startResp.task else {
                activeRepacks.removeValue(forKey: model.directory)
                throw CoreFailure("无法启动模型重排任务。")
            }
            let tid = task.taskId
            activeRepacks[model.directory] = MIVRepackProgress(
                taskId: tid,
                progress: max(5.0, task.progress),
                phase: task.phase.isEmpty ? "正在重排张量…" : task.phase,
                error: nil
            )
            while true {
                try await Task.sleep(for: .milliseconds(400))
                let list = try await client.listOQTasks()
                guard let current = list.tasks.first(where: { $0.taskId == tid }) else {
                    activeRepacks.removeValue(forKey: model.directory)
                    break
                }
                activeRepacks[model.directory] = MIVRepackProgress(
                    taskId: tid,
                    progress: current.progress,
                    phase: current.phase.isEmpty ? "正在重排张量…" : current.phase,
                    error: current.error.isEmpty ? nil : current.error
                )
                switch current.statusEnum {
                case .completed:
                    activeRepacks.removeValue(forKey: model.directory)
                    await refreshModelLibrary()
                    if autoLoadAfter && !meta.isDraft {
                        try await setModelLoaded(model, loaded: true)
                    }
                    return
                case .failed:
                    let err = current.error.isEmpty ? "重排打包失败。" : current.error
                    activeRepacks.removeValue(forKey: model.directory)
                    throw CoreFailure(err)
                case .cancelled:
                    activeRepacks.removeValue(forKey: model.directory)
                    return
                default:
                    continue
                }
            }
        } catch {
            activeRepacks.removeValue(forKey: model.directory)
            throw error
        }
    }

    func cancelRepack(for directory: String) {
        guard let active = activeRepacks[directory], !active.taskId.isEmpty else {
            activeRepacks.removeValue(forKey: directory)
            return
        }
        let client = ModelToolsClient(root: libraryRoot, roots: libraryRoots)
        Task {
            _ = try? await client.cancelOQTask(taskId: active.taskId)
            activeRepacks.removeValue(forKey: directory)
        }
    }

    func setModelLoaded(_ model: MIVLibraryModel, loaded: Bool) async throws {
        guard settings.mode == .managed else { throw CoreFailure("仅本机托管模式支持加载或卸载模型。") }
        guard !isStopping else { throw CoreFailure("核心正在停止，请稍候。") }
        if let active = modelTransitions[model.apiID], active.isActive {
            throw CoreFailure("该模型正在加载或卸载中。")
        }
        let meta = metadata(for: model)
        if loaded {
            if meta.capability == .unsupported {
                throw CoreFailure(meta.capabilityReason.isEmpty ? "MIV 引擎不支持此模型格式。" : meta.capabilityReason)
            }
            if meta.capability == .needsQuantize {
                throw CoreFailure("此模型无法直接运行，请先前往「量化」模块量化为 MIVFP4 / MIVFP4e。")
            }
            if meta.capability == .needsRepack && !meta.hasNativeMIV && (model.engine["artifact"] ?? "").isEmpty {
                try await repackAndLoad(model, autoLoadAfter: !meta.isDraft)
                return
            }
        }
        modelTransitionNotice = nil
        let wasLoaded = models.contains { $0.id == model.apiID }
        let previousEnabled = model.enabled
        var next = model
        next.enabled = loaded
        try saveModel(next)

        let estimatedBytes: UInt64? = {
            if let mem = models.first(where: { $0.id == model.apiID })?.residentMemoryBytes, mem > 0 {
                return UInt64(mem)
            }
            if let mem = health?.models?.first(where: { $0.id == model.apiID })?.residentMemoryBytes, mem > 0 {
                return UInt64(mem)
            }
            return meta.sizeBytes > 0 ? UInt64(meta.sizeBytes) : nil
        }()

        let optimistic = CoreModelTransition(
            id: model.apiID,
            alias: model.alias.isEmpty ? nil : model.alias,
            state: loaded ? "loading" : "unloading",
            phase: loaded ? "preparing" : "unloading",
            bytesDone: 0,
            bytesTotal: estimatedBytes,
            progress: loaded ? 0.01 : 0.0,
            bytesPerSecond: nil,
            error: nil
        )

        // If the server is booting up (process running, HTTP not yet bound), wait briefly
        // for it to finish binding rather than killing an in-progress startup load.
        if isRunning && !hasBoundListener {
            setPendingTransition(optimistic)
            let deadline = Date().addingTimeInterval(300)
            while isRunning && !isStopping && !hasBoundListener && Date() < deadline {
                try await Task.sleep(for: .milliseconds(150))
            }
            if !isRunning {
                clearPendingTransition(for: model.apiID)
                if loaded {
                    setPendingTransition(optimistic)
                    try start()
                }
                return
            }
        }

        // Preferred path: hot-load or hot-unload on the live server without disturbing other models.
        if isRunning && hasBoundListener {
            setPendingTransition(optimistic)
            do {
                let conn = try adminConnection()
                let serverTransition: CoreModelTransition
                if loaded {
                    let overlay = try resolvedOverlay(for: next)
                    var sanitizedDefaults = globalGeneration
                    sanitizedDefaults.removeValue(forKey: "temperature")
                    MIVPhaseTemperature.migrateLegacyRoutes(in: &sanitizedDefaults)
                    let typedDefaults = try ModelField.typed(sanitizedDefaults, fields: ModelField.generationAll)
                    serverTransition = try await conn.loadModel(
                        modelOverlay: overlay,
                        defaults: typedDefaults,
                        replace: wasLoaded
                    )
                } else {
                    serverTransition = try await conn.unloadModel(id: model.apiID, force: true)
                }
                acceptServerTransition(serverTransition)
                return
            } catch let failure as CoreFailure where failure.statusCode == 404 {
                if !loaded {
                    // Already unloaded on server (or legacy binary without dynamic unload).
                    clearPendingTransition(for: model.apiID)
                    await refresh()
                    if !models.contains(where: { $0.id == model.apiID }) {
                        return
                    }
                    // Legacy binary still has the model loaded: fall through to restart.
                }
                // Fall through to legacy restart if core binary does not expose /v1/models/load.
            } catch {
                clearPendingTransition(for: model.apiID)
                var rollback = next
                rollback.enabled = previousEnabled
                try? saveModel(rollback)
                throw error
            }
        }

        // Fallback / cold-start path (server stopped, or legacy core binary without dynamic endpoints).
        guard !isChangingModels else { throw CoreFailure("服务正在切换模型。") }
        isChangingModels = true
        defer { isChangingModels = false }
        let wasRunning = isRunning
        if wasRunning {
            stop()
            while isRunning { try await Task.sleep(nanoseconds: 100_000_000) }
        }
        if loaded {
            setPendingTransition(optimistic)
        }
        // Keep the server running in standby mode even after unloading the last model.
        if loaded || wasRunning || libraryRows.contains(where: { isModelSelected($0) }) {
            try start()
        }
    }

    func isModelSelected(_ model: MIVLibraryModel) -> Bool {
        model.enabled ?? configuredModels.contains {
            Self.normalPath($0.directory) == model.directory && (model.sourceID == nil || $0.id == model.sourceID)
        }
    }

    func refreshModelLibrary() async {
        guard settings.mode == .managed else { return }
        let roots = libraryRoots
        let cache = hfDiscoveryEnabled ? HFCacheDiscovery.hub() : nil
        let configuration = settings
        let source = effectiveConfigURL
        let executable = coreExecutable
        let tracked = modelLibrary.map(\.directory)
        libraryRevision += 1
        let revision = libraryRevision
        let (paths, cached, items, meta, error) = await Task.detached {
            let paths = Self.scanDirectories(roots)
            let cached = cache.map(HFCacheDiscovery.scan) ?? []
            var configured: [MIVConfiguredModel] = []
            var loadError: String?
            if let executable {
                do {
                    let task = Process(), output = Pipe()
                    task.executableURL = executable
                    var args = try configuration.launchArguments()
                    if configuration.configPath.isEmpty {
                        args += source.map { ["--config", $0.path] } ?? ["--no-default-config"]
                    }
                    task.arguments = args + ["--describe-models"]
                    task.standardOutput = output
                    task.standardError = FileHandle.nullDevice
                    try task.run()
                    let data = output.fileHandleForReading.readDataToEndOfFile()
                    task.waitUntilExit()
                    guard task.terminationStatus == 0 else { throw CoreFailure("核心无法读取当前配置，请检查 TOML 文件。") }
                    configured = try JSONDecoder().decode([MIVConfiguredModel].self, from: data)
                } catch {
                    loadError = error.localizedDescription
                }
            }
            let cachedByDir = Dictionary(uniqueKeysWithValues: cached.map { ($0.directory, $0.repoID) })
            let allDirs = Set(paths + cached.map(\.directory) + configured.map { Self.normalPath($0.directory) } + tracked)
            var metaMap: [String: MIVModelMetadata] = [:]
            for dir in allDirs {
                var inspected = Self.inspectModelDirectory(URL(fileURLWithPath: dir), isInHFCache: cachedByDir[dir] != nil)
                if inspected.identity.sourceRepoID.isEmpty, let repoID = cachedByDir[dir] {
                    inspected.identity.sourceRepoID = repoID
                }
                metaMap[dir] = inspected
            }
            return (paths, cached, configured, metaMap, loadError)
        }.value
        guard settings == configuration, libraryRevision == revision else { return }
        hfCacheModels = cached
        scannedModelPaths = paths
        configuredModels = items
        modelMetadata = meta
        libraryError = error

        // Refine exact packer capability classification via ModelTools worker (/miv/inspect-models).
        let inspectPaths = Array(meta.keys)
        if !inspectPaths.isEmpty {
            let client = ModelToolsClient(root: libraryRoot, roots: libraryRoots)
            Task { @MainActor [weak self] in
                guard let self, self.libraryRevision == revision else { return }
                guard let resp = try? await client.inspectMIVModels(paths: inspectPaths) else { return }
                guard self.libraryRevision == revision else { return }
                var updated = self.modelMetadata
                for (path, cap) in resp.models {
                    var item = updated[path] ?? MIVModelMetadata()
                    item.hasNativeMIV = cap.hasMiv
                    item.isDraft = cap.isDraft
                    item.canQuantize = cap.canQuantize
                    item.canRepack = cap.canRepack
                    item.canConvertMIV = cap.canRepack && !cap.hasMiv
                    item.capabilityReason = cap.reason
                    if !cap.formatLabel.isEmpty { item.weightFormat = cap.formatLabel }
                    if cap.isDraft { item.modelType = "draft" }
                    switch cap.status {
                    case "ready": item.capability = .ready
                    case "needs_repack": item.capability = .needsRepack
                    case "needs_quantize": item.capability = .needsQuantize
                    default: item.capability = .unsupported
                    }
                    updated[path] = item
                }
                self.modelMetadata = updated
            }
        }
    }

    private nonisolated static func scanDirectories(_ roots: [URL]) -> [String] {
        let fm = FileManager.default
        var paths = Set<String>()
        for root in roots {
            if isModelDirectory(root) { paths.insert(root.resolvingSymlinksInPath().standardizedFileURL.path); continue }
            guard let entries = fm.enumerator(at: root, includingPropertiesForKeys: [.isDirectoryKey],
                                               options: [.skipsHiddenFiles, .skipsPackageDescendants]) else { continue }
            for case let url as URL in entries {
                guard (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true,
                      isModelDirectory(url) else { continue }
                paths.insert(url.resolvingSymlinksInPath().standardizedFileURL.path)
                entries.skipDescendants()
            }
        }
        return paths.sorted()
    }

    nonisolated static func isModelDirectory(_ url: URL) -> Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: url.appendingPathComponent("config.json").path) ||
               fm.fileExists(atPath: url.appendingPathComponent("model.miv").path) ||
               fm.fileExists(atPath: url.appendingPathComponent("model.omlxm5").path)
    }

    nonisolated static func inspectModelDirectory(_ url: URL, isInHFCache: Bool) -> MIVModelMetadata {
        let fm = FileManager.default
        var meta = MIVModelMetadata()
        meta.isInHFCache = isInHFCache
        guard let entries = try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey, .isDirectoryKey], options: [.skipsHiddenFiles]) else {
            return meta
        }
        var totalBytes: Int64 = 0
        var hasSafetensors = false
        var hasWeightSafetensors = false
        var hasGGUF = false
        var hasReproduceDir = false
        var mainMIVURL: URL?
        var singleSafetensorsURL: URL?
        var emptyWeightFiles: [String] = []
        var indexFiles: [URL] = []
        var engramCandidates: [MIVEngramArtifactCandidate] = []
        for file in entries {
            let resolved = file.resolvingSymlinksInPath()
            let name = file.lastPathComponent.lowercased()
            var fileSize: Int64 = 0
            if let vals = try? resolved.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey, .isDirectoryKey]) {
                if vals.isDirectory == true, name == "reproduce" {
                    hasReproduceDir = true
                }
                if vals.isRegularFile == true {
                    fileSize = Int64(vals.fileSize ?? 0)
                    totalBytes += fileSize
                }
            }
            if fileSize > 0,
               (name == "engram.miv" || name == "engram.omlxm5" ||
                ((name.hasPrefix("engram_") || name.hasPrefix("engram-")) &&
                 (name.hasSuffix(".miv") || name.hasSuffix(".omlxm5")))) {
                let isDef = (name == "engram.miv" || name == "engram.omlxm5")
                let probed = Self.inspectEngramArtifactFormat(at: resolved)
                engramCandidates.append(MIVEngramArtifactCandidate(
                    path: file.path,
                    fileName: file.lastPathComponent,
                    sizeBytes: fileSize,
                    isDefault: isDef,
                    precisionTag: probed.precisionTag,
                    isRowInterleaved: probed.isRowInterleaved
                ))
            }
            if name == "model.miv" || name == "model.omlxm5" || name.hasSuffix(".miv") {
                meta.hasNativeMIV = true
                if name == "model.miv" {
                    mainMIVURL = resolved
                } else if name == "model.omlxm5", mainMIVURL == nil {
                    mainMIVURL = resolved
                }
                if fileSize == 0 {
                    emptyWeightFiles.append(file.lastPathComponent)
                }
            } else if name.hasSuffix(".safetensors.index.json") {
                indexFiles.append(file)
                hasWeightSafetensors = true
            } else if name.hasSuffix(".safetensors") {
                hasSafetensors = true
                if name != "miv_rotation_basis.safetensors" {
                    hasWeightSafetensors = true
                }
                if name == "model.safetensors" {
                    singleSafetensorsURL = resolved
                }
                if fileSize == 0 {
                    emptyWeightFiles.append(file.lastPathComponent)
                }
            } else if name.hasSuffix(".gguf") {
                hasGGUF = true
                if fileSize == 0 {
                    emptyWeightFiles.append(file.lastPathComponent)
                }
            }
        }
        meta.identity.hasWeightSafetensors = hasWeightSafetensors
        var missingShards = emptyWeightFiles
        for indexURL in indexFiles {
            if let data = try? Data(contentsOf: indexURL),
               let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let weightMap = obj["weight_map"] as? [String: String] {
                let uniqueFiles = Set(weightMap.values).sorted()
                for relPath in uniqueFiles {
                    let shardURL = url.appendingPathComponent(relPath).resolvingSymlinksInPath()
                    let vals = try? shardURL.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
                    let ok = vals?.isRegularFile == true && (vals?.fileSize ?? 0) > 0
                    if !ok {
                        missingShards.append(relPath)
                    }
                }
            }
        }
        if !missingShards.isEmpty {
            meta.missingFiles = Array(Set(missingShards)).sorted()
            meta.isIncomplete = true
        }
        meta.sizeBytes = totalBytes
        meta.canConvertMIV = hasSafetensors && !meta.hasNativeMIV
        meta.hasEmbeddedMTP = fm.fileExists(atPath: url.appendingPathComponent("mtp.miv").path)
            || fm.fileExists(atPath: url.appendingPathComponent("mtp.omlxm5").path)
        let sortedCandidates = engramCandidates.sorted { a, b in
            let ra = Self.engramPriorityRank(fileName: a.fileName, precisionTag: a.precisionTag)
            let rb = Self.engramPriorityRank(fileName: b.fileName, precisionTag: b.precisionTag)
            if ra != rb { return ra < rb }
            return a.fileName.localizedStandardCompare(b.fileName) == .orderedAscending
        }
        meta.engramArtifacts = sortedCandidates.enumerated().map { idx, item in
            var copy = item
            copy.isDefault = (idx == 0)
            return copy
        }
        if !meta.engramArtifacts.isEmpty {
            meta.hasEngramPLE = true
        }

        let folderLower = url.lastPathComponent.lowercased()
        var isMoE = false
        var quantMethod = ""
        var groupSize = 0
        if let cfgData = try? Data(contentsOf: url.appendingPathComponent("config.json")),
           let cfg = try? JSONSerialization.jsonObject(with: cfgData) as? [String: Any] {
            let textCfg = (cfg["text_config"] as? [String: Any]) ?? cfg
            if let maxPos = textCfg["max_position_embeddings"] as? Int {
                meta.nativeContextLength = maxPos
            }
            if (cfg["mtp_num_hidden_layers"] as? Int
                ?? textCfg["mtp_num_hidden_layers"] as? Int
                ?? cfg["num_nextn_predict_layers"] as? Int
                ?? textCfg["num_nextn_predict_layers"] as? Int
                ?? 0) > 0 {
                meta.hasEmbeddedMTP = true
            }
            let pleLayers = (textCfg["ple_layer_ids"] as? [Any])
                ?? (cfg["ple_layer_ids"] as? [Any])
                ?? (textCfg["engram_layer_ids"] as? [Any])
                ?? (cfg["engram_layer_ids"] as? [Any])
            let pleDim = (textCfg["ple_embed_dim"] as? Int) ?? (cfg["ple_embed_dim"] as? Int) ?? 0
            let ngramSz = (textCfg["ngram_size"] as? Int) ?? (cfg["ngram_size"] as? Int) ?? 0
            if (pleLayers?.isEmpty == false) || pleDim > 0 || ngramSz > 1 {
                meta.hasEngramPLE = true
            }
            let archs = (cfg["architectures"] as? [String]) ?? []
            meta.identity.configModelType = ((cfg["model_type"] as? String) ?? "").lowercased()
            meta.identity.architectures = archs.map { $0.lowercased() }
            meta.identity.numHiddenLayers = (textCfg["num_hidden_layers"] as? Int) ?? (cfg["num_hidden_layers"] as? Int)
            meta.identity.hiddenSize = (textCfg["hidden_size"] as? Int) ?? (cfg["hidden_size"] as? Int)
            meta.identity.numExperts = (textCfg["num_experts"] as? Int)
                ?? (textCfg["num_local_experts"] as? Int)
                ?? (cfg["num_experts"] as? Int)
                ?? (cfg["num_local_experts"] as? Int)
            if let dflashCfg = cfg["dflash_config"] as? [String: Any],
               let ids = dflashCfg["target_layer_ids"] as? [Int] {
                meta.identity.dflashTargetLayerIDs = ids
            }
            if cfg["dflash_config"] != nil || archs.contains("DFlash2DraftModel") {
                meta.isDraft = true
                meta.modelType = "draft"
            }
            if let nExp = textCfg["num_experts"] as? Int, nExp > 1 { isMoE = true }
            if let nExp2 = textCfg["num_local_experts"] as? Int, nExp2 > 1 { isMoE = true }
            let modelTypeStr = ((cfg["model_type"] as? String) ?? "").lowercased()
            if !meta.isDraft {
                let isSeqClass = archs.contains { $0.localizedCaseInsensitiveContains("SequenceClassification") }
                if cfg["vision_config"] != nil || modelTypeStr.contains("vl") || modelTypeStr.contains("vision") {
                    meta.modelType = "vlm"
                } else if modelTypeStr.contains("rerank") || folderLower.contains("rerank") || isSeqClass {
                    meta.modelType = "reranker"
                } else if modelTypeStr.contains("decision") || folderLower.contains("decision") {
                    meta.modelType = "decision"
                } else if modelTypeStr.contains("whisper") || modelTypeStr.contains("asr") || modelTypeStr.contains("stt")
                    || folderLower.contains("whisper") || folderLower.contains("stt") {
                    meta.modelType = "audio_stt"
                } else if modelTypeStr.contains("sts") || modelTypeStr.contains("speech_to_speech") || folderLower.contains("sts") {
                    meta.modelType = "audio_sts"
                } else if modelTypeStr.contains("tts") || modelTypeStr.contains("kokoro") || modelTypeStr.contains("audio")
                    || modelTypeStr.contains("speech") || folderLower.contains("tts") {
                    meta.modelType = "audio_tts"
                } else if modelTypeStr.contains("bert") || modelTypeStr.contains("embed") || folderLower.contains("embed") {
                    meta.modelType = "embedding"
                }
            }
            if let q = cfg["quantization"] as? [String: Any] {
                let bits = q["bits"] as? Int ?? 0
                groupSize = q["group_size"] as? Int ?? 0
                let mode = (q["mode"] as? String ?? "").lowercased()
                quantMethod = mode.isEmpty ? "affine" : mode
                if mode.contains("mivfp4e") { meta.weightFormat = "MIVFP4e" }
                else if mode.contains("mivfp4") { meta.weightFormat = "MIVFP4" }
                else if mode.contains("mxfp4") { meta.weightFormat = "MXFP4" }
                else if mode.contains("nvfp4") { meta.weightFormat = "NVFP4" }
                else if bits > 0 { meta.weightFormat = groupSize > 0 ? "oQ\(bits) (g\(groupSize))" : "oQ\(bits)" }
            } else if let qc = cfg["quantization_config"] as? [String: Any] {
                let qm = (qc["quant_method"] as? String ?? "").lowercased()
                quantMethod = qm
                groupSize = qc["group_size"] as? Int ?? 0
                if qm.contains("mivfp4e") { meta.weightFormat = "MIVFP4e" }
                else if qm.contains("mivfp4") { meta.weightFormat = "MIVFP4" }
                else if qm.contains("fp8") { meta.weightFormat = "FP8" }
                else if qm.contains("mxfp4") { meta.weightFormat = "MXFP4" }
                else if qm.contains("nvfp4") { meta.weightFormat = "NVFP4" }
                else if qm.contains("awq") { meta.weightFormat = "AWQ" }
                else if qm.contains("gptq") { meta.weightFormat = "GPTQ" }
            }
        }
        if let packData = try? Data(contentsOf: url.appendingPathComponent("model_pack.json")),
           let pack = try? JSONSerialization.jsonObject(with: packData) as? [String: Any] {
            meta.identity.packQuantFormat = (pack["quant_format"] as? String ?? "").lowercased()
            meta.identity.packDFlash2Quant = (pack["dflash2_quant"] as? String ?? "").lowercased()
            meta.identity.requiresExternalEngram = !(pack["engram_artifact"] as? String ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .isEmpty
            if meta.weightFormat.isEmpty {
                if meta.identity.packQuantFormat == "mivfp4e" { meta.weightFormat = "MIVFP4e" }
                else if meta.identity.packQuantFormat == "mivfp4" { meta.weightFormat = "MIVFP4" }
            }
        }
        let convURL = url.appendingPathComponent("model.miv.conversion.json").resolvingSymlinksInPath()
        if let convVals = try? convURL.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]),
           convVals.isRegularFile == true,
           (convVals.fileSize ?? 0) > 0,
           (convVals.fileSize ?? 0) <= 2 * 1024 * 1024,
           let convData = try? Data(contentsOf: convURL),
           let conv = try? JSONSerialization.jsonObject(with: convData) as? [String: Any] {
            meta.identity.conversionArtifactSHA256 = (conv["artifact_sha256"] as? String ?? "").lowercased()
            meta.identity.conversionSourceModel = ((conv["source_repo"] as? String)
                ?? (conv["source_model"] as? String)
                ?? "").lowercased()
        }
        if let mainMIVURL {
            meta.identity.mivManifestSHA16 = Self.inspectMIVManifestSHA16(at: mainMIVURL)
        }
        if let singleSafetensorsURL {
            meta.identity.safetensorsHeaderSHA16 = Self.inspectSafetensorsHeaderSHA16(at: singleSafetensorsURL)
        }
        let readmeURL = url.appendingPathComponent("README.md").resolvingSymlinksInPath()
        if let fh = try? FileHandle(forReadingFrom: readmeURL) {
            defer { try? fh.close() }
            if let snippetData = try? fh.read(upToCount: 4096),
               let snippet = String(data: snippetData, encoding: .utf8) ?? String(data: snippetData, encoding: .isoLatin1) {
                let lowerSnippet = snippet.lowercased()
                for line in snippet.split(whereSeparator: \.isNewline) {
                    let trimmed = line.trimmingCharacters(in: .whitespaces)
                    if trimmed.hasPrefix("# ") {
                        meta.identity.readmeHeading = trimmed.lowercased()
                        break
                    }
                }
                if lowerSnippet.contains("self-distilled") || lowerSnippet.contains("thinkdistill") {
                    meta.identity.readmeHasSelfDistilled = true
                }
            }
        }
        let derivativeTokens = ["heretic", "abliterat", "uncensored"]
        var isDerivative = derivativeTokens.contains { folderLower.contains($0) || meta.identity.readmeHeading.contains($0) }
        var reproRawLower = ""
        var reproSelectedTrial: Int? = nil
        var reproVariantLower = ""
        if hasReproduceDir {
            let reproURL = url.appendingPathComponent("reproduce/reproduce.json").resolvingSymlinksInPath()
            if let reproVals = try? reproURL.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]),
               reproVals.isRegularFile == true,
               (reproVals.fileSize ?? 0) > 0,
               (reproVals.fileSize ?? 0) <= 2 * 1024 * 1024,
               let reproData = try? Data(contentsOf: reproURL) {
                reproRawLower = (String(data: reproData, encoding: .utf8) ?? "").lowercased()
                if let reproObj = try? JSONSerialization.jsonObject(with: reproData) as? [String: Any] {
                    if let t = reproObj["selected_trial"] as? Int {
                        reproSelectedTrial = t
                    } else if let n = reproObj["selected_trial"] as? NSNumber {
                        reproSelectedTrial = n.intValue
                    }
                    let formatVer = (reproObj["format_version"] as? String ?? "").lowercased()
                    reproVariantLower = (reproObj["variant"] as? String ?? "").lowercased()
                    let modifier = (reproObj["modifier"] as? String ?? "").lowercased()
                    if !isDerivative {
                        isDerivative = [formatVer, reproVariantLower, modifier, reproRawLower].contains { field in
                            derivativeTokens.contains { field.contains($0) }
                        }
                    }
                } else if !isDerivative {
                    isDerivative = derivativeTokens.contains { reproRawLower.contains($0) }
                }
            }
        }
        meta.identity.isDerivativeVariant = isDerivative
        if folderLower.contains("heretic") || meta.identity.readmeHeading.contains("heretic") || reproRawLower.contains("heretic") {
            meta.identity.derivativeFamily = "heretic-mlx"
        }
        if let reproSelectedTrial {
            meta.identity.derivativeTrialID = reproSelectedTrial
        } else if let regex = try? NSRegularExpression(pattern: #"tr(?:ia|ai)l[-_]?([0-9]+)"#) {
            for probe in [folderLower, meta.identity.readmeHeading, reproVariantLower] where !probe.isEmpty {
                let nsRange = NSRange(probe.startIndex..<probe.endIndex, in: probe)
                if let match = regex.firstMatch(in: probe, range: nsRange),
                   match.numberOfRanges > 1,
                   let numRange = Range(match.range(at: 1), in: probe),
                   let parsed = Int(probe[numRange]) {
                    meta.identity.derivativeTrialID = parsed
                    break
                }
            }
        }
        if meta.weightFormat.isEmpty {
            if folderLower.contains("mivfp4e") { meta.weightFormat = "MIVFP4e" }
            else if folderLower.contains("mivfp4") { meta.weightFormat = "MIVFP4" }
            else if meta.isDraft { meta.weightFormat = meta.hasNativeMIV ? "DFlash2 (.miv)" : "DFlash2 草稿" }
            else if let r = folderLower.range(of: #"oq[0-9]+(\.[0-9]+)?[eh]?"#, options: .regularExpression) {
                meta.weightFormat = String(folderLower[r]).replacingOccurrences(of: "oq", with: "oQ")
            } else if hasGGUF {
                meta.weightFormat = "GGUF"
            } else if meta.hasNativeMIV {
                meta.weightFormat = "MIV"
            } else if hasSafetensors {
                meta.weightFormat = "BF16"
            }
        }
        // Fast baseline capability classification (refined asynchronously by packer inspect_source_checkpoint).
        if meta.isIncomplete && (!meta.hasNativeMIV || emptyWeightFiles.contains(where: { $0.lowercased().hasSuffix(".miv") || $0.lowercased() == "model.omlxm5" })) {
            meta.capability = .unsupported
            meta.canQuantize = false
            meta.canRepack = false
            let preview = meta.missingFiles.prefix(3).joined(separator: ", ")
            let suffix = meta.missingFiles.count > 3 ? " 等 \(meta.missingFiles.count) 个" : ""
            meta.capabilityReason = meta.missingFiles.isEmpty
                ? "模型权重文件不完整或已损坏"
                : "模型分片缺失或损坏（\(preview)\(suffix)）"
        } else if meta.hasNativeMIV {
            meta.capability = .ready
            meta.canQuantize = hasSafetensors && !meta.isDraft && (meta.weightFormat == "BF16" || meta.weightFormat == "FP16" || meta.weightFormat == "FP8")
        } else if hasGGUF || quantMethod.contains("awq") || quantMethod.contains("gptq") || quantMethod.contains("bitsandbytes") {
            meta.capability = .unsupported
            meta.capabilityReason = "MIV 引擎不支持 \(meta.weightFormat) 格式"
        } else if meta.isDraft && hasSafetensors {
            meta.capability = .needsRepack
            meta.canRepack = true
            meta.capabilityReason = "草稿模型：运行前仅自动无损重排为 .miv（不改权重）"
        } else if meta.weightFormat == "FP8" {
            meta.capability = .needsQuantize
            meta.canQuantize = true
            meta.capabilityReason = "FP8 模型无法直接运行，请先前往量化模块量化为 MIVFP4 / MIVFP4e"
        } else if meta.weightFormat.hasPrefix("oQ") {
            if groupSize == 0 || groupSize == 64 || groupSize == 128 {
                meta.capability = .needsRepack
                meta.canRepack = true
                meta.capabilityReason = "点击运行将自动无损打包重排为 .miv"
            } else {
                meta.capability = .unsupported
                meta.capabilityReason = "仅支持 g64 / g128 分组的 oQ 模型"
            }
        } else if meta.weightFormat == "MXFP4" || meta.weightFormat == "NVFP4" {
            meta.capability = .needsRepack
            meta.canRepack = true
            meta.capabilityReason = "点击运行将自动打包重排为 .miv"
        } else if hasSafetensors {
            meta.canQuantize = true
            if isMoE {
                meta.capability = .needsQuantize
                meta.capabilityReason = "全精度 MoE 模型需先前往量化模块量化为 MIVFP4 / MIVFP4e"
            } else {
                meta.capability = .needsRepack
                meta.canRepack = true
                meta.capabilityReason = "点击运行将自动重排打包为 .miv，或前往量化模块量化"
            }
        } else {
            meta.capability = .unsupported
            meta.capabilityReason = "缺少权重文件"
        }
        return meta
    }

    nonisolated static func inspectMIVManifestSHA16(at url: URL) -> String {
        guard let fh = try? FileHandle(forReadingFrom: url) else { return "" }
        defer { try? fh.close() }
        guard let header = try? fh.read(upToCount: 64), header.count == 64 else { return "" }
        let magic = Data(header.prefix(8))
        guard magic == Data("MIV00001".utf8)
            || magic == Data("MIV2\0\0\0\0".utf8)
            || magic == Data("OMLXM5\0\0".utf8) else { return "" }
        func readLE64(_ offset: Int) -> UInt64 {
            var value: UInt64 = 0
            for i in 0..<8 {
                value |= UInt64(header[offset + i]) << UInt64(i * 8)
            }
            return value
        }
        let manifestOffset = readLE64(16)
        let manifestBytes = readLE64(24)
        guard manifestOffset == 64 && manifestBytes > 0 && manifestBytes <= 4 * 1024 * 1024 else { return "" }
        guard (try? fh.seek(toOffset: manifestOffset)) != nil,
              let manifestData = try? fh.read(upToCount: Int(manifestBytes)),
              manifestData.count == Int(manifestBytes) else { return "" }
        let digest = SHA256.hash(data: manifestData)
        return digest.prefix(8).map { String(format: "%02x", $0) }.joined()
    }

    nonisolated static func inspectSafetensorsHeaderSHA16(at url: URL) -> String {
        guard let fh = try? FileHandle(forReadingFrom: url) else { return "" }
        defer { try? fh.close() }
        guard let lenData = try? fh.read(upToCount: 8), lenData.count == 8 else { return "" }
        var headerLen: UInt64 = 0
        for i in 0..<8 {
            headerLen |= UInt64(lenData[i]) << UInt64(i * 8)
        }
        guard headerLen > 0 && headerLen <= 4 * 1024 * 1024 else { return "" }
        guard let headerData = try? fh.read(upToCount: Int(headerLen)),
              headerData.count == Int(headerLen) else { return "" }
        let digest = SHA256.hash(data: headerData)
        return digest.prefix(8).map { String(format: "%02x", $0) }.joined()
    }

    nonisolated static func engramPriorityRank(fileName: String, precisionTag: String?) -> Int {
        let lower = fileName.lowercased()
        if lower == "engram.miv" || lower == "engram.omlxm5" {
            return 0
        }
        if lower.hasPrefix("engram_q6") || lower.hasPrefix("engram-q6") || precisionTag == "Q6" {
            return 1
        }
        if lower.hasPrefix("engram_fp8") || lower.hasPrefix("engram-fp8") || precisionTag == "FP8" {
            return 2
        }
        if lower.hasPrefix("engram_q4") || lower.hasPrefix("engram-q4") || precisionTag == "Q4" {
            return 3
        }
        return 4
    }

    nonisolated static func inspectEngramArtifactFormat(at url: URL) -> (precisionTag: String?, isRowInterleaved: Bool) {
        if let fh = try? FileHandle(forReadingFrom: url) {
            defer { try? fh.close() }
            if let header = try? fh.read(upToCount: 64), header.count == 64 {
                let magic = Data(header.prefix(8))
                let isMiv0 = (magic == Data("MIV00001".utf8))
                let isMiv2 = (magic == Data("MIV2\0\0\0\0".utf8))
                let isLegacy = (magic == Data("OMLXM5\0\0".utf8))
                if isMiv0 || isMiv2 || isLegacy {
                    func readLE64(_ offset: Int) -> UInt64 {
                        var value: UInt64 = 0
                        for i in 0..<8 {
                            value |= UInt64(header[offset + i]) << UInt64(i * 8)
                        }
                        return value
                    }
                    let manifestOffset = readLE64(16)
                    let manifestBytes = readLE64(24)
                    if manifestOffset == 64 && manifestBytes > 0 && manifestBytes <= 4 * 1024 * 1024 {
                        if (try? fh.seek(toOffset: manifestOffset)) != nil,
                           let manifestData = try? fh.read(upToCount: Int(manifestBytes)),
                           manifestData.count == Int(manifestBytes),
                           let json = try? JSONSerialization.jsonObject(with: manifestData) as? [String: Any],
                           let objects = json["objects"] as? [[String: Any]] {
                            for obj in objects {
                                guard let fmt = obj["format"] as? String else { continue }
                                switch fmt {
                                case "oq_affine_q6_g32_bf16_row_v1":
                                    return ("Q6", true)
                                case "oq_affine_q4_g32_bf16_row_v1":
                                    return ("Q4", true)
                                case "fp8_e4m3_ue8m0_g32_row_v1":
                                    return ("FP8", true)
                                case "oq_affine_q4_g32_bf16_v1":
                                    return ("Q4", false)
                                case "oq_affine_q8_g32_bf16_v1":
                                    return ("Q8", false)
                                default:
                                    continue
                                }
                            }
                        }
                    }
                }
            }
        }
        let lower = url.lastPathComponent.lowercased()
        if lower.contains("_q6") || lower.contains("-q6") { return ("Q6", false) }
        if lower.contains("_q4") || lower.contains("-q4") { return ("Q4", false) }
        if lower.contains("_fp8") || lower.contains("-fp8") { return ("FP8", false) }
        if lower.contains("_q8") || lower.contains("-q8") { return ("Q8", false) }
        return (nil, false)
    }

    nonisolated static func isDraftModel(_ item: MIVLibraryModel, meta: MIVModelMetadata) -> Bool {
        if meta.isDraft || meta.modelType == "draft" { return true }
        let dirName = URL(fileURLWithPath: item.directory).lastPathComponent.lowercased()
        let titleLower = item.title.lowercased()
        let isMuseAssistant = (dirName.contains("muse-glimmer") || dirName.contains("muse_glimmer") || dirName.contains("museglimmer"))
            && (dirName.hasSuffix("-assistant") || dirName.hasSuffix("_assistant"))
            || (titleLower.contains("muse-glimmer") || titleLower.contains("muse_glimmer") || titleLower.contains("museglimmer"))
            && (titleLower.hasSuffix("-assistant") || titleLower.hasSuffix("_assistant"))
        return isMuseAssistant
            || titleLower.contains("dflash")
            || dirName.contains("dflash")
            || meta.weightFormat.lowercased().contains("dflash")
    }

    nonisolated static func isBF16Model(_ item: MIVLibraryModel, meta: MIVModelMetadata) -> Bool {
        if isDraftModel(item, meta: meta) { return false }
        let fmt = meta.weightFormat.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
        if fmt == "BF16" { return true }
        let isQuantized = fmt.contains("MIVFP4")
            || fmt.contains("MXFP4")
            || fmt.contains("NVFP4")
            || fmt.contains("FP8")
            || fmt.hasPrefix("OQ")
            || fmt.contains("AWQ")
            || fmt.contains("GPTQ")
            || fmt.contains("GGUF")
        if isQuantized { return false }
        let dirName = URL(fileURLWithPath: item.directory).lastPathComponent.lowercased()
        return dirName.contains("bf16") || item.title.lowercased().contains("bf16")
    }

    nonisolated static func partitionLibraryRows(
        _ rows: [MIVLibraryModel],
        metadata: (MIVLibraryModel) -> MIVModelMetadata
    ) -> MIVModelLibraryPartition {
        var mainModels: [MIVLibraryModel] = []
        var draftModels: [MIVLibraryModel] = []
        var hiddenBF16Count = 0
        for item in rows {
            let meta = metadata(item)
            if isDraftModel(item, meta: meta) {
                draftModels.append(item)
            } else if isBF16Model(item, meta: meta) {
                hiddenBF16Count += 1
            } else {
                mainModels.append(item)
            }
        }
        return MIVModelLibraryPartition(
            mainModels: mainModels,
            draftModels: draftModels,
            hiddenBF16Count: hiddenBF16Count
        )
    }

    func partitionedLibraryRows() -> MIVModelLibraryPartition {
        Self.partitionLibraryRows(libraryRows) { metadata(for: $0) }
    }

    var discoveredDraftModels: [MIVLibraryModel] {
        libraryRows.filter { item in
            Self.isDraftModel(item, meta: metadata(for: item))
        }
    }

    func preferredCompanionDraftDir(for model: MIVLibraryModel) -> String? {
        let dirName = URL(fileURLWithPath: model.directory).lastPathComponent
        let hint = dirName.isEmpty ? model.apiID : dirName
        let candidates = discoveredDraftModels
            .filter { $0.directory != model.directory }
            .map { ($0.title, $0.directory) }
        return MIVModelPreset.preferredDraftDirectory(forModelName: hint, candidates: candidates)
    }

    func preferredQwen4CompanionDraftDirs(for model: MIVLibraryModel) -> (v1: String?, v2: String?) {
        let dirName = URL(fileURLWithPath: model.directory).lastPathComponent
        let hint = dirName.isEmpty ? model.apiID : dirName
        let candidates = discoveredDraftModels
            .filter { $0.directory != model.directory }
            .map { ($0.title, $0.directory) }
        return MIVModelPreset.preferredQwen4DraftDirectories(forModelName: hint, candidates: candidates)
    }

    func resolvedOverlay(for model: MIVLibraryModel) throws -> [String: Any] {
        let meta = metadata(for: model)
        let preferred = preferredCompanionDraftDir(for: model)
        let q4Pair = preferredQwen4CompanionDraftDirs(for: model)
        return try model
            .resolvingCompanionDraft(preferredDraftDir: preferred,
                                     preferredV1DraftDir: q4Pair.v1,
                                     preferredV2DraftDir: q4Pair.v2,
                                     isDraft: meta.isDraft)
            .overlay()
    }

    nonisolated static func directoryExistsOnDisk(_ path: String) -> Bool {
        var isDir: ObjCBool = false
        return !path.isEmpty && FileManager.default.fileExists(atPath: path, isDirectory: &isDir) && isDir.boolValue
    }

    @discardableResult
    func disableMissingStartupModels(
        directoryExists: (String) -> Bool = CoreService.directoryExistsOnDisk
    ) -> [MIVLibraryModel] {
        var skipped: [MIVLibraryModel] = []
        var updated = modelLibrary
        for idx in updated.indices where updated[idx].enabled == true {
            let dir = updated[idx].directory
            if dir.isEmpty || !directoryExists(dir) {
                skipped.append(updated[idx])
                updated[idx].enabled = false
            }
        }
        guard !skipped.isEmpty else { return [] }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        if let data = try? encoder.encode(updated), defaults.data(forKey: "modelLibrary") != data {
            defaults.set(data, forKey: "modelLibrary")
        }
        modelLibrary = updated
        return skipped
    }

    func writeModelOverlay(
        directoryExists: (String) -> Bool = CoreService.directoryExistsOnDisk
    ) throws -> URL? {
        guard !modelLibrary.isEmpty || !globalGeneration.isEmpty else { return nil }
        var sanitizedDefaults = globalGeneration
        sanitizedDefaults.removeValue(forKey: "temperature")
        MIVPhaseTemperature.migrateLegacyRoutes(in: &sanitizedDefaults)
        let modelRecords: [[String: Any]] = try modelLibrary.map { entry in
            var record = try resolvedOverlay(for: entry)
            if entry.enabled == true && (entry.directory.isEmpty || !directoryExists(entry.directory)) {
                record["enabled"] = false
            }
            return record
        }
        let contents: [String: Any] = ["models": modelRecords,
            "defaults": try ModelField.typed(sanitizedDefaults, fields: ModelField.generationAll)]
        let data = try JSONSerialization.data(withJSONObject: contents, options: [.sortedKeys])
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("MIV-models-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        let file = directory.appendingPathComponent("models.json")
        do { try data.write(to: file, options: .atomic) }
        catch { try? FileManager.default.removeItem(at: directory); throw error }
        return file
    }
}

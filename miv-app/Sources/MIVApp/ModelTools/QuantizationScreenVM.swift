import SwiftUI

@MainActor
@Observable
final class QuantizationScreenVM {
    // Form state (MIVFP4 Quantize / Transcode / DFlash2 card)
    var selectedModelPath: String = ""
    var sensitivityModelPath: String = ""
    /// Target format: "mivfp4e", "mivt25e" (256 GiB tier <= 205 GB), or "mivfp4".
    var quantTarget: String = "mivfp4e"
    /// DeepSeek-V4.1 Engram precision mode: "fp8" (0-ULP default) or "q6" (-40 GB SSD).
    var engramFormat: String = "fp8"
    /// Resume MIVT quantization from existing `.mivt_resume` staging directory.
    var mivtResume: Bool = false
    /// Explicit encoder rotation toggles (both ON by default).
    var mivfp4ClosedLoop: Bool = true
    var mivfp4Fwht64: Bool = true
    /// Companion DFlash2 path (auto-detected or manually picked; empty = none).
    var companionDFlash2Path: String = ""
    /// Companion or standalone DFlash2 precision tier: "q8" (recommended), "mivfp4", or "bf16".
    var dflash2Quant: String = "q8"

    // Pack card state (file browser / index -> target .miv container format)
    var packModelPath: String = ""
    /// "nax_pretile", "standard", or "mivfp4_transcode"
    var packTarget: String = "nax_pretile"
    /// Standalone DFlash2 precision tier in the packing card: "q8" (recommended), "mivfp4", or "bf16".
    var packDFlash2Quant: String = "q8"
    private(set) var isStartingPack: Bool = false
    private(set) var isQuickRepacking: Bool = false

    // Inspected capability for arbitrarily browsed folders (outside Server → Model Directories)
    var inspectedCapabilities: [String: MIVModelCapabilityDTO] = [:]

    var mivfp4Tier: String {
        if isSelectedTranscode { return "transcode" }
        if isSelectedDFlash2 { return "dflash2_\(dflash2Quant)" }
        if quantTarget == "mivt25e" { return "mivt25e" }
        return quantTarget == "mivfp4" ? "mivfp4" : "mivfp4e"
    }
    var isSelectedDeepSeekV41: Bool {
        if inspectedCapabilities[selectedModelPath]?.isDeepseekV41 == true {
            return true
        }
        if mivfp4Estimate?.isDeepseekV41 == true {
            return true
        }
        return selectedModelPath.localizedCaseInsensitiveContains("deepseek-v4")
            || selectedModelPath.localizedCaseInsensitiveContains("deepseek_v4")
    }
    var isTargetMIVFP4: Bool { true }

    // Server state
    private(set) var models: [OQModelInfo] = []
    private(set) var allModels: [OQModelInfo] = []
    private(set) var modelsLoaded: Bool = false
    private(set) var tasks: [OQTaskDTO] = []
    private(set) var estimate: OQEstimateResponse?
    private(set) var mivfp4Estimate: MIVFP4EstimateResponse?
    private(set) var packEstimate: MIVFP4EstimateResponse?

    // Upload state — covers the sheet + the Upload Tasks section. The token
    // is hydrated from Keychain on `start()` and re-written after a
    // successful `validateHFUploadToken` round-trip. We hold it in plain
    // memory while the screen is mounted so the sheet's SecureField stays
    // bound; it never gets persisted anywhere except the ModelToolsKeychain.
    var uploadTasks: [HFUploadTaskDTO] = []
    var uploadTarget: OQTaskDTO?
    var uploadCandidateModels: [HFUploadModelInfo] = []
    var uploadToken: String = ""
    var uploadValidatedUsername: String?
    var uploadOrgs: [HFOrgInfo] = []
    var uploadNamespace: String = ""
    var isValidatingToken: Bool = false
    var lastUploadError: String?

    // UI state
    private(set) var isStarting: Bool = false
    private(set) var isStartingMivfp4: Bool = false
    var lastError: String?
    var lastSuccess: String?

    @ObservationIgnored
    private var client: ModelToolsClient?
    @ObservationIgnored
    private var pollTask: Task<Void, Never>?
    @ObservationIgnored
    private var estimateDebounceTask: Task<Void, Never>?
    @ObservationIgnored
    private var mivfp4EstimateDebounceTask: Task<Void, Never>?
    @ObservationIgnored
    private var packEstimateDebounceTask: Task<Void, Never>?
    @ObservationIgnored
    private var successClearTask: Task<Void, Never>?

    // Settings (no Codable persistence — form lives only while screen is open).
    private static let groupSize = 64

    // MARK: Derived

    /// Unified conversion model list sorted by detected path:
    /// full-precision/FP8 -> MXFP4/NVFP4 -> DFlash2 -> oQ (all routable via source detection).
    var selectableSourceModels: [OQModelInfo] {
        var seen = Set<String>()
        var combined: [OQModelInfo] = []
        for item in models + allModels where !seen.contains(item.path) {
            seen.insert(item.path)
            combined.append(item)
        }
        return combined.sorted { lhs, rhs in
            let lr = Self.sourceSortRank(lhs.mivfp4SourceKind)
            let rr = Self.sourceSortRank(rhs.mivfp4SourceKind)
            if lr != rr { return lr < rr }
            return (lhs.sourceRepoId ?? lhs.name).localizedCaseInsensitiveCompare(rhs.sourceRepoId ?? rhs.name) == .orderedAscending
        }
    }

    private static func sourceSortRank(_ kind: String?) -> Int {
        switch kind {
        case "full_precision": return 0
        case "fp8": return 1
        case "mxfp4", "nvfp4", "mxfp4_fp8", "nvfp4_fp8": return 2
        case "dflash2", "dflash2_bf16": return 3
        case "oq_affine": return 4
        default: return 5
        }
    }

    /// Count of directly quantizable (BF16/FP16/FP8) models in the index.
    var quantizableSourceCount: Int {
        selectableSourceModels.filter { ["full_precision", "fp8"].contains($0.mivfp4SourceKind ?? "") }.count
    }

    /// Indexed DFlash2 draft models available as companion or standalone sources.
    var dflash2Candidates: [OQModelInfo] {
        selectableSourceModels.filter {
            let k = $0.mivfp4SourceKind ?? ""
            return k == "dflash2" || k == "dflash2_bf16"
        }
    }

    /// Models eligible for .miv packing or MXFP4/NVFP4 lossless transcode.
    var packableModels: [OQModelInfo] {
        var seen = Set<String>()
        var result: [OQModelInfo] = []
        for item in allModels + models where !seen.contains(item.path) {
            seen.insert(item.path)
            result.append(item)
        }
        return result
    }

    var selectedPackInfo: OQModelInfo? {
        packableModels.first(where: { $0.path == packModelPath })
    }

    var selectedPackSourceKind: String {
        if let cap = inspectedCapabilities[packModelPath], !cap.sourceKind.isEmpty {
            return cap.sourceKind
        }
        return selectedPackInfo?.mivfp4SourceKind ?? ""
    }

    var isPackDFlash2: Bool {
        if let cap = inspectedCapabilities[packModelPath], cap.isDraft {
            return true
        }
        return selectedPackSourceKind == "dflash2" || selectedPackSourceKind == "dflash2_bf16"
    }

    var packSupportsTranscode: Bool {
        ["mxfp4", "nvfp4", "mxfp4_fp8", "nvfp4_fp8"].contains(selectedPackSourceKind)
    }

    var packMemoryText: String {
        packEstimate?.memoryStreamingFormatted ?? ""
    }

    var packBpwText: String {
        guard let est = packEstimate else { return "" }
        return String(format: "%.2f", est.effectiveBpw)
    }

    var packOutputSizeText: String {
        packEstimate?.outputSizeFormatted ?? ""
    }

    var canStartPack: Bool {
        guard !packModelPath.isEmpty, !isStartingPack else { return false }
        if packTarget == "mivfp4_transcode" { return packSupportsTranscode }
        return true
    }

    var canStartSelectedQuant: Bool {
        guard !selectedModelPath.isEmpty, !isStarting, !isStartingMivfp4, !isQuickRepacking else { return false }
        return mivfp4CanStart
    }

    var unifiedMemoryText: String {
        mivfp4Estimate?.memoryStreamingFormatted ?? ""
    }

    var unifiedBpwText: String {
        guard let est = mivfp4Estimate else { return "" }
        return String(format: "%.2f", est.effectiveBpw)
    }

    var unifiedOutputSizeText: String {
        mivfp4Estimate?.outputSizeFormatted ?? ""
    }

    var selectedSourceInfo: OQModelInfo? {
        models.first(where: { $0.path == selectedModelPath })
            ?? allModels.first(where: { $0.path == selectedModelPath })
    }

    var selectedMivfp4SourceKind: String {
        if let cap = inspectedCapabilities[selectedModelPath], !cap.sourceKind.isEmpty {
            return cap.sourceKind
        }
        if let kind = selectedSourceInfo?.mivfp4SourceKind, !kind.isEmpty {
            return kind
        }
        return selectedModelPath.isEmpty ? "" : "full_precision"
    }

    var mivfp4IsOQAffineBlocked: Bool {
        selectedMivfp4SourceKind == "oq_affine"
    }

    var isSelectedTranscode: Bool {
        ["mxfp4", "nvfp4", "mxfp4_fp8", "nvfp4_fp8"].contains(selectedMivfp4SourceKind)
    }

    var isSelectedDFlash2: Bool {
        if let cap = inspectedCapabilities[selectedModelPath], cap.isDraft {
            return true
        }
        return selectedMivfp4SourceKind == "dflash2" || selectedMivfp4SourceKind == "dflash2_bf16"
    }

    var isSelectedQuantizableMain: Bool {
        let kind = selectedMivfp4SourceKind
        if let cap = inspectedCapabilities[selectedModelPath], cap.isDraft {
            return false
        }
        return kind == "full_precision" || kind == "fp8"
    }

    var hasCompanionDFlash2: Bool {
        isSelectedQuantizableMain && !companionDFlash2Path.isEmpty
    }

    var mivfp4CanStart: Bool {
        guard !selectedModelPath.isEmpty, !isStartingMivfp4, !isQuickRepacking, !mivfp4IsOQAffineBlocked else {
            return false
        }
        if isSelectedTranscode || isSelectedDFlash2 {
            return true
        }
        let kind = selectedMivfp4SourceKind
        if let cap = inspectedCapabilities[selectedModelPath] {
            return cap.canQuantize || kind == "full_precision" || kind == "fp8"
        }
        return kind == "full_precision" || kind == "fp8"
    }

    var mivfp4SummaryText: String {
        guard let est = mivfp4Estimate else { return "" }
        let mem = est.memoryStreamingFormatted.map { " · ~\($0)" } ?? ""
        return String(format: "%.2f bpw · ~%@%@", est.effectiveBpw, est.outputSizeFormatted, mem)
    }

    var sensitivityCandidates: [OQModelInfo] {
        guard let source = selectedSourceInfo,
              ["full_precision", "fp8"].contains(selectedMivfp4SourceKind)
        else { return [] }
        return allModels.filter { m in
            m.path != selectedModelPath
            && m.isQuantized
            && m.modelType == source.modelType
        }
    }

    func inspectExternalFolder(path: String, client: ModelToolsClient) {
        guard !path.isEmpty else { return }
        Task { [weak self] in
            guard let resp = try? await client.inspectMIVModels(paths: [path]),
                  let cap = resp.models[path] else { return }
            await MainActor.run {
                guard let self else { return }
                self.inspectedCapabilities[path] = cap
                if self.selectedModelPath == path {
                    self.scheduleMivfp4EstimateRefresh(client: client)
                }
                if self.packModelPath == path {
                    self.handlePackSelectionChanged(client: client)
                }
            }
        }
    }

    // MARK: Lifecycle

    func start(client: ModelToolsClient) async {
        self.client = client
        // Hydrate the HF token from ModelToolsKeychain. Silent on miss — the sheet
        // shows an empty SecureField and the user can paste a new token.
        if let stored = ModelToolsKeychain.read(), !stored.isEmpty {
            self.uploadToken = stored
        }
        await loadModels()
        await loadUploadCandidates()
        await loadTasks()
        await loadUploadTasks()
        startPollingIfNeeded()
    }

    func stop() {
        pollTask?.cancel(); pollTask = nil
        estimateDebounceTask?.cancel(); estimateDebounceTask = nil
        mivfp4EstimateDebounceTask?.cancel(); mivfp4EstimateDebounceTask = nil
        packEstimateDebounceTask?.cancel(); packEstimateDebounceTask = nil
        successClearTask?.cancel(); successClearTask = nil
    }

    func handleSourceSelectionChanged(client: ModelToolsClient) {
        sensitivityModelPath = ""
        companionDFlash2Path = selectedSourceInfo?.dflash2CompanionPath ?? ""
        if selectedSourceInfo?.mivfp4RecommendedTier == "mivt25e" || isSelectedDeepSeekV41 {
            quantTarget = "mivt25e"
        } else if quantTarget == "mivt25e" {
            quantTarget = "mivfp4e"
        }
        if !selectedModelPath.isEmpty && selectedSourceInfo == nil {
            inspectExternalFolder(path: selectedModelPath, client: client)
        }
        scheduleMivfp4EstimateRefresh(client: client)
    }

    func handleQuantTargetChanged(client: ModelToolsClient) {
        scheduleMivfp4EstimateRefresh(client: client)
    }

    func handlePackSelectionChanged(client: ModelToolsClient? = nil) {
        if !packModelPath.isEmpty, let client, selectedPackInfo == nil, inspectedCapabilities[packModelPath] == nil {
            inspectExternalFolder(path: packModelPath, client: client)
        }
        if packSupportsTranscode {
            packTarget = "mivfp4_transcode"
        } else if packTarget == "mivfp4_transcode" {
            packTarget = "nax_pretile"
        }
        if let client {
            schedulePackEstimateRefresh(client: client)
        }
    }

    func schedulePackEstimateRefresh(client: ModelToolsClient) {
        packEstimateDebounceTask?.cancel()
        packEstimate = nil
        guard !packModelPath.isEmpty, (isPackDFlash2 || packTarget == "mivfp4_transcode") else { return }
        let path = packModelPath
        let tier = isPackDFlash2 ? "dflash2_\(packDFlash2Quant)" : "transcode"
        let dfq = packDFlash2Quant
        packEstimateDebounceTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(250))
            if Task.isCancelled { return }
            do {
                let est = try await client.estimateMIVFP4(
                    modelPath: path,
                    tier: tier,
                    closedLoop: false,
                    preserveMtp: false,
                    sensitivityModelPath: "",
                    dflash2Quant: dfq
                )
                guard let self, !Task.isCancelled, self.packModelPath == path else { return }
                self.packEstimate = est
            } catch {
                // Silent fallback while debouncing.
            }
        }
    }

    func startSelectedQuantization(client: ModelToolsClient) {
        startMivfp4Quantization(client: client)
    }

    /// Direct 1-click native NAX repack for oQ checkpoints selected in the conversion card.
    func startQuickRepackFromSource(client: ModelToolsClient) {
        guard !selectedModelPath.isEmpty, !isQuickRepacking, !isStartingPack else { return }
        isQuickRepacking = true
        lastError = nil
        lastSuccess = nil
        let sourceInfo = selectedSourceInfo
        let displayName = sourceInfo?.name ?? URL(fileURLWithPath: selectedModelPath).lastPathComponent
        let body = MIVPackStartRequest(modelPath: selectedModelPath, targetFormat: "nax_pretile")
        let targetLabel = String(localized: "quant.pack.option.nax_short", defaultValue: "Native .miv v2 (NAX)")
        Task { [weak self] in
            defer { Task { @MainActor [weak self] in self?.isQuickRepacking = false } }
            do {
                let resp = try await client.startMIVPack(body)
                await MainActor.run {
                    guard let self else { return }
                    if resp.success {
                        self.lastSuccess = String(localized: "quant.pack.success.started",
                                                  defaultValue: "Packing started: \(displayName) → \(targetLabel)")
                        self.scheduleSuccessClear()
                    } else {
                        self.lastError = String(localized: "quant.error.server_refused", defaultValue: "Server refused the request")
                    }
                }
                await self?.loadTasks()
                self?.startPollingIfNeeded()
            } catch {
                await MainActor.run {
                    self?.lastError = String(localized: "quant.error.start_failed", defaultValue: "Failed to start: \(error)")
                }
            }
        }
    }

    func startPacking(client: ModelToolsClient) {
        guard canStartPack else { return }
        isStartingPack = true
        lastError = nil
        lastSuccess = nil
        let sourceInfo = selectedPackInfo
        let body = MIVPackStartRequest(
            modelPath: packModelPath,
            targetFormat: packTarget,
            dflash2Quant: isPackDFlash2 ? packDFlash2Quant : nil
        )
        let displayName = sourceInfo?.name ?? URL(fileURLWithPath: packModelPath).lastPathComponent
        let targetLabel: String
        if isPackDFlash2 {
            targetLabel = "DFlash2 \(packDFlash2Quant.uppercased()) (.miv)"
        } else {
            switch packTarget {
            case "mivfp4_transcode":
                targetLabel = String(localized: "quant.pack.option.transcode_short", defaultValue: "MIVFP4 Lossless Transcode (.miv)")
            case "standard":
                targetLabel = String(localized: "quant.pack.option.standard_short", defaultValue: "Standard .miv v2")
            default:
                targetLabel = String(localized: "quant.pack.option.nax_short", defaultValue: "Native .miv v2 (NAX)")
            }
        }
        Task { [weak self] in
            defer { Task { @MainActor [weak self] in self?.isStartingPack = false } }
            do {
                let resp = try await client.startMIVPack(body)
                await MainActor.run {
                    guard let self else { return }
                    if resp.success {
                        self.lastSuccess = String(localized: "quant.pack.success.started",
                                                  defaultValue: "Packing started: \(displayName) → \(targetLabel)")
                        self.scheduleSuccessClear()
                    } else {
                        self.lastError = String(localized: "quant.error.server_refused", defaultValue: "Server refused the request")
                    }
                }
                await self?.loadTasks()
                self?.startPollingIfNeeded()
            } catch {
                await MainActor.run {
                    self?.lastError = String(localized: "quant.error.start_failed", defaultValue: "Failed to start: \(error)")
                }
            }
        }
    }

    // MARK: Loaders

    private func loadModels() async {
        guard let client else { return }
        do {
            let resp = try await client.listOQModels()
            self.models = resp.models
            self.allModels = resp.allModels
            self.modelsLoaded = true
        } catch {
            self.modelsLoaded = true
            self.lastError = String(localized: "quant.error.load_models",
                                    defaultValue: "Failed to load models: \(error)",
                                    comment: "Banner error message when listing OQ models fails. Placeholder is the underlying error")
        }
    }

    private func loadTasks() async {
        guard let client else { return }
        do {
            let resp = try await client.listOQTasks()
            // If a task just transitioned from active → completed, refresh
            // the model list (so the new quantized model shows up as a
            // sensitivity candidate) and the upload candidate list (so the
            // README picker can copy from it). No manual reload required.
            let hadActive = self.tasks.contains(where: { $0.isActive })
            let hasActiveNow = resp.tasks.contains(where: { $0.isActive })
            self.tasks = resp.tasks
            if hadActive && !hasActiveNow {
                await loadModels()
                await loadUploadCandidates()
            }
        } catch {
            // Polling failure is expected during server restarts — don't
            // clobber the user-facing banner with transient errors.
        }
    }

    /// Loads local oQ models that can serve as a README source when the user
    /// picks "Copy from <model>" in the upload sheet. Filtered to oQ output
    /// (matching the HTML panel's `oq_models` slot) so the dropdown stays
    /// short.
    func loadUploadCandidates() async {
        guard let client else { return }
        do {
            let resp = try await client.listHFUploadModels()
            self.uploadCandidateModels = resp.oqModels
        } catch {
            // Soft-fail — the auto-generate path still works without
            // candidates, so we don't block the sheet on this.
        }
    }

    private func loadUploadTasks() async {
        guard let client else { return }
        do {
            let resp = try await client.listHFUploadTasks()
            self.uploadTasks = resp.tasks
        } catch {
            // Polling failure: stay quiet (same rationale as loadTasks).
        }
    }

    // MARK: Polling

    private func startPollingIfNeeded() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let hasActive = await MainActor.run {
                    self.tasks.contains(where: { $0.isActive })
                    || self.uploadTasks.contains(where: { $0.isActive })
                }
                if hasActive {
                    try? await Task.sleep(for: .seconds(2))
                    if Task.isCancelled { return }
                    await self.loadTasks()
                    await self.loadUploadTasks()
                } else {
                    // Idle poll cadence — 6 s while no work is queued.
                    try? await Task.sleep(for: .seconds(6))
                    if Task.isCancelled { return }
                    await self.loadTasks()
                    await self.loadUploadTasks()
                }
            }
        }
    }

    func scheduleMivfp4EstimateRefresh(client: ModelToolsClient) {
        mivfp4EstimateDebounceTask?.cancel()
        mivfp4Estimate = nil
        guard mivfp4CanStart else { return }
        let path = selectedModelPath
        let tier = mivfp4Tier
        let closedLoop = isSelectedQuantizableMain ? mivfp4ClosedLoop : false
        let sens = isSelectedQuantizableMain ? sensitivityModelPath : ""
        let dfq = dflash2Quant
        let egf = engramFormat
        let res = mivtResume
        mivfp4EstimateDebounceTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(250))
            if Task.isCancelled { return }
            do {
                let est = try await client.estimateMIVFP4(
                    modelPath: path,
                    tier: tier,
                    closedLoop: closedLoop,
                    preserveMtp: false,
                    sensitivityModelPath: sens,
                    dflash2Quant: dfq,
                    engramFormat: egf,
                    resume: res
                )
                guard let self, !Task.isCancelled, self.selectedModelPath == path else { return }
                self.mivfp4Estimate = est
            } catch {
                // Silent fallback while debouncing.
            }
        }
    }

    // MARK: Actions

    func startMivfp4Quantization(client: ModelToolsClient) {
        guard mivfp4CanStart else { return }
        isStartingMivfp4 = true
        lastError = nil
        lastSuccess = nil
        let sourceInfo = selectedSourceInfo
        let effClosedLoop = isSelectedQuantizableMain ? mivfp4ClosedLoop : false
        let effFwht64 = isSelectedQuantizableMain ? mivfp4Fwht64 : false
        let effCompanion = isSelectedQuantizableMain
            ? (companionDFlash2Path.isEmpty ? "none" : companionDFlash2Path)
            : ""
        let body = MIVFP4StartRequest(
            modelPath: selectedModelPath,
            tier: mivfp4Tier,
            closedLoop: effClosedLoop,
            fwht64: effFwht64,
            preserveMtp: false,
            sensitivityModelPath: isSelectedQuantizableMain ? sensitivityModelPath : "",
            dflash2ModelPath: effCompanion,
            dflash2Quant: dflash2Quant,
            engramFormat: (quantTarget == "mivt25e" || isSelectedDeepSeekV41) ? engramFormat : nil,
            resume: (quantTarget == "mivt25e" || isSelectedDeepSeekV41) ? mivtResume : nil
        )
        let displayName = sourceInfo?.name ?? URL(fileURLWithPath: selectedModelPath).lastPathComponent
        let tierLabel: String
        if isSelectedTranscode {
            tierLabel = "MIVFP4e (Transcode)"
        } else if isSelectedDFlash2 {
            tierLabel = "DFlash2 \(dflash2Quant.uppercased())"
        } else {
            tierLabel = mivfp4Tier.uppercased()
        }
        Task { [weak self] in
            defer { Task { @MainActor [weak self] in self?.isStartingMivfp4 = false } }
            do {
                let resp = try await client.startMIVFP4Quantization(body)
                await MainActor.run {
                    guard let self else { return }
                    if resp.success {
                        self.lastSuccess = String(localized: "quant.success.started",
                                                  defaultValue: "Quantization started: \(displayName) → \(tierLabel)")
                        self.scheduleSuccessClear()
                    } else {
                        self.lastError = String(localized: "quant.error.server_refused",
                                                defaultValue: "Server refused the request",
                                                comment: "Banner error when the server returned success=false for a quant start")
                    }
                }
                await self?.loadTasks()
                self?.startPollingIfNeeded()
            } catch {
                await MainActor.run {
                    self?.lastError = String(localized: "quant.error.start_failed",
                                             defaultValue: "Failed to start: \(error)",
                                             comment: "Banner error when starting a quant job throws. Placeholder is the underlying error")
                }
            }
        }
    }

    func cancelTask(taskId: String, client: ModelToolsClient) {
        Task { [weak self] in
            do {
                _ = try await client.cancelOQTask(taskId: taskId)
                await self?.loadTasks()
            } catch {
                await MainActor.run {
                    self?.lastError = String(localized: "quant.error.cancel_failed",
                                             defaultValue: "Cancel failed: \(error)",
                                             comment: "Banner error when cancelling a quant task throws. Placeholder is the underlying error")
                }
            }
        }
    }

    func removeTask(taskId: String, client: ModelToolsClient) {
        Task { [weak self] in
            do {
                _ = try await client.removeOQTask(taskId: taskId)
                await self?.loadTasks()
            } catch {
                await MainActor.run {
                    self?.lastError = String(localized: "quant.error.remove_failed",
                                             defaultValue: "Remove failed: \(error)",
                                             comment: "Banner error when removing a quant task throws. Placeholder is the underlying error")
                }
            }
        }
    }

    private func scheduleSuccessClear() {
        successClearTask?.cancel()
        successClearTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(5))
            if Task.isCancelled { return }
            await MainActor.run { self?.lastSuccess = nil }
        }
    }

    // MARK: Upload actions

    /// Validates the current `uploadToken` against `/api/upload/validate-token`.
    /// On success the token is persisted to the Keychain so the next session
    /// skips this round-trip, and the namespace defaults to the returned
    /// username (with orgs available via the Popup in the sheet).
    func validateUploadToken(client: ModelToolsClient) async {
        let token = uploadToken.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !token.isEmpty else {
            lastUploadError = String(localized: "quant.upload.error.empty_token",
                                     defaultValue: "Token is empty",
                                     comment: "Validation error when the HF token field is empty before validation")
            return
        }
        isValidatingToken = true
        lastUploadError = nil
        defer { isValidatingToken = false }
        do {
            let resp = try await client.validateHFUploadToken(hfToken: token)
            self.uploadValidatedUsername = resp.username
            self.uploadOrgs = resp.orgs
            self.uploadNamespace = resp.username
            ModelToolsKeychain.write(token)
        } catch {
            self.uploadValidatedUsername = nil
            self.uploadOrgs = []
            self.uploadNamespace = ""
            self.lastUploadError = String(localized: "quant.upload.error.validate_failed",
                                          defaultValue: "Validate failed: \(error.localizedDescription)",
                                          comment: "Error message when HF token validation throws. Placeholder is the underlying error description")
        }
    }

    /// Submits a configured upload job. The caller (the sheet) clears
    /// `uploadTarget` on success; on failure we surface the message via
    /// `lastUploadError` and leave the sheet open so the user can correct
    /// the body and retry without losing their inputs.
    func startUpload(body: HFUploadStartRequest, client: ModelToolsClient) async {
        lastUploadError = nil
        do {
            let resp = try await client.startHFUpload(body)
            if resp.success == false {
                lastUploadError = String(localized: "quant.upload.error.server_refused",
                                         defaultValue: "Server refused the request",
                                         comment: "Error when the server returned success=false for an upload start")
            }
            await loadUploadTasks()
            // Make sure the polling loop picks up the new active task even
            // if nothing else was running before this submission.
            startPollingIfNeeded()
        } catch {
            lastUploadError = String(localized: "quant.upload.error.start_failed",
                                     defaultValue: "Upload failed: \(error.localizedDescription)",
                                     comment: "Error when an upload start request throws. Placeholder is the underlying error description")
        }
    }

    func cancelUpload(taskId: String, client: ModelToolsClient) {
        Task { [weak self] in
            do {
                _ = try await client.cancelHFUploadTask(taskId: taskId)
                await self?.loadUploadTasks()
            } catch {
                await MainActor.run {
                    self?.lastUploadError = String(localized: "quant.upload.error.cancel_failed",
                                                   defaultValue: "Cancel failed: \(error)",
                                                   comment: "Error when cancelling an upload task throws. Placeholder is the underlying error")
                }
            }
        }
    }

    func removeUpload(taskId: String, client: ModelToolsClient) {
        Task { [weak self] in
            do {
                _ = try await client.removeHFUploadTask(taskId: taskId)
                await self?.loadUploadTasks()
            } catch {
                await MainActor.run {
                    self?.lastUploadError = String(localized: "quant.upload.error.remove_failed",
                                                   defaultValue: "Remove failed: \(error)",
                                                   comment: "Error when removing an upload task throws. Placeholder is the underlying error")
                }
            }
        }
    }

}

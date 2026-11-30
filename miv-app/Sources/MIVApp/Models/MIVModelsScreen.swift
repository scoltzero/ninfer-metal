import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct MIVModelsScreen: View {
    @ObservedObject var service: CoreService
    @EnvironmentObject private var navigation: NavigationState
    @Environment(\.omlxTheme) private var theme

    @State private var selected: MIVLibraryModel?
    @State private var initialModelPage = ModelPage.overview
    @State private var inspectedID: String?
    @State private var pendingDelete: MIVLibraryModel?
    @State private var deletingID: String?
    @State private var isRefreshingLibrary = false
    @State private var notice: String?

    private var managed: Bool { service.settings.mode == .managed }

    private var totalActiveFootprint: Int64 {
        service.models.reduce(0) { sum, m in
            if let mem = m.residentMemoryBytes { return sum + Int64(mem) }
            if let local = service.libraryRows.first(where: { $0.apiID == m.id }) {
                return sum + service.metadata(for: local).sizeBytes
            }
            return sum
        }
    }

    private var totalLibraryDiskBytes: Int64 {
        service.libraryRows.reduce(0) { $0 + service.metadata(for: $1).sizeBytes }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if let model = selected, managed {
                MIVModelSettings(service: service, initial: model, initialPage: initialModelPage) {
                    selected = nil
                    initialModelPage = .overview
                }
                    .id(model.id)
            } else if let id = inspectedID {
                inspectedModelView(id: id)
            } else {
                // MARK: Active Models (1:1 oMLX)
                SectionHeader(
                    String(localized: "models.active.title", defaultValue: "Active Models"),
                    subtitle: String(localized: "models.active.subtitle",
                                     defaultValue: "\(service.models.count) loaded · \(formatBytes(totalActiveFootprint))")
                )
                ListGroup {
                    if service.models.isEmpty {
                        FreeRow(isLast: true) {
                            Text(service.modelsError ?? String(localized: "models.active.empty", defaultValue: "No models loaded"))
                                .font(.omlxText(DesignTokens.FontSize.callout))
                                .foregroundStyle(theme.textTertiary)
                                .frame(maxWidth: .infinity, alignment: .center)
                                .padding(.vertical, 14)
                        }
                    } else {
                        ForEach(Array(service.models.enumerated()), id: \.element.id) { idx, m in
                            activeRow(m, isLast: idx == service.models.count - 1)
                        }
                    }
                }

                // MARK: Model Library (1:1 oMLX — directories configured in Server → Storage)
                if managed {
                    let rows = service.libraryRows
                    SectionHeader(
                        String(localized: "models.library.title", defaultValue: "Model Library"),
                        subtitle: String(localized: "models.library.subtitle",
                                         defaultValue: "Models: \(rows.count) · \(formatBytes(totalLibraryDiskBytes)) on disk")
                    ) {
                        Button {
                            Task {
                                isRefreshingLibrary = true
                                await service.refreshModelLibrary()
                                isRefreshingLibrary = false
                            }
                        } label: {
                            HStack(spacing: 5) {
                                if isRefreshingLibrary {
                                    ProgressView().controlSize(.mini)
                                } else {
                                    Image(systemName: "arrow.triangle.2.circlepath")
                                }
                                Text(String(localized: "models.updates.check", defaultValue: "重新扫描"))
                            }
                        }
                        .buttonStyle(.omlx(.normal, size: .small))
                        .disabled(isRefreshingLibrary)
                    }

                    ListGroup {
                        if rows.isEmpty {
                            FreeRow(isLast: true) {
                                VStack(spacing: 8) {
                                    Text(String(localized: "models.library.empty.title", defaultValue: "No models discovered"))
                                        .font(.omlxText(DesignTokens.FontSize.callout))
                                        .foregroundStyle(theme.textTertiary)
                                    Text(String(localized: "models.library.empty.sub",
                                                defaultValue: "Use the Downloads screen to fetch a model from Hugging Face, or add model directories in Server → Storage."))
                                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                                        .foregroundStyle(theme.textTertiary)
                                        .multilineTextAlignment(.center)
                                    HStack(spacing: 8) {
                                        Button("前往服务器 → 存储") { navigation.section = .server }
                                            .buttonStyle(.omlx(.normal, size: .small))
                                        Button("前往下载") { navigation.section = .downloads }
                                            .buttonStyle(.omlx(.primary, size: .small))
                                    }
                                    .padding(.top, 2)
                                }
                                .frame(maxWidth: .infinity, alignment: .center)
                                .padding(.vertical, 16)
                            }
                        } else {
                            ForEach(Array(rows.enumerated()), id: \.element.id) { idx, item in
                                let active = service.models.contains { $0.id == item.apiID }
                                let meta = service.metadata(for: item)
                                let repack = service.activeRepacks[item.directory]
                                MIVLibraryRow(
                                    model: item,
                                    meta: meta,
                                    repack: repack,
                                    isLast: idx == rows.count - 1,
                                    isLoaded: active,
                                    isBusy: service.isChangingModels || service.isStopping || deletingID == item.id,
                                    onToggleLoad: { load in change(item, load: load) },
                                    onCancelRepack: { service.cancelRepack(for: item.directory) },
                                    onToggleFavorite: {
                                        var edited = item
                                        edited.favorite.toggle()
                                        do { try service.saveModel(edited) } catch { notice = error.localizedDescription }
                                    },
                                    onOpenSettings: { selected = item },
                                    onGoQuantize: {
                                        navigation.pendingQuantizeModelPath = item.directory
                                        navigation.section = .quantization
                                    },
                                    onRequestDelete: { pendingDelete = item }
                                )
                            }
                        }
                    }
                }

                FooterBar(error: notice ?? service.libraryError)
            }
        }
        .onChange(of: selected?.id) { _, _ in NotificationCenter.default.post(name: .init("MIVScrollToTop"), object: nil) }
        .onAppear { consumePendingModelPage() }
        .onChange(of: navigation.pendingModelPage) { _, _ in consumePendingModelPage() }
        .onChange(of: service.libraryRows.count) { _, _ in consumePendingModelPage() }
        .task(id: service.settings) { await service.refreshModelLibrary() }
        .onReceive(NotificationCenter.default.publisher(for: .init("MIVShowModel"))) { notification in
            guard let id = notification.object as? String else { return }
            initialModelPage = .overview
            selected = service.libraryRows.first { $0.id == id || $0.apiID == id }
        }
        .confirmationDialog(
            String(localized: "models.delete.confirm_title", defaultValue: "Delete this model from disk?"),
            isPresented: Binding(get: { pendingDelete != nil }, set: { if !$0 { pendingDelete = nil } }),
            titleVisibility: .visible,
            presenting: pendingDelete
        ) { target in
            Button(String(localized: "models.delete.confirm_button", defaultValue: "Delete \(target.title)"), role: .destructive) {
                Task {
                    deletingID = target.id
                    defer { deletingID = nil }
                    do {
                        try await service.deleteModelFromDisk(target)
                        notice = nil
                    } catch {
                        notice = error.localizedDescription
                    }
                }
            }
            Button(String(localized: "common.cancel", defaultValue: "Cancel"), role: .cancel) { pendingDelete = nil }
        } message: { target in
            if service.metadata(for: target).isInHFCache {
                Text(String(localized: "models.delete.confirm_message_hf_cache",
                            defaultValue: "This model is in the shared Hugging Face cache. Other apps that use the cache will need to download it again."))
            } else {
                Text(String(localized: "models.delete.confirm_message",
                            defaultValue: "The model files will be permanently removed from disk and unloaded if currently running."))
            }
        }
    }

    @ViewBuilder
    private func activeRow(_ m: CoreModel, isLast: Bool) -> some View {
        let local = service.libraryRows.first(where: { $0.apiID == m.id })
        let meta = local.map { service.metadata(for: $0) }
        FreeRow(isLast: isLast) {
            HStack(spacing: 10) {
                if local?.pinned == true {
                    Image(systemName: "pin.fill")
                        .font(.system(size: 11))
                        .foregroundStyle(theme.textSecondary)
                }
                Text(local?.title ?? m.id)
                    .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                    .foregroundStyle(theme.text)
                    .lineLimit(1)
                    .truncationMode(.middle)
                if let alias = local?.alias, !alias.isEmpty {
                    Text(alias)
                        .font(.omlxMono(DesignTokens.FontSize.caption))
                        .foregroundStyle(theme.textSecondary)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(theme.codeBg, in: Capsule())
                }
                Spacer(minLength: 8)
                if let meta, meta.hasNativeMIV {
                    ModelFormatPill(label: ".miv", tint: theme.accent)
                }
                if let meta, !meta.weightFormat.isEmpty {
                    ModelFormatPill(label: meta.weightFormat, tint: theme.textSecondary)
                }
                StatusPill(status: .custom(color: theme.greenDot,
                                           label: String(localized: "models.active.badge.loaded", defaultValue: "Loaded"),
                                           fillBg: true))
                Text(m.residentMemoryBytes.map { formatBytes(Int64($0)) } ?? (meta?.formattedSize ?? "—"))
                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textSecondary)
                    .frame(minWidth: 60, alignment: .trailing)
                if managed, let local {
                    Button {
                        change(local, load: false)
                    } label: {
                        Image(systemName: "eject")
                            .font(.system(size: 12))
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                    .disabled(service.isChangingModels || service.isStopping)
                    .help(String(localized: "models.active.unload.help", defaultValue: "Unload model"))
                } else {
                    Button { inspectedID = m.id } label: {
                        Image(systemName: "chevron.right").font(.system(size: 11))
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                }
            }
        }
        .contentShape(Rectangle())
        .onTapGesture {
            if managed, let local { selected = local }
            else { inspectedID = m.id }
        }
    }

    @ViewBuilder
    private func inspectedModelView(id: String) -> some View {
        HStack {
            Button {
                inspectedID = nil
            } label: {
                Label(String(localized: "sidebar.models", defaultValue: "Models"), systemImage: "chevron.backward")
            }
            .buttonStyle(.omlx(.plain, size: .small))
            Spacer()
        }
        .padding(.horizontal, 18)
        .padding(.bottom, 6)
        SectionHeader(id)
        if let model = service.models.first(where: { $0.id == id }) {
            ListGroup {
                Row(label: "上下文窗口") { Text(model.maxModelLen.map(String.init) ?? "—").font(.omlxMono(DesignTokens.FontSize.callout)) }
                Row(label: "并发槽位") { Text(model.maxConcurrency.map(String.init) ?? "—").font(.omlxMono(DesignTokens.FontSize.callout)) }
                Row(label: "KV 缓存格式") { Text(model.kvDtype ?? "—").font(.omlxMono(DesignTokens.FontSize.callout)) }
                Row(label: "推测解码后端") { Text(model.specBackend ?? "—").font(.omlxMono(DesignTokens.FontSize.callout)) }
                Row(label: "运行后端", isLast: true) { Text(model.backendMode ?? "—").font(.omlxMono(DesignTokens.FontSize.callout)) }
            }
            PrefillRuntimeSection(model: model)
            KvAccelRuntimeSection(model: model)
        } else {
            FooterBar(hint: service.modelsError ?? "当前模型列表中没有此模型。")
        }
    }

    private func consumePendingModelPage() {
        guard let raw = navigation.pendingModelPage, let target = ModelPage(rawValue: raw) else { return }
        if managed {
            if selected == nil {
                let activeIDs = Set(service.models.map(\.id))
                selected = service.libraryRows.first(where: { activeIDs.contains($0.apiID) })
                    ?? service.libraryRows.first
            }
            guard selected != nil else { return }
            navigation.pendingModelPage = nil
            initialModelPage = target
            NotificationCenter.default.post(name: .init("MIVSelectModelPage"), object: target.rawValue)
        } else {
            navigation.pendingModelPage = nil
            if inspectedID == nil {
                inspectedID = service.models.first?.id
            }
        }
    }

    private func change(_ item: MIVLibraryModel, load: Bool) {
        Task {
            do {
                try await service.setModelLoaded(item, loaded: load)
                notice = nil
            } catch {
                notice = error.localizedDescription
            }
        }
    }

    private func formatBytes(_ bytes: Int64) -> String {
        let b = Double(max(0, bytes))
        if b >= 1024 * 1024 * 1024 { return String(format: "%.1f GB", b / (1024 * 1024 * 1024)) }
        if b >= 1024 * 1024 { return String(format: "%.0f MB", b / (1024 * 1024)) }
        if b >= 1024 { return String(format: "%.0f KB", b / 1024) }
        return "0 B"
    }
}

private struct ModelFormatPill: View {
    let label: String
    let tint: Color

    var body: some View {
        Text(label)
            .font(.omlxMono(10.5, weight: .semibold))
            .foregroundStyle(tint)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(tint.opacity(0.12), in: RoundedRectangle(cornerRadius: 5, style: .continuous))
            .fixedSize(horizontal: true, vertical: false)
    }
}

private struct MIVLibraryRow: View {
    let model: MIVLibraryModel
    let meta: MIVModelMetadata
    let repack: MIVRepackProgress?
    let isLast: Bool
    let isLoaded: Bool
    let isBusy: Bool
    let onToggleLoad: (Bool) -> Void
    let onCancelRepack: () -> Void
    let onToggleFavorite: () -> Void
    let onOpenSettings: () -> Void
    let onGoQuantize: () -> Void
    let onRequestDelete: () -> Void

    @Environment(\.omlxTheme) private var theme
    @State private var isHovered = false
    @State private var copied = false

    var body: some View {
        FreeRow(isLast: isLast, verticalPadding: 8) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 10) {
                    ModelIconTile(systemSymbol: meta.systemSymbol)
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 6) {
                            Text(model.title)
                                .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                                .foregroundStyle(meta.capability == .unsupported ? theme.textSecondary : theme.text)
                                .lineLimit(1)
                                .truncationMode(.middle)
                            if !model.alias.isEmpty {
                                Text(model.alias)
                                    .font(.omlxMono(DesignTokens.FontSize.caption))
                                    .foregroundStyle(theme.textSecondary)
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 1)
                                    .background(theme.codeBg, in: Capsule())
                            }
                        }
                        HStack(spacing: 6) {
                            Text(meta.formattedSize)
                                .font(.omlxMono(DesignTokens.FontSize.subheadline))
                                .foregroundStyle(theme.textSecondary)
                            if meta.isDraft {
                                ModelFormatPill(label: "草稿模型", tint: Color.purple)
                            }
                            if meta.hasNativeMIV {
                                ModelFormatPill(label: ".miv", tint: theme.accent)
                            }
                            if !meta.weightFormat.isEmpty {
                                ModelFormatPill(label: meta.weightFormat, tint: theme.textSecondary)
                            }
                            capabilityBadge
                            if meta.isInHFCache {
                                ModelFormatPill(label: "HF Cache", tint: theme.textTertiary)
                            }
                        }
                    }
                    Spacer(minLength: 8)

                    if isHovered {
                        Button {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(model.apiID, forType: .string)
                            copied = true
                            DispatchQueue.main.asyncAfter(deadline: .now() + 1.2) { copied = false }
                        } label: {
                            Image(systemName: copied ? "checkmark" : "doc.on.doc")
                                .font(.system(size: 11.5))
                                .foregroundStyle(copied ? theme.greenDot : theme.textSecondary)
                        }
                        .buttonStyle(.omlx(.plain, size: .small))
                        .help(String(localized: "common.copy_model_id", defaultValue: "Copy model ID"))

                        Button(action: onRequestDelete) {
                            Image(systemName: "trash")
                                .font(.system(size: 11.5))
                                .foregroundStyle(theme.redDot)
                        }
                        .buttonStyle(.omlx(.plain, size: .small))
                        .disabled(isBusy || repack != nil)
                        .help(String(localized: "models.library.remove.help", defaultValue: "Delete model"))
                    }

                    Button(action: onToggleFavorite) {
                        Image(systemName: model.favorite ? "star.fill" : "star")
                            .font(.system(size: 12))
                            .foregroundStyle(model.favorite ? Color.orange : theme.textTertiary)
                    }
                    .buttonStyle(.plain)
                    .help(model.favorite ? "取消收藏" : "收藏")

                    actionControl

                    Button(action: onOpenSettings) {
                        Image(systemName: "chevron.right")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(theme.textTertiary)
                    }
                    .buttonStyle(.plain)
                }

                if let repack {
                    HStack(spacing: 10) {
                        ProgressView(value: min(100, max(0, repack.progress)), total: 100)
                            .progressViewStyle(.linear)
                            .frame(maxWidth: .infinity)
                        Text("\(Int(repack.progress.rounded()))%")
                            .font(.omlxMono(11, weight: .semibold))
                            .foregroundStyle(theme.textSecondary)
                            .frame(width: 34, alignment: .trailing)
                        Text(repack.phase)
                            .font(.omlxText(11))
                            .foregroundStyle(theme.textSecondary)
                            .lineLimit(1)
                        Button("取消", action: onCancelRepack)
                            .buttonStyle(.omlx(.plain, size: .small))
                    }
                    .padding(.leading, 42)
                }
            }
        }
        .contentShape(Rectangle())
        .onHover { isHovered = $0 }
        .onTapGesture(perform: onOpenSettings)
        .contextMenu {
            Button(String(localized: "common.copy_model_id", defaultValue: "Copy model ID")) {
                NSPasteboard.general.clearContents()
                NSPasteboard.general.setString(model.apiID, forType: .string)
            }
            if !model.alias.isEmpty {
                Button("复制别名") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(model.alias, forType: .string)
                }
            }
            if meta.capability == .needsQuantize || meta.canQuantize || meta.isDraft {
                Button(meta.isDraft ? "前往量化草稿 (Q8 / MIVFP4)…" : "前往量化为 MIVFP4…", action: onGoQuantize)
            }
            Button("模型设置…", action: onOpenSettings)
            Button("在访达中显示") {
                NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: model.directory)])
            }
            Divider()
            Button("删除模型…", role: .destructive, action: onRequestDelete)
                .disabled(isBusy || repack != nil)
        }
    }

    @ViewBuilder
    private var capabilityBadge: some View {
        switch meta.capability {
        case .ready:
            if meta.isDraft {
                ModelFormatPill(label: "已就绪", tint: theme.greenDot)
            }
        case .needsRepack:
            ModelFormatPill(label: "需重排", tint: theme.accent)
                .help(meta.capabilityReason.isEmpty ? "点击开关将自动无损重排打包为 .miv 后运行" : meta.capabilityReason)
        case .needsQuantize:
            ModelFormatPill(label: "需量化", tint: Color.orange)
                .help(meta.capabilityReason.isEmpty ? "请先前往量化模块量化为 MIVFP4 / MIVFP4e" : meta.capabilityReason)
        case .unsupported:
            ModelFormatPill(label: "不支持", tint: theme.redDot)
                .help(meta.capabilityReason.isEmpty ? "当前引擎不支持此模型格式" : meta.capabilityReason)
        }
    }

    @ViewBuilder
    private var actionControl: some View {
        if repack != nil {
            ProgressView()
                .controlSize(.small)
                .frame(width: 34)
        } else {
            switch meta.capability {
            case .ready:
                if meta.isDraft {
                    Text("草稿已就绪")
                        .font(.omlxText(11, weight: .medium))
                        .foregroundStyle(theme.greenDot)
                } else {
                    Toggle("", isOn: Binding(get: { isLoaded }, set: onToggleLoad))
                        .toggleStyle(.switch)
                        .controlSize(.small)
                        .labelsHidden()
                        .disabled(isBusy)
                }
            case .needsRepack:
                if meta.isDraft {
                    Button("无损重排") { onToggleLoad(true) }
                        .buttonStyle(.omlx(.normal, size: .small))
                        .disabled(isBusy)
                        .help("仅无损重排为 .miv，不改动草稿权重")
                } else {
                    Toggle("", isOn: Binding(get: { isLoaded }, set: onToggleLoad))
                        .toggleStyle(.switch)
                        .controlSize(.small)
                        .labelsHidden()
                        .disabled(isBusy)
                        .help("一键运行：自动无损重排为 .miv 并启动服务")
                }
            case .needsQuantize:
                Button("去量化", action: onGoQuantize)
                    .buttonStyle(.omlx(.normal, size: .small))
                    .help(meta.capabilityReason)
            case .unsupported:
                Toggle("", isOn: .constant(false))
                    .toggleStyle(.switch)
                    .controlSize(.small)
                    .labelsHidden()
                    .disabled(true)
                    .help(meta.capabilityReason)
            }
        }
    }
}

// MARK: - Model Settings Drill-in

enum ModelPage: String, CaseIterable, Identifiable {
    case overview = "基本与生成"
    case acceleration = "推理加速"
    case kvAccel = "KV 加速"
    case advanced = "高级"
    case miv = "MIV 核心"
    case profiles = "采样配置"
    var id: Self { self }

    var title: String {
        switch self {
        case .kvAccel:
            String(localized: "settings.miv.kv_accel.page.title", defaultValue: "KV 与预填加速")
        default:
            rawValue
        }
    }
}

private struct MIVModelSettings: View {
    @ObservedObject var service: CoreService
    @Environment(\.omlxTheme) private var theme
    @State private var draft: MIVLibraryModel
    @State private var page: ModelPage
    @State private var message: String?
    @State private var profile = ""

    // oMLX-style preset manager state
    @State private var customPresets: [MIVCustomConfigPreset]
    @State private var selectedPresetToken: String = "builtin:\(MIVModelPreset.fullSpeedDFlash2.rawValue)"
    @State private var showSavePresetInput = false
    @State private var newPresetName = ""

    // Collapsed-by-default advanced DisclosureGroups inside KV & Prefill Acceleration
    @State private var expandActKV = false
    @State private var expandKVMem = false
    @State private var expandRope = false
    @State private var expandPrefill = false

    var back: () -> Void

    init(service: CoreService, initial: MIVLibraryModel, initialPage: ModelPage = .overview, back: @escaping () -> Void) {
        self.service = service
        _draft = State(initialValue: initial.migratingLegacyANE)
        _page = State(initialValue: initialPage)
        _customPresets = State(initialValue: MIVModelPresetStore.load(from: service.defaults))
        self.back = back
    }

    private var running: CoreModel? { service.models.first { $0.id == draft.apiID } }
    private var configured: MIVConfiguredModel? {
        service.configuredModels.first { CoreService.normalPath($0.directory) == draft.directory && (draft.sourceID == nil || $0.id == draft.sourceID) }
    }
    private var inheritedEngine: [String: String] { configured?.engine ?? [:] }
    private var kvValidationIssue: MIVKVAccelValidationIssue? {
        MIVKVAccelValidation.detailedWarning(engine: draft.engine, inherited: inheritedEngine)
    }

    private func resolvedEngineValue(_ key: String) -> String? {
        if let explicit = draft.engine[key]?.trimmingCharacters(in: .whitespacesAndNewlines), !explicit.isEmpty {
            return explicit
        }
        if let base = inheritedEngine[key]?.trimmingCharacters(in: .whitespacesAndNewlines), !base.isEmpty {
            return base
        }
        return nil
    }

    private var effectiveKvMode: String? {
        if let val = resolvedEngineValue(MIVKVAccelMode.key) { return val }
        if let active = running?.kvAccelModeEffective, !active.isEmpty { return active }
        return nil
    }
    private var effectiveRopeMode: String? {
        if let val = resolvedEngineValue(MIVRopeScalingMode.key) { return val }
        if let active = running?.ropeScalingMode, !active.isEmpty { return active }
        return nil
    }
    private var effectiveMaxContext: Int? {
        if let raw = resolvedEngineValue("max_context"), let n = Int(raw) { return n }
        return configured?.max_context ?? running?.maxModelLen
    }
    private var effectiveConcurrency: Int? {
        if let raw = resolvedEngineValue("max_concurrency"), let n = Int(raw) { return n }
        return configured?.max_concurrency ?? running?.maxConcurrency ?? service.settings.maxConcurrency
    }
    private var activeSpecMode: MIVSpecBackend {
        MIVSpecBackend.resolved(from: resolvedEngineValue(MIVSpecBackend.key) ?? configured?.spec_backend)
    }
    private var discoveredDraftModels: [MIVLibraryModel] {
        service.libraryRows.filter { item in
            let meta = service.metadata(for: item)
            let lower = item.title.lowercased()
            return meta.isDraft || lower.contains("dflash")
        }
    }
    private var preferredCompanionDraftDir: String? {
        let dirName = URL(fileURLWithPath: draft.directory).lastPathComponent
        let hint = dirName.isEmpty ? draft.apiID : dirName
        return MIVModelPreset.preferredDraftDirectory(
            forModelName: hint,
            candidates: discoveredDraftModels.map { ($0.title, $0.directory) }
        )
    }

    private var specSummary: String {
        activeSpecMode.shortLabel
    }

    private var kvAccelSummary: String? {
        var parts: [String] = []
        if let ctx = effectiveMaxContext {
            parts.append(KvAccelRuntimeSection.formatTokenCount(UInt64(max(0, ctx))))
        }
        if let raw = effectiveKvMode {
            parts.append(MIVKVAccelMode(rawValue: raw)?.shortLabel ?? raw)
        }
        if let rawRope = effectiveRopeMode, rawRope != MIVRopeScalingMode.off.rawValue {
            parts.append(MIVRopeScalingMode(rawValue: rawRope)?.shortLabel ?? rawRope)
        }
        if let quick = MIVPrefillQuickMode.matching(engine: draft.engine, inherited: inheritedEngine),
           quick != .losslessOff {
            parts.append(quick.title)
        } else if let prefill = MIVPrefillPreset.matching(engine: draft.engine, inherited: inheritedEngine) {
            parts.append(prefill.shortTitle)
        }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    private var actkvSummaryBadge: String {
        let budgetStr: String
        if let raw = resolvedEngineValue("actkv_budget_tokens"), let b = Int(raw), b > 0 {
            budgetStr = "B=\(KvAccelRuntimeSection.formatTokenCount(UInt64(b)))"
        } else {
            budgetStr = String(localized: "settings.miv.kv_accel.summary.auto_budget", defaultValue: "B=自动")
        }
        let reserve = resolvedEngineValue("actkv_reserve_tokens") ?? "2048"
        let sink = resolvedEngineValue("actkv_sink_pages") ?? "2"
        let decay = resolvedEngineValue("actkv_lrfu_decay") ?? "0.95"
        return "\(budgetStr) · R=\(reserve) · Sink=\(sink) · λ=\(decay)"
    }

    private var kvmemSummaryBadge: String {
        let diskGb = resolvedEngineValue("kvmem_disk_gb") ?? "32"
        let recall = resolvedEngineValue("kvmem_recall_top_pages") ?? "16"
        let prefixOn = (resolvedEngineValue("rolling_prefix_cache") ?? "true") == "true"
        let prefixTag = prefixOn
            ? String(localized: "settings.miv.kv_accel.summary.prefix_on", defaultValue: "前缀复用 开")
            : String(localized: "settings.miv.kv_accel.summary.prefix_off", defaultValue: "前缀复用 关")
        return "\(diskGb) GiB · Top-\(recall) · \(prefixTag)"
    }

    private var ropeSummaryBadge: String {
        let modeRaw = effectiveRopeMode ?? MIVRopeScalingMode.off.rawValue
        let modeLabel = MIVRopeScalingMode(rawValue: modeRaw)?.shortLabel ?? modeRaw
        if modeRaw == MIVRopeScalingMode.off.rawValue {
            return modeLabel
        }
        if let factorRaw = resolvedEngineValue("rope_yarn_factor"),
           let factor = Double(factorRaw), factor > 0 {
            return "\(modeLabel) · \(String(format: "%.1fx", factor))"
        }
        return "\(modeLabel) · " + String(localized: "settings.miv.kv_accel.summary.auto_tier", defaultValue: "自动分档")
    }

    private var prefillSwitchState: MIVPrefillSwitchState {
        MIVPrefillSwitchState(engine: draft.engine, inherited: inheritedEngine)
    }

    private var prefillSummaryBadge: String {
        let state = prefillSwitchState
        var parts: [String] = []
        if let quick = MIVPrefillQuickMode.matching(engine: draft.engine, inherited: inheritedEngine) {
            parts.append(quick.title)
        } else {
            if state.routeA {
                parts.append(state.routeAIsAuto ? "路线 A (auto)" : "路线 A (W4A8)")
            }
            if state.routeB {
                parts.append(state.sparseMInference ? "路线 B (Sage2+MInf)" : "路线 B (Sage2)")
            }
            if state.ane {
                parts.append("ANE (\(state.aneModeRaw))")
            }
        }
        if (resolvedEngineValue("prefill_cache_blend") ?? "false") == "true" {
            parts.append("CacheBlend")
        }
        return parts.joined(separator: " · ")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Button {
                    if page == .overview { back() } else { page = .overview }
                } label: {
                    Label(page == .overview
                          ? String(localized: "sidebar.models", defaultValue: "Models")
                          : String(localized: "settings.header.back_to_model", defaultValue: "Back to Model Settings"),
                          systemImage: "chevron.backward")
                }
                .buttonStyle(.omlx(.plain, size: .small))
                Spacer()
                Button("在访达中显示") {
                    NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: draft.directory)])
                }
                .buttonStyle(.omlx(.normal, size: .small))
            }
            .padding(.horizontal, 14)
            .padding(.bottom, 8)

            SectionHeader(draft.title, subtitle: draft.apiID)
            if let model = running {
                Text("已加载 · " + [model.kvDtype, model.specBackend, model.maxModelLen.map { "\($0) tokens" }].compactMap { $0 }.joined(separator: " · "))
                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.greenDot)
                    .padding(.horizontal, 28)
                    .padding(.bottom, 6)
            }

            switch page {
            case .overview:
                presetManagerSection

                SectionHeader(String(localized: "settings.basic.section", defaultValue: "Basic"))
                ListGroup {
                    Row(label: "显示名称", sublabel: "在本机模型库和菜单栏中显示。") {
                        TextInput(text: $draft.displayName, placeholder: draft.apiID, width: .controlMedium)
                    }
                    Row(label: "API 别名", sublabel: "客户端可使用别名或原有模型标识。") {
                        TextInput(text: $draft.alias, placeholder: draft.apiID, mono: true, width: .controlMedium)
                    }
                    Row(label: "固定在内存中", sublabel: "在活动模型列表中标示固定图标。") {
                        RowSwitch(isOn: $draft.pinned)
                    }
                    Row(label: "收藏", sublabel: "在模型库中优先显示。", isLast: true) {
                        RowSwitch(isOn: $draft.favorite)
                    }
                }

                overviewLoadingSection

                ListGroup {
                    pageRow(.acceleration, symbol: "bolt.fill", gradient: SquircleGradient.performance, value: specSummary)
                    pageRow(.kvAccel, symbol: "cylinder.split.1x2.fill", gradient: SquircleGradient.throughputBench, value: kvAccelSummary)
                    pageRow(.advanced, symbol: "gearshape.fill", gradient: SquircleGradient.server)
                    pageRow(.miv, symbol: "cpu.fill", gradient: SquircleGradient.quantization)
                    pageRow(.profiles, symbol: "square.stack.3d.up.fill", gradient: SquircleGradient.models, last: true)
                }
                .padding(.top, 8)

                fields(ModelField.generation.filter { !["reasoning_effort", "chat_template_kwargs"].contains($0.id) },
                       title: "生成默认值", generation: true)
                HStack {
                    Spacer()
                    Button("读取模型的 generation_config.json") {
                        do { draft.generation.merge(try generationFile()) { _, new in new }; message = "已读取生成参数，保存后生效。" }
                        catch { message = error.localizedDescription }
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                }
                .padding(.horizontal, 14)
                .padding(.bottom, 8)

            case .acceleration:
                speculativeDecodingPage

            case .kvAccel:
                kvAndPrefillAccelerationPage

            case .advanced:
                fields(ModelField.advanced, title: "适配器与模板")
                fields(ModelField.generation.filter { ["reasoning_effort", "chat_template_kwargs"].contains($0.id) },
                       title: "对话模板参数", generation: true)

            case .miv:
                SectionHeader("配置来源", subtitle: "单模型设置优先于本机启动默认值及 TOML。留空继承原配置；调整这些参数需要重新加载模型。")
                ListGroup {
                    Row(label: "外部配置文件", sublabel: service.effectiveConfigURL?.path ?? "使用核心内置默认值", isLast: true) {
                        if let url = service.effectiveConfigURL {
                            Button("在访达中显示") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
                                .buttonStyle(.omlx(.normal, size: .small))
                        }
                    }
                }
                fields(ModelField.miv, title: "MIV 核心参数")

            case .profiles:
                SectionHeader("生成配置", subtitle: "配置按此模型单独保存。应用配置后请保存设置并重新加载。")
                ListGroup {
                    Row(label: "保存当前生成参数") {
                        HStack(spacing: 6) {
                            TextInput(text: $profile, placeholder: "配置名称", width: .controlCompact)
                            Button("保存配置") {
                                do {
                                    _ = try ModelField.typed(draft.generation, fields: ModelField.generation)
                                    draft.profiles[profile] = draft.generation
                                    save(reload: false)
                                } catch { message = error.localizedDescription }
                            }
                            .buttonStyle(.omlx(.normal, size: .small))
                            .disabled(profile.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                        }
                    }
                    ForEach(draft.profiles.keys.sorted(), id: \.self) { name in
                        Row(label: name, isLast: name == draft.profiles.keys.sorted().last) {
                            HStack(spacing: 6) {
                                Button("应用") { draft.generation = draft.profiles[name] ?? [:]; message = "已应用到当前编辑，保存后生效。" }
                                    .buttonStyle(.omlx(.normal, size: .small))
                                Button("删除") { draft.profiles.removeValue(forKey: name); save(reload: false) }
                                    .buttonStyle(.omlx(.destructive, size: .small))
                            }
                        }
                    }
                }
            }

            FooterBar(hint: message) {
                Button("重置当前分栏") { resetPage() }
                    .buttonStyle(.omlx(.normal))
                Button("保存设置") { save(reload: false) }
                    .buttonStyle(.omlx(.normal))
                Button(running == nil ? "保存并加载" : "保存并重新加载") { save(reload: true) }
                    .buttonStyle(.omlx(.primary))
                    .disabled(service.isChangingModels || service.isStopping)
            }
        }
        .onChange(of: page) { _, _ in NotificationCenter.default.post(name: .init("MIVScrollToTop"), object: nil) }
        .onReceive(NotificationCenter.default.publisher(for: .init("MIVSelectModelPage"))) { notification in
            guard let raw = notification.object as? String, let target = ModelPage(rawValue: raw) else { return }
            page = target
        }
    }

    // MARK: - Overview Loading & Memory (Visually Emphasized Concurrency)

    @ViewBuilder
    private var overviewLoadingSection: some View {
        let slotsText: String = {
            if let slots = effectiveConcurrency {
                return String(
                    format: String(localized: "settings.miv.field.max_concurrency.slots_fmt",
                                   defaultValue: "%lld 槽位"),
                    Int64(slots)
                )
            }
            return String(localized: "settings.miv.field.max_concurrency.slots_default",
                          defaultValue: "继承默认")
        }()

        SectionHeader(
            String(localized: "settings.miv.section.loading_memory", defaultValue: "加载与内存"),
            subtitle: "留空或选择「继承」来使用启动配置。"
        )
        ListGroup {
            FreeRow(verticalPadding: 11) {
                HStack(alignment: .center, spacing: 12) {
                    VStack(alignment: .leading, spacing: 3) {
                        HStack(spacing: 6) {
                            Circle()
                                .fill(theme.accent)
                                .frame(width: 8, height: 8)
                                .accessibilityHidden(true)
                            Text(ModelField.concurrency.label)
                                .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                                .foregroundStyle(theme.text)
                            Text(slotsText)
                                .font(.omlxMono(DesignTokens.FontSize.subheadline, weight: .semibold))
                                .foregroundStyle(theme.accent)
                                .padding(.horizontal, 8)
                                .padding(.vertical, 2)
                                .background(theme.accentSoft, in: Capsule())
                                .overlay(
                                    Capsule()
                                        .strokeBorder(theme.accent.opacity(0.32), lineWidth: 0.75)
                                )
                        }
                        Text(ModelField.concurrency.detail)
                            .font(.omlxText(11.5))
                            .foregroundStyle(theme.textSecondary)
                            .lineLimit(2)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Spacer(minLength: 12)
                    control(ModelField.concurrency, generation: false)
                }
            }
            .background(theme.accentSoft.opacity(0.35))

            Row(label: ModelField.memoryBudget.label,
                sublabel: ModelField.memoryBudget.detail,
                mivSetting: true,
                isLast: true) {
                control(ModelField.memoryBudget, generation: false)
            }
        }
    }

    // MARK: - Overview Preset Manager (oMLX-style)

    @ViewBuilder
    private var presetManagerSection: some View {
        let matchedHero = MIVModelPreset.matchingHero(engine: draft.engine, inherited: inheritedEngine)
        let presetOptions: [(String, String)] = MIVModelPreset.allCases.map { ("builtin:\($0.rawValue)", $0.title) }
            + customPresets.map { ("custom:\($0.id)", "★ \($0.name)") }
        let selectedBuiltIn: MIVModelPreset? = selectedPresetToken.hasPrefix("builtin:")
            ? MIVModelPreset(rawValue: String(selectedPresetToken.dropFirst("builtin:".count)))
            : nil
        let selectedCustom: MIVCustomConfigPreset? = selectedPresetToken.hasPrefix("custom:")
            ? customPresets.first { $0.id == String(selectedPresetToken.dropFirst("custom:".count)) }
            : nil

        SectionHeader(
            String(localized: "settings.miv.preset.bar.title", defaultValue: "配置预设"),
            subtitle: String(localized: "settings.miv.preset.bar.sub",
                             defaultValue: "一键套用 256K 全速默认预设，或切换扩展预设 / 保存你自己的自定义完整配置。")
        ) {
            Button(showSavePresetInput
                   ? String(localized: "common.cancel", defaultValue: "取消")
                   : String(localized: "settings.miv.preset.save_current", defaultValue: "+ 保存当前配置")) {
                showSavePresetInput.toggle()
                if !showSavePresetInput { newPresetName = "" }
            }
            .buttonStyle(.omlx(.normal, size: .small))
        }

        ListGroup {
            FreeRow {
                VStack(alignment: .leading, spacing: 8) {
                    HStack(spacing: 8) {
                        ForEach(MIVModelPreset.heroDefaults) { preset in
                            let isMatched = matchedHero == preset
                            Button {
                                preset.apply(
                                    to: &draft.engine,
                                    inherited: inheritedEngine,
                                    preferredDraftDir: preferredCompanionDraftDir
                                )
                                selectedPresetToken = "builtin:\(preset.rawValue)"
                                message = String(
                                    format: String(localized: "settings.miv.kv_accel.preset.applied_msg",
                                                   defaultValue: "已填入「%@」预设，保存并重新加载模型后生效。"),
                                    preset.title
                                )
                            } label: {
                                HStack(spacing: 5) {
                                    Image(systemName: preset == .fullSpeedDFlash2 ? "bolt.fill" : "sparkles")
                                        .font(.system(size: 11, weight: .semibold))
                                    Text(preset.title)
                                        .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                                }
                                .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.omlx(isMatched ? .primary : .normal, size: .regular))
                            .help(preset.subtitle)
                        }
                    }

                    Text(String(localized: "settings.miv.preset.hero.caption",
                                defaultValue: "256K · 全速预填（路线A+B）· Affine4 KV，KVMem / ActKV-Lite / YaRN 默认关闭可按需开启"))
                        .font(.omlxText(11.5))
                        .foregroundStyle(theme.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            Row(label: String(localized: "settings.miv.preset.picker.label", defaultValue: "快速套用预设"),
                sublabel: selectedBuiltIn?.subtitle
                    ?? selectedCustom.map {
                        String(format: String(localized: "settings.miv.preset.custom.sub_fmt",
                                              defaultValue: "自定义完整配置（包含 %lld 项引擎参数与 %lld 项生成参数）。"),
                               $0.engine.count, $0.generation.count)
                    },
                isLast: !showSavePresetInput && customPresets.isEmpty) {
                HStack(spacing: 6) {
                    Popup(selection: $selectedPresetToken, width: 280, options: presetOptions)
                    Button(String(localized: "settings.miv.preset.apply", defaultValue: "应用")) {
                        if let builtIn = selectedBuiltIn {
                            builtIn.apply(
                                to: &draft.engine,
                                inherited: inheritedEngine,
                                preferredDraftDir: preferredCompanionDraftDir
                            )
                            message = String(
                                format: String(localized: "settings.miv.kv_accel.preset.applied_msg",
                                               defaultValue: "已填入「%@」预设，保存并重新加载模型后生效。"),
                                builtIn.title
                            )
                        } else if let custom = selectedCustom {
                            custom.apply(to: &draft)
                            message = String(
                                format: String(localized: "settings.miv.preset.custom.applied_msg",
                                               defaultValue: "已应用自定义预设「%@」，保存并重新加载模型后生效。"),
                                custom.name
                            )
                        }
                    }
                    .buttonStyle(.omlx(.primary, size: .small))
                }
            }

            if showSavePresetInput {
                Row(label: String(localized: "settings.miv.preset.save_row.label", defaultValue: "新预设名称"),
                    sublabel: String(localized: "settings.miv.preset.save_row.sub",
                                     defaultValue: "保存当前模型的全部引擎与生成参数，供跨模型一键复用。"),
                    isLast: customPresets.isEmpty) {
                    HStack(spacing: 6) {
                        TextInput(text: $newPresetName,
                                  placeholder: String(localized: "settings.miv.preset.save_row.placeholder",
                                                      defaultValue: "如：代码日常 256K"),
                                  width: .controlMedium)
                        Button(String(localized: "settings.miv.preset.save_btn", defaultValue: "保存")) {
                            do {
                                let saved = try MIVModelPresetStore.save(
                                    name: newPresetName,
                                    engine: draft.engine,
                                    generation: draft.generation,
                                    to: service.defaults
                                )
                                customPresets = saved
                                if let created = saved.first(where: { $0.name == newPresetName.trimmingCharacters(in: .whitespacesAndNewlines) }) {
                                    selectedPresetToken = "custom:\(created.id)"
                                }
                                message = String(
                                    format: String(localized: "settings.miv.preset.saved_msg",
                                                   defaultValue: "已保存自定义预设「%@」。"),
                                    newPresetName.trimmingCharacters(in: .whitespacesAndNewlines)
                                )
                                newPresetName = ""
                                showSavePresetInput = false
                            } catch {
                                message = error.localizedDescription
                            }
                        }
                        .buttonStyle(.omlx(.primary, size: .small))
                        .disabled(newPresetName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    }
                }
            }

            ForEach(customPresets) { preset in
                Row(label: preset.name,
                    sublabel: String(format: String(localized: "settings.miv.preset.custom.row_sub",
                                                    defaultValue: "已保存预设 · %lld 项引擎参数 · %lld 项生成参数"),
                                     preset.engine.count, preset.generation.count),
                    isLast: preset.id == customPresets.last?.id) {
                    HStack(spacing: 6) {
                        Button(String(localized: "settings.miv.preset.apply", defaultValue: "应用")) {
                            preset.apply(to: &draft)
                            selectedPresetToken = "custom:\(preset.id)"
                            message = String(
                                format: String(localized: "settings.miv.preset.custom.applied_msg",
                                               defaultValue: "已应用自定义预设「%@」，保存并重新加载模型后生效。"),
                                preset.name
                            )
                        }
                        .buttonStyle(.omlx(.normal, size: .small))
                        Button(String(localized: "settings.miv.preset.delete", defaultValue: "删除")) {
                            customPresets = MIVModelPresetStore.delete(id: preset.id, from: service.defaults)
                            if selectedPresetToken == "custom:\(preset.id)" {
                                selectedPresetToken = "builtin:\(MIVModelPreset.fullSpeedDFlash2.rawValue)"
                            }
                            message = String(
                                format: String(localized: "settings.miv.preset.deleted_msg",
                                               defaultValue: "已删除自定义预设「%@」。"),
                                preset.name
                            )
                        }
                        .buttonStyle(.omlx(.destructive, size: .small))
                    }
                }
            }
        }
    }

    // MARK: - Speculative Decoding (Strict 3-Mode Conditional UI)

    @ViewBuilder
    private var speculativeDecodingPage: some View {
        let mode = activeSpecMode
        let modeBinding = Binding<MIVSpecBackend>(
            get: { activeSpecMode },
            set: { newMode in
                draft.engine[MIVSpecBackend.key] = newMode.rawValue
                if newMode == .mtp, let raw = draft.engine["draft_tokens"], let n = Int(raw), n > 4 {
                    draft.engine["draft_tokens"] = "4"
                }
            }
        )
        let conditionalFields = ModelField.accelerationFields(for: mode)

        SectionHeader(
            String(localized: "settings.miv.spec.section.title", defaultValue: "推测解码"),
            subtitle: String(localized: "settings.miv.spec.section.sub",
                             defaultValue: "固定三选一：关闭 / MTP / DFlash2，仅显示当前模式对应的专属参数。")
        )
        ListGroup {
            Row(label: ModelField.specBackendField.label,
                sublabel: mode.label,
                mivSetting: true,
                isLast: mode == .none) {
                Segmented(
                    selection: modeBinding,
                    options: MIVSpecBackend.allCases.map { ($0, $0.shortLabel) }
                )
                .frame(width: 240)
            }

            if mode == .dflash2, !discoveredDraftModels.isEmpty {
                let draftSelection = Binding<String>(
                    get: { draft.engine["draft_dir"] ?? "" },
                    set: { if !$0.isEmpty { draft.engine["draft_dir"] = $0 } }
                )
                let draftOptions = [("", String(localized: "settings.miv.spec.dflash2.pick_placeholder",
                                                defaultValue: "从本地模型库快速选择…"))]
                    + discoveredDraftModels.map { ($0.directory, $0.title) }
                Row(label: String(localized: "settings.miv.spec.dflash2.quick_pick.label", defaultValue: "本地 DFlash2 草稿模型"),
                    sublabel: String(localized: "settings.miv.spec.dflash2.quick_pick.sub",
                                     defaultValue: "直接选择本机模型库中已发现的 DFlash2 草稿目录。")) {
                    Popup(selection: draftSelection, width: .controlMedium, options: draftOptions)
                }
            }

            ForEach(conditionalFields) { field in
                Row(label: field.label,
                    sublabel: field.detail,
                    mivSetting: true,
                    isLast: field.id == conditionalFields.last?.id) {
                    control(field, generation: false)
                }
            }
        }

        if mode == .none {
            HintLine(text: String(localized: "settings.miv.spec.none_hint",
                                  defaultValue: "推测解码已关闭，模型将按原生自回归（AR）路径运行。"))
                .padding(.horizontal, 28)
                .padding(.top, 10)
        }
    }

    // MARK: - KV & Prefill Acceleration Page (Clean Default Surface + 4 Collapsed Disclosures)

    @ViewBuilder
    private var kvAndPrefillAccelerationPage: some View {
        if let issue = kvValidationIssue {
            VStack(alignment: .leading, spacing: 6) {
                MessageBanner(error: issue.message)
                if let section = issue.section, !isAdvancedSectionExpanded(section) {
                    HStack {
                        Spacer()
                        Button(String(localized: "settings.miv.kv_accel.error.expand_section", defaultValue: "展开异常参数分组")) {
                            expandAdvancedSection(section)
                        }
                        .buttonStyle(.omlx(.normal, size: .small))
                    }
                    .padding(.horizontal, 14)
                }
            }
        }

        // 1. Context Extension Presets (256K / 512K / 1M)
        SectionHeader(
            String(localized: "settings.miv.kv_accel.presets.title", defaultValue: "场景预设"),
            subtitle: String(localized: "settings.miv.kv_accel.presets.sub",
                             defaultValue: "一键应用上下文扩展档位；修改后需保存并重新加载模型生效。")
        )
        ListGroup {
            Row(label: String(localized: "settings.miv.kv_accel.ctx_presets.title", defaultValue: "上下文扩展"),
                sublabel: String(localized: "settings.miv.kv_accel.ctx_presets.short_sub",
                                 defaultValue: "联动设置上下文长度、Dynamic YaRN 与 KV 加速策略。"),
                isLast: true) {
                HStack(spacing: 6) {
                    ForEach(MIVContextExtensionPreset.allCases) { preset in
                        let isCurrent = effectiveMaxContext == preset.maxContextTokens
                            && (effectiveRopeMode ?? MIVRopeScalingMode.off.rawValue) == preset.ropeMode.rawValue
                            && (effectiveKvMode ?? MIVKVAccelMode.off.rawValue) == preset.kvMode.rawValue
                        Button(preset.title) {
                            preset.apply(to: &draft.engine)
                            message = String(
                                format: String(localized: "settings.miv.kv_accel.preset.applied_msg",
                                               defaultValue: "已填入「%@」预设，保存并重新加载模型后生效。"),
                                preset.title
                            )
                        }
                        .buttonStyle(.omlx(isCurrent ? .primary : .normal, size: .small))
                        .help(preset.subtitle)
                    }
                }
            }
        }

        // 2. Prefill Acceleration (Quick Full Speed / Full Speed + ANE + 3 Independent Orthogonal Switches)
        let prefillState = prefillSwitchState
        let matchedQuick = MIVPrefillQuickMode.matching(engine: draft.engine, inherited: inheritedEngine)
        let routeABinding = Binding<Bool>(
            get: { prefillSwitchState.routeA },
            set: { MIVPrefillSwitchState.setRouteA($0, in: &draft.engine) }
        )
        let routeBBinding = Binding<Bool>(
            get: { prefillSwitchState.routeB },
            set: { MIVPrefillSwitchState.setRouteB($0, in: &draft.engine) }
        )
        let aneBinding = Binding<Bool>(
            get: { prefillSwitchState.ane },
            set: { MIVPrefillSwitchState.setANE($0, in: &draft.engine, inherited: inheritedEngine) }
        )

        SectionHeader(
            String(localized: "settings.miv.kv_accel.prefill.section.title", defaultValue: "预填充加速"),
            subtitle: String(localized: "settings.miv.kv_accel.prefill.section.sub",
                             defaultValue: "路线 A（W4A8）、路线 B（Sage2）与 ANE 协同均为独立正交开关，也可直接点选快捷全速模式。")
        )
        ListGroup {
            FreeRow {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        Button(MIVPrefillQuickMode.fullSpeed.title) {
                            MIVPrefillQuickMode.fullSpeed.apply(to: &draft.engine, inherited: inheritedEngine)
                            message = String(
                                format: String(localized: "settings.miv.kv_accel.preset.applied_msg",
                                               defaultValue: "已填入「%@」预设，保存并重新加载模型后生效。"),
                                MIVPrefillQuickMode.fullSpeed.title
                            )
                        }
                        .buttonStyle(.omlx(matchedQuick == .fullSpeed ? .primary : .normal, size: .small))
                        .help(MIVPrefillQuickMode.fullSpeed.subtitle)

                        Button(MIVPrefillQuickMode.fullSpeedWithANE.title) {
                            MIVPrefillQuickMode.fullSpeedWithANE.apply(to: &draft.engine, inherited: inheritedEngine)
                            message = String(
                                format: String(localized: "settings.miv.kv_accel.preset.applied_msg",
                                               defaultValue: "已填入「%@」预设，保存并重新加载模型后生效。"),
                                MIVPrefillQuickMode.fullSpeedWithANE.title
                            )
                        }
                        .buttonStyle(.omlx(matchedQuick == .fullSpeedWithANE ? .primary : .normal, size: .small))
                        .help(MIVPrefillQuickMode.fullSpeedWithANE.subtitle)

                        Spacer(minLength: 4)

                        Button(MIVPrefillQuickMode.losslessOff.title) {
                            MIVPrefillQuickMode.losslessOff.apply(to: &draft.engine, inherited: inheritedEngine)
                            message = String(
                                format: String(localized: "settings.miv.kv_accel.preset.applied_msg",
                                               defaultValue: "已填入「%@」预设，保存并重新加载模型后生效。"),
                                MIVPrefillQuickMode.losslessOff.title
                            )
                        }
                        .buttonStyle(.omlx(matchedQuick == .losslessOff ? .primary : .plain, size: .small))
                        .help(MIVPrefillQuickMode.losslessOff.subtitle)
                    }

                    Text(matchedQuick?.subtitle
                         ?? String(localized: "settings.miv.kv_accel.prefill_quick.caption",
                                   defaultValue: "全速：路线 A（W4A8）+ 路线 B（Sage2 + MInference）纯 GPU 全速；全速 + ANE 协同：同步开启 Dual-ANE 协同卸载。"))
                        .font(.omlxText(11.5))
                        .foregroundStyle(theme.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            Row(label: String(localized: "settings.miv.kv_accel.prefill.route_a.label", defaultValue: "路线 A（线性加速 · W4A8）"),
                sublabel: String(localized: "settings.miv.kv_accel.prefill.route_a.sub",
                                 defaultValue: "W4A8 预填线性加速（包含 W4A8，down_proj 与 Decode 保持 W4A16 无损）"),
                mivSetting: true) {
                HStack(spacing: 8) {
                    if prefillState.routeAIsAuto {
                        Text(String(localized: "settings.miv.kv_accel.prefill.route_a.auto_badge", defaultValue: "自动"))
                            .font(.omlxMono(DesignTokens.FontSize.caption))
                            .foregroundStyle(theme.textSecondary)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(theme.codeBg, in: Capsule())
                    }
                    RowSwitch(isOn: routeABinding)
                }
            }

            Row(label: String(localized: "settings.miv.kv_accel.prefill.route_b.label", defaultValue: "路线 B（注意力加速 · Sage2）"),
                sublabel: String(localized: "settings.miv.kv_accel.prefill.route_b.sub",
                                 defaultValue: "Sage2（INT8 QK + FP16 PV）注意力加速，默认搭配 MInference 动态块稀疏（可在高级参数细调）"),
                mivSetting: true) {
                RowSwitch(isOn: routeBBinding)
            }

            Row(label: String(localized: "settings.miv.kv_accel.prefill.ane.label", defaultValue: "ANE 协同（双 ANE 卸载）"),
                sublabel: String(localized: "settings.miv.kv_accel.prefill.ane.sub",
                                 defaultValue: "GPU + Dual-ANE 并行协同卸载（Dense 波次对齐 / MoE 共享专家），可与路线 A / B 独立叠加"),
                mivSetting: true,
                isLast: true) {
                HStack(spacing: 8) {
                    if prefillState.ane,
                       prefillState.aneModeRaw != MIVANEMode.auto.rawValue,
                       let modeText = MIVANEMode.reported(prefillState.aneModeRaw) {
                        Text(modeText)
                            .font(.omlxMono(DesignTokens.FontSize.caption))
                            .foregroundStyle(theme.textSecondary)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(theme.codeBg, in: Capsule())
                    }
                    RowSwitch(isOn: aneBinding)
                }
            }
        }

        // 2. Primary 3 Visible KV Controls (max_context, kv_accel_mode, kv_dtype)
        fields(ModelField.kvPrimary,
               title: String(localized: "settings.miv.kv_accel.section.primary", defaultValue: "核心 KV 设置"))

        // 3. Compact Runtime Telemetry Cards (when loaded)
        if let running {
            KvAccelRuntimeSection(model: running)
            PrefillRuntimeSection(model: running)
        }

        // 4. Four Collapsed-by-Default Advanced DisclosureGroups with Live Summary Badges
        SectionHeader(
            String(localized: "settings.miv.kv_accel.advanced.title", defaultValue: "高级参数"),
            subtitle: String(localized: "settings.miv.kv_accel.advanced.sub",
                             defaultValue: "默认折叠以保持界面清爽，标题栏实时展示当前生效摘要。")
        )
        advancedDisclosure(
            title: String(localized: "settings.miv.kv_accel.disclosure.actkv", defaultValue: "ActKV-Lite 高级参数"),
            summary: actkvSummaryBadge,
            hasError: kvValidationIssue?.section == .actkv,
            isExpanded: $expandActKV,
            fields: ModelField.kvActKVAdvanced
        )
        advancedDisclosure(
            title: String(localized: "settings.miv.kv_accel.disclosure.kvmem", defaultValue: "KVMem（NVMe 归档）高级参数"),
            summary: kvmemSummaryBadge,
            hasError: kvValidationIssue?.section == .kvmem,
            isExpanded: $expandKVMem,
            fields: ModelField.kvMemAdvanced
        )
        advancedDisclosure(
            title: String(localized: "settings.miv.kv_accel.disclosure.rope", defaultValue: "RoPE 动态扩展（Dynamic YaRN）高级参数"),
            summary: ropeSummaryBadge,
            hasError: kvValidationIssue?.section == .rope,
            isExpanded: $expandRope,
            fields: ModelField.kvRope
        )
        advancedDisclosure(
            title: String(localized: "settings.miv.kv_accel.disclosure.prefill", defaultValue: "Prefill 加速高级参数"),
            summary: prefillSummaryBadge,
            hasError: kvValidationIssue?.section == .prefill,
            isExpanded: $expandPrefill,
            fields: ModelField.kvPrefillAdvanced
        )

        HintLine(text: String(localized: "settings.miv.kv_accel.reload_hint",
                              defaultValue: "保存 KV 与预填加速配置后，需重新加载模型才能生效。"))
            .padding(.horizontal, 28)
            .padding(.top, 10)
    }

    private func isAdvancedSectionExpanded(_ section: MIVKVAdvancedSection) -> Bool {
        switch section {
        case .actkv: expandActKV
        case .kvmem: expandKVMem
        case .rope: expandRope
        case .prefill: expandPrefill
        }
    }

    private func expandAdvancedSection(_ section: MIVKVAdvancedSection) {
        switch section {
        case .actkv: expandActKV = true
        case .kvmem: expandKVMem = true
        case .rope: expandRope = true
        case .prefill: expandPrefill = true
        }
    }

    @ViewBuilder
    private func advancedDisclosure(
        title: String,
        summary: String,
        hasError: Bool,
        isExpanded: Binding<Bool>,
        fields: [ModelField]
    ) -> some View {
        ListGroup {
            DisclosureGroup(isExpanded: isExpanded) {
                VStack(alignment: .leading, spacing: 0) {
                    Rectangle()
                        .fill(theme.rowSep)
                        .frame(height: 0.5)
                        .padding(.horizontal, 14)
                    ForEach(fields) { field in
                        let isDisabledMInference = field.id == "prefill_sparse_minference" && !prefillSwitchState.routeB
                        Row(label: field.label,
                            sublabel: isDisabledMInference
                                ? String(localized: "settings.miv.kv_accel.field.prefill_sparse_minference.disabled_detail",
                                         defaultValue: "开启上方「路线 B（注意力加速 · Sage2）」后可细调 MInference 动态块稀疏。")
                                : field.detail,
                            mivSetting: true,
                            isLast: field.id == fields.last?.id) {
                            control(field, generation: false)
                                .disabled(isDisabledMInference)
                                .opacity(isDisabledMInference ? 0.55 : 1.0)
                        }
                    }
                }
            } label: {
                HStack(spacing: 8) {
                    Text(title)
                        .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                        .foregroundStyle(theme.text)
                    if hasError {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .font(.system(size: 11))
                            .foregroundStyle(theme.redDot)
                    }
                    Spacer(minLength: 8)
                    Text(summary)
                        .font(.omlxMono(DesignTokens.FontSize.caption))
                        .foregroundStyle(theme.textSecondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(theme.codeBg, in: Capsule())
                }
                .padding(.vertical, 8)
                .contentShape(Rectangle())
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 2)
        }
        .padding(.bottom, 8)
    }

    private func pageRow(_ destination: ModelPage, symbol: String, gradient: [Color], value: String? = nil, last: Bool = false) -> some View {
        NavRow(label: destination.title, value: value, isLast: last, action: { page = destination }) {
            Squircle(systemSymbol: symbol, gradient: gradient)
        }
    }

    private func fields(_ fields: [ModelField], title: String, generation: Bool = false) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            SectionHeader(title, subtitle: generation ? "留空继承全局默认值。请求中显式传入的参数优先。" : "留空或选择「继承」来使用启动配置。")
            ListGroup {
                ForEach(fields) { field in
                    Row(label: field.label, sublabel: field.detail, mivSetting: !generation, isLast: field.id == fields.last?.id) {
                        control(field, generation: generation)
                    }
                }
            }
        }
    }

    @ViewBuilder private func control(_ field: ModelField, generation: Bool) -> some View {
        let value = Binding(get: { (generation ? draft.generation : draft.engine)[field.id] ?? "" },
                            set: { new in
                                if generation { draft.generation[field.id] = new }
                                else { draft.engine[field.id] = new }
                            })
        switch field.kind {
        case .choice(let choices):
            Popup(selection: value, width: .controlMedium, options: [("", inherited(field, generation: generation))] + choices)
        case .directory, .file:
            HStack(spacing: 6) {
                TextInput(text: value, placeholder: inherited(field, generation: generation), mono: true, width: .controlMedium)
                Button {
                    let picker = NSOpenPanel()
                    if case .directory = field.kind { picker.canChooseDirectories = true; picker.canChooseFiles = false }
                    else { picker.canChooseDirectories = false; picker.canChooseFiles = true }
                    if picker.runModal() == .OK, let url = picker.url { value.wrappedValue = url.path }
                } label: {
                    Image(systemName: "folder")
                }
                .buttonStyle(.omlx(.plain, size: .small))
            }
        default:
            TextInput(text: value, placeholder: inherited(field, generation: generation), mono: true, width: .controlCompact)
        }
    }

    private func inherited(_ field: ModelField, generation: Bool) -> String {
        if generation { return service.globalGeneration[field.id].map { "继承 · " + $0 } ?? "继承" }
        guard let configured else { return "继承" }
        let inherited = configured.engine ?? [:]
        let setting = field.id == MIVANEMode.key ? MIVANEMode.selection(in: inherited) : inherited[field.id]
        if let raw = setting, !raw.isEmpty {
            if case .choice(let options) = field.kind, let localized = options.first(where: { $0.0 == raw })?.1 {
                return "继承 · " + localized
            }
            return "继承 · " + raw
        }
        switch field.id {
        case "max_context": return "继承 · \(configured.max_context)"
        case "max_concurrency": return "继承 · \(configured.max_concurrency)"
        default: return "继承"
        }
    }

    private func generationFile() throws -> [String: String] {
        let url = URL(fileURLWithPath: draft.directory).appendingPathComponent("generation_config.json")
        let raw = try Data(contentsOf: url)
        guard let object = try JSONSerialization.jsonObject(with: raw) as? [String: Any] else {
            throw CoreFailure("generation_config.json 必须是 JSON 对象。")
        }
        var values: [String: String] = [:]
        for field in ModelField.generation {
            guard let value = object[field.id] ?? (field.id == "max_tokens" ? object["max_new_tokens"] : nil) else { continue }
            if let text = value as? String { values[field.id] = text }
            else if let number = value as? NSNumber {
                values[field.id] = CFGetTypeID(number) == CFBooleanGetTypeID() ? String(number.boolValue) : number.stringValue
            } else if JSONSerialization.isValidJSONObject(value) {
                values[field.id] = String(decoding: try JSONSerialization.data(withJSONObject: value), as: UTF8.self)
            }
        }
        if object["do_sample"] as? Bool == false { values["temperature"] = "0" }
        guard !values.isEmpty else { throw CoreFailure("该文件没有可用于 MIV 的生成参数。") }
        _ = try ModelField.typed(values, fields: ModelField.generation)
        return values
    }

    private func save(reload: Bool) {
        if let issue = kvValidationIssue {
            if let section = issue.section { expandAdvancedSection(section) }
            message = issue.message
            return
        }
        do {
            try service.saveModel(draft)
            if reload {
                Task {
                    do { try await service.setModelLoaded(draft, loaded: true); draft.enabled = true; message = "核心正在加载新配置。" }
                    catch { message = error.localizedDescription }
                }
            } else { message = "已保存。核心下次加载此模型时生效。" }
        } catch { message = error.localizedDescription }
    }

    private func resetPage() {
        let keys: [ModelField]
        switch page {
        case .overview:
            draft.generation = [:]
            draft.displayName = ""
            draft.alias = ""
            draft.favorite = false
            draft.pinned = false
            keys = ModelField.overviewLoading
        case .acceleration: keys = ModelField.acceleration
        case .kvAccel: keys = ModelField.kvAccel
        case .advanced:
            draft.generation.removeValue(forKey: "chat_template_kwargs")
            draft.generation.removeValue(forKey: "reasoning_effort")
            keys = ModelField.advanced
        case .miv: keys = ModelField.miv
        case .profiles: profile = ""; return
        }
        for field in keys { draft.engine.removeValue(forKey: field.id) }
        message = "当前分栏已恢复继承，保存后生效。"
    }
}

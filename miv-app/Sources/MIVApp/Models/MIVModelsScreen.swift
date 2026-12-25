import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct MIVModelsScreen: View {
    @ObservedObject var service: CoreService
    @EnvironmentObject private var navigation: NavigationState
    @Environment(\.omlxTheme) private var theme

    @State private var pendingDelete: MIVLibraryModel?
    @State private var deletingID: String?
    @State private var isRefreshingLibrary = false
    @State private var showDraftModels = false
    @State private var notice: String?

    private var managed: Bool { service.settings.mode == .managed }

    private enum ActiveEntry: Identifiable {
        case loaded(CoreModel, transition: CoreModelTransition?)
        case yielded(CoreYieldedModel)
        case transitioning(CoreModelTransition)

        var id: String {
            switch self {
            case .loaded(let m, _): return m.id
            case .yielded(let y): return "yielded:\(y.id)"
            case .transitioning(let t): return t.id
            }
        }
    }

    private var activeEntries: [ActiveEntry] {
        var entries: [ActiveEntry] = []
        var seen = Set<String>()
        for m in service.models {
            seen.insert(m.id)
            let t = service.modelTransitions[m.id]
            entries.append(.loaded(m, transition: (t?.isActive == true) ? t : nil))
        }
        for y in service.yieldedModels where !seen.contains(y.id) {
            seen.insert(y.id)
            if let t = service.modelTransitions[y.id], t.isActive {
                entries.append(.transitioning(t))
            } else {
                entries.append(.yielded(y))
            }
        }
        let extra = service.modelTransitions.values
            .filter { $0.isActive && !seen.contains($0.id) }
            .sorted { $0.id.localizedStandardCompare($1.id) == .orderedAscending }
        for t in extra {
            entries.append(.transitioning(t))
        }
        return entries
    }

    private func residentBytes(for m: CoreModel) -> Int64? {
        if let mem = m.residentMemoryBytes, mem > 0 { return Int64(mem) }
        if let hmem = service.health?.models?.first(where: { $0.id == m.id })?.residentMemoryBytes, hmem > 0 {
            return Int64(hmem)
        }
        return nil
    }

    private var totalActiveFootprint: Int64 {
        service.models.reduce(0) { sum, m in
            if let mem = residentBytes(for: m) { return sum + mem }
            if let local = service.libraryRows.first(where: { $0.apiID == m.id }) {
                return sum + service.metadata(for: local).sizeBytes
            }
            return sum
        }
    }

    private var activeSubtitle: String {
        let transitions = service.modelTransitions.values.filter(\.isActive)
        let loadingCount = transitions.filter(\.isLoading).count
        let unloadingCount = transitions.filter(\.isUnloading).count
        let yieldedCount = service.yieldedModels.count
        let allIdleStandby = yieldedCount > 0 && service.yieldedModels.allSatisfy { $0.reason == "idle_timeout" }
        let standbyWord = allIdleStandby ? "空闲待命" : "已避让待命"
        if loadingCount == 0 && unloadingCount == 0 {
            if yieldedCount > 0 {
                return "\(service.models.count) 个已加载 · \(yieldedCount) 个\(standbyWord) · \(formatBytes(totalActiveFootprint))"
            }
            return String(localized: "models.active.subtitle",
                          defaultValue: "\(service.models.count) loaded · \(formatBytes(totalActiveFootprint))")
        }
        let steadyLoadedCount = service.models.filter { !(service.modelTransitions[$0.id]?.isActive ?? false) }.count
        var parts: [String] = []
        if steadyLoadedCount > 0 {
            parts.append(String(localized: "models.active.count.loaded", defaultValue: "\(steadyLoadedCount) 个已加载"))
        }
        if yieldedCount > 0 {
            parts.append("\(yieldedCount) 个\(standbyWord)")
        }
        if loadingCount > 0 {
            parts.append(String(localized: "models.active.count.loading", defaultValue: "\(loadingCount) 个加载中"))
        }
        if unloadingCount > 0 {
            parts.append(String(localized: "models.active.count.unloading", defaultValue: "\(unloadingCount) 个卸载中"))
        }
        if totalActiveFootprint > 0 {
            parts.append(formatBytes(totalActiveFootprint))
        }
        return parts.joined(separator: " · ")
    }

    private func libraryRowView(_ item: MIVLibraryModel, isLast: Bool) -> some View {
        let active = service.models.contains { $0.id == item.apiID }
        let meta = service.metadata(for: item)
        let repack = service.activeRepacks[item.directory]
        let transition = service.transition(for: item.apiID)
        return MIVLibraryRow(
            model: item,
            meta: meta,
            repack: repack,
            transition: transition,
            isLast: isLast,
            isLoaded: active,
            isDeleting: deletingID == item.id,
            isBusy: (transition?.isActive == true) || service.isChangingModels || service.isStopping || deletingID == item.id,
            onToggleLoad: { load in change(item, load: load) },
            onCancelRepack: { service.cancelRepack(for: item.directory) },
            onToggleFavorite: {
                var edited = item
                edited.favorite.toggle()
                do { try service.saveModel(edited) } catch { notice = error.localizedDescription }
            },
            onOpenSettings: { navigation.openModelDetail(item) },
            onGoQuantize: {
                navigation.pendingQuantizeModelPath = item.directory
                navigation.section = .quantization
            },
            onRequestDelete: { pendingDelete = item }
        )
    }

    var body: some View {
        Group {
            if let model = navigation.selectedModel, managed {
                let startPage = navigation.initialModelPage.flatMap(ModelPage.init(rawValue:)) ?? .overview
                MIVModelSettings(service: service, initial: model, initialPage: startPage) {
                    navigation.clearModelDetail()
                }
                .id(model.id)
            } else if let id = navigation.inspectedModelID {
                inspectedModelView(id: id)
            } else {
                let entries = activeEntries
                let activeError = [notice, service.modelTransitionNotice, service.serviceMessage, service.libraryError]
                    .compactMap { $0?.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .first { !$0.isEmpty }
                VStack(alignment: .leading, spacing: 0) {
                    if let activeError {
                        HStack(alignment: .center, spacing: 10) {
                            Image(systemName: "exclamationmark.triangle.fill")
                                .foregroundStyle(theme.redDot)
                            Text(activeError)
                                .font(.omlxText(DesignTokens.FontSize.subheadline))
                                .foregroundStyle(theme.redDot)
                                .textSelection(.enabled)
                                .fixedSize(horizontal: false, vertical: true)
                            Spacer(minLength: 8)
                            Button("查看日志") {
                                navigation.section = .logs
                            }
                            .buttonStyle(.omlx(.normal, size: .small))
                            Button {
                                notice = nil
                                service.clearNotices()
                                service.libraryError = nil
                            } label: {
                                Image(systemName: "xmark")
                                    .font(.system(size: 11, weight: .semibold))
                            }
                            .buttonStyle(.omlx(.plain, size: .small))
                            .help("关闭提示")
                        }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 10)
                        .background(
                            RoundedRectangle(cornerRadius: 8)
                                .fill(theme.warningBg)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 8)
                                .stroke(theme.redDot.opacity(0.35), lineWidth: 1)
                        )
                        .padding(.bottom, 12)
                    }

                    // MARK: Active Models (1:1 oMLX)
                SectionHeader(
                    String(localized: "models.active.title", defaultValue: "Active Models"),
                    subtitle: activeSubtitle
                )
                ListGroup {
                    if entries.isEmpty {
                        FreeRow(isLast: true) {
                            Text(service.modelsError ?? String(localized: "models.active.empty", defaultValue: "No models loaded"))
                                .font(.omlxText(DesignTokens.FontSize.callout))
                                .foregroundStyle(theme.textTertiary)
                                .frame(maxWidth: .infinity, alignment: .center)
                                .padding(.vertical, 14)
                        }
                    } else {
                        ForEach(Array(entries.enumerated()), id: \.element.id) { idx, entry in
                            let isLast = idx == entries.count - 1
                            switch entry {
                            case .loaded(let m, let transition):
                                if let transition {
                                    activeTransitionRow(transition, loadedModel: m, isLast: isLast)
                                } else {
                                    activeRow(m, isLast: isLast)
                                }
                            case .yielded(let y):
                                activeYieldedRow(y, isLast: isLast)
                            case .transitioning(let transition):
                                activeTransitionRow(transition, loadedModel: nil, isLast: isLast)
                            }
                        }
                    }
                }

                // MARK: Model Library (1:1 oMLX — directories configured in Server → Storage)
                if managed {
                    let partition = service.partitionedLibraryRows()
                    let mainRows = partition.mainModels
                    let draftRows = partition.draftModels
                    let mainDiskBytes = mainRows.reduce(Int64(0)) { $0 + service.metadata(for: $1).sizeBytes }
                    let draftDiskBytes = draftRows.reduce(Int64(0)) { $0 + service.metadata(for: $1).sizeBytes }
                    SectionHeader(
                        String(localized: "models.library.title", defaultValue: "Model Library"),
                        subtitle: String(localized: "models.library.subtitle",
                                         defaultValue: "Models: \(mainRows.count) · \(formatBytes(mainDiskBytes)) on disk")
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
                        if mainRows.isEmpty {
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
                                    if partition.hiddenBF16Count > 0 {
                                        Text("已隐藏 \(partition.hiddenBF16Count) 个 BF16 模型（可在「量化」中使用）")
                                            .font(.omlxText(DesignTokens.FontSize.caption))
                                            .foregroundStyle(theme.textTertiary)
                                    }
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
                            ForEach(Array(mainRows.enumerated()), id: \.element.id) { idx, item in
                                libraryRowView(item, isLast: idx == mainRows.count - 1)
                            }
                        }
                    }

                    if !draftRows.isEmpty {
                        ListGroup {
                            FreeRow(isLast: !showDraftModels, verticalPadding: 7) {
                                Button {
                                    withAnimation(.easeInOut(duration: 0.16)) {
                                        showDraftModels.toggle()
                                    }
                                } label: {
                                    HStack(spacing: 6) {
                                        Image(systemName: showDraftModels ? "chevron.down" : "chevron.right")
                                            .font(.system(size: 10, weight: .semibold))
                                            .foregroundStyle(theme.textTertiary)
                                            .frame(width: 12, alignment: .center)
                                        Text("草稿模型（\(draftRows.count)）")
                                            .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .medium))
                                            .foregroundStyle(theme.textSecondary)
                                        if draftDiskBytes > 0 {
                                            Text("· \(formatBytes(draftDiskBytes))")
                                                .font(.omlxText(DesignTokens.FontSize.subheadline))
                                                .foregroundStyle(theme.textTertiary)
                                        }
                                        Spacer()
                                        Text(showDraftModels ? "收起" : "展开")
                                            .font(.omlxText(DesignTokens.FontSize.caption))
                                            .foregroundStyle(theme.textTertiary)
                                    }
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                            }
                            if showDraftModels {
                                ForEach(Array(draftRows.enumerated()), id: \.element.id) { idx, item in
                                    libraryRowView(item, isLast: idx == draftRows.count - 1)
                                }
                            }
                        }
                    }
                }

                FooterBar()
                }
            }
        }
        .onAppear { consumePendingModelPage() }
        .onChange(of: navigation.pendingModelPage) { _, _ in consumePendingModelPage() }
        .onChange(of: service.libraryRows.count) { _, _ in consumePendingModelPage() }
        .task(id: service.settings) { await service.refreshModelLibrary() }
        .onReceive(NotificationCenter.default.publisher(for: .init("MIVShowModel"))) { notification in
            guard let id = notification.object as? String else { return }
            if let found = service.libraryRows.first(where: { $0.id == id || $0.apiID == id }) {
                navigation.openModelDetail(found)
            }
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
        let memText = residentBytes(for: m).map(formatBytes) ?? (meta?.formattedSize ?? "—")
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
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.text)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .help(alias)
                }
                Spacer(minLength: 8)
                StatusPill(status: .custom(color: theme.greenDot,
                                           label: String(localized: "models.active.badge.loaded", defaultValue: "Loaded"),
                                           fillBg: true))
                Text(memText)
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
                    Button { navigation.openInspectedModel(m.id) } label: {
                        Image(systemName: "chevron.right").font(.system(size: 11))
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                }
            }
        }
        .contentShape(Rectangle())
        .onTapGesture {
            if managed, let local { navigation.openModelDetail(local) }
            else { navigation.openInspectedModel(m.id) }
        }
    }

    @ViewBuilder
    private func activeYieldedRow(_ y: CoreYieldedModel, isLast: Bool) -> some View {
        let local = service.libraryRows.first(where: { $0.apiID == y.id })
        let meta = local.map { service.metadata(for: $0) }
        let memText = y.estimatedResidentBytes.map { formatBytes(Int64(min($0, UInt64(Int64.max)))) }
            ?? (meta?.formattedSize ?? "—")
        let badgeColor: Color = (y.reason == "idle_timeout" || (y.autoRestoreEligible == true && y.kvmemPersisted != true))
            ? theme.blueDot
            : theme.amberDot
        let badgeLabel: String = {
            if y.reason == "idle_timeout" {
                return y.kvmemPersisted == true ? "空闲待命 · KV已落盘" : "空闲待命"
            }
            if y.kvmemPersisted == true {
                return "已避让待命 · KV已落盘"
            }
            if y.autoRestoreEligible == true {
                return "已避让 · 冷却自动恢复"
            }
            return "已避让待命"
        }()

        FreeRow(isLast: isLast) {
            HStack(spacing: 10) {
                if (y.pinned ?? local?.pinned) == true {
                    Image(systemName: "pin.fill")
                        .font(.system(size: 11))
                        .foregroundStyle(theme.textSecondary)
                }
                Text(local?.title ?? y.id)
                    .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                    .foregroundStyle(theme.text)
                    .lineLimit(1)
                    .truncationMode(.middle)
                if let alias = local?.alias, !alias.isEmpty {
                    Text(alias)
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.text)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .help(alias)
                }
                Spacer(minLength: 8)
                StatusPill(status: .custom(color: badgeColor, label: badgeLabel, fillBg: true))
                Text(memText)
                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textSecondary)
                    .frame(minWidth: 60, alignment: .trailing)
                if managed, let local {
                    Button {
                        change(local, load: true)
                    } label: {
                        Image(systemName: "play.fill")
                            .font(.system(size: 11))
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                    .disabled(service.isChangingModels || service.isStopping)
                    .help("唤醒模型")

                    Button {
                        change(local, load: false)
                    } label: {
                        Image(systemName: "eject")
                            .font(.system(size: 12))
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                    .disabled(service.isChangingModels || service.isStopping)
                    .help("从待命列表卸载")
                }
            }
        }
        .contentShape(Rectangle())
        .onTapGesture {
            if managed, let local { navigation.openModelDetail(local) }
            else { navigation.openInspectedModel(y.id) }
        }
    }

    @ViewBuilder
    private func activeTransitionRow(_ transition: CoreModelTransition, loadedModel: CoreModel?, isLast: Bool) -> some View {
        let local = service.libraryRows.first(where: { $0.apiID == transition.id })
        let meta = local.map { service.metadata(for: $0) }
        let title = local?.title ?? transition.id
        let alias = (local?.alias.isEmpty == false ? local?.alias : nil)
            ?? (transition.alias?.isEmpty == false ? transition.alias : nil)
        let frac = MIVModelTransitionFormat.progressFraction(for: transition)
        let speedText = MIVModelTransitionFormat.formatSpeed(transition.bytesPerSecond)
        let byteText = MIVModelTransitionFormat.formatByteProgress(
            done: transition.bytesDone,
            total: transition.bytesTotal ?? (meta.map { $0.sizeBytes > 0 ? UInt64($0.sizeBytes) : 0 })
        )
        let phaseText = MIVModelTransitionFormat.phaseLabel(for: transition)

        FreeRow(isLast: isLast, verticalPadding: 10) {
            VStack(alignment: .leading, spacing: 7) {
                HStack(spacing: 10) {
                    if local?.pinned == true {
                        Image(systemName: "pin.fill")
                            .font(.system(size: 11))
                            .foregroundStyle(theme.textSecondary)
                    }
                    Text(title)
                        .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                        .foregroundStyle(theme.text)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    if let alias, !alias.isEmpty {
                        Text(alias)
                            .font(.omlxText(DesignTokens.FontSize.subheadline))
                            .foregroundStyle(theme.textSecondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .help(alias)
                    }
                    Spacer(minLength: 8)
                    if transition.isUnloading {
                        StatusPill(status: .custom(
                            color: theme.amberDot,
                            label: String(localized: "models.active.badge.unloading", defaultValue: "Unloading"),
                            fillBg: true
                        ))
                        if let mem = loadedModel.flatMap(residentBytes(for:)).map(formatBytes) ?? meta?.formattedSize {
                            Text(mem)
                                .font(.omlxMono(DesignTokens.FontSize.subheadline))
                                .foregroundStyle(theme.textSecondary)
                                .frame(minWidth: 60, alignment: .trailing)
                        }
                        ProgressView()
                            .controlSize(.small)
                            .frame(width: 24, height: 24)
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
                                .padding(.horizontal, 6)
                                .padding(.vertical, 2)
                                .background(theme.accentSoft, in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                        }
                        Text(MIVModelTransitionFormat.percentText(for: transition))
                            .font(.omlxMono(DesignTokens.FontSize.subheadline, weight: .semibold))
                            .monospacedDigit()
                            .foregroundStyle(theme.textSecondary)
                            .frame(minWidth: 36, alignment: .trailing)
                    }
                }

                if transition.isLoading {
                    VStack(alignment: .leading, spacing: 4) {
                        ProgressBar(progress: max(0.015, frac), colors: [theme.blueDot, theme.accent])
                        HStack(spacing: 6) {
                            ProgressView()
                                .controlSize(.mini)
                                .scaleEffect(0.75)
                                .frame(width: 12, height: 12)
                            Text(phaseText)
                                .font(.omlxText(DesignTokens.FontSize.subheadline))
                                .foregroundStyle(theme.textSecondary)
                                .lineLimit(1)
                            Spacer(minLength: 8)
                            if let byteText {
                                Text(byteText)
                                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                                    .monospacedDigit()
                                    .foregroundStyle(theme.textSecondary)
                                    .lineLimit(1)
                            }
                        }
                    }
                } else if transition.isUnloading {
                    Text(phaseText)
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textSecondary)
                        .lineLimit(1)
                }
            }
        }
        .contentShape(Rectangle())
        .onTapGesture {
            if managed, let local { navigation.openModelDetail(local) }
        }
    }

    @ViewBuilder
    private func inspectedModelView(id: String) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                if let model = service.models.first(where: { $0.id == id }) {
                    ListGroup {
                        Row(label: "上下文窗口") { Text(model.maxModelLen.map(String.init) ?? "—").font(.omlxMono(DesignTokens.FontSize.callout)) }
                        Row(label: "并发槽位") { Text(model.maxConcurrency.map(String.init) ?? "—").font(.omlxMono(DesignTokens.FontSize.callout)) }
                        Row(label: "KV 缓存格式") { Text(model.kvDtype ?? "—").font(.omlxMono(DesignTokens.FontSize.callout)) }
                        Row(label: "推测解码后端") { Text(model.specBackend ?? "—").font(.omlxMono(DesignTokens.FontSize.callout)) }
                        if let ple = model.pleResidencyEffective, !ple.isEmpty {
                            let pleLabel: String = {
                                let mode = ple == "mmap" ? "SSD Offload (mmap)" : "常驻统一内存 (resident)"
                                var parts: [String] = []
                                if let fmt = model.pleFormat, !fmt.isEmpty {
                                    if let file = model.pleArtifactFile, !file.isEmpty, file != "embedded" {
                                        parts.append("\(fmt.uppercased()) (\(file))")
                                    } else {
                                        parts.append(fmt.uppercased())
                                    }
                                }
                                parts.append(mode)
                                if let tbl = model.pleTableBytes, tbl > 0 {
                                    let res = model.pleResidentBytes ?? 0
                                    parts.append("表 \(MIVModelTransitionFormat.formatBytes(Int64(min(tbl, UInt64(Int64.max)))))")
                                    parts.append("GPU \(MIVModelTransitionFormat.formatBytes(Int64(min(res, UInt64(Int64.max)))))")
                                }
                                return parts.joined(separator: " · ")
                            }()
                            Row(label: "Engram 存储") { Text(pleLabel).font(.omlxMono(DesignTokens.FontSize.callout)) }
                        }
                        Row(label: "运行后端", isLast: true) { Text(model.backendMode ?? "—").font(.omlxMono(DesignTokens.FontSize.callout)) }
                    }
                    .padding(.top, 14)
                    PrefillRuntimeSection(model: model)
                    KvAccelRuntimeSection(model: model)
                } else {
                    FooterBar(hint: service.modelsError ?? "当前模型列表中没有此模型。")
                }
            }
            .frame(maxWidth: 1200, alignment: .topLeading)
            .frame(maxWidth: .infinity, alignment: .top)
            .padding(.horizontal, 6)
            .padding(.bottom, 36)
        }
        .scrollContentBackground(.hidden)
        .onAppear {
            navigation.detailTitle = id
            navigation.detailSubtitle = nil
        }
        .toolbar {
            ToolbarItem(placement: .navigation) {
                Button {
                    navigation.clearModelDetail()
                } label: {
                    Label(String(localized: "settings.header.back_to_models", defaultValue: "Back to Models"),
                          systemImage: "chevron.left")
                        .labelStyle(.iconOnly)
                }
            }
        }
    }

    private func consumePendingModelPage() {
        guard let raw = navigation.pendingModelPage, let target = ModelPage(rawValue: raw) else { return }
        if managed {
            if navigation.selectedModel == nil {
                let activeIDs = Set(service.models.map(\.id))
                if let candidate = service.libraryRows.first(where: { activeIDs.contains($0.apiID) })
                    ?? service.partitionedLibraryRows().mainModels.first
                    ?? service.libraryRows.first {
                    navigation.openModelDetail(candidate, page: target.rawValue)
                }
            }
            guard navigation.selectedModel != nil else { return }
            navigation.pendingModelPage = nil
            navigation.initialModelPage = target.rawValue
            NotificationCenter.default.post(name: .init("MIVSelectModelPage"), object: target.rawValue)
        } else {
            navigation.pendingModelPage = nil
            if navigation.inspectedModelID == nil, let first = service.models.first?.id {
                navigation.openInspectedModel(first)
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
        MIVModelTransitionFormat.formatBytes(bytes)
    }
}

enum MIVModelTransitionFormat {
    static func progressFraction(for transition: CoreModelTransition) -> Double {
        min(1.0, max(0.0, transition.progress ?? 0.0))
    }

    static func percentText(for transition: CoreModelTransition) -> String {
        "\(Int((progressFraction(for: transition) * 100.0).rounded()))%"
    }

    static func formatBytes(_ bytes: Int64) -> String {
        let b = Double(max(0, bytes))
        if b >= 1024 * 1024 * 1024 { return String(format: "%.1f GB", b / (1024 * 1024 * 1024)) }
        if b >= 1024 * 1024 { return String(format: "%.0f MB", b / (1024 * 1024)) }
        if b >= 1024 { return String(format: "%.0f KB", b / 1024) }
        return "0 B"
    }

    static func formatSpeed(_ bytesPerSecond: Double?) -> String? {
        guard let bps = bytesPerSecond, bps.isFinite, bps >= 1024 else { return nil }
        let gib = 1024.0 * 1024.0 * 1024.0
        let mib = 1024.0 * 1024.0
        if bps >= gib { return String(format: "%.1f GB/s", bps / gib) }
        if bps >= mib { return String(format: "%.0f MB/s", bps / mib) }
        return String(format: "%.0f KB/s", bps / 1024.0)
    }

    static func formatByteProgress(done: UInt64?, total: UInt64?) -> String? {
        guard let total, total > 0 else { return nil }
        let totalI64 = Int64(min(total, UInt64(Int64.max)))
        guard let done, done > 0 else { return formatBytes(totalI64) }
        let doneI64 = Int64(min(done, total))
        let gib = Double(1024 * 1024 * 1024)
        if Double(totalI64) >= gib {
            return String(format: "%.1f / %.1f GB", Double(doneI64) / gib, Double(totalI64) / gib)
        }
        return "\(formatBytes(doneI64)) / \(formatBytes(totalI64))"
    }

    static func phaseLabel(for transition: CoreModelTransition) -> String {
        if transition.isUnloading {
            return String(localized: "models.active.phase.unloading", defaultValue: "正在释放 GPU 权重与缓存…")
        }
        switch transition.phase ?? "" {
        case "preparing":
            return String(localized: "models.active.phase.preparing", defaultValue: "准备加载权重…")
        case "verifying":
            return String(localized: "models.active.phase.verifying", defaultValue: "校验权重文件")
        case "uploading":
            return String(localized: "models.active.phase.uploading", defaultValue: "加载权重到 GPU")
        case "draft_verifying":
            return String(localized: "models.active.phase.draft_verifying", defaultValue: "校验草稿模型")
        case "draft_uploading":
            return String(localized: "models.active.phase.draft_uploading", defaultValue: "加载草稿模型")
        case "engram_verifying":
            return String(localized: "models.active.phase.engram_verifying", defaultValue: "校验 Engram 权重")
        case "engram_uploading":
            return String(localized: "models.active.phase.engram_uploading", defaultValue: "加载 Engram 权重")
        case "initializing":
            return String(localized: "models.active.phase.initializing", defaultValue: "初始化推理引擎…")
        case "ready":
            return String(localized: "models.active.phase.ready", defaultValue: "权重已就绪，等待服务响应…")
        default:
            return String(localized: "models.active.phase.loading", defaultValue: "正在加载模型…")
        }
    }
}

// 1:1 oMLX 0.8.4 LibraryRow: star LEFT -> monochrome ModelIconTile -> title + single quiet
// monochrome metadata line -> hover-only Copy + Trash (fixed width, zero layout shift) ->
// crisp circular LoadToggle -> chevron.right.
private struct MIVLibraryRow: View {
    let model: MIVLibraryModel
    let meta: MIVModelMetadata
    let repack: MIVRepackProgress?
    let transition: CoreModelTransition?
    let isLast: Bool
    let isLoaded: Bool
    let isDeleting: Bool
    let isBusy: Bool
    let onToggleLoad: (Bool) -> Void
    let onCancelRepack: () -> Void
    let onToggleFavorite: () -> Void
    let onOpenSettings: () -> Void
    let onGoQuantize: () -> Void
    let onRequestDelete: () -> Void

    @Environment(\.omlxTheme) private var theme
    @State private var isHovered = false

    private var showsHoverActions: Bool { isHovered || isDeleting }

    private var typeLabel: String {
        if meta.isDraft {
            return String(localized: "models.library.type.draft", defaultValue: "草稿模型")
        }
        switch meta.modelType {
        case "vlm": return "VLM"
        case "embedding": return "Embedding"
        case "reranker": return "Reranker"
        case "decision": return "Decision"
        case "audio_stt": return "Audio STT"
        case "audio_tts": return "Audio TTS"
        case "audio_sts": return "Audio STS"
        case "audio": return "Audio"
        default: return "LLM"
        }
    }

    private var metadataLineParts: [String] {
        var parts: [String] = [typeLabel, meta.formattedSize]
        if meta.hasNativeMIV {
            parts.append(".miv")
        }
        let fmt = meta.weightFormat.trimmingCharacters(in: .whitespacesAndNewlines)
        if !fmt.isEmpty && fmt != ".miv" {
            parts.append(fmt)
        }
        if meta.isInHFCache {
            parts.append(String(localized: "models.library.hf_cache.badge", defaultValue: "HF cache"))
        }
        return parts
    }

    private var hereticBadgeLabel: String? {
        let id = meta.identity
        if id.mivManifestSHA16 == "52d3ed0a185b1a5a"
            || id.sourceRepoID.lowercased() == "scoltzero/qwen4-35b-a3b-mivfp4e-heretic-mlx-trial33"
            || (id.derivativeFamily == "heretic-mlx" && id.derivativeTrialID == 33) {
            return "heretic-mlx · Trial 33"
        }
        if id.derivativeFamily == "heretic-mlx" {
            return id.derivativeTrialID.map { "heretic-mlx · Trial \($0)" } ?? "heretic-mlx"
        }
        return nil
    }

    var body: some View {
        FreeRow(isLast: isLast, verticalPadding: 8) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 10) {
                    favoriteButton
                    ModelIconTile(systemSymbol: meta.systemSymbol)
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 6) {
                            Text(model.title)
                                .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                                .foregroundStyle(meta.capability == .unsupported ? theme.textSecondary : theme.text)
                                .lineLimit(1)
                                .truncationMode(.tail)
                            if let hereticBadgeLabel {
                                let isTrial33 = hereticBadgeLabel == "heretic-mlx · Trial 33"
                                Text(hereticBadgeLabel)
                                    .font(.omlxText(DesignTokens.FontSize.caption, weight: .semibold))
                                    .foregroundStyle(theme.accent)
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 1)
                                    .background(theme.accentSoft, in: Capsule())
                                    .help(isTrial33
                                          ? String(localized: "models.library.heretic_trial33.help",
                                                   defaultValue: "heretic-mlx uncensored derivative (ARA Trial 33 · L19–28 · Refusals 85→7/100 · KL 0.0526)")
                                          : hereticBadgeLabel)
                            }
                            if meta.isIncomplete {
                                Text("文件不完整")
                                    .font(.omlxText(DesignTokens.FontSize.caption, weight: .semibold))
                                    .foregroundStyle(theme.warningText)
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 1)
                                    .background(theme.warningBg, in: Capsule())
                                    .help(meta.capabilityReason)
                            }
                        }
                        details
                    }
                    Spacer(minLength: 8)
                    HStack(spacing: 10) {
                        HStack(spacing: 2) {
                            CopyIconButton(
                                value: model.alias.isEmpty ? model.apiID : model.alias,
                                helpText: model.alias.isEmpty
                                    ? String(localized: "common.copy_model_id", defaultValue: "Copy model ID")
                                    : String(localized: "models.library.copy_alias", defaultValue: "Copy alias")
                            )
                            removeButton
                        }
                        .opacity(showsHoverActions ? 1 : 0)
                        .allowsHitTesting(showsHoverActions)

                        actionControl

                        Button(action: onOpenSettings) {
                            Image(systemName: "chevron.right")
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(theme.textTertiary)
                                .frame(width: 18, height: 24)
                                .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .help(String(localized: "models.library.settings.help", defaultValue: "Settings"))
                    }
                    .fixedSize(horizontal: true, vertical: false)
                    .layoutPriority(1)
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
                        Button(String(localized: "common.cancel", defaultValue: "取消"), action: onCancelRepack)
                            .buttonStyle(.omlx(.plain, size: .small))
                    }
                    .padding(.leading, 48)
                } else if let transition, transition.isActive {
                    if transition.isLoading {
                        let frac = MIVModelTransitionFormat.progressFraction(for: transition)
                        let speedText = MIVModelTransitionFormat.formatSpeed(transition.bytesPerSecond)
                        let byteText = MIVModelTransitionFormat.formatByteProgress(
                            done: transition.bytesDone,
                            total: transition.bytesTotal ?? (meta.sizeBytes > 0 ? UInt64(meta.sizeBytes) : nil)
                        )
                        VStack(alignment: .leading, spacing: 4) {
                            HStack(spacing: 8) {
                                ProgressBar(progress: max(0.015, frac), colors: [theme.blueDot, theme.accent])
                                if let speedText {
                                    Text(speedText)
                                        .font(.omlxMono(11, weight: .semibold))
                                        .monospacedDigit()
                                        .foregroundStyle(theme.accent)
                                        .fixedSize()
                                }
                                Text(MIVModelTransitionFormat.percentText(for: transition))
                                    .font(.omlxMono(11, weight: .semibold))
                                    .monospacedDigit()
                                    .foregroundStyle(theme.textSecondary)
                                    .frame(width: 34, alignment: .trailing)
                            }
                            HStack(spacing: 6) {
                                Text(MIVModelTransitionFormat.phaseLabel(for: transition))
                                    .font(.omlxText(11))
                                    .foregroundStyle(theme.textSecondary)
                                    .lineLimit(1)
                                Spacer(minLength: 8)
                                if let byteText {
                                    Text(byteText)
                                        .font(.omlxMono(11))
                                        .monospacedDigit()
                                        .foregroundStyle(theme.textSecondary)
                                        .lineLimit(1)
                                }
                            }
                        }
                        .padding(.leading, 48)
                    } else if transition.isUnloading {
                        HStack(spacing: 6) {
                            ProgressView()
                                .controlSize(.mini)
                                .scaleEffect(0.75)
                                .frame(width: 12, height: 12)
                            Text(MIVModelTransitionFormat.phaseLabel(for: transition))
                                .font(.omlxText(11))
                                .foregroundStyle(theme.amberDot)
                                .lineLimit(1)
                        }
                        .padding(.leading, 48)
                    }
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
                Button(String(localized: "models.library.copy_alias", defaultValue: "Copy alias")) {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(model.alias, forType: .string)
                }
            }
            if meta.capability == .needsQuantize || meta.canQuantize || meta.isDraft {
                Button(meta.isDraft ? "前往量化草稿 (Q8 / MIVFP4)…" : "前往量化为 MIVFP4…", action: onGoQuantize)
            }
            Button(String(localized: "models.library.settings.help", defaultValue: "Settings"), action: onOpenSettings)
            Button("在访达中显示") {
                NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: model.directory)])
            }
            Divider()
            Button(String(localized: "models.library.remove.help", defaultValue: "Remove from disk"),
                   role: .destructive, action: onRequestDelete)
                .disabled(isBusy || repack != nil)
        }
    }

    private var favoriteButton: some View {
        Button(action: onToggleFavorite) {
            Image(systemName: model.favorite ? "star.fill" : "star")
                .font(.system(size: 12))
                .foregroundStyle(model.favorite ? Color.yellow : theme.textTertiary)
        }
        .buttonStyle(.plain)
        .help(model.favorite
              ? String(localized: "models.library.favorite_on.help", defaultValue: "Favorite — click to remove")
              : String(localized: "models.library.favorite_off.help", defaultValue: "Add to favorites"))
    }

    private var details: some View {
        HStack(spacing: 0) {
            if !model.alias.isEmpty {
                Text(model.alias)
                    .foregroundStyle(theme.text)
                    .truncationMode(.middle)
                Text(" · ").fixedSize()
            }
            if model.title != model.apiID {
                Text("\(model.apiID) · ")
                    .truncationMode(.middle)
            }
            Text(metadataLineParts.joined(separator: " · "))
                .fixedSize()
        }
        .font(.omlxText(DesignTokens.FontSize.subheadline))
        .foregroundStyle(theme.textSecondary)
        .lineLimit(1)
    }

    private var removeButton: some View {
        Button(action: onRequestDelete) {
            if isDeleting {
                ProgressView()
                    .controlSize(.mini)
            } else {
                Image(systemName: "trash")
                    .font(.system(size: 11))
                    .foregroundStyle(theme.textSecondary)
            }
        }
        .buttonStyle(.omlx(.plain, size: .small))
        .disabled(isBusy || repack != nil)
        .help(String(localized: "models.library.remove.help", defaultValue: "Remove from disk"))
    }

    @ViewBuilder
    private var actionControl: some View {
        if repack != nil {
            ProgressView()
                .controlSize(.small)
                .frame(width: 24, height: 24)
        } else {
            switch meta.capability {
            case .ready:
                if meta.isDraft {
                    Text(String(localized: "models.library.type.draft", defaultValue: "草稿模型"))
                        .font(.omlxText(DesignTokens.FontSize.caption, weight: .medium))
                        .foregroundStyle(theme.textSecondary)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 3)
                        .background(theme.controlBg, in: Capsule())
                        .overlay(Capsule().strokeBorder(theme.groupBorder, lineWidth: 0.5))
                } else {
                    MIVLoadToggle(
                        isLoaded: isLoaded,
                        isLoading: isBusy,
                        onLoad: { onToggleLoad(true) },
                        onUnload: { onToggleLoad(false) }
                    )
                }
            case .needsRepack:
                Button(String(localized: "models.library.action.convert", defaultValue: "转换")) {
                    onToggleLoad(true)
                }
                .buttonStyle(.omlx(.normal, size: .small))
                .disabled(isBusy)
                .help(meta.capabilityReason.isEmpty
                      ? "自动无损重排打包为 .miv"
                      : meta.capabilityReason)
            case .needsQuantize:
                Button(String(localized: "models.library.action.quantize", defaultValue: "去量化"), action: onGoQuantize)
                    .buttonStyle(.omlx(.normal, size: .small))
                    .help(meta.capabilityReason)
            case .unsupported:
                Text(String(localized: "models.library.capability.unsupported", defaultValue: "不支持"))
                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textTertiary)
                    .help(meta.capabilityReason)
            }
        }
    }
}

/// 1:1 oMLX 0.8.4 circular SF Symbol load/unload control.
private struct MIVLoadToggle: View {
    let isLoaded: Bool
    let isLoading: Bool
    let onLoad: () -> Void
    let onUnload: () -> Void

    @Environment(\.omlxTheme) private var theme
    @State private var isHovered = false

    var body: some View {
        Button(action: isLoaded ? onUnload : onLoad) {
            Group {
                if isLoading {
                    ProgressView()
                        .controlSize(.small)
                } else {
                    Image(systemName: symbol)
                        .foregroundStyle(isLoaded || isHovered ? theme.text : theme.textSecondary)
                }
            }
            .font(.system(size: 17))
            .frame(width: 24, height: 24)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(isLoading)
        .onHover { isHovered = $0 }
        .help(label)
        .accessibilityLabel(Text(label))
    }

    private var symbol: String {
        if isLoaded {
            return isHovered ? "eject.circle.fill" : "checkmark.circle.fill"
        }
        return isHovered ? "arrow.up.circle.fill" : "arrow.up.circle"
    }

    private var label: String {
        isLoaded
            ? String(localized: "models.library.unload", defaultValue: "Unload")
            : String(localized: "models.library.load", defaultValue: "Load")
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
        case .profiles:
            String(localized: "settings.profiles.row.title", defaultValue: "配置档")
        default:
            rawValue
        }
    }
}

private struct MIVModelSettings: View {
    @ObservedObject var service: CoreService
    @EnvironmentObject private var navigation: NavigationState
    @Environment(\.omlxTheme) private var theme
    @State private var draft: MIVLibraryModel
    @State private var page: ModelPage
    @State private var message: String?

    // Global fallback profiles + top-right ... menu state
    @State private var globalProfiles: [MIVCustomConfigPreset]
    @State private var pendingResetAll = false
    @State private var notImplementedMessage: String?

    // Collapsed-by-default advanced DisclosureGroups inside KV & Prefill Acceleration
    @State private var expandActKV = false
    @State private var expandKVMem = false
    @State private var expandRope = false
    @State private var expandPrefill = false

    var back: () -> Void

    init(service: CoreService, initial: MIVLibraryModel, initialPage: ModelPage = .overview, back: @escaping () -> Void) {
        self.service = service
        var migrated = initial.migratingLegacyANE
        MIVPhaseTemperature.populateMissingDefaults(in: &migrated.generation)
        _draft = State(initialValue: migrated)
        _page = State(initialValue: initialPage)
        _globalProfiles = State(initialValue: MIVModelPresetStore.load(from: service.defaults))
        self.back = back
    }

    private var running: CoreModel? { service.models.first { $0.id == draft.apiID } }
    private var reportedReasoningEfforts: [String] {
        if let levels = running?.capabilities?.thinking?.reasoningEffort?.levels, !levels.isEmpty {
            return levels
        }
        if let levels = running?.reasoningEfforts, !levels.isEmpty {
            return levels
        }
        if MIVPresetModelFamily.detect(modelID: draft.apiID, directory: draft.directory) == .muse_glimmer_15_30b {
            return ["low", "medium", "high", "xhigh"]
        }
        return []
    }
    private var reportedDefaultReasoningEffort: String? {
        if let def = running?.capabilities?.thinking?.reasoningEffort?.defaultLevel, !def.isEmpty {
            return def
        }
        if MIVPresetModelFamily.detect(modelID: draft.apiID, directory: draft.directory) == .muse_glimmer_15_30b {
            return "xhigh"
        }
        return nil
    }
    private var configured: MIVConfiguredModel? {
        service.configuredModels.first { CoreService.normalPath($0.directory) == draft.directory && (draft.sourceID == nil || $0.id == draft.sourceID) }
    }
    private var inheritedEngine: [String: String] { configured?.engine ?? [:] }
    private var effectiveSharedSsdPoolEnabled: Bool {
        if let livePool = service.health?.ssdCachePool {
            return livePool.mode.lowercased() != "off"
        }
        return MIVManagementSettings.normalizedSsdCacheMode(MIVManagement.settings.ssdCacheMode) != "off"
    }

    private var effectiveSharedSsdPoolTotalGB: Double? {
        if let livePool = service.health?.ssdCachePool {
            if livePool.mode.lowercased() == "off" { return nil }
            return Double(livePool.totalQuotaBytes) / Double(1 << 30)
        }
        return MIVManagement.effectiveSsdPoolTotalGB(for: MIVManagement.settings)
    }

    private var kvValidationIssue: MIVKVAccelValidationIssue? {
        MIVKVAccelValidation.detailedWarning(
            engine: draft.engine,
            inherited: inheritedEngine,
            sharedSsdPoolTotalGB: effectiveSharedSsdPoolTotalGB,
            sharedSsdPoolEnabled: effectiveSharedSsdPoolEnabled
        )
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
        service.discoveredDraftModels
    }
    private var preferredCompanionDraftDir: String? {
        service.preferredCompanionDraftDir(for: draft)
    }
    private var supportsSsdOffload: Bool {
        service.metadata(for: draft).hasEngramPLE
            || running?.pleResidencyEffective != nil
            || !(draft.engine["ple_residency"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            || !(draft.engine["engram_artifact"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }
    private var pleSsdOffloadState: MIVPleSsdOffloadState {
        MIVPleSsdOffloadState(
            engine: draft.engine,
            inherited: inheritedEngine,
            runningEffective: running?.pleResidencyEffective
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
        let rawDisk = resolvedEngineValue("kvmem_disk_gb") ?? "-1"
        let trimmedDisk = rawDisk.trimmingCharacters(in: .whitespacesAndNewlines)
        let isAutoDisk = trimmedDisk.isEmpty || trimmedDisk.lowercased() == "auto"
            || (Double(trimmedDisk).map { abs($0 + 1.0) <= 1e-9 } ?? false)
        let diskLabel: String
        if isAutoDisk {
            if !effectiveSharedSsdPoolEnabled {
                diskLabel = "自动 (共用池已关)"
            } else if let poolGB = effectiveSharedSsdPoolTotalGB {
                let txt = poolGB.truncatingRemainder(dividingBy: 1) == 0
                    ? String(format: "%.0f", poolGB)
                    : String(format: "%.1f", poolGB)
                diskLabel = "自动 (共用池 ≤\(txt) GiB)"
            } else {
                diskLabel = "自动 (共用池)"
            }
        } else {
            diskLabel = "\(trimmedDisk) GiB"
        }
        let recall = resolvedEngineValue("kvmem_recall_top_pages") ?? "16"
        let prefixOn = (resolvedEngineValue("rolling_prefix_cache") ?? "true") == "true"
        let prefixTag = prefixOn
            ? String(localized: "settings.miv.kv_accel.summary.prefix_on", defaultValue: "前缀复用 开")
            : String(localized: "settings.miv.kv_accel.summary.prefix_off", defaultValue: "前缀复用 关")
        return "\(diskLabel) · Top-\(recall) · \(prefixTag)"
    }

    private var kvmemQuotaRuleCaption: String {
        if !effectiveSharedSsdPoolEnabled {
            return "全局 SSD 冷缓存池当前已关闭；请保持 -1（auto）或 0，或先在「性能 → SSD 冷缓存池」启用。"
        }
        if let poolGB = effectiveSharedSsdPoolTotalGB {
            let poolText = poolGB.truncatingRemainder(dividingBy: 1) == 0
                ? String(format: "%.0f", poolGB)
                : String(format: "%.1f", poolGB)
            return "auto (-1) 共用全局 SSD 冷缓存池（总计 \(poolText) GiB）；手动填写不可超过总盘上限 \(poolText) GiB。"
        }
        return "auto (-1) 共用全局 SSD 冷缓存池；手动填写不可超过公用池总上限。"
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

    private var serverDefaultEngine: [String: String] {
        var eng: [String: String] = [:]
        if let ctx = service.settings.maxContext { eng["max_context"] = String(ctx) }
        if let conc = service.settings.maxConcurrency { eng["max_concurrency"] = String(conc) }
        if let kv = service.settings.kvDtype, !kv.isEmpty { eng["kv_dtype"] = kv }
        if let spec = service.settings.speculativeBackend, !spec.isEmpty, spec != "auto" {
            eng[MIVSpecBackend.key] = spec
        }
        return eng
    }

    private func syncToolbarTitle() {
        if page == .overview {
            navigation.detailTitle = draft.title
            navigation.detailSubtitle = nil
        } else {
            navigation.detailTitle = page.title
            navigation.detailSubtitle = draft.title
        }
    }

    @ViewBuilder
    private var modelHeader: some View {
        let meta = service.metadata(for: draft)
        HStack(spacing: 12) {
            ModelIconTile(modelType: meta.modelType, size: 44)
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 4) {
                    Text(draft.title)
                        .font(.omlxText(DesignTokens.FontSize.title2, weight: .semibold))
                        .foregroundStyle(theme.text)
                        .lineLimit(1)
                        .truncationMode(.tail)
                    if meta.modelType == "vlm" || running?.visionEnabled == true {
                        Text("Vision")
                            .font(.omlxMono(DesignTokens.FontSize.caption, weight: .semibold))
                            .foregroundStyle(theme.accent)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(theme.accentSoft, in: Capsule())
                    }
                    CopyIconButton(value: draft.apiID)
                }
                Text([draft.title != draft.apiID ? draft.apiID : nil, meta.formattedSize]
                    .compactMap { $0 }
                    .joined(separator: " · "))
                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textSecondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                if let model = running {
                    let pleTag = model.pleResidencyEffective.flatMap { mode -> String? in
                        if mode == "mmap" { return "Engram SSD" }
                        if mode == "resident" { return "Engram UMA" }
                        return nil
                    }
                    Text("已加载 · " + [model.kvDtype, model.specBackend, pleTag, model.maxModelLen.map { "\($0) tokens" }].compactMap { $0 }.joined(separator: " · "))
                        .font(.omlxMono(DesignTokens.FontSize.caption))
                        .foregroundStyle(theme.greenDot)
                }
            }
            .layoutPriority(1)
            Spacer()
            Button {
                NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: draft.directory)])
            } label: {
                Label("在访达中显示", systemImage: "folder")
                    .labelStyle(.iconOnly)
            }
            .buttonStyle(.omlx(.plain, size: .small))
            .help("在访达中显示")
        }
        .padding(.horizontal, 14)
        .padding(.bottom, 10)
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 0) {
                switch page {
                case .overview:
                    modelHeader

                    // 1:1 oMLX 0.8.4 `配置档` row directly below Model Header (neutral monochrome tile, zero purple!)
                    ListGroup {
                        NavRow(
                            label: String(localized: "settings.profiles.row.title", defaultValue: "配置档"),
                            value: draft.activeProfile?.name ?? String(localized: "profile.banner.defaults.title", defaultValue: "无配置文件"),
                            isLast: true,
                            action: { page = .profiles }
                        ) {
                            ModelIconTile(systemSymbol: "square.3.layers.3d", size: 26)
                        }
                    }
                    .padding(.bottom, 4)

                    SectionHeader(String(localized: "settings.basic.section", defaultValue: "Basic"))
                    ListGroup {
                        Row(label: "显示名称", sublabel: "在本机模型库和菜单栏中显示。") {
                            TextInput(text: $draft.displayName, placeholder: draft.apiID, width: .controlMedium)
                        }
                        Row(label: "API 别名", sublabel: "客户端可使用别名或原有模型标识。") {
                            TextInput(text: $draft.alias, placeholder: draft.apiID, mono: true, width: .controlMedium)
                        }
                        Row(label: "固定在内存中", sublabel: "内存压力下优先保留权重；仅在极端紧急压力下暂存落盘并在内存恢复后自动拉起。") {
                            RowSwitch(isOn: $draft.pinned)
                        }
                        Row(label: "收藏", sublabel: "在模型库中优先显示。", isLast: true) {
                            RowSwitch(isOn: $draft.favorite)
                        }
                    }

                    overviewLoadingSection

                    let isVisionModel = service.metadata(for: draft).modelType == "vlm"
                        || running?.visionEnabled == true
                        || !(draft.engine["vision_max_pixels"] ?? "").isEmpty
                    if isVisionModel {
                        overviewVisionSection
                    }

                    ListGroup {
                        pageRow(.acceleration, symbol: "bolt.fill", gradient: SquircleGradient.performance, value: specSummary)
                        pageRow(.kvAccel, symbol: "cylinder.split.1x2.fill", gradient: SquircleGradient.throughputBench, value: kvAccelSummary)
                        pageRow(.advanced, symbol: "gearshape.fill", gradient: SquircleGradient.server)
                        pageRow(.miv, symbol: "cpu.fill", gradient: SquircleGradient.quantization, value: MIVPhaseTemperature.summary(in: draft.generation), last: true)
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
                        .padding(.top, 8)

                case .kvAccel:
                    kvAndPrefillAccelerationPage
                        .padding(.top, 8)

                case .advanced:
                    fields(ModelField.advanced, title: "适配器与模板")
                    fields(ModelField.generation.filter { ["reasoning_effort", "chat_template_kwargs"].contains($0.id) },
                           title: "对话模板参数", generation: true)
                    if MIVPresetModelFamily.detect(modelID: draft.apiID, directory: draft.directory) == .muse_glimmer_15_30b {
                        HintLine(text: String(
                            localized: "settings.miv.muse15.reasoning_effort.hint",
                            defaultValue: "Muse-Glimmer 模板使用 reasoning_effort（low / medium / high / xhigh，默认 xhigh）而非 enable_thinking；Anthropic 接口请使用 thinking: adaptive/enabled，切勿传 thinking.type=disabled。"
                        ))
                        .padding(.horizontal, 28)
                        .padding(.top, 10)
                    }

                case .miv:
                    HStack(alignment: .firstTextBaseline) {
                        SectionHeader(
                            String(localized: "settings.miv.phase_temp.section.title", defaultValue: "Dynamic Temperature Routing"),
                            subtitle: String(localized: "settings.miv.phase_temp.section.sub",
                                             defaultValue: "Automatically switches temperature across <think>, Answer, and <tool_call> phases within a single generation whenever the client omits explicit temperature.")
                        )
                        Spacer()
                        Button(String(localized: "settings.miv.phase_temp.restore_defaults", defaultValue: "Restore Defaults")) {
                            MIVPhaseTemperature.applyRecommendedDefaults(to: &draft.generation)
                            message = String(localized: "settings.miv.phase_temp.restored_msg",
                                             defaultValue: "Restored default phase temperatures (0.65 / 0.4 / 0.2). Save to apply.")
                        }
                        .buttonStyle(.omlx(.normal, size: .small))
                        .padding(.trailing, 14)
                    }
                    ListGroup {
                        ForEach(MIVPhaseTemperature.allCases) { phase in
                            let binding = Binding<String>(
                                get: { draft.generation[phase.rawValue] ?? "" },
                                set: { draft.generation[phase.rawValue] = $0 }
                            )
                            Row(label: phase.label,
                                sublabel: phase.detail,
                                mivSetting: true,
                                isLast: phase == MIVPhaseTemperature.allCases.last) {
                                TextInput(text: binding, placeholder: phase.recommendedValue, mono: true, width: .controlCompact)
                            }
                        }
                    }

                    fields(ModelField.miv, title: String(localized: "settings.miv.engram.section.title", defaultValue: "Engram 与外部存储"))

                    SectionHeader("配置来源", subtitle: "单模型设置优先于本机启动默认值及 TOML。留空继承原配置；调整存储位置需要重新加载模型。")
                    ListGroup {
                        Row(label: "外部配置文件", sublabel: service.effectiveConfigURL?.path ?? "使用核心内置默认值", isLast: true) {
                            if let url = service.effectiveConfigURL {
                                Button("在访达中显示") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
                                    .buttonStyle(.omlx(.normal, size: .small))
                            }
                        }
                    }

                case .profiles:
                    let meta = service.metadata(for: draft)
                    MIVProfilesSubpage(
                        draft: $draft,
                        globalProfiles: $globalProfiles,
                        inheritedEngine: inheritedEngine,
                        preferredCompanionDraftDir: preferredCompanionDraftDir,
                        nativeContextTokens: meta.nativeContextLength,
                        hasEmbeddedMTP: meta.hasEmbeddedMTP,
                        serverDefaultEngine: serverDefaultEngine,
                        serverDefaultGeneration: service.globalGeneration,
                        defaults: service.defaults,
                        onPersistModel: {
                            do { try service.saveModel(draft) }
                            catch { message = error.localizedDescription }
                        },
                        onMessage: { msg in message = msg },
                        onEditServer: { navigation.section = .server }
                    )
                    .padding(.top, 14)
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
            .frame(maxWidth: 1200, alignment: .topLeading)
            .frame(maxWidth: .infinity, alignment: .top)
            .padding(.horizontal, 6)
            .padding(.bottom, 36)
        }
        // Each subpage resets cleanly to top scroll offset (1:1 oMLX 0.8.4 ModelSettingsScreen).
        .id(page)
        .scrollContentBackground(.hidden)
        .toolbar {
            ToolbarItem(placement: .navigation) {
                Button {
                    if page != .overview { page = .overview }
                    else { back() }
                } label: {
                    Label(page == .overview
                          ? String(localized: "settings.header.back_to_models", defaultValue: "Back to Models")
                          : String(localized: "settings.header.back_to_model", defaultValue: "Back to Model Settings"),
                          systemImage: "chevron.left")
                        .labelStyle(.iconOnly)
                }
            }
            ToolbarItem(placement: .primaryAction) {
                Menu {
                    Button(String(localized: "settings.actions.optimal", defaultValue: "下载社区最优配置…")) {
                        notImplementedMessage = String(localized: "settings.actions.optimal.not_implemented",
                                                       defaultValue: "社区最优配置下载功能尚未实现。")
                    }
                    Button(String(localized: "settings.actions.recipe", defaultValue: "应用自定义配方…")) {
                        notImplementedMessage = String(localized: "settings.actions.recipe.not_implemented",
                                                       defaultValue: "自定义配方导入功能尚未实现。")
                    }
                    Button(String(localized: "settings.actions.submit_perf", defaultValue: "提交配置性能…")) {
                        notImplementedMessage = String(localized: "settings.actions.submit_perf.not_implemented",
                                                       defaultValue: "配置性能提交功能尚未实现。")
                    }
                    Divider()
                    Button(String(localized: "settings.actions.reset", defaultValue: "重置为默认…"), role: .destructive) {
                        pendingResetAll = true
                    }
                } label: {
                    Label(String(localized: "settings.actions.menu", defaultValue: "Settings Actions"),
                          systemImage: "ellipsis.circle")
                }
                .help(String(localized: "settings.actions.menu", defaultValue: "Settings Actions"))
            }
        }
        .onAppear { syncToolbarTitle() }
        .onChange(of: page) { _, _ in syncToolbarTitle() }
        .onChange(of: draft.displayName) { _, _ in syncToolbarTitle() }
        .onReceive(NotificationCenter.default.publisher(for: .init("MIVSelectModelPage"))) { notification in
            guard let raw = notification.object as? String, let target = ModelPage(rawValue: raw) else { return }
            page = target
        }
        .alert(String(localized: "common.not_implemented.title", defaultValue: "尚未实现"),
               isPresented: Binding(get: { notImplementedMessage != nil }, set: { if !$0 { notImplementedMessage = nil } })) {
            Button(String(localized: "common.ok", defaultValue: "好"), role: .cancel) { notImplementedMessage = nil }
        } message: {
            Text(notImplementedMessage ?? "")
        }
        .confirmationDialog(
            String(localized: "settings.actions.reset.confirm_title", defaultValue: "重置此模型的全部设置？"),
            isPresented: $pendingResetAll,
            titleVisibility: .visible
        ) {
            Button(String(localized: "settings.actions.reset.confirm_button", defaultValue: "重置"), role: .destructive) {
                draft.resetToDefaults()
                do {
                    try service.saveModel(draft)
                    message = String(localized: "settings.actions.reset.done_msg",
                                     defaultValue: "已重置全部单模型设置并解除配置档绑定，重新加载模型后生效。")
                } catch {
                    message = error.localizedDescription
                }
            }
            Button(String(localized: "common.cancel", defaultValue: "取消"), role: .cancel) { pendingResetAll = false }
        } message: {
            Text(String(localized: "settings.actions.reset.confirm_message",
                        defaultValue: "采样、推理加速、预填路线、KV 加速、并发/内存、别名、固定/收藏标记与配置档绑定都将恢复为默认。"))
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
                        if (effectiveConcurrency ?? 1) > 1 {
                            Text(String(localized: "models.concurrency.progressive_hint", defaultValue: "Idle keeps 1 slot to save UMA; bursts expand up to configured slots within available memory headroom."))
                                .font(.omlxText(DesignTokens.FontSize.caption))
                                .foregroundStyle(theme.textTertiary)
                        }
                        if let warn = running?.slotCapacityWarning, !warn.isEmpty {
                            Text(warn)
                                .font(.omlxText(DesignTokens.FontSize.caption, weight: .medium))
                                .foregroundStyle(theme.amberDot)
                        }
                    }
                    Spacer(minLength: 12)
                    control(ModelField.concurrency, generation: false)
                }
            }
            .background(theme.accentSoft.opacity(0.35))

            let showEngram = supportsSsdOffload
            let meta = service.metadata(for: draft)
            let customEngramPath = (draft.engine["engram_artifact"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let showEngramArtifactPicker = showEngram && (meta.engramArtifacts.count > 1 || !customEngramPath.isEmpty)

            Row(label: ModelField.memoryBudget.label,
                sublabel: ModelField.memoryBudget.detail,
                mivSetting: true,
                isLast: !showEngram) {
                control(ModelField.memoryBudget, generation: false)
            }

            if showEngram {
                let state = pleSsdOffloadState
                let offloadBinding = Binding<Bool>(
                    get: { pleSsdOffloadState.isOffloadOn },
                    set: { MIVPleSsdOffloadState.setOffload($0, in: &draft.engine) }
                )
                let statusPillText: String = {
                    switch state.explicitValue {
                    case "mmap": return "已开启 · SSD"
                    case "resident": return "已关闭 · 常驻 UMA"
                    default:
                        if state.runningEffective == "mmap" { return "自动 · SSD Offload" }
                        if state.runningEffective == "resident" { return "自动 · 常驻 UMA" }
                        return "自动"
                    }
                }()
                let baseDetail = String(localized: "settings.miv.ssd_offload.detail",
                                        defaultValue: "将 Engram N-gram 表以零拷贝 mmap 按需从 SSD 读取，释放统一内存并保持近零掉速；修改后保存并重载生效。")
                let runtimeDetail: String = {
                    if let tbl = running?.pleTableBytes, tbl > 0 {
                        let res = running?.pleResidentBytes ?? 0
                        let tblText = MIVModelTransitionFormat.formatBytes(Int64(min(tbl, UInt64(Int64.max))))
                        let resText = MIVModelTransitionFormat.formatBytes(Int64(min(res, UInt64(Int64.max))))
                        let fmtPrefix: String = {
                            if let fmt = running?.pleFormat, !fmt.isEmpty {
                                if let file = running?.pleArtifactFile, !file.isEmpty, file != "embedded" {
                                    return "\(fmt.uppercased()) (\(file)) · "
                                }
                                return "\(fmt.uppercased()) · "
                            }
                            return ""
                        }()
                        return "\(baseDetail) 当前运行：\(fmtPrefix)表 \(tblText) · GPU 常驻 \(resText)。"
                    }
                    return baseDetail
                }()

                FreeRow(isLast: !showEngramArtifactPicker) {
                    HStack(alignment: .center, spacing: 12) {
                        VStack(alignment: .leading, spacing: 3) {
                            HStack(spacing: 6) {
                                Text(String(localized: "settings.miv.ssd_offload.label", defaultValue: "SSD Offload"))
                                    .font(.omlxText(DesignTokens.FontSize.body))
                                    .foregroundStyle(theme.text)
                                Text(statusPillText)
                                    .font(.omlxMono(DesignTokens.FontSize.caption, weight: .semibold))
                                    .foregroundStyle(state.isOffloadOn ? theme.accent : theme.textSecondary)
                                    .padding(.horizontal, 7)
                                    .padding(.vertical, 2)
                                    .background(state.isOffloadOn ? theme.accentSoft : theme.codeBg, in: Capsule())
                            }
                            Text(runtimeDetail)
                                .font(.omlxText(11.5))
                                .foregroundStyle(theme.textSecondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer(minLength: 12)
                        HStack(spacing: 8) {
                            if state.isExplicitOverride {
                                Button(String(localized: "settings.miv.ssd_offload.restore_auto", defaultValue: "恢复自动")) {
                                    MIVPleSsdOffloadState.restoreAuto(in: &draft.engine, inherited: inheritedEngine)
                                }
                                .buttonStyle(.omlx(.normal, size: .small))
                            }
                            RowSwitch(isOn: offloadBinding)
                        }
                    }
                }

                if showEngramArtifactPicker {
                    let selectionState = MIVEngramSelectionState(engine: draft.engine, candidates: meta.engramArtifacts)
                    let defaultFileLabel = selectionState.defaultCandidate.map {
                        "\($0.shortLabel) (\($0.fileName))"
                    } ?? "engram.miv"
                    let runtimePrecisionNote: String = {
                        if let fmt = running?.pleFormat, !fmt.isEmpty {
                            let file = running?.pleArtifactFile ?? ""
                            let filePart = (!file.isEmpty && file != "embedded") ? " (\(file))" : ""
                            return " 当前运行：\(fmt.uppercased())\(filePart)。"
                        }
                        return ""
                    }()
                    let precisionSublabel = String(
                        format: String(localized: "settings.engram.precision.detail",
                                       defaultValue: "默认自动加载 %@（仅含单一精度文件时会自动回退）；切换后保存并重载生效。%@"),
                        defaultFileLabel,
                        runtimePrecisionNote
                    )

                    Row(label: String(localized: "settings.engram.precision", defaultValue: "Engram 精度"),
                        sublabel: precisionSublabel,
                        mivSetting: true,
                        isLast: true) {
                        if selectionState.customExternalPath == nil && meta.engramArtifacts.count >= 2 && meta.engramArtifacts.count <= 3 {
                            HStack(spacing: 6) {
                                ForEach(meta.engramArtifacts) { cand in
                                    let isSelected = selectionState.selectedCandidate?.path == cand.path
                                    Button(cand.buttonLabel) {
                                        MIVEngramSelectionState.select(cand, in: &draft.engine, candidates: meta.engramArtifacts)
                                    }
                                    .buttonStyle(.omlx(isSelected ? .primary : .normal, size: .small))
                                    .help(cand.fileName)
                                }
                            }
                        } else {
                            let defaultKey = selectionState.defaultCandidate?.path ?? ""
                            let dedupOptions: [(String, String)] = {
                                var opts: [(String, String)] = meta.engramArtifacts.map { cand in
                                    let key = cand.isDefault ? "" : cand.path
                                    return (key, cand.menuLabel)
                                }
                                if let ext = selectionState.customExternalPath {
                                    let extName = URL(fileURLWithPath: ext).lastPathComponent
                                    opts.append((ext, extName.isEmpty ? ext : extName))
                                }
                                if opts.isEmpty {
                                    opts.append((defaultKey, "自动默认 (engram.miv)"))
                                }
                                return opts
                            }()
                            let artifactBinding = Binding<String>(
                                get: {
                                    if let ext = selectionState.customExternalPath { return ext }
                                    if let sel = selectionState.selectedCandidate {
                                        return sel.isDefault ? "" : sel.path
                                    }
                                    return ""
                                },
                                set: { newVal in
                                    if newVal.isEmpty { draft.engine.removeValue(forKey: "engram_artifact") }
                                    else { draft.engine["engram_artifact"] = newVal }
                                }
                            )
                            Popup(selection: artifactBinding, width: .controlMedium, options: dedupOptions)
                        }
                    }
                }
            }
        }
    }

    @ViewBuilder
    private var overviewVisionSection: some View {
        let currentPixels = Int((draft.engine["vision_max_pixels"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines))
            ?? running?.visionMaxPixels
            ?? MIVVisionMaxPixelsPreset.defaultPixels
        let pixelsBinding = Binding<String>(
            get: { draft.engine["vision_max_pixels"] ?? "" },
            set: { draft.engine["vision_max_pixels"] = $0 }
        )

        SectionHeader(
            String(localized: "settings.miv.vision.section.title", defaultValue: "视觉输入设置"),
            subtitle: String(localized: "settings.miv.vision.section.sub",
                             defaultValue: "独立设置该模型读图时的最大像素预算（65,536 – 16,777,216），留空使用默认 2,073,600。")
        )
        ListGroup {
            Row(label: String(localized: "settings.miv.vision.presets.label", defaultValue: "分辨率档位预设"),
                sublabel: String(localized: "settings.miv.vision.presets.sub", defaultValue: "快速切换单图最大像素上限，点选后可在右侧微调精确像素数。")) {
                HStack(spacing: 6) {
                    ForEach(MIVVisionMaxPixelsPreset.allCases) { preset in
                        let isSelected = currentPixels == preset.rawValue
                        Button(preset.title) {
                            draft.engine["vision_max_pixels"] = preset.stringValue
                            message = String(
                                format: String(localized: "settings.miv.vision.preset.applied_msg",
                                               defaultValue: "已设置视觉最大像素为 %@，保存并重新加载模型后生效。"),
                                preset.stringValue
                            )
                        }
                        .buttonStyle(.omlx(isSelected ? .primary : .normal, size: .small))
                    }
                }
            }
            Row(label: ModelField.visionMaxPixelsField.label,
                sublabel: ModelField.visionMaxPixelsField.detail,
                mivSetting: true,
                isLast: true) {
                HStack(spacing: 6) {
                    TextInput(text: pixelsBinding,
                              placeholder: String(MIVVisionMaxPixelsPreset.defaultPixels),
                              mono: true,
                              width: .controlCompact)
                    if !(draft.engine["vision_max_pixels"] ?? "").isEmpty {
                        Button(String(localized: "common.reset_default", defaultValue: "默认")) {
                            draft.engine.removeValue(forKey: "vision_max_pixels")
                        }
                        .buttonStyle(.omlx(.normal, size: .small))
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
                if newMode == .mtp, let raw = draft.engine["draft_tokens"], let n = Int(raw), n > 5 {
                    draft.engine["draft_tokens"] = "5"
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

            if mode == .dflash2,
               MIVPresetModelFamily.detect(modelID: draft.apiID, directory: draft.directory) == .qwen4_35b_a3b {
                let q4Pair = service.preferredQwen4CompanionDraftDirs(for: draft)
                let policyBinding = Binding<MIVQwen4DraftPolicy>(
                    get: { MIVQwen4DraftPolicy.resolved(from: draft.engine[MIVQwen4DraftPolicy.key]) },
                    set: { newPolicy in
                        draft.engine[MIVQwen4DraftPolicy.key] = newPolicy.rawValue
                        draft.engine.removeValue(forKey: "draft_dir")
                        draft.engine.removeValue(forKey: "draft_dir_v1")
                        draft.engine.removeValue(forKey: "draft_dir_v2")
                    }
                )
                let detectedText: String = {
                    switch (q4Pair.v1 != nil, q4Pair.v2 != nil) {
                    case (true, true):
                        return String(localized: "settings.miv.spec.qwen4_policy.found_both",
                                      defaultValue: "本地已发现：v1 + v2（自动双草稿约 +0.56 GiB UMA）")
                    case (true, false):
                        return String(localized: "settings.miv.spec.qwen4_policy.found_v1",
                                      defaultValue: "本地仅发现 v1（思考与非思考均使用 v1）")
                    case (false, true):
                        return String(localized: "settings.miv.spec.qwen4_policy.found_v2",
                                      defaultValue: "本地仅发现 v2（思考与非思考均使用 v2）")
                    case (false, false):
                        return String(localized: "settings.miv.spec.qwen4_policy.found_none",
                                      defaultValue: "未发现本地草稿，可在「下载」页获取 DFlash2-Q8 v1 / v2")
                    }
                }()
                Row(label: ModelField.draftPolicyField.label,
                    sublabel: detectedText,
                    mivSetting: true) {
                    Segmented(
                        selection: policyBinding,
                        options: MIVQwen4DraftPolicy.allCases.map { ($0, $0.shortLabel) }
                    )
                    .frame(width: 280)
                }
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

        if mode == .dflash2,
           MIVPresetModelFamily.detect(modelID: draft.apiID, directory: draft.directory) == .qwen4_35b_a3b {
            HintLine(text: String(
                localized: "settings.miv.spec.qwen4_policy.hint",
                defaultValue: "v2 · Thinking：思考链更强（W2 AL +4.4%）；v1 · 代码/并发：代码 / 非思考 / T=0 / 并发更强（W1 AL +4.8% · W4 +37% · B=4 +4.7%）；自动：B=1 思考用 v2，其余与 B≥2 并发用 v1。"
            ))
            .padding(.horizontal, 28)
            .padding(.top, 10)
        }

        if mode == .dflash2,
           MIVPresetModelFamily.detect(modelID: draft.apiID, directory: draft.directory) == .muse_glimmer_15_30b {
            HintLine(text: String(
                localized: "settings.miv.spec.muse15.hint",
                defaultValue: "Muse-Glimmer-1.5-30B 原生支持 block_size=16 草稿（推荐 DFlash2-MIVFP4）；将草稿块大小留空或填 0 将自动启用单流 K=15 Tree16 与 B=4 单瓦微树，并随 kv_dtype=bf16 自动开启 39L SWA BF16 + 13L Global Affine4 混合 KV。"
            ))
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
                                 defaultValue: "联动设置上下文长度、YaRN 与 KVMem 冷归档（小内存机器可手动将 KV 加速改为 KVMem + ActKV-Lite）。"),
                isLast: true) {
                HStack(spacing: 6) {
                    let family = MIVPresetModelFamily.detect(modelID: draft.apiID, directory: draft.directory)
                    ForEach(MIVModelContextQuickOption.options(for: family)) { opt in
                        let isCurrent = effectiveMaxContext == opt.maxContext
                            && (effectiveRopeMode ?? MIVRopeScalingMode.off.rawValue) == opt.ropeMode.rawValue
                            && (effectiveKvMode ?? MIVKVAccelMode.off.rawValue) == opt.kvMode.rawValue
                        Button(opt.title) {
                            opt.apply(to: &draft.engine)
                            message = String(
                                format: String(localized: "settings.miv.kv_accel.preset.applied_msg",
                                               defaultValue: "已填入「%@」预设，保存并重新加载模型后生效。"),
                                opt.title
                            )
                        }
                        .buttonStyle(.omlx(isCurrent ? .primary : .normal, size: .small))
                        .help(opt.subtitle)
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
            if field.id == "engram_artifact" {
                let candidates = service.metadata(for: draft).engramArtifacts
                let selectionState = MIVEngramSelectionState(engine: draft.engine, candidates: candidates)
                VStack(alignment: .trailing, spacing: 6) {
                    if !candidates.isEmpty {
                        HStack(spacing: 6) {
                            ForEach(candidates) { cand in
                                let isSelected = selectionState.selectedCandidate?.path == cand.path
                                Button(cand.buttonLabel) {
                                    MIVEngramSelectionState.select(cand, in: &draft.engine, candidates: candidates)
                                }
                                .buttonStyle(.omlx(isSelected ? .primary : .normal, size: .small))
                                .help(cand.fileName)
                            }
                        }
                    }
                    HStack(spacing: 6) {
                        TextInput(text: value, placeholder: inherited(field, generation: generation), mono: true, width: .controlMedium)
                        Button {
                            let picker = NSOpenPanel()
                            picker.canChooseDirectories = false
                            picker.canChooseFiles = true
                            if picker.runModal() == .OK, let url = picker.url { value.wrappedValue = url.path }
                        } label: {
                            Image(systemName: "folder")
                        }
                        .buttonStyle(.omlx(.plain, size: .small))
                    }
                }
            } else {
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
            }
        default:
            if field.id == "reasoning_effort", !reportedReasoningEfforts.isEmpty {
                let current = value.wrappedValue.trimmingCharacters(in: .whitespacesAndNewlines)
                VStack(alignment: .trailing, spacing: 6) {
                    HStack(spacing: 6) {
                        Button("继承") { value.wrappedValue = "" }
                            .buttonStyle(.omlx(current.isEmpty ? .primary : .normal, size: .small))
                        ForEach(reportedReasoningEfforts, id: \.self) { level in
                            let label = level == reportedDefaultReasoningEffort ? "\(level) (默认)" : level
                            Button(label) { value.wrappedValue = level }
                                .buttonStyle(.omlx(current == level ? .primary : .normal, size: .small))
                        }
                    }
                    TextInput(text: value, placeholder: inherited(field, generation: generation), mono: true, width: .controlCompact)
                }
            } else if field.id == "kvmem_disk_gb" {
                let current = value.wrappedValue.trimmingCharacters(in: .whitespacesAndNewlines)
                let isAuto = current.isEmpty || current.lowercased() == "auto" || (Double(current).map { abs($0 + 1.0) <= 1e-9 } ?? false)
                VStack(alignment: .trailing, spacing: 4) {
                    HStack(spacing: 6) {
                        Button("自动（共用池）") { value.wrappedValue = "-1" }
                            .buttonStyle(.omlx(isAuto ? .primary : .normal, size: .small))
                        TextInput(text: value, placeholder: "-1 (自动·共用池)", mono: true, suffix: "GiB", width: .controlCompact)
                    }
                    Text(kvmemQuotaRuleCaption)
                        .font(.omlxText(DesignTokens.FontSize.caption))
                        .foregroundStyle(theme.textTertiary)
                        .multilineTextAlignment(.trailing)
                }
            } else {
                TextInput(text: value, placeholder: inherited(field, generation: generation), mono: true, width: .controlCompact)
            }
        }
    }

    private func inherited(_ field: ModelField, generation: Bool) -> String {
        if generation {
            if let global = service.globalGeneration[field.id], !global.isEmpty {
                return "继承 · " + global
            }
            switch field.id {
            case "top_p": return "0.95"
            case "min_p": return "0.05"
            case "top_k": return "20"
            default: return "继承"
            }
        }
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
            for field in ModelField.generation where !["reasoning_effort", "chat_template_kwargs"].contains(field.id) {
                draft.generation.removeValue(forKey: field.id)
            }
            draft.displayName = ""
            draft.alias = ""
            draft.favorite = false
            draft.pinned = false
            keys = ModelField.overviewLoading + [ModelField.visionMaxPixelsField]
        case .acceleration: keys = ModelField.acceleration
        case .kvAccel: keys = ModelField.kvAccel
        case .advanced:
            draft.generation.removeValue(forKey: "chat_template_kwargs")
            draft.generation.removeValue(forKey: "reasoning_effort")
            keys = ModelField.advanced
        case .miv:
            MIVPhaseTemperature.applyRecommendedDefaults(to: &draft.generation)
            keys = ModelField.miv
        case .profiles:
            draft.activeProfile = nil
            message = String(localized: "profile.banner.detached_msg", defaultValue: "已解除配置档绑定，当前参数保留在模型编辑中。")
            return
        }
        for field in keys { draft.engine.removeValue(forKey: field.id) }
        message = "当前分栏已恢复继承，保存后生效。"
    }
}

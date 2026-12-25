// PR 8 — Downloads screen.
//
// Wires the HF downloader endpoints (POST /admin/api/hf/download,
// GET /admin/api/hf/tasks at 2 Hz, cancel / retry / delete, /hf/recommended).
//
// Phase 2 — adds a source selector (HF / ModelScope) at the top. The MS
// branch mirrors the HF flow 1:1 against /admin/api/ms/*. Switching the
// source swaps the form + mirror editor; the task list, recent tasks, and
// suggested-models sections rebind to whichever source is active (their
// underlying DTOs are identical — see MSTaskDTO.swift).

import SwiftUI

/// Active downloader source. Mirrors the HTML admin's `downloaderSource`
/// state at `apps/omlx-web/omlx_web/static/js/dashboard.js:266`.
enum DownloadSource: String, CaseIterable, Hashable, Sendable {
    case hf, ms

    var label: String {
        switch self {
        case .hf: return String(localized: "downloads.source.hf",
                                defaultValue: "Hugging Face",
                                comment: "Source selector option label for Hugging Face")
        case .ms: return String(localized: "downloads.source.ms",
                                defaultValue: "ModelScope",
                                comment: "Source selector option label for ModelScope")
        }
    }
}

struct MIVDownloadsScreen: View {
    @ObservedObject var service: CoreService
    private var client: ModelToolsClient { ModelToolsClient(root: service.libraryRoot, roots: service.libraryRoots) }
    @State private var vm = DownloadsScreenVM()

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            SourceSwitcher(
                source: $vm.source,
                msAvailable: vm.msAvailable
            )

            if vm.source == .hf {
                AddFromHFSection(
                    repoText: $vm.repoText,
                    isStarting: vm.isStarting,
                    mirrorHost: vm.mirrorHost,
                    mirrorIsCustom: vm.mirrorIsCustom,
                    isEditingMirror: $vm.isEditingMirror,
                    mirrorDraft: $vm.mirrorDraft,
                    mirrorBusy: vm.mirrorBusy,
                    searchResults: vm.searchResults,
                    searchLoading: vm.searchLoading,
                    searchDismissed: vm.searchDismissed,
                    onSubmit: { vm.requestDownload(client: client) },
                    onSaveMirror: { vm.saveMirror(client: client) },
                    onResetMirror: { vm.resetMirror(client: client) },
                    onPickResult: { vm.pickSearchResult($0) },
                    onDismissSearch: { vm.dismissSearch() },
                    onShowCard: { repo in vm.showModelCard(repoId: repo) }
                )
                .onChange(of: vm.repoText) { _, newValue in
                    vm.updateSearch(query: newValue, client: client)
                }
                .onChange(of: vm.hfModelFormat) { _, _ in
                    vm.updateSearch(query: vm.repoText, client: client)
                    Task { await vm.loadRecommended(client: client) }
                }
            } else {
                AddFromMSSection(
                    repoText: $vm.msRepoText,
                    isStarting: vm.isStarting,
                    mirrorHost: vm.msMirrorHost,
                    mirrorIsCustom: vm.msMirrorIsCustom,
                    isEditingMirror: $vm.isEditingMsMirror,
                    mirrorDraft: $vm.msMirrorDraft,
                    mirrorBusy: vm.msMirrorBusy,
                    searchResults: vm.msSearchResults,
                    searchLoading: vm.msSearchLoading,
                    searchDismissed: vm.msSearchDismissed,
                    onSubmit: { vm.startDownload(client: client) },
                    onSaveMirror: { vm.saveMsMirror(client: client) },
                    onResetMirror: { vm.resetMsMirror(client: client) },
                    onPickResult: { vm.pickMsSearchResult($0) },
                    onDismissSearch: { vm.dismissMsSearch() },
                    onShowCard: { repo in vm.showModelCard(repoId: repo) }
                )
                .onChange(of: vm.msRepoText) { _, newValue in
                    vm.updateMsSearch(query: newValue, client: client)
                }
            }

            ActiveDownloadsSection(
                tasks: vm.activeTasks,
                onCancel: { id in vm.cancel(taskId: id, client: client) },
                onRemove: { id in vm.remove(taskId: id, client: client) }
            )

            CompletedTasksSection(
                tasks: vm.terminalTasks,
                onRetry: { id in vm.retry(taskId: id, client: client) },
                onRemove: { id in vm.remove(taskId: id, client: client) },
                onShowCard: { repo in vm.showModelCard(repoId: repo) }
            )

            SupportedModelsCatalogSection(
                installedMatches: MIVSupportedDownloadCatalog.installedMatches(
                    libraryRows: service.libraryRows,
                    metadata: { service.metadata(for: $0) }
                ),
                onGet: { repo in
                    vm.source = .hf
                    vm.requestDownload(repo: repo, client: client)
                },
                onShowCard: { repo in
                    vm.source = .hf
                    vm.modelCardTarget = ModelCardTarget(repoId: repo, source: .huggingFace)
                }
            )

            FooterBar(error: vm.lastError)
        }
        .task { await vm.start(client: client) }
        .onDisappear { vm.stop() }
        .sheet(item: $vm.modelCardTarget) { target in
            ModelCardSheet(
                target: target,
                client: client,
                onDownload: { repo, files in
                    // Sheet dismisses itself before this fires; the
                    // download lands in the Active section under
                    // whichever source the sheet was opened from.
                    vm.startDownload(repo: repo, files: files, client: client)
                }
            )
        }
    }
}

// MARK: - Source switcher

/// HF / ModelScope tabs pinned at the top of Downloads, rendered as a
/// centered segmented control — the macOS convention for top-of-pane tabs
/// (System Settings › Trackpad, Finder settings). When the server's
/// modelscope SDK isn't installed (`/admin/api/ms/status` returns
/// `available: false`), the MS option is disabled with a note underneath
/// rather than hidden — so a user looking for it can see why it's not
/// usable.
private struct SourceSwitcher: View {
    @Binding var source: DownloadSource
    let msAvailable: Bool

    var body: some View {
        VStack(spacing: 6) {
            Segmented(
                selection: $source,
                options: DownloadSource.allCases.map { ($0, $0.label) }
            )
            .disabled(!msAvailable)
            // A fixed frame makes the picker split the width into equal
            // tab-sized segments instead of hugging the labels.
            .frame(width: 280)
            if !msAvailable {
                Text(String(localized: "downloads.source.ms_unavailable",
                            defaultValue: "ModelScope SDK unavailable in this build",
                            comment: "Note shown under the source switcher when the ModelScope SDK isn't installed"))
                    .font(.omlxText(10.5))
                    .foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.horizontal, 14)
        .padding(.top, 4)
        .padding(.bottom, 8)
    }
}

// MARK: - Add from HF

private struct AddFromHFSection: View {
    @Binding var repoText: String
    let isStarting: Bool
    let mirrorHost: String
    let mirrorIsCustom: Bool
    @Binding var isEditingMirror: Bool
    @Binding var mirrorDraft: String
    let mirrorBusy: Bool
    let searchResults: [HFModelInfo]
    let searchLoading: Bool
    let searchDismissed: Bool
    let onSubmit: () -> Void
    let onSaveMirror: () -> Void
    let onResetMirror: () -> Void
    let onPickResult: (HFModelInfo) -> Void
    let onDismissSearch: () -> Void
    let onShowCard: (String) -> Void

    @Environment(\.omlxTheme) private var theme
    @FocusState private var mirrorFocused: Bool

    private var showsDropdown: Bool {
        !searchDismissed && (searchLoading || !searchResults.isEmpty)
    }

    var body: some View {
        SectionHeader(String(localized: "downloads.hf.section.title",
                              defaultValue: "Add Model from Hugging Face",
                              comment: "Section heading above the Hugging Face download form"))

        ListGroup {
            FreeRow(isLast: true) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 8) {
                        TextInput(
                            text: $repoText,
                            placeholder: "mlx-community/Llama-3.2-3B-Instruct-4bit",
                            mono: true
                        )
                        .frame(maxWidth: .infinity)
                        .onSubmit(onSubmit)
                        if searchLoading {
                            ProgressView()
                                .controlSize(.small)
                                .padding(.trailing, 2)
                        }
                        Button {
                            onSubmit()
                        } label: {
                            Label(String(localized: "downloads.button.download",
                                         defaultValue: "Download",
                                         comment: "Primary button that starts downloading the entered repo"),
                                  systemImage: "icloud.and.arrow.down")
                                .labelStyle(.titleAndIcon)
                        }
                        .buttonStyle(.omlx(.primary))
                        .disabled(repoText.isEmpty || isStarting)
                    }
                    if showsDropdown {
                        SearchDropdown(
                            results: searchResults,
                            isLoading: searchLoading,
                            onPick: onPickResult,
                            onDismiss: onDismissSearch,
                            onShowCard: onShowCard
                        )
                    }
                    if isEditingMirror {
                        mirrorEditor
                    } else {
                        mirrorSummary
                    }
                }
            }
        }
    }

    private var mirrorSummary: some View {
        HStack(spacing: 8) {
            Image(systemName: "globe")
                .font(.system(size: 11))
                .foregroundStyle(theme.textTertiary)
            Text(String(localized: "downloads.mirror.label",
                        defaultValue: "Mirror:",
                        comment: "Inline label preceding the mirror host on the Downloads screen"))
                .font(.omlxText(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textTertiary)
            Text(mirrorHost)
                .font(.omlxMono(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textSecondary)
            if mirrorIsCustom {
                Text(String(localized: "downloads.mirror.custom",
                            defaultValue: "custom",
                            comment: "Badge shown next to the mirror host when the user has configured a custom endpoint"))
                    .font(.omlxText(DesignTokens.FontSize.caption, weight: .medium))
                    .foregroundStyle(theme.blueDot)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(theme.blueDot.opacity(0.12))
                    .clipShape(Capsule())
            }
            Spacer(minLength: 8)
            Button(String(localized: "downloads.mirror.configure",
                          defaultValue: "Configure mirror…",
                          comment: "Button that opens the inline mirror editor")) {
                mirrorDraft = mirrorIsCustom ? mirrorHost : ""
                isEditingMirror = true
            }
            .buttonStyle(.omlx(.plain, size: .small))
            .disabled(mirrorBusy)
        }
    }

    private var mirrorEditor: some View {
        HStack(spacing: 8) {
            TextInput(
                text: $mirrorDraft,
                placeholder: String(localized: "downloads.hf.mirror.placeholder",
                                    defaultValue: "https://hf-mirror.com  (empty = huggingface.co)",
                                    comment: "Placeholder for the HF mirror endpoint input"),
                mono: true
            )
            .frame(maxWidth: .infinity)
            .focused($mirrorFocused)
            .onSubmit { onSaveMirror() }
            Button(String(localized: "downloads.mirror.reset",
                          defaultValue: "Reset",
                          comment: "Button that clears the mirror endpoint back to the default")) {
                mirrorDraft = ""
                onResetMirror()
            }
            .buttonStyle(.omlx(.plain, size: .small))
            .disabled(mirrorBusy || (!mirrorIsCustom && mirrorDraft.isEmpty))
            Button(String(localized: "common.cancel",
                          defaultValue: "Cancel",
                          comment: "Generic cancel button")) {
                isEditingMirror = false
                mirrorDraft = ""
            }
            .buttonStyle(.omlx(.normal, size: .small))
            .disabled(mirrorBusy)
            Button(String(localized: "common.save",
                          defaultValue: "Save",
                          comment: "Generic save button")) { onSaveMirror() }
                .buttonStyle(.omlx(.primary, size: .small))
                .disabled(mirrorBusy)
        }
        .onAppear { mirrorFocused = true }
    }
}

// MARK: - Add from MS

/// Visual + behavioral parallel of AddFromHFSection for the ModelScope flow.
/// Keeps the two source forms structurally identical so users moving between
/// them aren't relearning the affordances — only labels + placeholders change.
private struct AddFromMSSection: View {
    @Binding var repoText: String
    let isStarting: Bool
    let mirrorHost: String
    let mirrorIsCustom: Bool
    @Binding var isEditingMirror: Bool
    @Binding var mirrorDraft: String
    let mirrorBusy: Bool
    let searchResults: [MSModelInfo]
    let searchLoading: Bool
    let searchDismissed: Bool
    let onSubmit: () -> Void
    let onSaveMirror: () -> Void
    let onResetMirror: () -> Void
    let onPickResult: (MSModelInfo) -> Void
    let onDismissSearch: () -> Void
    let onShowCard: (String) -> Void

    @Environment(\.omlxTheme) private var theme
    @FocusState private var mirrorFocused: Bool

    private var showsDropdown: Bool {
        !searchDismissed && (searchLoading || !searchResults.isEmpty)
    }

    var body: some View {
        SectionHeader(String(localized: "downloads.ms.section.title",
                              defaultValue: "Add Model from ModelScope",
                              comment: "Section heading above the ModelScope download form"))

        ListGroup {
            FreeRow(isLast: true) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 8) {
                        TextInput(
                            text: $repoText,
                            placeholder: "mlx-community/Qwen2.5-7B-Instruct-4bit",
                            mono: true
                        )
                        .frame(maxWidth: .infinity)
                        .onSubmit(onSubmit)
                        if searchLoading {
                            ProgressView()
                                .controlSize(.small)
                                .padding(.trailing, 2)
                        }
                        Button {
                            onSubmit()
                        } label: {
                            Label(String(localized: "downloads.button.download",
                                         defaultValue: "Download",
                                         comment: "Primary button that starts downloading the entered repo"),
                                  systemImage: "icloud.and.arrow.down")
                                .labelStyle(.titleAndIcon)
                        }
                        .buttonStyle(.omlx(.primary))
                        .disabled(repoText.isEmpty || isStarting)
                    }
                    if showsDropdown {
                        SearchDropdown(
                            results: searchResults,
                            isLoading: searchLoading,
                            onPick: onPickResult,
                            onDismiss: onDismissSearch,
                            onShowCard: onShowCard
                        )
                    }
                    if isEditingMirror {
                        mirrorEditor
                    } else {
                        mirrorSummary
                    }
                }
            }
        }
    }

    private var mirrorSummary: some View {
        HStack(spacing: 8) {
            Image(systemName: "globe")
                .font(.system(size: 11))
                .foregroundStyle(theme.textTertiary)
            Text(String(localized: "downloads.mirror.label",
                        defaultValue: "Mirror:",
                        comment: "Inline label preceding the mirror host on the Downloads screen"))
                .font(.omlxText(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textTertiary)
            Text(mirrorHost)
                .font(.omlxMono(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textSecondary)
            if mirrorIsCustom {
                Text(String(localized: "downloads.mirror.custom",
                            defaultValue: "custom",
                            comment: "Badge shown next to the mirror host when the user has configured a custom endpoint"))
                    .font(.omlxText(DesignTokens.FontSize.caption, weight: .medium))
                    .foregroundStyle(theme.blueDot)
                    .padding(.horizontal, 5)
                    .padding(.vertical, 1)
                    .background(theme.blueDot.opacity(0.12))
                    .clipShape(Capsule())
            }
            Spacer(minLength: 8)
            Button(String(localized: "downloads.mirror.configure",
                          defaultValue: "Configure mirror…",
                          comment: "Button that opens the inline mirror editor")) {
                mirrorDraft = mirrorIsCustom ? mirrorHost : ""
                isEditingMirror = true
            }
            .buttonStyle(.omlx(.plain, size: .small))
            .disabled(mirrorBusy)
        }
    }

    private var mirrorEditor: some View {
        HStack(spacing: 8) {
            TextInput(
                text: $mirrorDraft,
                placeholder: String(localized: "downloads.ms.mirror.placeholder",
                                    defaultValue: "https://modelscope.cn  (empty = ModelScope default)",
                                    comment: "Placeholder for the ModelScope mirror endpoint input"),
                mono: true
            )
            .frame(maxWidth: .infinity)
            .focused($mirrorFocused)
            .onSubmit { onSaveMirror() }
            Button(String(localized: "downloads.mirror.reset",
                          defaultValue: "Reset",
                          comment: "Button that clears the mirror endpoint back to the default")) {
                mirrorDraft = ""
                onResetMirror()
            }
            .buttonStyle(.omlx(.plain, size: .small))
            .disabled(mirrorBusy || (!mirrorIsCustom && mirrorDraft.isEmpty))
            Button(String(localized: "common.cancel",
                          defaultValue: "Cancel",
                          comment: "Generic cancel button")) {
                isEditingMirror = false
                mirrorDraft = ""
            }
            .buttonStyle(.omlx(.normal, size: .small))
            .disabled(mirrorBusy)
            Button(String(localized: "common.save",
                          defaultValue: "Save",
                          comment: "Generic save button")) { onSaveMirror() }
                .buttonStyle(.omlx(.primary, size: .small))
                .disabled(mirrorBusy)
        }
        .onAppear { mirrorFocused = true }
    }
}

// MARK: - Search dropdown

private struct SearchDropdown: View {
    let results: [HFModelInfo]
    let isLoading: Bool
    let onPick: (HFModelInfo) -> Void
    let onDismiss: () -> Void
    /// Reveal a small `info.circle` action on the hovered row. Skipped
    /// from the always-visible button family because each dropdown row
    /// is itself a Button (`onPick`); a permanent trailing icon would
    /// crowd the dense row and confuse "did the user mean to pick this
    /// or open the card?". Finder-style hover reveal sidesteps both
    /// problems.
    let onShowCard: (String) -> Void

    @Environment(\.omlxTheme) private var theme
    @State private var hoveredId: String?

    /// Cap visible rows at 8 — anything more is noise and the user can keep
    /// typing to narrow further. The HF API returns up to `limit` items
    /// (20 by default in the VM), we just truncate the visible slice.
    private var visible: ArraySlice<HFModelInfo> { results.prefix(8) }

    var body: some View {
        VStack(spacing: 0) {
            if results.isEmpty && isLoading {
                HStack(spacing: 8) {
                    Text(String(localized: "downloads.search.loading",
                                defaultValue: "Searching…",
                                comment: "Placeholder shown inside the autocomplete dropdown while a search is in flight"))
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textTertiary)
                    Spacer()
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
            } else {
                ForEach(Array(visible.enumerated()), id: \.element.repoId) { idx, m in
                    // Two distinct tap targets in a single HStack:
                    //   1. row Button (left) — selects this result for download
                    //   2. info Button (right, hover-only) — opens the model card
                    // On hover we also hide the downloads count so the icon
                    // slots into the trailing area cleanly instead of overlapping.
                    HStack(spacing: 0) {
                        Button {
                            onPick(m)
                        } label: {
                            row(model: m, isHovered: hoveredId == m.repoId)
                        }
                        .buttonStyle(.plain)
                        .frame(maxWidth: .infinity)
                        if hoveredId == m.repoId {
                            Button {
                                onShowCard(m.repoId)
                            } label: {
                                Image(systemName: "info.circle")
                                    .font(.system(size: 12))
                                    .foregroundStyle(theme.textSecondary)
                                    .padding(.horizontal, 12)
                                    .padding(.vertical, 6)
                                    .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .help(String(localized: "downloads.button.show_card",
                                         defaultValue: "View model card",
                                         comment: "Tooltip on the info button that opens a model's README sheet"))
                            .transition(.opacity)
                        }
                    }
                    .onHover { hovering in
                        withAnimation(.easeOut(duration: 0.1)) {
                            hoveredId = hovering ? m.repoId : nil
                        }
                    }
                    if idx < visible.count - 1 {
                        Divider().opacity(0.4)
                    }
                }
            }
        }
        .background(theme.groupBg)
        .overlay(
            RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous)
                .strokeBorder(theme.groupBorder, lineWidth: 0.5)
        )
        .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .onExitCommand(perform: onDismiss)
    }

    private func row(model m: HFModelInfo, isHovered: Bool) -> some View {
        HStack(spacing: 8) {
            Image(systemName: "cube.transparent")
                .font(.system(size: 11))
                .foregroundStyle(theme.textTertiary)
            VStack(alignment: .leading, spacing: 1) {
                Text(m.repoId)
                    .font(.omlxMono(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.text)
                    .lineLimit(1)
                    .truncationMode(.middle)
                if let detail = secondaryLine(m) {
                    Text(detail)
                        .font(.omlxText(10.5))
                        .foregroundStyle(theme.textTertiary)
                        .lineLimit(1)
                }
            }
            Spacer(minLength: 6)
            // Hide the downloads count on hover so the trailing slot is
            // free for the info button (rendered as a sibling outside
            // this row Button so its tap doesn't fall through to onPick).
            if !isHovered, let downloads = m.downloads, downloads > 0 {
                Text(CountFormat.count(downloads))
                    .font(.omlxMono(10.5))
                    .foregroundStyle(theme.textTertiary)
                    .padding(.trailing, 12)
            }
        }
        .padding(.leading, 12)
        .padding(.vertical, 6)
        .contentShape(Rectangle())
    }

    private func secondaryLine(_ m: HFModelInfo) -> String? {
        var parts: [String] = []
        if let p = m.paramsFormatted, !p.isEmpty { parts.append(p) }
        if let s = m.sizeFormatted, !s.isEmpty { parts.append(s) }
        if let arch = m.architecture { parts.append("GGUF · \(arch)") }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }
}

// MARK: - Active downloads

private struct ActiveDownloadsSection: View {
    let tasks: [HFTaskDTO]
    let onCancel: (String) -> Void
    let onRemove: (String) -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        SectionHeader(
            String(localized: "downloads.active.title",
                   defaultValue: "Active Downloads",
                   comment: "Section heading for the list of in-progress downloads"),
            subtitle: tasks.isEmpty
                ? String(localized: "downloads.active.subtitle.empty",
                         defaultValue: "No active tasks",
                         comment: "Subtitle for Active Downloads when there are none")
                : String(localized: "downloads.active.subtitle.running",
                         defaultValue: "\(tasks.count) running",
                         comment: "Subtitle for Active Downloads; placeholder is the count of running tasks")
        )

        if !tasks.isEmpty {
            ListGroup {
                ForEach(Array(tasks.enumerated()), id: \.element.id) { idx, task in
                    FreeRow(isLast: idx == tasks.count - 1) {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack(spacing: 8) {
                                Image(systemName: "icloud.and.arrow.down")
                                    .font(.system(size: 12))
                                    .foregroundStyle(theme.blueDot)
                                Text(task.ggufFilesText.map { "\(task.repoId) · \($0)" } ?? task.repoId)
                                    .font(.omlxMono(DesignTokens.FontSize.callout))
                                    .foregroundStyle(theme.text)
                                    .lineLimit(1)
                                    .truncationMode(.middle)
                                Spacer(minLength: 4)
                                if let speed = task.speedText {
                                    Text(speed)
                                        .font(.omlxMono(DesignTokens.FontSize.subheadline))
                                        .foregroundStyle(theme.blueDot)
                                }
                                Text(String(localized: "downloads.progress.bytes",
                                            defaultValue: "\(Int(task.progress))% · \(toolByteCount(task.downloadedSize)) of \(toolByteCount(task.totalSize))",
                                            comment: "Per-row progress line during downloads. Placeholders: percent, bytes downloaded, total bytes"))
                                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                                    .foregroundStyle(theme.textSecondary)
                                if let eta = task.etaText {
                                    Text(String(localized: "downloads.progress.eta",
                                                defaultValue: "\(eta) left",
                                                comment: "Remaining download time after the progress line. Placeholder: duration such as 2h 30m"))
                                        .font(.omlxMono(DesignTokens.FontSize.subheadline))
                                        .foregroundStyle(theme.textSecondary)
                                }
                                Button {
                                    if task.statusEnum == .pending || task.statusEnum == .downloading {
                                        onCancel(task.taskId)
                                    } else {
                                        onRemove(task.taskId)
                                    }
                                } label: {
                                    Image(systemName: "xmark")
                                        .font(.system(size: 11))
                                }
                                .buttonStyle(.omlx(.plain, size: .small))
                                .help(String(localized: "downloads.cancel.help",
                                             defaultValue: "Cancel",
                                             comment: "Tooltip on the X button that cancels or removes a download task"))
                            }
                            ProgressBar(progress: task.progress / 100, colors: [Color(rgb24: 0x0A84FF), Color(rgb24: 0x5E5CE6)])
                            HStack(spacing: 12) {
                                StatusChip(task: task)
                                if !task.error.isEmpty {
                                    Text(task.error)
                                        .font(.omlxMono(10.5))
                                        .foregroundStyle(theme.redDot)
                                        .lineLimit(2)
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

private struct StatusChip: View {
    let task: HFTaskDTO
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        let cfg: (Color, String) = {
            switch task.statusEnum {
            case .downloading: return (theme.blueDot,
                                       String(localized: "downloads.status.downloading",
                                              defaultValue: "Downloading",
                                              comment: "Status chip label while a download is actively transferring bytes"))
            case .pending:     return (theme.amberDot,
                                       String(localized: "downloads.status.queued",
                                              defaultValue: "Queued",
                                              comment: "Status chip label for a download waiting to start"))
            case .completed:   return (theme.greenDot,
                                       String(localized: "downloads.status.completed",
                                              defaultValue: "Completed",
                                              comment: "Status chip label for a finished download"))
            case .failed:      return (theme.redDot,
                                       String(localized: "downloads.status.failed",
                                              defaultValue: "Failed",
                                              comment: "Status chip label for a download that errored out"))
            case .cancelled:   return (theme.textTertiary,
                                       String(localized: "downloads.status.cancelled",
                                              defaultValue: "Cancelled",
                                              comment: "Status chip label for a download cancelled by the user"))
            case .paused:      return (theme.amberDot,
                                       String(localized: "downloads.status.paused",
                                              defaultValue: "Paused",
                                              comment: "Status chip label for a paused download"))
            case .none:        return (theme.textTertiary, task.status.capitalized)
            }
        }()
        StatusPill(status: .custom(color: cfg.0, label: cfg.1, fillBg: true))
    }
}

// MARK: - Completed / Failed tasks

private struct CompletedTasksSection: View {
    let tasks: [HFTaskDTO]
    let onRetry: (String) -> Void
    let onRemove: (String) -> Void
    /// Open the model-card sheet for a row. Source is resolved by the VM
    /// from the active downloader tab.
    let onShowCard: (String) -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        if tasks.isEmpty { EmptyView() } else {
            SectionHeader(String(localized: "downloads.recent.title",
                                  defaultValue: "Recent Tasks",
                                  comment: "Section heading for recently completed or failed downloads"),
                          subtitle: String(localized: "downloads.recent.subtitle",
                                           defaultValue: "Recent: \(tasks.count)",
                                           comment: "Subtitle for Recent Tasks; placeholder is the count of recent terminal tasks"))
            ListGroup {
                ForEach(Array(tasks.enumerated()), id: \.element.id) { idx, task in
                    FreeRow(isLast: idx == tasks.count - 1) {
                        HStack(spacing: 8) {
                            StatusChip(task: task)
                            Text(task.ggufFilesText.map { "\(task.repoId) · \($0)" } ?? task.repoId)
                                .font(.omlxMono(DesignTokens.FontSize.callout))
                                .foregroundStyle(theme.text)
                                .lineLimit(1)
                                .truncationMode(.middle)
                            Spacer(minLength: 4)
                            if task.statusEnum == .failed || task.statusEnum == .cancelled {
                                Button(String(localized: "downloads.button.retry",
                                              defaultValue: "Retry",
                                              comment: "Button label that re-runs a failed or cancelled download")) { onRetry(task.taskId) }
                                    .buttonStyle(.omlx(.normal, size: .small))
                            }
                            Button {
                                onShowCard(task.repoId)
                            } label: {
                                Image(systemName: "info.circle")
                                    .font(.system(size: 11))
                            }
                            .buttonStyle(.omlx(.plain, size: .small))
                            .help(String(localized: "downloads.button.show_card",
                                         defaultValue: "View model card",
                                         comment: "Tooltip on the info button that opens a model's README sheet"))
                            Button {
                                onRemove(task.taskId)
                            } label: {
                                Image(systemName: "trash")
                                    .font(.system(size: 11))
                            }
                            .buttonStyle(.omlx(.plain, size: .small))
                        }
                    }
                }
            }
        }
    }
}

// MARK: - Flagship Supported Models Catalog

struct MIVSupportedDownloadItem: Identifiable, Equatable, Sendable {
    enum Kind: String, Sendable {
        case mivfp4e
        case bf16
        case draft
    }
    let id: String
    let label: String
    let repoId: String?
    let badge: String
    let detail: String
    let kind: Kind

    var folderNameLowercased: String? {
        guard let repoId, let last = repoId.split(separator: "/").last else { return nil }
        return String(last).lowercased()
    }
}

struct MIVSupportedDownloadGroup: Identifiable, Equatable, Sendable {
    let id: String
    let title: String
    let subtitle: String
    let items: [MIVSupportedDownloadItem]
}

enum MIVSupportedDownloadCatalog {
    static var models: [MIVSupportedDownloadGroup] {
        [
            MIVSupportedDownloadGroup(
                id: "qwen4-35b-a3b",
                title: "Qwen4-35B-A3B",
                subtitle: String(localized: "downloads.supported.qwen4.subtitle",
                                 defaultValue: "35B-A3B · GDN + QSA + 4-Stream HC + PLE · Recommended B=1–4"),
                items: [
                    MIVSupportedDownloadItem(
                        id: "qwen4-35b-mivfp4e",
                        label: "MIVFP4e",
                        repoId: "scoltzero/Qwen4-35B-A3B-MIVFP4e",
                        badge: String(localized: "downloads.supported.badge.recommended",
                                      defaultValue: "Recommended"),
                        detail: String(localized: "downloads.supported.qwen4.mivfp4e.detail",
                                       defaultValue: "3-file split (model 19.36 + mtp 0.46 + engram q6 16.69 GiB)"),
                        kind: .mivfp4e
                    ),
                    MIVSupportedDownloadItem(
                        id: "qwen4-35b-mivfp4e-heretic-trial33",
                        label: "MIVFP4e · heretic-mlx trial33",
                        repoId: "scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33",
                        badge: String(localized: "downloads.supported.badge.heretic_uncensored",
                                      defaultValue: "heretic-mlx · Uncensored"),
                        detail: String(localized: "downloads.supported.qwen4.heretic_trial33.detail",
                                       defaultValue: "ARA L19–28 · Refusals 85→7/100 · KL 0.0526 · 3-file split + Q6/Q4 engram"),
                        kind: .mivfp4e
                    ),
                    MIVSupportedDownloadItem(
                        id: "qwen4-35b-bf16",
                        label: "BF16",
                        repoId: "Qwen/Qwen4-35B-A3B",
                        badge: String(localized: "downloads.supported.badge.original",
                                      defaultValue: "Original"),
                        detail: String(localized: "downloads.supported.bf16.detail",
                                       defaultValue: "Official BF16 weights (for local encoder/ conversion)"),
                        kind: .bf16
                    ),
                    MIVSupportedDownloadItem(
                        id: "qwen4-35b-draft-q8-v1",
                        label: "DFlash2-Q8 v1",
                        repoId: "scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1",
                        badge: String(localized: "downloads.supported.badge.v1",
                                      defaultValue: "Recommended · Code/Batch"),
                        detail: String(localized: "downloads.supported.qwen4.v1.detail",
                                       defaultValue: "incoai source · W1 AL +4.8% · W4 +37% · B=4 +4.7%"),
                        kind: .draft
                    ),
                    MIVSupportedDownloadItem(
                        id: "qwen4-35b-draft-q8-v2",
                        label: "DFlash2-Q8 v2",
                        repoId: "scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2",
                        badge: String(localized: "downloads.supported.badge.v2",
                                      defaultValue: "Recommended · Thinking"),
                        detail: String(localized: "downloads.supported.qwen4.v2.detail",
                                       defaultValue: "ThinkDistill self-distilled · W2_SEEDED AL +4.4%"),
                        kind: .draft
                    ),
                    MIVSupportedDownloadItem(
                        id: "qwen4-35b-draft-bf16-v1",
                        label: "DFlash2 BF16 v1",
                        repoId: "incoai/Qwen4-35B-A3B-DFlash2",
                        badge: String(localized: "downloads.supported.badge.draft_base",
                                      defaultValue: "Draft Source"),
                        detail: String(localized: "downloads.supported.qwen4.bf16_v1.detail",
                                       defaultValue: "BF16 source weights for v1"),
                        kind: .draft
                    ),
                    MIVSupportedDownloadItem(
                        id: "qwen4-35b-draft-bf16-v2",
                        label: "DFlash2 BF16 v2",
                        repoId: "scoltzero/Qwen4-35B-A3B-DFlash2-v2",
                        badge: String(localized: "downloads.supported.badge.draft_master",
                                      defaultValue: "Draft Master"),
                        detail: String(localized: "downloads.supported.qwen4.bf16_v2.detail",
                                       defaultValue: "Self-distilled BF16 master for v2"),
                        kind: .draft
                    )
                ]
            ),
            MIVSupportedDownloadGroup(
                id: "qwen38-27b",
                title: "Qwen3.8-27B",
                subtitle: String(localized: "downloads.supported.qwen38_27b.subtitle",
                                 defaultValue: "27B Dense · 3:1 GDN + GQA · 512K/1M YaRN · Recommended B=1–4"),
                items: [
                    MIVSupportedDownloadItem(
                        id: "qwen38-27b-mivfp4e",
                        label: "MIVFP4e",
                        repoId: "scoltzero/Qwen3.8-27B-MIVFP4e",
                        badge: String(localized: "downloads.supported.badge.recommended",
                                      defaultValue: "Recommended"),
                        detail: String(localized: "downloads.supported.qwen38_27b.mivfp4e.detail",
                                       defaultValue: "15.24 GiB · includes lossless VLM vision tower"),
                        kind: .mivfp4e
                    ),
                    MIVSupportedDownloadItem(
                        id: "qwen38-27b-bf16",
                        label: "BF16",
                        repoId: "Qwen/Qwen3.8-27B",
                        badge: String(localized: "downloads.supported.badge.original",
                                      defaultValue: "Original"),
                        detail: String(localized: "downloads.supported.bf16.detail",
                                       defaultValue: "Official BF16 weights (for local encoder/ conversion)"),
                        kind: .bf16
                    ),
                    MIVSupportedDownloadItem(
                        id: "qwen38-27b-draft-mivfp4",
                        label: "DFlash2-MIVFP4",
                        repoId: "scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4",
                        badge: String(localized: "downloads.supported.badge.recommended",
                                      defaultValue: "Recommended"),
                        detail: String(localized: "downloads.supported.qwen38_27b.draft.detail",
                                       defaultValue: "Companion 4-bit speculative draft"),
                        kind: .draft
                    ),
                    MIVSupportedDownloadItem(
                        id: "qwen38-27b-draft-bf16",
                        label: "DFlash2 BF16",
                        repoId: "z-lab/Qwen3.8-27B-DFlash2",
                        badge: String(localized: "downloads.supported.badge.draft_base",
                                      defaultValue: "Draft Source"),
                        detail: String(localized: "downloads.supported.qwen38_27b.draft_bf16.detail",
                                       defaultValue: "Upstream z-lab BF16 draft weights"),
                        kind: .draft
                    )
                ]
            ),
            MIVSupportedDownloadGroup(
                id: "muse-glimmer-15-30b",
                title: "Muse-Glimmer-1.5-30B",
                subtitle: String(localized: "downloads.supported.muse15_30b.subtitle",
                                 defaultValue: "30.5B Dense · 3:1 SWA-2048 + Global NoPE · Native 1M · Recommended B=1–4"),
                items: [
                    MIVSupportedDownloadItem(
                        id: "muse15-30b-mivfp4e",
                        label: "MIVFP4e",
                        repoId: "scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e",
                        badge: String(localized: "downloads.supported.badge.recommended",
                                      defaultValue: "Recommended"),
                        detail: String(localized: "downloads.supported.muse15_30b.mivfp4e.detail",
                                       defaultValue: "18.99 GiB · lossless VLM vision tower · 39L BF16 + 13L Affine4 hybrid KV"),
                        kind: .mivfp4e
                    ),
                    MIVSupportedDownloadItem(
                        id: "muse15-30b-bf16",
                        label: "BF16",
                        repoId: "meta-models/Muse-Glimmer-1.5-30B",
                        badge: String(localized: "downloads.supported.badge.original",
                                      defaultValue: "Original"),
                        detail: String(localized: "downloads.supported.bf16.detail",
                                       defaultValue: "Official BF16 weights (for local encoder/ conversion)"),
                        kind: .bf16
                    ),
                    MIVSupportedDownloadItem(
                        id: "muse15-30b-draft-mivfp4",
                        label: "DFlash2-MIVFP4",
                        repoId: "scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-MIVFP4",
                        badge: String(localized: "downloads.supported.badge.recommended",
                                      defaultValue: "Recommended"),
                        detail: String(localized: "downloads.supported.muse15_30b.draft.detail",
                                       defaultValue: "1.74 GiB · native block_size=16 companion 4-bit speculative draft"),
                        kind: .draft
                    ),
                    MIVSupportedDownloadItem(
                        id: "muse15-30b-draft-bf16",
                        label: "DFlash2 BF16 (assistant)",
                        repoId: "meta-models/Muse-Glimmer-1.5-30B-assistant",
                        badge: String(localized: "downloads.supported.badge.draft_base",
                                      defaultValue: "Draft Source"),
                        detail: String(localized: "downloads.supported.muse15_30b.draft_bf16.detail",
                                       defaultValue: "Official Meta BF16 assistant draft weights (block_size=16)"),
                        kind: .draft
                    )
                ]
            ),
            MIVSupportedDownloadGroup(
                id: "qwen38-flash-next",
                title: "Qwen3.8-Flash-Next",
                subtitle: String(localized: "downloads.supported.qwen38_fn.subtitle",
                                 defaultValue: "180B-A6.04B · GDN + QSA + 4-Stream HC + PLE · Recommended B=1–2"),
                items: [
                    MIVSupportedDownloadItem(
                        id: "qwen38-fn-mivfp4e",
                        label: "MIVFP4e",
                        repoId: nil,
                        badge: String(localized: "downloads.supported.badge.coming_soon",
                                      defaultValue: "Coming Soon"),
                        detail: String(localized: "downloads.supported.qwen38_fn.mivfp4e.detail",
                                       defaultValue: "Public HF mirror not yet published; encode locally from BF16 via encoder/"),
                        kind: .mivfp4e
                    ),
                    MIVSupportedDownloadItem(
                        id: "qwen38-fn-bf16",
                        label: "BF16",
                        repoId: "Qwen/Qwen3.8-Flash-Next",
                        badge: String(localized: "downloads.supported.badge.original",
                                      defaultValue: "Original"),
                        detail: String(localized: "downloads.supported.qwen38_fn.bf16.detail",
                                       defaultValue: "Official BF16 weights (for local P3v2 encoding)"),
                        kind: .bf16
                    ),
                    MIVSupportedDownloadItem(
                        id: "qwen38-fn-draft-bf16",
                        label: "DFlash2 BF16",
                        repoId: "incoai/Qwen3.8-Flash-Next-DFlash2",
                        badge: String(localized: "downloads.supported.badge.draft_base",
                                      defaultValue: "Draft Source"),
                        detail: String(localized: "downloads.supported.qwen38_fn.draft_bf16.detail",
                                       defaultValue: "Upstream incoai BF16 draft weights"),
                        kind: .draft
                    )
                ]
            )
        ]
    }

    // MARK: - 3-tier installed-model identity matching

    private static let derivativeTokens = ["heretic", "abliterat", "uncensored"]

    /// Verified fast header/manifest SHA-256 prefixes (first 16 lowercase hex chars)
    /// from canonical flagship artifacts, used for instant rename-proof identification.
    private static let manifestSHA16ByItemID: [String: Set<String>] = [
        "qwen4-35b-mivfp4e": ["9c4b5d71e8f48461"],
        "qwen4-35b-mivfp4e-heretic-trial33": ["52d3ed0a185b1a5a"],
        "qwen4-35b-draft-q8-v1": ["8a381fa044f46645"],
        "qwen4-35b-draft-q8-v2": ["9a4f06fc32395f59"],
        "qwen38-27b-mivfp4e": ["4bdf190e9785d7fd"],
        "qwen38-27b-draft-mivfp4": ["e2087d054d5a8973"],
        "muse15-30b-mivfp4e": ["b78d9951672f7142", "e2a61c5de5f1e780"],
        "muse15-30b-draft-mivfp4": ["3714ef6a2da5b0d0"],
    ]

    private static let conversionSHA16ByItemID: [String: Set<String>] = [
        "qwen4-35b-mivfp4e": ["c6b066cdc5965430"],
        "qwen4-35b-draft-q8-v1": ["74215685f319004c"],
        "qwen4-35b-draft-q8-v2": ["f73919e41e2bbe98"],
        "qwen38-27b-mivfp4e": ["c1dec49d8851c27e"],
        "qwen38-27b-draft-mivfp4": ["eb4e56ed3abc5dd1"],
        "muse15-30b-mivfp4e": ["6cf8267bc5fed9a4", "347175f5a57bcf4f"],
        "muse15-30b-draft-mivfp4": ["d53b9e22c16e7400"],
    ]

    private static let safetensorsHeaderSHA16ByItemID: [String: Set<String>] = [
        "qwen4-35b-draft-bf16-v1": ["0544780a28ce66c0"],
        "qwen4-35b-draft-bf16-v2": ["a2691c1831ac11c0"],
        "qwen38-27b-draft-bf16": ["0c2c70601b30f8d1"],
        "qwen38-fn-draft-bf16": ["5ef4772f77b6a3ea"],
        "muse15-30b-draft-bf16": ["9e37d992653b60ea"],
    ]

    private static let knownFolderAliasesByItemID: [String: Set<String>] = [
        "qwen4-35b-mivfp4e-heretic-trial33": ["qwen4-35b-a3b-mivfp4e-heretic-mlx-trail33"],
        "qwen4-35b-draft-bf16-v2": ["qwen4-35b-a3b-dflash2-thinkdistill-bf16"],
        "muse15-30b-mivfp4e": ["muse-glimmer-1.5-30b-mivfp4e-text"],
        "muse15-30b-draft-bf16": ["muse-glimmer-1.5-30b-mivfp4e-dflash2-bf16", "muse-glimmer-1.5-30b-dflash2"],
    ]

    static func installedMatches(
        libraryRows: [MIVLibraryModel],
        metadata: (MIVLibraryModel) -> MIVModelMetadata
    ) -> [String: MIVLibraryModel] {
        var matched: [String: MIVLibraryModel] = [:]
        let metas = libraryRows.map { (row: $0, meta: metadata($0)) }
        for group in models {
            for item in group.items where item.repoId != nil {
                if let hit = metas.first(where: { matches(item, row: $0.row, meta: $0.meta) }) {
                    matched[item.id] = hit.row
                }
            }
        }
        return matched
    }

    static func isInstalled(
        _ item: MIVSupportedDownloadItem,
        libraryRows: [MIVLibraryModel],
        metadata: (MIVLibraryModel) -> MIVModelMetadata
    ) -> Bool {
        libraryRows.contains { matches(item, row: $0, meta: metadata($0)) }
    }

    static func matches(
        _ item: MIVSupportedDownloadItem,
        row: MIVLibraryModel,
        meta: MIVModelMetadata
    ) -> Bool {
        guard let repoId = item.repoId else { return false }
        guard !meta.isIncomplete else { return false }

        let id = meta.identity
        let folderLower = URL(fileURLWithPath: row.directory).lastPathComponent.lowercased()
        let sourceIDLower = (row.sourceID ?? "").lowercased()
        let displayNameLower = row.displayName.lowercased()

        let isDerivativeCatalogItem = (item.id == "qwen4-35b-mivfp4e-heretic-trial33")
        let derivativeProbes = [folderLower, sourceIDLower, displayNameLower, id.readmeHeading]
        let isDerivativeRow = id.isDerivativeVariant
            || derivativeProbes.contains(where: { probe in derivativeTokens.contains { probe.contains($0) } })
        let isTrial33Fingerprint = (id.mivManifestSHA16 == "52d3ed0a185b1a5a")
            || (!id.sourceRepoID.isEmpty && id.sourceRepoID.lowercased() == "scoltzero/qwen4-35b-a3b-mivfp4e-heretic-mlx-trial33")
        if !isDerivativeCatalogItem && (isDerivativeRow || isTrial33Fingerprint) {
            return false
        }
        if isDerivativeCatalogItem && !isDerivativeRow && !isTrial33Fingerprint {
            return false
        }

        // For models requiring external engram artifacts, require at least one (q6 or q4 or any engram_*.miv).
        if item.kind == .mivfp4e && id.requiresExternalEngram && meta.engramArtifacts.isEmpty {
            return false
        }

        // Tier 1: Exact provenance and fast cryptographic header/manifest fingerprints.
        let formatContradicts = formatContradictsItem(item, meta: meta)
        if !id.sourceRepoID.isEmpty && id.sourceRepoID.lowercased() == repoId.lowercased() && !formatContradicts {
            return true
        }

        var claimedByOtherFingerprint = false
        if !id.mivManifestSHA16.isEmpty {
            for (itemID, hashes) in manifestSHA16ByItemID where hashes.contains(id.mivManifestSHA16) {
                if itemID == item.id { return true }
                claimedByOtherFingerprint = true
            }
        }
        if !id.conversionArtifactSHA256.isEmpty {
            let convPrefix = String(id.conversionArtifactSHA256.prefix(16))
            for (itemID, hashes) in conversionSHA16ByItemID where hashes.contains(convPrefix) {
                if itemID == item.id { return true }
                claimedByOtherFingerprint = true
            }
        }
        if !id.safetensorsHeaderSHA16.isEmpty {
            for (itemID, hashes) in safetensorsHeaderSHA16ByItemID where hashes.contains(id.safetensorsHeaderSHA16) {
                if itemID == item.id { return true }
                claimedByOtherFingerprint = true
            }
        }
        if claimedByOtherFingerprint {
            return false
        }

        // Tier 2: Content & architecture metadata match.
        let isDraftArch = meta.isDraft || id.architectures.contains("dflash2draftmodel")
        let isMIVFP4e = meta.hasNativeMIV && (id.packQuantFormat == "mivfp4e" || meta.weightFormat.lowercased() == "mivfp4e")
        let isBF16Main = !meta.isDraft && !meta.hasNativeMIV && id.hasWeightSafetensors
            && (meta.weightFormat.isEmpty || meta.weightFormat.uppercased() == "BF16")
        let isBF16Draft = isDraftArch && id.hasWeightSafetensors
            && id.packDFlash2Quant != "q8" && id.packDFlash2Quant != "mivfp4"
            && id.packQuantFormat != "dflash2_q8" && id.packQuantFormat != "dflash2_mivfp4"
        let isQ8Draft = isDraftArch && meta.hasNativeMIV
            && (id.packQuantFormat == "dflash2_q8" || id.packDFlash2Quant == "q8")
        let isMIVFP4Draft = isDraftArch && meta.hasNativeMIV
            && (id.packQuantFormat == "dflash2_mivfp4" || id.packDFlash2Quant == "mivfp4")
        let isV2Draft = isLikelyV2Draft(folderLower: folderLower, displayNameLower: displayNameLower, identity: id)
        let isMuse15Arch = id.configModelType == "muse_glimmer"
            || id.configModelType == "muse_glimmer_text"
            || id.architectures.contains("museglimmerforconditionalgeneration")
            || id.architectures.contains("museglimmerforcausallm")

        switch item.id {
        case "qwen4-35b-mivfp4e":
            if !isDraftArch && isMIVFP4e
                && (id.configModelType == "qwen4_moe" || id.architectures.contains("qwen4moeforconditionalgeneration"))
                && id.numHiddenLayers == 40 && id.hiddenSize == 2048 && id.numExperts == 256 {
                return true
            }
        case "qwen4-35b-mivfp4e-heretic-trial33":
            let isTrial33 = (id.derivativeTrialID == 33)
                || derivativeProbes.contains(where: {
                    $0.range(of: #"tr(?:ia|ai)l[-_]?33([^0-9]|$)"#, options: .regularExpression) != nil
                })
            if !isDraftArch && isMIVFP4e
                && (id.configModelType == "qwen4_moe" || id.architectures.contains("qwen4moeforconditionalgeneration"))
                && id.numHiddenLayers == 40 && id.hiddenSize == 2048 && id.numExperts == 256
                && isDerivativeRow && isTrial33 {
                return true
            }
        case "qwen4-35b-bf16":
            if isBF16Main
                && (id.configModelType == "qwen4_moe" || id.architectures.contains("qwen4moeforconditionalgeneration"))
                && id.numHiddenLayers == 40 && id.hiddenSize == 2048 && id.numExperts == 256 {
                return true
            }
        case "qwen4-35b-draft-q8-v2":
            if isQ8Draft && id.hiddenSize == 2048 && id.dflashTargetLayerIDs == [19, 23, 27, 31, 35] && isV2Draft {
                return true
            }
        case "qwen4-35b-draft-q8-v1":
            if isQ8Draft && id.hiddenSize == 2048 && id.dflashTargetLayerIDs == [19, 23, 27, 31, 35] && !isV2Draft {
                return true
            }
        case "qwen4-35b-draft-bf16-v2":
            if isBF16Draft && id.hiddenSize == 2048 && id.dflashTargetLayerIDs == [19, 23, 27, 31, 35] && isV2Draft {
                return true
            }
        case "qwen4-35b-draft-bf16-v1":
            if isBF16Draft && id.hiddenSize == 2048 && id.dflashTargetLayerIDs == [19, 23, 27, 31, 35] && !isV2Draft {
                return true
            }
        case "qwen38-27b-mivfp4e":
            if !isDraftArch && isMIVFP4e
                && (id.configModelType == "qwen3_5" || id.architectures.contains("qwen3_5forconditionalgeneration"))
                && id.numHiddenLayers == 64 && id.hiddenSize == 5120 && (id.numExperts ?? 0) <= 1 {
                return true
            }
        case "qwen38-27b-bf16":
            if isBF16Main
                && (id.configModelType == "qwen3_5" || id.architectures.contains("qwen3_5forconditionalgeneration"))
                && id.numHiddenLayers == 64 && id.hiddenSize == 5120 && (id.numExperts ?? 0) <= 1 {
                return true
            }
        case "qwen38-27b-draft-mivfp4":
            if isMIVFP4Draft && id.hiddenSize == 5120 && id.dflashTargetLayerIDs == [5, 19, 33, 47, 61] {
                return true
            }
        case "qwen38-27b-draft-bf16":
            if isBF16Draft && id.hiddenSize == 5120 && id.dflashTargetLayerIDs == [5, 19, 33, 47, 61] {
                return true
            }
        case "muse15-30b-mivfp4e":
            if !isDraftArch && isMIVFP4e && isMuse15Arch && id.numHiddenLayers == 52 && id.hiddenSize == 6656 {
                return true
            }
        case "muse15-30b-bf16":
            if isBF16Main && isMuse15Arch && id.numHiddenLayers == 52 && id.hiddenSize == 6656 {
                return true
            }
        case "muse15-30b-draft-mivfp4":
            if isMIVFP4Draft && id.hiddenSize == 6656 && id.dflashTargetLayerIDs == [1, 13, 25, 37, 49] {
                return true
            }
        case "muse15-30b-draft-bf16":
            if (isBF16Draft || (isDraftArch && meta.hasNativeMIV && (id.packQuantFormat == "dflash2_bf16" || id.packDFlash2Quant == "bf16")))
                && id.hiddenSize == 6656 && id.dflashTargetLayerIDs == [1, 13, 25, 37, 49] {
                return true
            }
        case "qwen38-fn-bf16":
            if isBF16Main
                && (id.configModelType == "qwen4_exp" || id.architectures.contains("qwen4expforconditionalgeneration"))
                && id.numHiddenLayers == 48 && id.hiddenSize == 2560 && id.numExperts == 512 {
                return true
            }
        case "qwen38-fn-draft-bf16":
            if isBF16Draft && id.hiddenSize == 2560 && id.dflashTargetLayerIDs == [5, 15, 25, 35, 45] {
                return true
            }
        default:
            break
        }

        // Tier 3: Normalized folder-name / alias fallback when format does not contradict item kind.
        guard !formatContradicts, let expected = item.folderNameLowercased else { return false }
        if folderLower == expected {
            return true
        }
        if let aliases = knownFolderAliasesByItemID[item.id], aliases.contains(folderLower) {
            return true
        }
        if item.kind == .mivfp4e || item.kind == .bf16 {
            let normalized = stripRevisionSuffix(folderLower)
            if normalized == expected {
                return true
            }
        }
        return false
    }

    private static func formatContradictsItem(_ item: MIVSupportedDownloadItem, meta: MIVModelMetadata) -> Bool {
        let id = meta.identity
        if meta.isDraft && item.kind != .draft { return true }
        if meta.hasNativeMIV && !id.hasWeightSafetensors && item.kind == .bf16 { return true }
        if !meta.hasNativeMIV && id.hasWeightSafetensors && item.kind == .mivfp4e { return true }
        return false
    }

    private static func isLikelyV2Draft(
        folderLower: String,
        displayNameLower: String,
        identity: MIVModelIdentity
    ) -> Bool {
        if identity.readmeHasSelfDistilled { return true }
        if identity.readmeHeading.range(of: #"(^|[^a-z0-9])v2([^a-z0-9]|$)"#, options: .regularExpression) != nil {
            return true
        }
        if identity.conversionSourceModel.contains("thinkdistill")
            || identity.conversionSourceModel.range(of: #"[-_]v2([^a-z0-9]|$)"#, options: .regularExpression) != nil {
            return true
        }
        for text in [folderLower, displayNameLower] where !text.isEmpty {
            if text.contains("thinkdistill") { return true }
            if let r = text.range(of: "dflash") {
                let tail = String(text[r.upperBound...])
                if tail.contains("-v2") || tail.contains("_v2") || tail.hasSuffix("v2") {
                    return true
                }
            }
            if text.hasSuffix("-v2") || text.hasSuffix("_v2") {
                return true
            }
        }
        return false
    }

    private static func stripRevisionSuffix(_ lower: String) -> String {
        var result = lower
        while let range = result.range(of: #"([-_]v\d+|[-_]p\d+(v\d+)?)$"#, options: .regularExpression) {
            result.removeSubrange(range)
        }
        return result
    }
}

private struct SupportedModelsCatalogSection: View {
    let installedMatches: [String: MIVLibraryModel]
    let onGet: (String) -> Void
    let onShowCard: (String) -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        SectionHeader(
            String(localized: "downloads.supported.title",
                   defaultValue: "支持模型下载"),
            subtitle: String(localized: "downloads.supported.subtitle",
                             defaultValue: "四款主力旗舰模型：MIVFP4e、BF16 与对应 DFlash2 草稿（均来自 Hugging Face）。")
        )

        ForEach(MIVSupportedDownloadCatalog.models) { group in
            VStack(alignment: .leading, spacing: 6) {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(group.title)
                        .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                        .foregroundStyle(theme.text)
                    Text(group.subtitle)
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textSecondary)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
                .padding(.horizontal, 14)
                .padding(.top, 8)

                ListGroup {
                    ForEach(Array(group.items.enumerated()), id: \.element.id) { idx, item in
                        let isLast = idx == group.items.count - 1
                        let matchedModel = installedMatches[item.id]
                        let isInstalled = matchedModel != nil
                        FreeRow(isLast: isLast) {
                            HStack(spacing: 10) {
                                ModelIconTile(systemSymbol: symbol(for: item.kind))
                                VStack(alignment: .leading, spacing: 2) {
                                    HStack(spacing: 6) {
                                        Text(item.label)
                                            .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                                            .foregroundStyle(theme.text)
                                        Text(item.badge)
                                            .font(.omlxText(10.5, weight: .medium))
                                            .foregroundStyle(item.repoId == nil ? theme.textTertiary : theme.textSecondary)
                                            .padding(.horizontal, 6)
                                            .padding(.vertical, 1.5)
                                            .background(theme.groupBorder.opacity(0.6), in: Capsule())
                                        if isInstalled {
                                            Label(String(localized: "downloads.supported.installed", defaultValue: "已下载"),
                                                  systemImage: "checkmark.circle.fill")
                                                .font(.omlxText(10.5, weight: .medium))
                                                .foregroundStyle(.green)
                                                .help(matchedModel?.directory ?? "")
                                        }
                                    }
                                    Text(item.repoId.map { "\($0) · \(item.detail)" } ?? item.detail)
                                        .font(.omlxMono(DesignTokens.FontSize.subheadline))
                                        .foregroundStyle(theme.textSecondary)
                                        .lineLimit(1)
                                        .truncationMode(.middle)
                                }
                                Spacer(minLength: 8)
                                if let repoId = item.repoId {
                                    Button {
                                        onShowCard(repoId)
                                    } label: {
                                        Image(systemName: "info.circle")
                                            .font(.system(size: 11))
                                    }
                                    .buttonStyle(.omlx(.plain, size: .small))
                                    .help(String(localized: "downloads.button.show_card",
                                                 defaultValue: "View model card"))
                                    Button {
                                        onGet(repoId)
                                    } label: {
                                        Label(String(localized: "downloads.suggested.get",
                                                     defaultValue: "下载"),
                                              systemImage: "icloud.and.arrow.down")
                                            .labelStyle(.titleAndIcon)
                                    }
                                    .buttonStyle(.omlx(.normal, size: .small))
                                } else {
                                    Text(String(localized: "downloads.supported.coming_soon", defaultValue: "敬请期待"))
                                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                                        .foregroundStyle(theme.textTertiary)
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    private func symbol(for kind: MIVSupportedDownloadItem.Kind) -> String {
        switch kind {
        case .mivfp4e: return "bolt.fill"
        case .bf16: return "cpu"
        case .draft: return "wand.and.stars"
        }
    }
}

// MARK: - Format

extension HFModelFormat {
    var label: String {
        switch self {
        case .mlx:  return String(localized: "downloads.format.mlx",
                                  defaultValue: "MLX only",
                                  comment: "Downloader filter option: show MLX repos only")
        case .gguf: return String(localized: "downloads.format.gguf",
                                  defaultValue: "GGUF only",
                                  comment: "Downloader filter option: show GGUF repos only")
        case .all:  return String(localized: "downloads.format.all",
                                  defaultValue: "All formats",
                                  comment: "Downloader filter option: show repos of every format")
        }
    }
}

// MARK: - Sort

enum SuggestedSort: String, Hashable, CaseIterable {
    case downloads, params, size

    var label: String {
        switch self {
        case .downloads: return String(localized: "downloads.suggested.sort.downloads",
                                       defaultValue: "Most downloaded",
                                       comment: "Sort option: rank suggested models by download count")
        case .params:    return String(localized: "downloads.suggested.sort.params",
                                       defaultValue: "Parameters: high to low",
                                       comment: "Sort option: rank suggested models by parameter count, descending")
        case .size:      return String(localized: "downloads.suggested.sort.size",
                                       defaultValue: "Size: high to low",
                                       comment: "Sort option: rank suggested models by on-disk size, descending")
        }
    }
}

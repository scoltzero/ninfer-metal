// PR 12 — Quantization screen (oQ universal dynamic quantization).
//
// Mirrors the "Quantizer" tab from the HTML admin panel
// (apps/omlx-web/omlx_web/templates/dashboard/_models.html:1025-1280 + dashboard.js:3437-
// 3680). Wires the /admin/api/oq/* endpoints — list / estimate / start /
// tasks / cancel / remove — onto a stack of sections:
//
//   Source Model section  — model picker, sensitivity picker (conditional
//                            on the source model offering candidates), oQ
//                            level picker, Start button, status banner.
//
//   Estimate strip        — memory / effective bpw / output size pills
//                            (live from /api/oq/estimate, debounced at
//                            300 ms to match the JS dashboard).
//
//   Enhanced quantization — oQe imatrix calibration controls: enable it,
//                            reuse or select the cache path, and require
//                            complete imatrix coverage.
//
//   Advanced settings     — collapsible block with text-only toggle (VLM
//                            only), preserve-MTP toggle (only when the
//                            source model exposes MTP heads), and the
//                            non-quant dtype segmented control.
//
//   Queue                 — every task `_oq_manager` returns. Polls at 2 Hz
//                            while any task is active, idles otherwise.
//                            Completed quant tasks expose an "Upload to HF"
//                            button that opens the upload sheet.
//
//   Upload sheet          — credentials + repo + README configuration, then
//                            POST /admin/api/upload/start. The HF token
//                            lives only in the macOS Keychain (service
//                            "io.ninfer.miv.hf-upload"); never persisted to
//                            UserDefaults or files.
//
//   Upload Tasks          — mirror of the Queue section for upload jobs.
//                            Polled in the same iteration as quant tasks
//                            (2 s while either side is active, 6 s idle).
//
//   About                 — static documentation card (matches the marketing
//                            copy in the HTML so users get the same context
//                            in either UI).

import AppKit
import SwiftUI
import Security

struct MIVQuantizationScreen: View {
    @ObservedObject var service: CoreService
    @EnvironmentObject private var navigation: NavigationState
    private var client: ModelToolsClient { ModelToolsClient(root: service.libraryRoot, roots: service.libraryRoots) }
    @State private var vm = QuantizationScreenVM()

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ScreenHeader(
                title: String(localized: "quant.miv.header.title",
                              defaultValue: "Convert, Quantize & Pack on Device"),
                subtitle: String(localized: "quant.miv.header.subtitle",
                                 defaultValue: "Automatically routes local checkpoints: quantize BF16 / FP16 / FP8 to MIVFP4 / MIVFP4e (with SpinQuant + W4A8 closed-loop & FWHT-64), losslessly transcode NVFP4 / MXFP4, or repack oQ / MXFP4 / BF16 / standalone DFlash2 drafts into zero-copy .miv v2 containers.")
            )

            SourceModelSection(
                models: vm.selectableSourceModels,
                quantizableCount: vm.quantizableSourceCount,
                canStart: vm.canStartSelectedQuant,
                selectedSourceKind: vm.selectedMivfp4SourceKind,
                isQuantizableMain: vm.isSelectedQuantizableMain,
                isTranscode: vm.isSelectedTranscode,
                isDFlash2: vm.isSelectedDFlash2,
                isOQBlocked: vm.mivfp4IsOQAffineBlocked,
                sensitivityCandidates: vm.sensitivityCandidates,
                dflash2Candidates: vm.dflash2Candidates,
                selectedModelPath: $vm.selectedModelPath,
                sensitivityModelPath: $vm.sensitivityModelPath,
                quantTarget: $vm.quantTarget,
                engramFormat: $vm.engramFormat,
                mivtResume: $vm.mivtResume,
                isDeepSeekV41: vm.isSelectedDeepSeekV41,
                closedLoop: $vm.mivfp4ClosedLoop,
                fwht64: $vm.mivfp4Fwht64,
                companionDFlash2Path: $vm.companionDFlash2Path,
                dflash2Quant: $vm.dflash2Quant,
                isStarting: vm.isStarting || vm.isStartingMivfp4,
                isQuickRepacking: vm.isQuickRepacking,
                modelsLoaded: vm.modelsLoaded,
                onStart: { vm.startSelectedQuantization(client: client) },
                onQuickRepack: { vm.startQuickRepackFromSource(client: client) }
            )

            if !vm.selectedModelPath.isEmpty && !vm.mivfp4IsOQAffineBlocked {
                EstimateStrip(
                    memoryText: vm.unifiedMemoryText,
                    bpwText: vm.unifiedBpwText,
                    outputSizeText: vm.unifiedOutputSizeText
                )
            }

            ModelPackSection(
                models: vm.packableModels,
                selectedModelPath: $vm.packModelPath,
                packTarget: $vm.packTarget,
                packDFlash2Quant: $vm.packDFlash2Quant,
                selectedSourceKind: vm.selectedPackSourceKind,
                isDFlash2: vm.isPackDFlash2,
                supportsTranscode: vm.packSupportsTranscode,
                canStart: vm.canStartPack,
                isStarting: vm.isStartingPack,
                modelsLoaded: vm.modelsLoaded,
                onStart: { vm.startPacking(client: client) }
            )

            if !vm.packModelPath.isEmpty && (vm.isPackDFlash2 || vm.packTarget == "mivfp4_transcode") {
                EstimateStrip(
                    memoryText: vm.packMemoryText,
                    bpwText: vm.packBpwText,
                    outputSizeText: vm.packOutputSizeText
                )
            } else {
                Spacer().frame(height: 12)
            }

            MessageBanner(error: vm.lastError, success: vm.lastSuccess)

            if vm.modelsLoaded && vm.selectableSourceModels.isEmpty && vm.packableModels.isEmpty {
                HintLine(text: String(localized: "quant.miv.empty_models_hint",
                                      defaultValue: "No local models found in configured model directories. Click \"Browse Folder…\" above to pick a local model directory, or configure model folders under Server → Storage."))
                    .padding(.horizontal, 14)
                    .padding(.top, 6)
            }

            QueueSection(
                tasks: vm.tasks,
                onCancel: { id in vm.cancelTask(taskId: id, client: client) },
                onRemove: { id in vm.removeTask(taskId: id, client: client) },
                onUpload: { task in vm.uploadTarget = task }
            )

            UploadTasksSection(
                tasks: vm.uploadTasks,
                onCancel: { id in vm.cancelUpload(taskId: id, client: client) },
                onRemove: { id in vm.removeUpload(taskId: id, client: client) }
            )

            AboutSection()
        }
        .task {
            await vm.start(client: client)
            consumePendingQuantizePath()
        }
        .onAppear { consumePendingQuantizePath() }
        .onChange(of: navigation.pendingQuantizeModelPath) { _, _ in consumePendingQuantizePath() }
        .onDisappear { vm.stop() }
        .onChange(of: vm.selectedModelPath) { _, _ in
            vm.handleSourceSelectionChanged(client: client)
        }
        .onChange(of: vm.quantTarget) { _, _ in
            vm.handleQuantTargetChanged(client: client)
        }
        .onChange(of: vm.engramFormat) { _, _ in
            vm.scheduleMivfp4EstimateRefresh(client: client)
        }
        .onChange(of: vm.mivtResume) { _, _ in
            vm.scheduleMivfp4EstimateRefresh(client: client)
        }
        .onChange(of: vm.mivfp4ClosedLoop) { _, _ in
            vm.scheduleMivfp4EstimateRefresh(client: client)
        }
        .onChange(of: vm.dflash2Quant) { _, _ in
            vm.scheduleMivfp4EstimateRefresh(client: client)
        }
        .onChange(of: vm.packModelPath) { _, _ in
            vm.handlePackSelectionChanged(client: client)
        }
        .onChange(of: vm.packTarget) { _, _ in
            vm.schedulePackEstimateRefresh(client: client)
        }
        .onChange(of: vm.packDFlash2Quant) { _, _ in
            vm.schedulePackEstimateRefresh(client: client)
        }
        .onChange(of: vm.sensitivityModelPath) { _, _ in
            vm.scheduleMivfp4EstimateRefresh(client: client)
        }
        .sheet(item: $vm.uploadTarget) { task in
            UploadModalView(task: task, vm: vm, client: client)
        }
    }

    private func consumePendingQuantizePath() {
        guard let pending = navigation.pendingQuantizeModelPath, !pending.isEmpty else { return }
        navigation.pendingQuantizeModelPath = nil
        vm.selectedModelPath = pending
        vm.handleSourceSelectionChanged(client: client)
    }
}

// MARK: - File Browser + Indexed Model Selector

private struct ModelFolderIndexPicker: View {
    let title: String
    let subtitle: String
    let emptyHint: String
    let models: [OQModelInfo]
    @Binding var selectedPath: String

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        FreeRow {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text(title)
                            .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                            .foregroundStyle(theme.text)
                        Text(subtitle)
                            .font(.omlxText(11.5))
                            .foregroundStyle(theme.textSecondary)
                    }
                    Spacer(minLength: 8)
                    Button {
                        if let chosen = chooseFolder() {
                            selectedPath = chosen.path
                        }
                    } label: {
                        Label(String(localized: "quant.miv.browse_folder", defaultValue: "Browse Folder…"), systemImage: "folder")
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                }

                if !selectedPath.isEmpty {
                    HStack(spacing: 6) {
                        Image(systemName: "folder.fill")
                            .font(.system(size: 11))
                            .foregroundStyle(theme.accent)
                        Text(selectedPath)
                            .font(.omlxMono(11))
                            .foregroundStyle(theme.text)
                            .lineLimit(1)
                            .truncationMode(.middle)
                        Spacer()
                        Button {
                            selectedPath = ""
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(.system(size: 11))
                                .foregroundStyle(theme.textTertiary)
                        }
                        .buttonStyle(.plain)
                        .help(String(localized: "quant.miv.clear_selection", defaultValue: "Clear selection"))
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(theme.windowBg)
                    .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).stroke(theme.accent.opacity(0.35), lineWidth: 1))
                }

                if models.isEmpty {
                    Text(emptyHint)
                        .font(.omlxText(11))
                        .foregroundStyle(theme.textTertiary)
                } else {
                    ScrollView {
                        VStack(spacing: 2) {
                            ForEach(models) { item in
                                let isSelected = selectedPath == item.path
                                Button {
                                    selectedPath = item.path
                                } label: {
                                    HStack(spacing: 8) {
                                        Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                                            .font(.system(size: 12))
                                            .foregroundStyle(isSelected ? theme.accent : theme.textTertiary)
                                        Text(item.sourceRepoId ?? item.name)
                                            .font(.omlxText(12, weight: isSelected ? .semibold : .regular))
                                            .foregroundStyle(theme.text)
                                            .lineLimit(1)
                                            .truncationMode(.middle)
                                        if let tag = formatBadge(for: item) {
                                            Text(tag)
                                                .font(.omlxMono(10, weight: .semibold))
                                                .foregroundStyle(theme.accent)
                                                .padding(.horizontal, 5)
                                                .padding(.vertical, 1)
                                                .background(theme.accent.opacity(0.12), in: RoundedRectangle(cornerRadius: 4, style: .continuous))
                                        }
                                        Spacer()
                                        Text(item.sizeFormatted)
                                            .font(.omlxMono(11))
                                            .foregroundStyle(theme.textSecondary)
                                    }
                                    .padding(.horizontal, 8)
                                    .padding(.vertical, 5)
                                    .background(isSelected ? theme.accent.opacity(0.10) : Color.clear, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                                    .contentShape(Rectangle())
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        .padding(4)
                    }
                    .frame(maxHeight: 148)
                    .background(theme.windowBg)
                    .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).stroke(theme.rowSep, lineWidth: 0.5))
                }
            }
        }
    }

    private func formatBadge(for m: OQModelInfo) -> String? {
        switch m.mivfp4SourceKind {
        case "fp8": return "FP8"
        case "mxfp4": return "MXFP4"
        case "nvfp4": return "NVFP4"
        case "mxfp4_fp8": return "MXFP4+FP8"
        case "nvfp4_fp8": return "NVFP4+FP8"
        case "oq_affine": return "oQ"
        case "dflash2", "dflash2_bf16": return "DFlash2"
        case "full_precision": return "BF16/FP16"
        default: return nil
        }
    }

    private func chooseFolder() -> URL? {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = String(localized: "quant.miv.choose_folder_prompt", defaultValue: "Select Model Folder")
        if !selectedPath.isEmpty {
            panel.directoryURL = URL(fileURLWithPath: selectedPath).deletingLastPathComponent()
        }
        return panel.runModal() == .OK ? panel.url : nil
    }
}

private func dflash2PrecisionOptions() -> [PopupOption<String>] {
    [
        PopupOption(
            value: "q8",
            label: String(localized: "quant.dflash2.option.q8",
                          defaultValue: "Q8 (Recommended · Faster & Smaller)")
        ),
        PopupOption(
            value: "mivfp4",
            label: String(localized: "quant.dflash2.option.mivfp4",
                          defaultValue: "MIVFP4 (Ultra-Compact · Fastest Draft)")
        ),
        PopupOption(
            value: "bf16",
            label: String(localized: "quant.dflash2.option.bf16",
                          defaultValue: "BF16 (Original Precision)")
        ),
    ]
}

private func dflash2PrecisionSublabel(_ mode: String) -> String {
    switch mode {
    case "mivfp4":
        return String(localized: "quant.dflash2.sub.mivfp4",
                      defaultValue: "4-bit Gaussian codebook + AWQ + FWHT-64 (~1.3 GiB for 27B draft, ~2× faster drafting; norms & convs stay BF16).")
    case "bf16":
        return String(localized: "quant.dflash2.sub.bf16",
                      defaultValue: "Keep all draft weights in original BF16 (~3.6 GiB for 27B draft); maximum compatibility.")
    default:
        return String(localized: "quant.dflash2.sub.q8",
                      defaultValue: "8-bit NAX pre-tiled linear matrices (~2.1 GiB for 27B draft, -27% draft latency, zero acceptance drop; norms & convs stay BF16).")
    }
}

// MARK: - Unified Conversion Section (MIVFP4 Quantize / Lossless Transcode / oQ 1-Click Repack / DFlash2)

private struct SourceModelSection: View {
    let models: [OQModelInfo]
    let quantizableCount: Int
    let canStart: Bool
    let selectedSourceKind: String
    let isQuantizableMain: Bool
    let isTranscode: Bool
    let isDFlash2: Bool
    let isOQBlocked: Bool
    let sensitivityCandidates: [OQModelInfo]
    let dflash2Candidates: [OQModelInfo]
    @Binding var selectedModelPath: String
    @Binding var sensitivityModelPath: String
    @Binding var quantTarget: String
    @Binding var engramFormat: String
    @Binding var mivtResume: Bool
    let isDeepSeekV41: Bool
    @Binding var closedLoop: Bool
    @Binding var fwht64: Bool
    @Binding var companionDFlash2Path: String
    @Binding var dflash2Quant: String
    let isStarting: Bool
    let isQuickRepacking: Bool
    let modelsLoaded: Bool
    let onStart: () -> Void
    let onQuickRepack: () -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        SectionHeader(
            String(localized: "quant.miv.section.title", defaultValue: "Model Conversion & Quantization"),
            subtitle: modelsLoaded
                ? String(localized: "quant.miv.section.subtitle",
                         defaultValue: "Indexed models: \(models.count) (BF16/FP16/FP8 quantizable: \(quantizableCount)) · Source type is auto-detected")
                : String(localized: "quant.source.subtitle.loading", defaultValue: "Loading…")
        )

        ListGroup {
            ModelFolderIndexPicker(
                title: String(localized: "quant.miv.picker.title", defaultValue: "Source Model Directory"),
                subtitle: String(localized: "quant.miv.picker.subtitle",
                                 defaultValue: "Select any local checkpoint: BF16 / FP16 / FP8 quantizes to MIVFP4e, NVFP4 / MXFP4 losslessly transcodes, oQ repacks directly to .miv, and DFlash2 converts to Q8 / MIVFP4 / BF16."),
                emptyHint: String(localized: "quant.miv.picker.empty",
                                  defaultValue: "No local models indexed yet. Click \"Browse Folder…\" to select a model directory."),
                models: models,
                selectedPath: $selectedModelPath
            )

            if isTranscode {
                Row(
                    label: String(localized: "quant.miv.transcode.label", defaultValue: "Detected Path: Lossless Transcode"),
                    sublabel: String(localized: "quant.miv.transcode.sub",
                                     defaultValue: "Algebraically folds NVFP4 / MXFP4 (including mixed FP8/BF16) into compact MIVFP4e + NAX pre-tiling in seconds without re-quantizing 4-bit blocks.")
                ) {
                    Text("transcode-mivfp4")
                        .font(.omlxMono(11, weight: .semibold))
                        .foregroundStyle(theme.accent)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(theme.accent.opacity(0.12), in: Capsule())
                }
            } else if isDFlash2 {
                Row(
                    label: String(localized: "quant.dflash2.standalone.label", defaultValue: "Detected Path: Standalone DFlash2 Draft"),
                    sublabel: String(localized: "quant.dflash2.standalone.sub",
                                     defaultValue: "Converts standalone DFlash2 weights (skips SpinQuant R1; ready for oQ4e / MXFP4 target models) while preserving norms, convs, and selector in BF16.")
                ) {
                    Text("DFlash2")
                        .font(.omlxMono(11, weight: .semibold))
                        .foregroundStyle(theme.accent)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(theme.accent.opacity(0.12), in: Capsule())
                }

                Row(
                    label: String(localized: "quant.dflash2.precision.label", defaultValue: "DFlash2 Precision"),
                    sublabel: dflash2PrecisionSublabel(dflash2Quant)
                ) {
                    Popup(
                        selection: $dflash2Quant,
                        width: .controlWide,
                        options: dflash2PrecisionOptions()
                    )
                }
            } else if !isOQBlocked {
                if !sensitivityCandidates.isEmpty && !selectedModelPath.isEmpty {
                    Row(
                        label: String(localized: "quant.source.row.sensitivity.label", defaultValue: "Sensitivity model"),
                        sublabel: String(localized: "quant.source.row.sensitivity.sub",
                                         defaultValue: "Use a quantized variant to analyze layer sensitivity with ~4× less memory")
                    ) {
                        Popup(
                            selection: $sensitivityModelPath,
                            width: .controlWide,
                            options: sensitivityOptions
                        )
                    }
                }

                Row(
                    label: String(localized: "quant.miv.format.label", defaultValue: "Quantization Format"),
                    sublabel: quantTarget == "mivt25e"
                        ? String(localized: "quant.miv.format.sub.mivt25e",
                                 defaultValue: "MIVT2.5e (256 GiB 档 · ≤ 205 GB): 40c NAX Tile Beam 混合 2.5/3-bit + 0-ULP FP8 Engram SSD。")
                        : (quantTarget == "mivfp4e"
                            ? String(localized: "quant.miv.format.sub.mivfp4e",
                                     defaultValue: "MIVFP4e (512 GiB 档): preserves MoE routers, MLA latent layers, and high-sensitivity layers in Q8 (~4.7 bpw) for top speed and accuracy.")
                            : String(localized: "quant.miv.format.sub.mivfp4",
                                     defaultValue: "MIVFP4: uniform 4.50 bpw Gaussian codebook for minimum footprint and maximum decode bandwidth."))
                ) {
                    Popup(
                        selection: $quantTarget,
                        width: .controlWide,
                        options: [
                            PopupOption(value: "mivt25e",
                                        label: String(localized: "quant.miv.format.opt.mivt25e",
                                                      defaultValue: "MIVT2.5e (256 GiB 档 · ≤ 205 GB · ~2.55 bpw)")),
                            PopupOption(value: "mivfp4e",
                                        label: String(localized: "quant.miv.format.opt.mivfp4e",
                                                      defaultValue: "MIVFP4e (512 GiB 档 · Q8 Sensitive Layers ~4.7 bpw)")),
                            PopupOption(value: "mivfp4",
                                        label: String(localized: "quant.miv.format.opt.mivfp4",
                                                      defaultValue: "MIVFP4 (Standard Full 4-bit · 4.50 bpw)")),
                        ]
                    )
                }

                if quantTarget == "mivt25e" || isDeepSeekV41 {
                    Row(
                        label: String(localized: "quant.miv.engram.label", defaultValue: "Engram Offload Format"),
                        sublabel: engramFormat == "fp8"
                            ? String(localized: "quant.miv.engram.sub.fp8",
                                     defaultValue: "FP8 0-ULP (默认): 零精度损失直接拷贝为 engram.miv (~202 GB SSD)。")
                            : String(localized: "quant.miv.engram.sub.q6",
                                     defaultValue: "Q6 压缩: 额外节省 ~40 GB SSD 空间 (~162 GB SSD)。")
                    ) {
                        Popup(
                            selection: $engramFormat,
                            width: .controlWide,
                            options: [
                                PopupOption(value: "fp8",
                                            label: String(localized: "quant.miv.engram.opt.fp8",
                                                          defaultValue: "FP8 (0-ULP 默认 · ~202 GB SSD)")),
                                PopupOption(value: "q6",
                                            label: String(localized: "quant.miv.engram.opt.q6",
                                                          defaultValue: "Q6 (省 ~40 GB SSD)")),
                            ]
                        )
                    }

                    Row(
                        label: String(localized: "quant.miv.resume.label", defaultValue: "断点续跑 (--resume)"),
                        sublabel: String(localized: "quant.miv.resume.sub",
                                         defaultValue: "保留 .mivt_resume 暂存分段，取消或中断后可从上次已验证层继续编码。")
                    ) {
                        RowSwitch(isOn: $mivtResume)
                    }
                }

                Row(
                    label: String(localized: "quant.miv.closed_loop.label", defaultValue: "SpinQuant + W4A8 Closed-Loop Calibration"),
                    sublabel: closedLoop
                        ? String(localized: "quant.miv.closed_loop.sub.on",
                                 defaultValue: "Enabled (Recommended): runs Pass 1 calibration, SpinQuant R1/R2 orthogonal rotation, AWQ channel smoothing, and GPTQ/MACaQ refinement.")
                        : String(localized: "quant.miv.closed_loop.sub.off",
                                 defaultValue: "Disabled: fast weight-only RTN quantization without calibration or global orthogonal rotation (lower W4A8 accuracy).")
                ) {
                    RowSwitch(isOn: $closedLoop)
                }

                Row(
                    label: String(localized: "quant.miv.fwht64.label", defaultValue: "FWHT-64 Block Rotation"),
                    sublabel: fwht64
                        ? String(localized: "quant.miv.fwht64.sub.on",
                                 defaultValue: "Enabled (Recommended): applies 64-dim Walsh-Hadamard block rotation to down_proj / o_proj to flatten local activation outliers.")
                        : String(localized: "quant.miv.fwht64.sub.off",
                                 defaultValue: "Disabled: skips local block Walsh-Hadamard rotation.")
                ) {
                    RowSwitch(isOn: $fwht64)
                }

                if isQuantizableMain && (!companionDFlash2Path.isEmpty || !dflash2Candidates.isEmpty) {
                    Row(
                        label: String(localized: "quant.dflash2.companion.label", defaultValue: "Companion DFlash2 Draft"),
                        sublabel: closedLoop
                            ? String(localized: "quant.dflash2.companion.sub.rotated",
                                     defaultValue: "Synchronously absorbs SpinQuant R1 into dflash2.fc and converts the companion draft to .miv.")
                            : String(localized: "quant.dflash2.companion.sub.unrotated",
                                     defaultValue: "Converts the companion draft to .miv without R1 rotation (closed-loop is off).")
                    ) {
                        Popup(
                            selection: $companionDFlash2Path,
                            width: .controlWide,
                            options: companionDFlash2Options
                        )
                    }

                    if !companionDFlash2Path.isEmpty {
                        Row(
                            label: String(localized: "quant.dflash2.precision.label", defaultValue: "DFlash2 Precision"),
                            sublabel: dflash2PrecisionSublabel(dflash2Quant)
                        ) {
                            Popup(
                                selection: $dflash2Quant,
                                width: .controlWide,
                                options: dflash2PrecisionOptions()
                            )
                        }
                    }
                }
            }

            Row(isLast: true) {
                HStack(spacing: 10) {
                    if !selectedModelPath.isEmpty && isOQBlocked {
                        Text(String(localized: "quant.miv.oq_blocked_warning",
                                    defaultValue: "Selected checkpoint is oQ quantized — secondary lossy quantization is disabled. Use 1-click lossless repack to .miv instead."))
                            .font(.omlxText(DesignTokens.FontSize.caption))
                            .foregroundStyle(.orange)
                            .fixedSize(horizontal: false, vertical: true)
                    } else if !selectedModelPath.isEmpty && !canStart {
                        Text(String(localized: "quant.miv.unsupported_warning",
                                    defaultValue: "Selected folder is not a supported source checkpoint. Choose a BF16/FP16/FP8, NVFP4/MXFP4, oQ, or DFlash2 directory."))
                            .font(.omlxText(DesignTokens.FontSize.caption))
                            .foregroundStyle(.orange)
                    }
                    Spacer()
                    if isOQBlocked {
                        Button {
                            onQuickRepack()
                        } label: {
                            if isQuickRepacking {
                                ProgressView()
                                    .controlSize(.small)
                                    .padding(.trailing, 2)
                                Text(String(localized: "quant.pack.button.starting", defaultValue: "Starting…"))
                            } else {
                                Label(String(localized: "quant.miv.button.repack_oq", defaultValue: "Repack to .miv"), systemImage: "shippingbox")
                                    .labelStyle(.titleAndIcon)
                            }
                        }
                        .buttonStyle(.omlx(.primary))
                        .disabled(isQuickRepacking)
                    } else {
                        Button {
                            onStart()
                        } label: {
                            if isStarting {
                                ProgressView()
                                    .controlSize(.small)
                                    .padding(.trailing, 2)
                                Text(String(localized: "quant.button.starting", defaultValue: "Starting…"))
                            } else {
                                Label(primaryActionTitle, systemImage: primaryActionIcon)
                                    .labelStyle(.titleAndIcon)
                            }
                        }
                        .buttonStyle(.omlx(.primary))
                        .disabled(isStarting || !canStart)
                    }
                }
            }
        }
    }

    private var primaryActionTitle: String {
        if isTranscode {
            return String(localized: "quant.miv.button.transcode", defaultValue: "Transcode to MIVFP4e")
        }
        if isDFlash2 {
            return String(localized: "quant.miv.button.convert_dflash2", defaultValue: "Convert DFlash2")
        }
        return String(localized: "quant.button.start", defaultValue: "Start Quantization")
    }

    private var primaryActionIcon: String {
        if isTranscode { return "bolt.fill" }
        if isDFlash2 { return "wand.and.stars" }
        return "sparkles"
    }

    private var sensitivityOptions: [PopupOption<String>] {
        var opts = [PopupOption(value: "", label: String(localized: "quant.source.option.no_sensitivity", defaultValue: "None (use source model)"))]
        opts += sensitivityCandidates.map { m in
            PopupOption(value: m.path, label: "\(m.sourceRepoId ?? m.name) (\(m.sizeFormatted))")
        }
        return opts
    }

    private var companionDFlash2Options: [PopupOption<String>] {
        var opts = [PopupOption(value: "", label: String(localized: "quant.dflash2.companion.none", defaultValue: "None (skip companion draft)"))]
        var seen = Set<String>()
        if !companionDFlash2Path.isEmpty {
            let label = dflash2Candidates.first(where: { $0.path == companionDFlash2Path })
                .map { "\($0.sourceRepoId ?? $0.name) (\($0.sizeFormatted))" }
                ?? URL(fileURLWithPath: companionDFlash2Path).lastPathComponent
            opts.append(PopupOption(value: companionDFlash2Path, label: label))
            seen.insert(companionDFlash2Path)
        }
        for m in dflash2Candidates where !seen.contains(m.path) {
            seen.insert(m.path)
            opts.append(PopupOption(value: m.path, label: "\(m.sourceRepoId ?? m.name) (\(m.sizeFormatted))"))
        }
        return opts
    }
}

// MARK: - Model Packing (.miv container / lossless transcode / standalone DFlash2)

private struct ModelPackSection: View {
    let models: [OQModelInfo]
    @Binding var selectedModelPath: String
    @Binding var packTarget: String
    @Binding var packDFlash2Quant: String
    let selectedSourceKind: String
    let isDFlash2: Bool
    let supportsTranscode: Bool
    let canStart: Bool
    let isStarting: Bool
    let modelsLoaded: Bool
    let onStart: () -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        SectionHeader(
            String(localized: "quant.pack.title", defaultValue: "Model Packing (.miv Container / Native Repack)"),
            subtitle: modelsLoaded
                ? String(localized: "quant.pack.subtitle",
                         defaultValue: "Pack oQ (g64/128), MXFP4, NVFP4, BF16/FP16, or standalone DFlash2 checkpoints into zero-copy .miv v2 containers.")
                : String(localized: "quant.source.subtitle.loading", defaultValue: "Loading…")
        )

        ListGroup {
            ModelFolderIndexPicker(
                title: String(localized: "quant.pack.source.label", defaultValue: "Source Model Directory"),
                subtitle: String(localized: "quant.pack.source.sub",
                                 defaultValue: "Supports oQ (g64/128), MXFP4, NVFP4, BF16/FP16, and standalone DFlash2 drafts without altering quantized main weights."),
                emptyHint: String(localized: "quant.pack.empty",
                                  defaultValue: "No packable models indexed yet. Click \"Browse Folder…\" to select a local model directory."),
                models: models,
                selectedPath: $selectedModelPath
            )

            if isDFlash2 {
                Row(
                    label: String(localized: "quant.dflash2.precision.label", defaultValue: "DFlash2 Precision"),
                    sublabel: dflash2PrecisionSublabel(packDFlash2Quant)
                ) {
                    Popup(
                        selection: $packDFlash2Quant,
                        width: .controlWide,
                        options: dflash2PrecisionOptions()
                    )
                }
            }

            Row(
                label: String(localized: "quant.pack.target.label", defaultValue: "Packing Mode"),
                sublabel: targetShortDescription
            ) {
                Popup(
                    selection: $packTarget,
                    width: .controlWide,
                    options: targetOptions
                )
            }

            // Explicit human-readable explanation comparing every .miv v2 packing mode
            FreeRow {
                VStack(alignment: .leading, spacing: 6) {
                    Text(String(localized: "quant.pack.guide.title", defaultValue: "Packing Mode Comparison"))
                        .font(.omlxText(11.5, weight: .semibold))
                        .foregroundStyle(theme.text)
                    modeGuideRow(
                        title: String(localized: "quant.pack.guide.nax.title", defaultValue: "Native .miv v2 (NAX Pre-Tiled · Recommended)"),
                        body: String(localized: "quant.pack.guide.nax.body",
                                     defaultValue: "Pre-tiles tensors offline for M5 NAX lanes into model.miv (fwht64=off for main weights). Zero-copy load eliminates startup repacking and saves ~2× load-time peak UMA."),
                        active: packTarget == "nax_pretile"
                    )
                    modeGuideRow(
                        title: String(localized: "quant.pack.guide.standard.title", defaultValue: "Standard .miv v2 (Row-Major Container)"),
                        body: String(localized: "quant.pack.guide.standard.body",
                                     defaultValue: "Preserves standard row-major layout in model.miv for debugging/compatibility; repacks on-the-fly into NAX layout during load (slower startup, higher load memory)."),
                        active: packTarget == "standard"
                    )
                    modeGuideRow(
                        title: String(localized: "quant.pack.guide.transcode.title", defaultValue: "MIVFP4 Lossless Transcode (MXFP4 / NVFP4 only)"),
                        body: String(localized: "quant.pack.guide.transcode.body",
                                     defaultValue: "Algebraically folds MXFP4 / NVFP4 (including mixed FP8) into native MIVFP4e + NAX pre-tiling (with 3D MoE experts) into a new model directory."),
                        active: packTarget == "mivfp4_transcode"
                    )
                }
                .padding(10)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(theme.windowBg)
                .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
            }

            Row(isLast: true) {
                HStack {
                    if !selectedModelPath.isEmpty && selectedSourceKind == "oq_affine" {
                        Text(String(localized: "quant.pack.oq_hint",
                                    defaultValue: "oQ (g64/128) is already M5-native high-speed format: use Native .miv v2 (NAX Pre-Tiled) for lossless packing."))
                            .font(.omlxText(DesignTokens.FontSize.caption))
                            .foregroundStyle(theme.textSecondary)
                    } else if !selectedModelPath.isEmpty && isDFlash2 {
                        Text(String(localized: "quant.pack.dflash2_hint",
                                    defaultValue: "Standalone DFlash2 skips SpinQuant R1 and packs directly into model.miv at your selected precision (Q8 recommended)."))
                            .font(.omlxText(DesignTokens.FontSize.caption))
                            .foregroundStyle(theme.textSecondary)
                    }
                    Spacer()
                    Button {
                        onStart()
                    } label: {
                        if isStarting {
                            ProgressView()
                                .controlSize(.small)
                                .padding(.trailing, 2)
                            Text(String(localized: "quant.pack.button.starting", defaultValue: "Starting…"))
                        } else {
                            Label(String(localized: "quant.pack.button.start", defaultValue: "Start Packing"), systemImage: "shippingbox")
                                .labelStyle(.titleAndIcon)
                        }
                    }
                    .buttonStyle(.omlx(.primary))
                    .disabled(!canStart)
                }
            }
        }
    }

    @ViewBuilder
    private func modeGuideRow(title: String, body: String, active: Bool) -> some View {
        HStack(alignment: .top, spacing: 6) {
            Circle()
                .fill(active ? theme.accent : theme.textTertiary.opacity(0.45))
                .frame(width: 6, height: 6)
                .padding(.top, 5)
            (Text(title + ": ").fontWeight(active ? .semibold : .medium).foregroundStyle(active ? theme.text : theme.textSecondary)
             + Text(body).foregroundStyle(theme.textSecondary))
                .font(.omlxText(11))
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var targetOptions: [PopupOption<String>] {
        var opts: [PopupOption<String>] = [
            PopupOption(value: "nax_pretile",
                        label: String(localized: "quant.pack.option.nax", defaultValue: "Native .miv v2 (NAX Pre-Tiled · Recommended)")),
            PopupOption(value: "standard",
                        label: String(localized: "quant.pack.option.standard", defaultValue: "Standard .miv v2 (Row-Major Container)")),
        ]
        if supportsTranscode {
            opts.insert(
                PopupOption(value: "mivfp4_transcode",
                            label: String(localized: "quant.pack.option.transcode", defaultValue: "MIVFP4 Lossless Transcode (MXFP4 / NVFP4 · 0-ULP)")),
                at: 0
            )
        }
        return opts
    }

    private var targetShortDescription: String {
        switch packTarget {
        case "mivfp4_transcode":
            return String(localized: "quant.pack.desc.transcode",
                          defaultValue: "Losslessly folds MXFP4 / NVFP4 into native MIVFP4e + NAX pre-tiling (including 3D MoE experts).")
        case "standard":
            return String(localized: "quant.pack.desc.standard",
                          defaultValue: "Row-major .miv v2 container; repacks into NAX layout at load time (slower load, higher load memory).")
        default:
            return String(localized: "quant.pack.desc.nax",
                          defaultValue: "Pre-tiles NAX lanes offline into in-place model.miv for zero-copy, zero-repack startup.")
        }
    }
}

// MARK: - Estimate strip

private struct EstimateStrip: View {
    let memoryText: String
    let bpwText: String
    let outputSizeText: String

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        HStack(spacing: 18) {
            pill(icon: "memorychip",
                 text: String(localized: "quant.estimate.memory",
                              defaultValue: "Est. memory: ~\(memoryText.isEmpty ? "—" : memoryText)",
                              comment: "Estimate pill: peak memory required to quantize. Placeholder is the formatted byte string"))
            pill(icon: "gauge.with.dots.needle.50percent",
                 text: bpwText.isEmpty
                    ? String(localized: "quant.estimate.calculating",
                             defaultValue: "Calculating…",
                             comment: "Estimate pill placeholder shown while values are being computed")
                    : String(localized: "quant.estimate.bpw",
                             defaultValue: "Effective \(bpwText) bpw",
                             comment: "Estimate pill: effective bits-per-weight. Placeholder is the formatted bpw value"))
            pill(icon: "shippingbox",
                 text: outputSizeText.isEmpty
                    ? String(localized: "quant.estimate.calculating",
                             defaultValue: "Calculating…",
                             comment: "Estimate pill placeholder shown while values are being computed")
                    : String(localized: "quant.estimate.output_size",
                             defaultValue: "Output size: ~\(outputSizeText)",
                             comment: "Estimate pill: predicted on-disk size of the quantized output. Placeholder is the formatted byte string"))
        }
        .padding(.horizontal, 14)
        .padding(.top, 4)
        .padding(.bottom, 10)
    }

    private func pill(icon: String, text: String) -> some View {
        HStack(spacing: 5) {
            Image(systemName: icon)
                .font(.system(size: 10.5))
                .foregroundStyle(theme.textTertiary)
            Text(text)
                .font(.omlxText(DesignTokens.FontSize.subheadline))
                .foregroundStyle(theme.textSecondary)
        }
    }
}

// MARK: - Queue

private struct QueueSection: View {
    let tasks: [OQTaskDTO]
    let onCancel: (String) -> Void
    let onRemove: (String) -> Void
    let onUpload: (OQTaskDTO) -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        if tasks.isEmpty {
            EmptyView()
        } else {
            SectionHeader(String(localized: "quant.queue.title",
                                  defaultValue: "Queue",
                                  comment: "Section heading for the quantization task queue"),
                          subtitle: String(localized: "quant.queue.subtitle",
                                           defaultValue: "Tasks: \(tasks.count)",
                                           comment: "Subtitle for the Queue section. Placeholder is the task count"))

            ListGroup {
                ForEach(Array(tasks.enumerated()), id: \.element.id) { idx, task in
                    FreeRow(isLast: idx == tasks.count - 1) {
                        QueueRow(
                            task: task,
                            onCancel: { onCancel(task.taskId) },
                            onRemove: { onRemove(task.taskId) },
                            onUpload: { onUpload(task) }
                        )
                    }
                }
            }
        }
    }
}

private struct QueueRow: View {
    let task: OQTaskDTO
    let onCancel: () -> Void
    let onRemove: () -> Void
    let onUpload: () -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Image(systemName: "sparkles")
                    .font(.system(size: 12))
                    .foregroundStyle(theme.blueDot)
                Text(task.outputName)
                    .font(.omlxMono(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.text)
                    .lineLimit(1)
                    .truncationMode(.middle)
                StatusChip(status: task.statusEnum)
                Spacer(minLength: 4)
                Text(elapsedText)
                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textTertiary)
                if task.statusEnum == .completed {
                    Button {
                        onUpload()
                    } label: {
                        Label(String(localized: "quant.queue.upload",
                                     defaultValue: "Upload to HF",
                                     comment: "Button label on a completed quant task that opens the HF upload sheet"),
                              systemImage: "arrow.up.circle")
                            .labelStyle(.titleAndIcon)
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .help(String(localized: "quant.queue.upload.help",
                                 defaultValue: "Upload to Hugging Face Hub",
                                 comment: "Tooltip on the Upload to HF button"))
                }
                Button {
                    if task.isActive { onCancel() } else { onRemove() }
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 11))
                }
                .buttonStyle(.omlx(.plain, size: .small))
                .help(task.isActive
                      ? String(localized: "quant.queue.cancel.help",
                               defaultValue: "Cancel",
                               comment: "Tooltip on the X button for an active quant task")
                      : String(localized: "quant.queue.remove.help",
                               defaultValue: "Remove",
                               comment: "Tooltip on the X button for a terminal quant task"))
            }
            if task.isActive {
                ProgressBar(progress: max(0, min(task.progress / 100, 1)), colors: [Color(rgb24: 0xFF2D55), Color(rgb24: 0xAF52DE)])
                HStack(spacing: 8) {
                    if !task.phase.isEmpty {
                        Text(task.phase)
                            .font(.omlxText(DesignTokens.FontSize.subheadline))
                            .foregroundStyle(theme.textSecondary)
                    }
                    Spacer(minLength: 0)
                    Text(progressText)
                        .font(.omlxMono(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textTertiary)
                }
            }
            if !task.error.isEmpty {
                Text(task.error)
                    .font(.omlxMono(10.5))
                    .foregroundStyle(theme.redDot)
                    .lineLimit(3)
            }
        }
    }

    private var progressText: String {
        // While running, show "67%". When complete, server emits 100 anyway.
        "\(Int(task.progress.rounded()))%"
    }

    private var elapsedText: String {
        let now = Date().timeIntervalSince1970
        let start = task.startedAt > 0 ? task.startedAt : task.createdAt
        let end = task.completedAt > 0 ? task.completedAt : now
        let secs = max(0, end - start)
        if secs < 60 { return "\(Int(secs))s" }
        let m = Int(secs / 60)
        let s = Int(secs.truncatingRemainder(dividingBy: 60))
        return "\(m)m \(s)s"
    }
}

private struct StatusChip: View {
    let status: OQTaskDTO.Status?
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        let cfg: (Color, String) = {
            switch status {
            case .pending:    return (theme.textTertiary,
                                       String(localized: "quant.status.pending",
                                              defaultValue: "Pending",
                                              comment: "Status chip label for a queued quantization task"))
            case .loading:    return (theme.blueDot,
                                       String(localized: "quant.status.loading",
                                              defaultValue: "Loading",
                                              comment: "Status chip label while the source model is being loaded"))
            case .quantizing: return (theme.blueDot,
                                       String(localized: "quant.status.quantizing",
                                              defaultValue: "Quantizing",
                                              comment: "Status chip label while quantization is running"))
            case .saving:     return (theme.blueDot,
                                       String(localized: "quant.status.saving",
                                              defaultValue: "Saving",
                                              comment: "Status chip label while the quantized output is being written"))
            case .completed:  return (theme.greenDot,
                                       String(localized: "quant.status.completed",
                                              defaultValue: "Completed",
                                              comment: "Status chip label for a finished quantization"))
            case .failed:     return (theme.redDot,
                                       String(localized: "quant.status.failed",
                                              defaultValue: "Failed",
                                              comment: "Status chip label for a failed quantization"))
            case .cancelled:  return (theme.textTertiary,
                                       String(localized: "quant.status.cancelled",
                                              defaultValue: "Cancelled",
                                              comment: "Status chip label for a quantization cancelled by the user"))
            case .none:       return (theme.textTertiary, "—")
            }
        }()
        Text(cfg.1)
            .font(.omlxText(DesignTokens.FontSize.caption, weight: .semibold))
            .foregroundStyle(cfg.0)
            .padding(.horizontal, 6)
            .padding(.vertical, 1)
            .background(cfg.0.opacity(0.12))
            .clipShape(Capsule())
    }
}

// MARK: - Upload tasks

// Renders the HF upload queue. Mirrors `QueueSection` for visual parity but
// reads from `vm.uploadTasks` and exposes an "Open" link for completed jobs
// so the user can jump to the freshly published repo on huggingface.co.
private struct UploadTasksSection: View {
    let tasks: [HFUploadTaskDTO]
    let onCancel: (String) -> Void
    let onRemove: (String) -> Void

    @Environment(\.omlxTheme) private var theme

    private var activeCount: Int { tasks.filter { $0.isActive }.count }
    private var completedCount: Int { tasks.filter { $0.statusEnum == .completed }.count }

    var body: some View {
        if tasks.isEmpty {
            EmptyView()
        } else {
            SectionHeader(
                String(localized: "quant.uploads.title",
                       defaultValue: "Uploads",
                       comment: "Section heading for the HF upload task list"),
                subtitle: String(localized: "quant.uploads.subtitle",
                                 defaultValue: "Active: \(activeCount) / completed: \(completedCount)",
                                 comment: "Subtitle for Uploads section. Placeholders: active count, completed count")
            )

            ListGroup {
                ForEach(Array(tasks.enumerated()), id: \.element.id) { idx, task in
                    FreeRow(isLast: idx == tasks.count - 1) {
                        UploadRow(
                            task: task,
                            onCancel: { onCancel(task.taskId) },
                            onRemove: { onRemove(task.taskId) }
                        )
                    }
                }
            }
        }
    }
}

private struct UploadRow: View {
    let task: HFUploadTaskDTO
    let onCancel: () -> Void
    let onRemove: () -> Void

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Image(systemName: "arrow.up.circle")
                    .font(.system(size: 12))
                    .foregroundStyle(theme.blueDot)
                Text(task.modelName)
                    .font(.omlxMono(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.text)
                    .lineLimit(1)
                    .truncationMode(.middle)
                UploadStatusChip(status: task.statusEnum)
                Spacer(minLength: 4)
                if task.statusEnum == .completed, !task.repoUrl.isEmpty,
                   let url = URL(string: task.repoUrl) {
                    Button {
                        NSWorkspace.shared.open(url)
                    } label: {
                        Label(String(localized: "quant.uploads.open",
                                     defaultValue: "Open",
                                     comment: "Button label that opens the published HF repo URL in a browser"),
                              systemImage: "arrow.up.right.square")
                            .labelStyle(.titleAndIcon)
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                    .help(task.repoUrl)
                }
                Button {
                    if task.isActive { onCancel() } else { onRemove() }
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 11))
                }
                .buttonStyle(.omlx(.plain, size: .small))
                .help(task.isActive
                      ? String(localized: "quant.uploads.cancel.help",
                               defaultValue: "Cancel",
                               comment: "Tooltip on the X button for an active upload task")
                      : String(localized: "quant.uploads.remove.help",
                               defaultValue: "Remove",
                               comment: "Tooltip on the X button for a terminal upload task"))
            }
            if task.isActive {
                ProgressBar(progress: max(0, min(task.progress / 100, 1)), colors: [Color(rgb24: 0xFF2D55), Color(rgb24: 0xAF52DE)])
                HStack(spacing: 8) {
                    Text(task.repoId)
                        .font(.omlxMono(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textSecondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer(minLength: 0)
                    Text("\(Int(task.progress.rounded()))%")
                        .font(.omlxMono(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textTertiary)
                }
            } else if !task.repoId.isEmpty {
                Text(task.repoId)
                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textTertiary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            if !task.error.isEmpty {
                Text(task.error)
                    .font(.omlxMono(10.5))
                    .foregroundStyle(theme.redDot)
                    .lineLimit(3)
            }
        }
    }
}

private struct UploadStatusChip: View {
    let status: HFUploadTaskDTO.Status?
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        let cfg: (Color, String) = {
            switch status {
            case .pending:   return (theme.textTertiary,
                                      String(localized: "quant.upload_status.pending",
                                             defaultValue: "Pending",
                                             comment: "Status chip label for a queued upload"))
            case .uploading: return (theme.blueDot,
                                      String(localized: "quant.upload_status.uploading",
                                             defaultValue: "Uploading",
                                             comment: "Status chip label while an upload is in progress"))
            case .completed: return (theme.greenDot,
                                      String(localized: "quant.upload_status.completed",
                                             defaultValue: "Completed",
                                             comment: "Status chip label for a finished upload"))
            case .failed:    return (theme.redDot,
                                      String(localized: "quant.upload_status.failed",
                                             defaultValue: "Failed",
                                             comment: "Status chip label for a failed upload"))
            case .cancelled: return (theme.textTertiary,
                                      String(localized: "quant.upload_status.cancelled",
                                             defaultValue: "Cancelled",
                                             comment: "Status chip label for an upload cancelled by the user"))
            case .none:      return (theme.textTertiary, "—")
            }
        }()
        Text(cfg.1)
            .font(.omlxText(DesignTokens.FontSize.caption, weight: .semibold))
            .foregroundStyle(cfg.0)
            .padding(.horizontal, 6)
            .padding(.vertical, 1)
            .background(cfg.0.opacity(0.12))
            .clipShape(Capsule())
    }
}

// MARK: - Upload modal

// Sheet presented when the user taps "Upload to HF" on a completed quant
// task. Three sections (Credentials / Repository / README) feed
// `POST /admin/api/upload/start` once the token has been validated and a
// repo name entered. Body submission closes the sheet via uploadTarget=nil.
private struct UploadModalView: View {
    let task: OQTaskDTO
    @Bindable var vm: QuantizationScreenVM
    let client: ModelToolsClient

    @Environment(\.omlxTheme) private var theme

    /// Editable repo name. Pre-filled with the quant task's output name —
    /// users are free to rename before publish.
    @State private var repoName: String = ""
    @State private var isPrivate: Bool = false
    /// "" sentinel triggers the auto-generated README path. Any other value
    /// is the absolute path of another local model whose README will be
    /// copied verbatim.
    @State private var readmeSourcePath: String = ""
    @State private var addRedownloadNotice: Bool = true
    @State private var isStarting: Bool = false
    @State private var localError: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Sheet header — explicit since `SectionHeader` styles map to a
            // scrollable screen, not a modal.
            VStack(alignment: .leading, spacing: 4) {
                Text(String(localized: "quant.upload_modal.title",
                            defaultValue: "Upload to Hugging Face",
                            comment: "Title of the upload-to-HF sheet"))
                    .font(.omlxText(DesignTokens.FontSize.title3, weight: .semibold))
                    .foregroundStyle(theme.text)
                Text(task.outputName)
                    .font(.omlxMono(11.5))
                    .foregroundStyle(theme.textSecondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            .padding(.horizontal, 14)
            .padding(.top, 16)
            .padding(.bottom, 8)

            credentialsSection
            repositorySection
            readmeSection

            if let err = localError, !err.isEmpty {
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(theme.redDot)
                        .font(.system(size: 11))
                        .padding(.top, 1)
                    Text(err)
                        .font(.omlxText(11.5))
                        .foregroundStyle(theme.text)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 0)
                }
                .padding(10)
                .background(theme.redDot.opacity(0.08))
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                .padding(.horizontal, 14)
                .padding(.top, 6)
            }

            footer
        }
        .frame(width: 560)
        .frame(minHeight: 480)
        .background(theme.windowBg)
        .onAppear {
            repoName = task.outputName
            readmeSourcePath = ""
            addRedownloadNotice = true
            localError = nil
        }
    }

    // MARK: Credentials

    private var credentialsSection: some View {
        VStack(alignment: .leading, spacing: 0) {
            SectionHeader(
                String(localized: "quant.upload_modal.credentials.title",
                       defaultValue: "Credentials",
                       comment: "Section heading inside the upload sheet for the HF token row"),
                subtitle: vm.uploadValidatedUsername.map {
                    String(localized: "quant.upload_modal.credentials.subtitle.logged_in",
                           defaultValue: "Logged in as @\($0)",
                           comment: "Subtitle when a token has been validated. Placeholder is the HF username")
                }
                    ?? String(localized: "quant.upload_modal.credentials.subtitle.needs_validate",
                              defaultValue: "Validate a token to enable upload",
                              comment: "Subtitle when no token has been validated yet")
            )

            ListGroup {
                Row(
                    label: String(localized: "quant.upload_modal.token.label",
                                  defaultValue: "HF token",
                                  comment: "Row label for the HF token input"),
                    sublabel: String(localized: "quant.upload_modal.token.sub",
                                     defaultValue: "Stored in macOS ModelToolsKeychain. Needs write access to your account.",
                                     comment: "Row sublabel explaining where the HF token is stored")
                ) {
                    HStack(spacing: 6) {
                        TextInput(
                            text: $vm.uploadToken,
                            placeholder: "hf_…",
                            isSecure: true,
                            mono: true,
                            width: .controlMedium
                        )
                        Button {
                            Task { await vm.validateUploadToken(client: client) }
                        } label: {
                            if vm.isValidatingToken {
                                ProgressView().controlSize(.small)
                                Text(String(localized: "quant.upload_modal.token.validating",
                                            defaultValue: "Validating…",
                                            comment: "Button label while the HF token validation request is in flight"))
                            } else {
                                Text(vm.uploadValidatedUsername == nil
                                     ? String(localized: "quant.upload_modal.token.validate",
                                              defaultValue: "Validate",
                                              comment: "Button label that triggers HF token validation")
                                     : String(localized: "quant.upload_modal.token.revalidate",
                                              defaultValue: "Re-validate",
                                              comment: "Button label that re-runs HF token validation after a successful one"))
                            }
                        }
                        .buttonStyle(.omlx(.normal, size: .small))
                        .disabled(vm.isValidatingToken || vm.uploadToken.isEmpty)
                    }
                }

                if vm.uploadValidatedUsername != nil && !vm.uploadOrgs.isEmpty {
                    Row(
                        label: String(localized: "quant.upload_modal.namespace.label",
                                      defaultValue: "Target namespace",
                                      comment: "Row label for the HF namespace picker (user or org)"),
                        sublabel: String(localized: "quant.upload_modal.namespace.sub.with_orgs",
                                         defaultValue: "Publish under your account or one of your orgs",
                                         comment: "Row sublabel when orgs are available to publish under"),
                        isLast: true
                    ) {
                        Popup(
                            selection: $vm.uploadNamespace,
                            width: .controlMedium,
                            options: namespaceOptions
                        )
                    }
                } else {
                    // Make the last visible row in the group flush with the
                    // bottom rounded edge by toggling `isLast` on it.
                    Row(
                        label: String(localized: "quant.upload_modal.namespace.label",
                                      defaultValue: "Target namespace",
                                      comment: "Row label for the HF namespace picker (user or org)"),
                        sublabel: vm.uploadValidatedUsername == nil
                            ? String(localized: "quant.upload_modal.namespace.sub.unvalidated",
                                     defaultValue: "Available after validation",
                                     comment: "Row sublabel before any token has been validated")
                            : String(localized: "quant.upload_modal.namespace.sub.user_only",
                                     defaultValue: "Your account is the only available namespace",
                                     comment: "Row sublabel when the validated user has no orgs"),
                        isLast: true
                    ) {
                        Text(vm.uploadNamespace.isEmpty ? "—" : "@\(vm.uploadNamespace)")
                            .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                            .foregroundStyle(theme.textSecondary)
                    }
                }
            }
        }
    }

    // MARK: Repository

    private var repositorySection: some View {
        VStack(alignment: .leading, spacing: 0) {
            SectionHeader(String(localized: "quant.upload_modal.repo.title",
                                  defaultValue: "Repository",
                                  comment: "Section heading for the repo-config rows inside the upload sheet"))
            ListGroup {
                Row(
                    label: String(localized: "quant.upload_modal.repo_name.label",
                                  defaultValue: "Repo name",
                                  comment: "Row label for the editable HF repo name"),
                    sublabel: String(localized: "quant.upload_modal.repo_name.sub",
                                     defaultValue: "Full repo id will be \(vm.uploadNamespace.isEmpty ? "<namespace>" : vm.uploadNamespace)/<repo-name>",
                                     comment: "Row sublabel previewing the full repo id. Placeholder is namespace or <namespace> sentinel")
                ) {
                    HStack(spacing: 6) {
                        Text(vm.uploadNamespace.isEmpty ? "<namespace>/" : "\(vm.uploadNamespace)/")
                            .font(.omlxMono(11.5))
                            .foregroundStyle(theme.textSecondary)
                        TextInput(
                            text: $repoName,
                            placeholder: "model-id",
                            mono: true,
                            width: .controlMedium
                        )
                    }
                }

                Row(
                    label: String(localized: "quant.upload_modal.private.label",
                                  defaultValue: "Private repo",
                                  comment: "Toggle row label: publish as private"),
                    sublabel: String(localized: "quant.upload_modal.private.sub",
                                     defaultValue: "Only you and your org will see this model",
                                     comment: "Toggle row sublabel explaining the private flag"),
                    isLast: true
                ) {
                    RowSwitch(isOn: $isPrivate)
                }
            }
        }
    }

    // MARK: README

    private var readmeSection: some View {
        VStack(alignment: .leading, spacing: 0) {
            SectionHeader(String(localized: "quant.upload_modal.readme.title",
                                  defaultValue: "README",
                                  comment: "Section heading for the README configuration inside the upload sheet"))
            ListGroup {
                Row(
                    label: String(localized: "quant.upload_modal.readme_source.label",
                                  defaultValue: "Source",
                                  comment: "Row label for the README source picker"),
                    sublabel: String(localized: "quant.upload_modal.readme_source.sub",
                                     defaultValue: "Generate a default card or copy from another local model",
                                     comment: "Row sublabel explaining the README source options")
                ) {
                    Popup(
                        selection: $readmeSourcePath,
                        width: .controlWide,
                        options: readmeOptions
                    )
                }
                if readmeSourcePath.isEmpty {
                    Row(
                        label: String(localized: "quant.upload_modal.notice.label.add",
                                      defaultValue: "Add re-download notice",
                                      comment: "Toggle row label: append a re-download banner to the auto-generated README"),
                        sublabel: String(localized: "quant.upload_modal.notice.sub.add",
                                         defaultValue: "Append a banner reminding downstream users to re-pull",
                                         comment: "Toggle row sublabel for the re-download notice"),
                        isLast: true
                    ) {
                        RowSwitch(isOn: $addRedownloadNotice)
                    }
                } else {
                    // Trailing row stays flush even when the toggle is hidden.
                    Row(
                        label: String(localized: "quant.upload_modal.notice.label.copied",
                                      defaultValue: "Re-download notice",
                                      comment: "Row label when README is copied — notice toggle is disabled"),
                        sublabel: String(localized: "quant.upload_modal.notice.sub.copied",
                                         defaultValue: "Disabled when copying an existing README",
                                         comment: "Row sublabel explaining why the notice toggle is off"),
                        isLast: true
                    ) {
                        Text(String(localized: "quant.upload_modal.notice.off",
                                    defaultValue: "Off",
                                    comment: "Value text displayed when the re-download notice is unavailable"))
                            .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                            .foregroundStyle(theme.textTertiary)
                    }
                }
            }
        }
    }

    // MARK: Footer

    private var footer: some View {
        HStack(spacing: 8) {
            Spacer()
            Button(String(localized: "common.cancel",
                          defaultValue: "Cancel",
                          comment: "Generic cancel button")) { vm.uploadTarget = nil }
                .buttonStyle(.omlx(.normal, size: .regular))
                .keyboardShortcut(.cancelAction)
            Button {
                submit()
            } label: {
                if isStarting {
                    ProgressView().controlSize(.small)
                    Text(String(localized: "quant.upload_modal.uploading",
                                defaultValue: "Uploading…",
                                comment: "Footer button label shown while the upload start request is in flight"))
                } else {
                    Label(String(localized: "quant.upload_modal.upload",
                                 defaultValue: "Upload",
                                 comment: "Primary footer button label that starts the HF upload"),
                          systemImage: "arrow.up.circle.fill")
                        .labelStyle(.titleAndIcon)
                }
            }
            .buttonStyle(.omlx(.primary))
            .disabled(!canSubmit || isStarting)
            .keyboardShortcut(.defaultAction)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
    }

    // MARK: Helpers

    private var canSubmit: Bool {
        vm.uploadValidatedUsername != nil
        && !vm.uploadNamespace.isEmpty
        && !repoName.trimmingCharacters(in: .whitespaces).isEmpty
    }

    private var namespaceOptions: [PopupOption<String>] {
        var opts: [PopupOption<String>] = []
        if let user = vm.uploadValidatedUsername {
            opts.append(PopupOption(value: user, label: "@\(user)"))
        }
        for org in vm.uploadOrgs {
            opts.append(PopupOption(value: org.name, label: org.name))
        }
        return opts
    }

    private var readmeOptions: [PopupOption<String>] {
        var opts = [PopupOption(value: "",
                                label: String(localized: "quant.upload_modal.readme_source.auto",
                                              defaultValue: "Auto-generate",
                                              comment: "Default option in the README source picker meaning generate a default card"))]
        opts += vm.uploadCandidateModels.map { m in
            PopupOption(value: m.path,
                        label: String(localized: "quant.upload_modal.readme_source.copy_from",
                                      defaultValue: "Copy from \(m.name)",
                                      comment: "README source option that copies an existing model's README. Placeholder is the source model name"))
        }
        return opts
    }

    private func submit() {
        let trimmed = repoName.trimmingCharacters(in: .whitespaces)
        guard canSubmit else { return }
        isStarting = true
        localError = nil
        let body = HFUploadStartRequest(
            modelPath: task.outputPath,
            repoId: "\(vm.uploadNamespace)/\(trimmed)",
            hfToken: vm.uploadToken,
            readmeSourcePath: readmeSourcePath,
            autoReadme: readmeSourcePath.isEmpty,
            redownloadNotice: readmeSourcePath.isEmpty && addRedownloadNotice,
            private: isPrivate
        )
        Task { @MainActor in
            await vm.startUpload(body: body, client: client)
            isStarting = false
            if let err = vm.lastUploadError, !err.isEmpty {
                localError = err
            } else {
                vm.uploadTarget = nil
            }
        }
    }
}

// MARK: - About MIV & MIVFP4

private struct AboutSection: View {
    @State private var isOpen = false

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Button {
                withAnimation(.easeOut(duration: 0.15)) { isOpen.toggle() }
            } label: {
                HStack(alignment: .center, spacing: 12) {
                    VStack(alignment: .leading, spacing: 3) {
                        Text(String(localized: "quant.miv.about.title", defaultValue: "About MIV Containers, MIVFP4 & DFlash2"))
                            .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                            .foregroundStyle(theme.text)
                        Text(String(localized: "quant.miv.about.subtitle",
                                    defaultValue: "Compare MIVFP4e / MIVFP4, DFlash2 Q8 / MIVFP4 / BF16, lossless transcode, and .miv v2 NAX pre-tiling."))
                            .font(.omlxText(11.5))
                            .foregroundStyle(theme.textSecondary)
                    }
                    Spacer(minLength: 12)
                    Image(systemName: isOpen ? "chevron.up" : "chevron.down")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(theme.textTertiary)
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 12)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if isOpen {
                Rectangle().fill(theme.rowSep).frame(height: 0.5)
                aboutContent
                    .padding(14)
            }
        }
        .background(theme.groupBg)
        .overlay {
            RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous)
                .stroke(theme.rowSep, lineWidth: 0.5)
        }
        .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .padding(.horizontal, 14)
        .padding(.bottom, 18)
    }

    private var aboutContent: some View {
        VStack(alignment: .leading, spacing: 20) {
            VStack(alignment: .leading, spacing: 8) {
                Text("MIV v2 与 MIVFP4：为 Apple Silicon Metal 4 / NAX 原生设计")
                    .font(.omlxText(15, weight: .bold))
                    .foregroundStyle(theme.text)
                Text("MIV（Metal Inference Vault）是面向 Apple Silicon 统一内存（UMA）的单文件零拷贝模型容器（.miv v2），与 MIVFP4 4-bit 量化码本及 NAX 硬件矩阵指令深度协同，在保持极低显存占用的同时跑满预填充与解码带宽。")
                    .font(.omlxText(11.5))
                    .foregroundStyle(theme.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            VStack(alignment: .leading, spacing: 10) {
                heading("MIVFP4 与 MIVFP4e 的区别")
                comparisonTable
            }

            VStack(alignment: .leading, spacing: 10) {
                heading("旋转与闭环校准的作用（为何提供显式开关）")
                feature(
                    icon: "arrow.triangle.2.circlepath",
                    title: "SpinQuant R1 / R2 + W4A8 闭环校准：",
                    body: "在 Pass 1 流式校准上学习全局正交旋转 R1 与注意力头旋转 R2，配合 AWQ 通道平滑、旋转域 GPTQ 与模拟 INT8 激活 MACaQ 精修，将激活离群值摊平后再量化，显著提升 W4A8 推理精度（并自动同步旋转配套 DFlash2 草稿模型）。关闭后仅执行纯权重 RTN 量化，速度快但 W4A8 精度会明显下降。"
                )
                feature(
                    icon: "square.grid.3x3.topleft.filled",
                    title: "FWHT-64 块旋转：",
                    body: "对 MLP down_proj 与注意力 o_proj 应用 64 维快速 Walsh-Hadamard 块旋转，进一步抑制通道尖峰。运行时在 NAX 微内核内融合在线逆变换，几乎零额外开销。"
                )
            }

            VStack(alignment: .leading, spacing: 10) {
                heading(".miv v2 打包方式区别与模型支持矩阵")
                step(1, title: "原生 .miv v2（NAX 预排布）：",
                     body: "离线按 M5 NAX 硬件分块（pi64 通道置换 + 融合 scale/bias）预排布权重，打包时严格关闭二次旋转（fwht64=off），不改动原始量化权重。加载时单份零拷贝直接映射，零运行时重排耗时。")
                step(2, title: "标准 .miv v2（行主序封装）：",
                     body: "保留标准行主序布局封装，跨版本兼容性与调试友好，但加载时需在内存中实时重排为 NAX 布局，启动较慢且峰值内存约为双份权重。")
                step(3, title: "MIVFP4 无损转码：",
                     body: "面向 MXFP4 / NVFP4（含混合 FP8），秒级代数折叠转为 M5 原生 MIVFP4 + NAX 预排布（包含 3D MoE 专家），MXFP4 保持 >99.8% 0-ULP 精确块。")
                step(4, title: "模型格式路由规则：",
                     body: "BF16 / FP16 / FP8 可直接在本页量化为 MIVFP4 / MIVFP4e；oQ（g64/128）、MXFP4、NVFP4、稠密 BF16/FP16 与 DFlash2 草稿模型均支持在「模型」页一键无损重排运行（不改权重）。")
            }
        }
    }

    private var comparisonTable: some View {
        let columns = Array(repeating: GridItem(.flexible(minimum: 72), alignment: .leading), count: 4)
        return LazyVGrid(columns: columns, alignment: .leading, spacing: 8) {
            tableCell("格式", header: true)
            tableCell("平均位宽", header: true)
            tableCell("精度策略", header: true)
            tableCell("适用场景", header: true)

            tableCell("MIVFP4e", header: true)
            tableCell("~4.70 bpw")
            tableCell("高敏感层、MoE 路由器与 MLA 潜在层自动提升 Q8 混排")
            tableCell("默认推荐，长上下文与推理/代码任务保真度最高")

            tableCell("MIVFP4", header: true)
            tableCell("4.50 bpw")
            tableCell("全模型统一 4-bit 高斯码本（G=64）")
            tableCell("极致省内存与最高解码带宽，适合超大参数量模型")

            tableCell(String(localized: "quant.miv.about.table.dflash2_q8", defaultValue: "DFlash2 Q8"), header: true)
            tableCell("~8.5 bpw")
            tableCell(String(localized: "quant.miv.about.table.dflash2_q8_policy",
                             defaultValue: "NAX Q8 linear matrices + BF16 norms/convs/selector (R1 absorbed if paired)"))
            tableCell(String(localized: "quant.miv.about.table.dflash2_q8_use",
                             defaultValue: "Recommended draft default: -42% size, -27% draft latency, zero acceptance drop"))

            tableCell(String(localized: "quant.miv.about.table.dflash2_mivfp4", defaultValue: "DFlash2 MIVFP4"), header: true)
            tableCell("~4.5 bpw")
            tableCell(String(localized: "quant.miv.about.table.dflash2_mivfp4_policy",
                             defaultValue: "4-bit Gaussian + AWQ + FWHT-64 linear matrices + BF16 norms/convs"))
            tableCell(String(localized: "quant.miv.about.table.dflash2_mivfp4_use",
                             defaultValue: "Ultra-compact draft: -65% size, ~2× faster drafting, maximum UMA savings"))

            tableCell("原生重排 .miv", header: true)
            tableCell("保持原格式")
            tableCell("保留 oQ / MXFP4 / BF16 / 草稿原权重，不做二次量化")
            tableCell("已有高质量量化或草稿模型一键加速运行")
        }
        .padding(.top, 2)
    }

    private func heading(_ value: String) -> some View {
        Text(value)
            .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
            .foregroundStyle(theme.text)
    }

    private func feature(icon: String, title: String, body: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: icon)
                .font(.system(size: 13))
                .foregroundStyle(theme.accent)
                .frame(width: 16)
            inlineText(title: title, body: body)
        }
    }

    private func step(_ number: Int, title: String, body: String) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Text("\(number)")
                .font(.omlxText(DesignTokens.FontSize.caption, weight: .semibold))
                .foregroundStyle(theme.textSecondary)
                .frame(width: 20, height: 20)
                .background(theme.rowSep)
                .clipShape(Circle())
            inlineText(title: title, body: body)
        }
    }

    private func inlineText(title: String, body: String) -> some View {
        (Text(title).fontWeight(.semibold).foregroundStyle(theme.text) + Text(body).foregroundStyle(theme.textSecondary))
            .font(.omlxText(11.5))
            .fixedSize(horizontal: false, vertical: true)
    }

    private func tableCell(_ value: String, header: Bool = false) -> some View {
        Text(value)
            .font(.omlxText(10.5, weight: header ? .semibold : .regular))
            .foregroundStyle(header ? theme.text : theme.textSecondary)
            .fixedSize(horizontal: false, vertical: true)
    }
}

// MARK: - Keychain helper

// Thin SecItem wrapper. Each secret is a service/account `Item`; the
// functions default to the HuggingFace upload token. The SecItem APIs are
// thread-safe so we don't need additional locking.
enum ModelToolsKeychain {
    struct Item: Sendable {
        let service: String
        let account: String

        static let huggingFaceToken = Item(service: "io.ninfer.miv.hf-upload", account: "huggingface-token")
    }

    /// Returns the stored token or `nil` if no item exists / the read fails.
    static func read(_ item: Item = .huggingFaceToken) -> String? {
        let service = item.service
        let account = item.account
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
            kSecMatchLimit as String: kSecMatchLimitOne,
            kSecReturnData as String: true,
        ]
        var item: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &item)
        guard status == errSecSuccess,
              let data = item as? Data,
              let str = String(data: data, encoding: .utf8) else {
            return nil
        }
        return str
    }

    /// Writes (or updates) the stored token. No-op on empty input so we
    /// don't accidentally clobber an existing entry with an empty string.
    @discardableResult
    static func write(_ value: String, to item: Item = .huggingFaceToken) -> Bool {
        guard let data = value.data(using: .utf8), !value.isEmpty else { return false }
        let service = item.service
        let account = item.account
        let baseQuery: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
        ]
        let updateStatus = SecItemUpdate(
            baseQuery as CFDictionary,
            [kSecValueData as String: data] as CFDictionary
        )
        if updateStatus == errSecSuccess { return true }
        if updateStatus == errSecItemNotFound {
            var addQuery = baseQuery
            addQuery[kSecValueData as String] = data
            return SecItemAdd(addQuery as CFDictionary, nil) == errSecSuccess
        }
        return false
    }

    @discardableResult
    static func delete(_ item: Item = .huggingFaceToken) -> Bool {
        let service = item.service
        let account = item.account
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: service,
            kSecAttrAccount as String: account,
        ]
        let status = SecItemDelete(query as CFDictionary)
        return status == errSecSuccess || status == errSecItemNotFound
    }
}

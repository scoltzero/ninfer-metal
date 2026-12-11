// 1:1 oMLX 0.8.4 Profiles Subpage & Visual Components for MIV:
//   • MIVProfileScopeMeta   — orange (Preset) / blue (Model, PRIMARY) / purple (Global, Fallback)
//   • MIVActiveProfileBanner — top status banner with active profile name + detach action
//   • MIVSaveAsPopover      — inline save-as-new popover (Model / Global)
//   • MIVProfileGroup       — scoped chip strip with single-click preview + double-click inline rename
//   • MIVProfileDetailCard  — visual summary card with sleek blue progress bars + MIV acceleration chips
//   • MIVProfilesSubpage    — full dedicated 配置档 subpage + Server Default Profile fallback card

import SwiftUI

// MARK: - Scope Meta

enum MIVProfileScopeMeta {
    static func color(_ scope: MIVProfileScope, theme: OMLXTheme) -> Color {
        switch scope {
        case .preset: return theme.amberDot
        case .model:  return theme.blueDot
        case .global: return Color(rgb24: 0xAF52DE)
        }
    }

    static func label(_ scope: MIVProfileScope) -> String {
        switch scope {
        case .preset:
            return String(localized: "profile.scope.preset", defaultValue: "预设")
        case .model:
            return String(localized: "profile.scope.model", defaultValue: "模型")
        case .global:
            return String(localized: "profile.scope.global", defaultValue: "全局")
        }
    }
}

// MARK: - FlowLayout (1:1 oMLX 0.8.4 chip wrapping)

struct MIVProfileFlowLayout: Layout {
    let spacing: CGFloat

    init(spacing: CGFloat = 6) { self.spacing = spacing }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let containerWidth = proposal.width ?? .greatestFiniteMagnitude
        return arrange(containerWidth: containerWidth, subviews: subviews).size
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let result = arrange(containerWidth: bounds.width, subviews: subviews)
        for (i, frame) in result.frames.enumerated() {
            subviews[i].place(
                at: CGPoint(x: bounds.minX + frame.origin.x, y: bounds.minY + frame.origin.y),
                proposal: ProposedViewSize(frame.size)
            )
        }
    }

    private struct Arrangement {
        let size: CGSize
        let frames: [CGRect]
    }

    private func arrange(containerWidth: CGFloat, subviews: Subviews) -> Arrangement {
        var frames: [CGRect] = []
        frames.reserveCapacity(subviews.count)
        var x: CGFloat = 0
        var y: CGFloat = 0
        var rowH: CGFloat = 0
        var maxRowEnd: CGFloat = 0

        for sub in subviews {
            let size = sub.sizeThatFits(.unspecified)
            if x > 0 && x + size.width > containerWidth {
                y += rowH + spacing
                x = 0
                rowH = 0
            }
            frames.append(CGRect(origin: CGPoint(x: x, y: y), size: size))
            x += size.width + spacing
            rowH = max(rowH, size.height)
            maxRowEnd = max(maxRowEnd, x - spacing)
        }
        return Arrangement(size: CGSize(width: maxRowEnd, height: y + rowH), frames: frames)
    }
}

// MARK: - ActiveProfileBanner

struct MIVActiveProfileBanner: View {
    let active: MIVActiveProfileRef?
    let onDetach: (() -> Void)?

    @Environment(\.omlxTheme) private var theme

    private var dotColor: Color {
        guard let active else { return theme.textTertiary }
        return MIVProfileScopeMeta.color(active.scope, theme: theme)
    }

    var body: some View {
        HStack(spacing: 12) {
            Circle()
                .fill(dotColor)
                .frame(width: 8, height: 8)
            VStack(alignment: .leading, spacing: 2) {
                Text(active?.name ?? String(localized: "profile.banner.defaults.title", defaultValue: "无配置文件"))
                    .font(.omlxText(13.5, weight: .semibold))
                    .foregroundStyle(theme.text)
                if let active {
                    Text(String(format: String(localized: "profile.banner.named.subtitle_fmt",
                                               defaultValue: "%@配置文件 · 当前应用于此模型"),
                                MIVProfileScopeMeta.label(active.scope)))
                        .font(.omlxText(11.5))
                        .foregroundStyle(theme.textSecondary)
                } else {
                    Text(String(localized: "profile.banner.defaults.subtitle",
                                defaultValue: "更改会自动保存到此模型"))
                        .font(.omlxText(11.5))
                        .foregroundStyle(theme.textSecondary)
                }
            }
            Spacer(minLength: 8)
            if active != nil, let onDetach {
                Button(String(localized: "profile.banner.action.detach", defaultValue: "解除绑定")) {
                    onDetach()
                }
                .buttonStyle(.omlx(.plain, size: .small))
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .background(theme.groupBg)
        .overlay(
            RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous)
                .strokeBorder(theme.groupBorder, lineWidth: 0.5)
        )
        .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .padding(.horizontal, 14)
        .padding(.bottom, 12)
    }
}

// MARK: - SaveAsPopover

struct MIVSaveAsPopover: View {
    @Binding var name: String
    @Binding var scope: MIVProfileScope
    let onCommit: () -> Void
    let onCancel: () -> Void

    @Environment(\.omlxTheme) private var theme
    @FocusState private var nameFocused: Bool

    var body: some View {
        HStack(spacing: 10) {
            Text(String(localized: "profile.save_as.title", defaultValue: "将当前配置另存为"))
                .font(.omlxText(DesignTokens.FontSize.callout, weight: .medium))
                .foregroundStyle(theme.textSecondary)
            Segmented(
                selection: $scope,
                options: [
                    (.model, String(localized: "profile.scope.model", defaultValue: "模型")),
                    (.global, String(localized: "profile.scope.global", defaultValue: "全局")),
                ]
            )
            TextInput(text: $name,
                      placeholder: String(localized: "profile.save_as.name.placeholder", defaultValue: "配置名称"),
                      mono: true)
                .frame(maxWidth: .infinity)
                .focused($nameFocused)
                .onSubmit { onCommit() }
            Button(String(localized: "common.cancel", defaultValue: "取消")) { onCancel() }
                .buttonStyle(.omlx(.normal, size: .small))
            Button(String(localized: "common.save", defaultValue: "保存")) { onCommit() }
                .buttonStyle(.omlx(.primary, size: .small))
                .disabled(name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
        .padding(12)
        .background(theme.groupBg)
        .overlay(
            RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous)
                .strokeBorder(theme.groupBorder, lineWidth: 0.5)
        )
        .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .padding(.horizontal, 14)
        .padding(.bottom, 12)
        .onAppear { nameFocused = true }
    }
}

// MARK: - ProfileGroup

struct MIVProfileChipItem: Identifiable, Equatable {
    let id: String
    let title: String
}

struct MIVProfileGroup: View {
    let scope: MIVProfileScope
    let label: String
    let items: [MIVProfileChipItem]
    let activeID: String?
    let previewID: String?
    let canSaveCurrent: Bool
    let onSelect: (String) -> Void
    let onSaveCurrent: () -> Void
    var onRefresh: (() -> Void)? = nil
    var onRename: ((String, String) -> Void)? = nil

    @Environment(\.omlxTheme) private var theme
    @State private var renamingID: String? = nil
    @State private var renameText: String = ""
    @FocusState private var renameFieldFocused: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            header
            chipRow
        }
        .padding(.horizontal, 14)
        .padding(.bottom, 12)
    }

    @ViewBuilder
    private var header: some View {
        HStack(spacing: 8) {
            Circle()
                .fill(MIVProfileScopeMeta.color(scope, theme: theme))
                .frame(width: 6, height: 6)
            Text(label)
                .font(.omlxText(10.5, weight: .heavy))
                .kerning(0.7)
                .textCase(.uppercase)
                .foregroundStyle(theme.textSecondary)
            Spacer(minLength: 8)
            if let onRefresh {
                Button(action: onRefresh) {
                    Image(systemName: "arrow.clockwise")
                        .font(.system(size: 11, weight: .semibold))
                }
                .buttonStyle(.omlx(.plain, size: .small))
                .help(String(localized: "profile.group.refresh.help", defaultValue: "刷新在线预设配置"))
            }
            if canSaveCurrent {
                Button(action: onSaveCurrent) {
                    Label(String(localized: "profile.group.save_current_as_new",
                                 defaultValue: "将当前另存为新配置"),
                          systemImage: "plus")
                        .labelStyle(.titleAndIcon)
                        .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .medium))
                }
                .buttonStyle(.omlx(.plain, size: .small))
                .overlay(
                    Capsule().strokeBorder(
                        theme.inputBorder, style: StrokeStyle(lineWidth: 1, dash: [3, 2])
                    )
                )
                .foregroundStyle(theme.textSecondary)
            }
        }
        .padding(.horizontal, 2)
    }

    @ViewBuilder
    private var chipRow: some View {
        let metaColor = MIVProfileScopeMeta.color(scope, theme: theme)
        Group {
            if items.isEmpty {
                Text(String(format: String(localized: "profile.group.empty_fmt",
                                           defaultValue: "暂无%@配置文件。"),
                            MIVProfileScopeMeta.label(scope)))
                    .font(.omlxText(11.5))
                    .foregroundStyle(theme.textTertiary)
                    .padding(.vertical, 10)
                    .padding(.horizontal, 12)
            } else {
                MIVProfileFlowLayout(spacing: 6) {
                    ForEach(items) { item in
                        chip(item: item, metaColor: metaColor)
                    }
                }
                .padding(.vertical, 8)
                .padding(.horizontal, 10)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(theme.groupBg)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .strokeBorder(theme.groupBorder, lineWidth: 0.5)
        )
    }

    @ViewBuilder
    private func chip(item: MIVProfileChipItem, metaColor: Color) -> some View {
        let isActive = activeID == item.id
        let isPreviewed = previewID == item.id
        let isEditing = renamingID == item.id

        HStack(spacing: 5) {
            if isActive && !isEditing {
                Image(systemName: "checkmark")
                    .font(.system(size: 10, weight: .bold))
                    .foregroundStyle(.white)
            }
            if isEditing {
                TextField("", text: $renameText)
                    .textFieldStyle(.plain)
                    .font(.omlxText(DesignTokens.FontSize.callout, weight: .medium))
                    .foregroundStyle(isActive ? .white : theme.text)
                    .fixedSize(horizontal: true, vertical: false)
                    .focused($renameFieldFocused)
                    .onSubmit { commitRename(item) }
                    .onExitCommand { renamingID = nil }
                    .onChange(of: renameFieldFocused) { _, focused in
                        if !focused && renamingID == item.id {
                            commitRename(item)
                        }
                    }
            } else {
                Text(item.title)
                    .font(.omlxText(DesignTokens.FontSize.callout, weight: .medium))
                    .foregroundStyle(isActive ? .white : theme.text)
            }
        }
        .padding(.horizontal, 11)
        .frame(height: 26)
        .background(
            Capsule().fill(
                isActive
                    ? metaColor
                    : (isPreviewed ? theme.selBg : theme.codeBg)
            )
        )
        .overlay(
            Capsule().strokeBorder(
                isActive ? Color.clear : (isPreviewed ? theme.text : theme.inputBorder),
                lineWidth: isPreviewed ? 1 : 0.5
            )
        )
        .contentShape(Capsule())
        .gesture(
            ExclusiveGesture(
                TapGesture(count: 2).onEnded {
                    guard onRename != nil, !isEditing else { return }
                    startRename(item)
                },
                TapGesture(count: 1).onEnded {
                    guard !isEditing else { return }
                    onSelect(item.id)
                }
            )
        )
        .help(onRename != nil
              ? String(localized: "profile.chip.rename.help", defaultValue: "单击预览，双击重命名")
              : String(localized: "profile.chip.preview.help", defaultValue: "单击预览详情"))
    }

    private func startRename(_ item: MIVProfileChipItem) {
        renamingID = item.id
        renameText = item.title
        DispatchQueue.main.async { renameFieldFocused = true }
    }

    private func commitRename(_ item: MIVProfileChipItem) {
        let trimmed = renameText.trimmingCharacters(in: .whitespacesAndNewlines)
        defer { renamingID = nil }
        guard !trimmed.isEmpty, trimmed != item.title else { return }
        onRename?(item.id, trimmed)
    }
}

// MARK: - ProfileDetailCard (1:1 oMLX 0.8.4 visual style)

struct MIVProfileDetailCard: View {
    let name: String
    let scope: MIVProfileScope? // nil -> Server Default Profile card
    let engine: [String: String]
    let generation: [String: String]
    let isActive: Bool
    var subtitleOverride: String? = nil
    var compact: Bool = false
    var onApply: (() -> Void)? = nil
    var onUpdateFromCurrent: (() -> Void)? = nil
    var onDelete: (() -> Void)? = nil
    var onClosePreview: (() -> Void)? = nil

    @Environment(\.omlxTheme) private var theme

    private var scopeColor: Color {
        guard let scope else { return theme.textTertiary }
        return MIVProfileScopeMeta.color(scope, theme: theme)
    }

    private var nonEmptyCount: Int {
        engine.values.filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }.count
        + generation.values.filter { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }.count
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            header
            sections
        }
        .padding(compact ? 12 : 14)
        .background(theme.groupBg)
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(theme.groupBorder, lineWidth: 0.5)
        )
        .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
        .padding(.horizontal, 14)
        .padding(.bottom, 14)
    }

    @ViewBuilder
    private var header: some View {
        HStack(spacing: 12) {
            iconBox
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    Text(name)
                        .font(.omlxText(16, weight: .semibold))
                        .foregroundStyle(theme.text)
                    if isActive {
                        Text(String(localized: "profile.detail.badge.active", defaultValue: "活动"))
                            .font(.omlxText(9.5, weight: .heavy))
                            .kerning(0.7)
                            .foregroundStyle(.white)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(theme.greenDot, in: RoundedRectangle(cornerRadius: 4, style: .continuous))
                    }
                }
                HStack(spacing: 6) {
                    Circle()
                        .fill(scopeColor)
                        .frame(width: 6, height: 6)
                    Text(subtitleText)
                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textSecondary)
                }
            }
            Spacer(minLength: 8)
            HStack(spacing: 6) {
                if let onClosePreview {
                    Button(String(localized: "profile.detail.action.done", defaultValue: "完成"), action: onClosePreview)
                        .buttonStyle(.omlx(.plain, size: .small))
                }
                if let onUpdateFromCurrent, scope != nil, scope != .preset {
                    Button(String(localized: "profile.detail.action.update_with_working", defaultValue: "更新为当前设置"),
                           action: onUpdateFromCurrent)
                        .buttonStyle(.omlx(.normal, size: .small))
                }
                if let onApply, !isActive {
                    Button(String(localized: "profile.detail.action.apply_this", defaultValue: "应用此配置"),
                           action: onApply)
                        .buttonStyle(.omlx(.primary, size: .small))
                }
                if let onDelete, scope != nil, scope != .preset {
                    Button(action: onDelete) {
                        Image(systemName: "trash")
                            .font(.system(size: 12))
                            .foregroundStyle(theme.redDot)
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                    .help(String(localized: "settings.miv.preset.delete", defaultValue: "删除"))
                }
            }
        }
    }

    @ViewBuilder
    private var iconBox: some View {
        let useScopeFill = isActive && scope != nil
        let symbol = scope == nil ? "gauge.medium" : "cpu"
        RoundedRectangle(cornerRadius: 10, style: .continuous)
            .fill(useScopeFill
                  ? LinearGradient(colors: [scopeColor, scopeColor.opacity(0.8)], startPoint: .top, endPoint: .bottom)
                  : LinearGradient(colors: [theme.codeBg, theme.codeBg], startPoint: .top, endPoint: .bottom))
            .frame(width: 36, height: 36)
            .overlay(
                Image(systemName: symbol)
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(useScopeFill ? .white : theme.textSecondary)
            )
    }

    private var subtitleText: String {
        if let subtitleOverride { return subtitleOverride }
        guard let scope else {
            return String(localized: "profile.detail.subtitle.defaults",
                          defaultValue: "当未设置配置档或配置档留空某字段时，将回退至此默认值")
        }
        return String(format: String(localized: "profile.detail.subtitle.named_fmt",
                                     defaultValue: "%@配置文件 · %lld 项设置"),
                      MIVProfileScopeMeta.label(scope), Int64(nonEmptyCount))
    }

    @ViewBuilder
    private var sections: some View {
        let samplingItems = samplingEntries
        let capacityItems = capacityEntries
        let accelItems = mivAccelerationChips

        VStack(alignment: .leading, spacing: 14) {
            if !samplingItems.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    sectionTitle(String(localized: "profile.detail.section.sampling", defaultValue: "采样"))
                    HStack(alignment: .top, spacing: 18) {
                        ForEach(Array(samplingItems.enumerated()), id: \.offset) { _, item in
                            meter(label: item.label, value: item.value, min: item.min, max: item.max, fmt: item.fmt)
                        }
                    }
                }
            }

            if !capacityItems.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    sectionTitle(String(localized: "profile.detail.section.capacity", defaultValue: "容量"))
                    HStack(alignment: .top, spacing: 18) {
                        ForEach(Array(capacityItems.enumerated()), id: \.offset) { _, item in
                            stat(label: item.label, value: item.value)
                        }
                    }
                }
            }

            if !accelItems.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    sectionTitle(String(localized: "profile.detail.section.miv_accel", defaultValue: "MIV 加速"))
                    MIVProfileFlowLayout(spacing: 6) {
                        ForEach(Array(accelItems.enumerated()), id: \.offset) { _, chip in
                            flagChip(label: chip.label, on: chip.on)
                        }
                    }
                }
            }

            if samplingItems.isEmpty && capacityItems.isEmpty && accelItems.isEmpty {
                Text(String(localized: "profile.detail.empty", defaultValue: "此配置档未覆盖任何参数（继承默认值）。"))
                    .font(.omlxText(DesignTokens.FontSize.callout))
                    .foregroundStyle(theme.textTertiary)
                    .frame(maxWidth: .infinity, alignment: .center)
                    .padding(.vertical, 10)
            }
        }
    }

    private var samplingEntries: [(label: String, value: Double, min: Double, max: Double, fmt: String)] {
        var list: [(String, Double, Double, Double, String)] = []
        if let v = generation["top_p"].flatMap(Double.init) {
            list.append((String(localized: "profile.detail.sampling.top_p", defaultValue: "TOP P"), v, 0, 1, "%.2f"))
        }
        if let v = generation["min_p"].flatMap(Double.init) {
            list.append((String(localized: "profile.detail.sampling.min_p", defaultValue: "MIN P"), v, 0, 1, "%.2f"))
        }
        if let v = generation["top_k"].flatMap(Double.init) {
            list.append((String(localized: "profile.detail.sampling.top_k", defaultValue: "TOP K"), v, 0, 64, "%.0f"))
        }
        return list
    }

    private var capacityEntries: [(label: String, value: String)] {
        var list: [(String, String)] = []
        if let raw = engine["max_context"], let ctx = Int(raw), ctx > 0 {
            let formatted = KvAccelRuntimeSection.formatTokenCount(UInt64(ctx))
            list.append((String(localized: "profile.detail.capacity.context", defaultValue: "上下文"), "\(formatted) tk"))
        }
        if let raw = generation["max_tokens"], let tok = Int(raw), tok > 0 {
            list.append((String(localized: "profile.detail.capacity.max_tokens", defaultValue: "最大 TOKEN 数"), "\(tok) tk"))
        }
        if let raw = engine["max_concurrency"], let slots = Int(raw), slots > 0 {
            list.append((
                String(localized: "profile.detail.capacity.concurrency", defaultValue: "并发槽位"),
                String(format: String(localized: "settings.miv.field.max_concurrency.slots_fmt", defaultValue: "%lld 槽位"), Int64(slots))
            ))
        }
        return list
    }

    private var mivAccelerationChips: [(label: String, on: Bool)] {
        var chips: [(String, Bool)] = []

        if let rawSpec = engine[MIVSpecBackend.key], !rawSpec.isEmpty {
            let mode = MIVSpecBackend.resolved(from: rawSpec)
            let depth = engine["draft_tokens"].flatMap(Int.init)
            let suffix: String = {
                guard let depth else { return "" }
                return depth == 0 ? " (自适应)" : " (D=\(depth))"
            }()
            switch mode {
            case .dflash2:
                chips.append(("推理加速 · DFlash2\(suffix)", true))
            case .mtp:
                chips.append(("推理加速 · MTP\(suffix)", true))
            case .none:
                chips.append(("推理加速 · 关闭", false))
            }
        }

        let hasPrefillFields = ["prefill_linear_mode", "prefill_attention_mode", "prefill_sparse_minference", MIVANEMode.key]
            .contains { !(engine[$0]?.isEmpty ?? true) }
        if hasPrefillFields {
            let sw = MIVPrefillSwitchState(engine: engine)
            if sw.routeA {
                chips.append((sw.routeAIsAuto ? "路线 A · 自动" : "路线 A · W4A8", true))
            }
            if sw.routeB {
                chips.append((sw.sparseMInference ? "路线 B · Sage2+MInf" : "路线 B · Sage2", true))
            }
            if sw.ane {
                chips.append(("ANE 协同 · \(MIVANEMode.reported(sw.aneModeRaw) ?? sw.aneModeRaw)", true))
            }
            if !sw.routeA && !sw.routeB && !sw.ane {
                chips.append(("预填充 · 原生 BF16", false))
            }
        }

        if let kvDtype = engine["kv_dtype"], !kvDtype.isEmpty {
            let isCompressed = kvDtype == "affine4_g128"
            chips.append((isCompressed ? "KV · Affine4 (g128)" : "KV · \(kvDtype.uppercased())", isCompressed))
        }

        if let kvModeRaw = engine[MIVKVAccelMode.key], !kvModeRaw.isEmpty {
            let mode = MIVKVAccelMode(rawValue: kvModeRaw) ?? .off
            chips.append(("KV 加速 · \(mode.shortLabel)", mode != .off))
        }

        if let ropeRaw = engine[MIVRopeScalingMode.key], !ropeRaw.isEmpty {
            let mode = MIVRopeScalingMode(rawValue: ropeRaw) ?? .off
            chips.append(("RoPE · \(mode.shortLabel)", mode != .off))
        }

        return chips
    }

    @ViewBuilder
    private func sectionTitle(_ s: String) -> some View {
        Text(s)
            .font(.omlxText(DesignTokens.FontSize.caption, weight: .heavy))
            .kerning(0.9)
            .textCase(.uppercase)
            .foregroundStyle(theme.textTertiary)
    }

    @ViewBuilder
    private func meter(label: String, value: Double, min minV: Double, max maxV: Double, fmt: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(alignment: .firstTextBaseline) {
                Text(label)
                    .font(.omlxText(10.5, weight: .heavy))
                    .kerning(0.6)
                    .textCase(.uppercase)
                    .foregroundStyle(theme.textSecondary)
                Spacer(minLength: 4)
                Text(String(format: fmt, value))
                    .font(.omlxMono(12.5, weight: .semibold))
                    .foregroundStyle(theme.text)
            }
            GeometryReader { geo in
                ZStack(alignment: .leading) {
                    RoundedRectangle(cornerRadius: 2, style: .continuous)
                        .fill(theme.text.opacity(theme.isDark ? 0.07 : 0.06))
                    let raw = (value - minV) / Swift.max(0.001, maxV - minV)
                    let pct = Swift.max(0, Swift.min(1, raw))
                    RoundedRectangle(cornerRadius: 2, style: .continuous)
                        .fill(theme.accent)
                        .frame(width: geo.size.width * pct)
                }
            }
            .frame(height: 4)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder
    private func stat(label: String, value: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(label)
                .font(.omlxText(10.5, weight: .heavy))
                .kerning(0.6)
                .textCase(.uppercase)
                .foregroundStyle(theme.textSecondary)
            Text(value)
                .font(.omlxMono(14, weight: .semibold))
                .foregroundStyle(theme.text)
                .lineLimit(1)
                .truncationMode(.tail)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder
    private func flagChip(label: String, on: Bool) -> some View {
        HStack(spacing: 6) {
            Circle()
                .fill(on ? theme.greenDot : theme.text.opacity(0.18))
                .frame(width: 6, height: 6)
            Text(label)
                .font(.omlxText(11.5, weight: .medium))
                .foregroundStyle(on ? theme.greenDot : theme.textSecondary)
        }
        .padding(.horizontal, 9)
        .frame(height: 24)
        .background(
            Capsule().fill(
                on ? theme.greenDot.opacity(theme.isDark ? 0.16 : 0.14)
                   : theme.text.opacity(theme.isDark ? 0.04 : 0.035)
            )
        )
        .overlay(
            Capsule().strokeBorder(
                on ? theme.greenDot.opacity(theme.isDark ? 0.25 : 0.30)
                   : theme.inputBorder,
                lineWidth: 0.5
            )
        )
    }
}

// MARK: - Dedicated 配置档 Subpage

struct MIVProfilesSubpage: View {
    @Binding var draft: MIVLibraryModel
    @Binding var globalProfiles: [MIVCustomConfigPreset]
    let inheritedEngine: [String: String]
    let preferredCompanionDraftDir: String?
    let nativeContextTokens: Int?
    let hasEmbeddedMTP: Bool
    let serverDefaultEngine: [String: String]
    let serverDefaultGeneration: [String: String]
    let defaults: UserDefaults
    let onPersistModel: () -> Void
    let onMessage: (String) -> Void
    let onEditServer: () -> Void

    @State private var preview: MIVActiveProfileRef? = nil
    @State private var saveAsOpen = false
    @State private var saveAsScope: MIVProfileScope = .model
    @State private var saveAsName = ""
    @State private var showingRefreshNotImpl = false

    private var modelFamily: MIVPresetModelFamily {
        MIVPresetModelFamily.detect(modelID: draft.apiID, directory: draft.directory)
    }

    private var builtInPresets: [MIVBuiltInPreset] {
        MIVBuiltInPreset.presets(
            for: modelFamily,
            preferredDraftDir: preferredCompanionDraftDir,
            hasEmbeddedMTP: hasEmbeddedMTP
        )
    }

    private var presetItems: [MIVProfileChipItem] {
        builtInPresets.map { MIVProfileChipItem(id: $0.id, title: $0.chipTitle) }
    }

    private var modelItems: [MIVProfileChipItem] {
        draft.modelProfiles.map { MIVProfileChipItem(id: $0.id, title: $0.name) }
    }

    private var globalItems: [MIVProfileChipItem] {
        globalProfiles.map { MIVProfileChipItem(id: $0.id, title: $0.name) }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Top active status banner
            MIVActiveProfileBanner(
                active: draft.activeProfile,
                onDetach: {
                    draft.activeProfile = nil
                    onPersistModel()
                    onMessage(String(localized: "profile.banner.detached_msg", defaultValue: "已解除配置档绑定，当前参数保留在模型编辑中。"))
                }
            )

            if saveAsOpen {
                MIVSaveAsPopover(
                    name: $saveAsName,
                    scope: $saveAsScope,
                    onCommit: commitSaveAs,
                    onCancel: {
                        saveAsOpen = false
                        saveAsName = ""
                    }
                )
            }

            // 1. Orange dot: Preset Profiles
            MIVProfileGroup(
                scope: .preset,
                label: String(localized: "settings.profiles.preset.label", defaultValue: "预设配置文件"),
                items: presetItems,
                activeID: draft.activeProfile?.scope == .preset ? draft.activeProfile?.id : nil,
                previewID: preview?.scope == .preset ? preview?.id : nil,
                canSaveCurrent: false,
                onSelect: { id in
                    if let p = MIVBuiltInPreset.lookup(id: id,
                                                       family: modelFamily,
                                                       preferredDraftDir: preferredCompanionDraftDir,
                                                       hasEmbeddedMTP: hasEmbeddedMTP) {
                        togglePreview(MIVActiveProfileRef(scope: .preset, id: id, name: p.chipTitle))
                    } else if let legacy = MIVModelPreset(rawValue: id) {
                        togglePreview(MIVActiveProfileRef(scope: .preset, id: id, name: legacy.chipTitle))
                    }
                },
                onSaveCurrent: {},
                onRefresh: { showingRefreshNotImpl = true }
            )

            // 2. Blue dot: Model Profiles (PRIMARY in MIV!)
            MIVProfileGroup(
                scope: .model,
                label: String(format: String(localized: "settings.profiles.model.label_fmt",
                                             defaultValue: "模型配置文件 · %@"),
                              draft.apiID),
                items: modelItems,
                activeID: draft.activeProfile?.scope == .model ? draft.activeProfile?.id : nil,
                previewID: preview?.scope == .model ? preview?.id : nil,
                canSaveCurrent: true,
                onSelect: { id in
                    if let p = draft.modelProfiles.first(where: { $0.id == id }) {
                        togglePreview(MIVActiveProfileRef(scope: .model, id: id, name: p.name))
                    }
                },
                onSaveCurrent: { openSaveAs(scope: .model) },
                onRename: renameModelProfile
            )

            // 3. Purple dot: Global Profiles (Fallback)
            MIVProfileGroup(
                scope: .global,
                label: String(localized: "settings.profiles.global.fallback_label", defaultValue: "全局配置文件（兜底）"),
                items: globalItems,
                activeID: draft.activeProfile?.scope == .global ? draft.activeProfile?.id : nil,
                previewID: preview?.scope == .global ? preview?.id : nil,
                canSaveCurrent: true,
                onSelect: { id in
                    if let p = globalProfiles.first(where: { $0.id == id }) {
                        togglePreview(MIVActiveProfileRef(scope: .global, id: id, name: p.name))
                    }
                },
                onSaveCurrent: { openSaveAs(scope: .global) },
                onRename: renameGlobalProfile
            )

            // 4. Profile Detail Card
            detailCard

            // 5. Bottom Fallback Card: Server Default Profile + Edit on Server →
            SectionHeader(
                String(localized: "settings.profiles.server_defaults.title", defaultValue: "服务器默认配置文件"),
                subtitle: String(localized: "settings.profiles.server_defaults.subtitle",
                                 defaultValue: "当未设置配置档或配置档留空某字段时，作为最终兜底默认值")
            ) {
                Button(String(localized: "settings.profiles.edit_on_server", defaultValue: "在服务器上编辑 →")) {
                    onEditServer()
                }
                .buttonStyle(.omlx(.plain, size: .small))
            }

            MIVProfileDetailCard(
                name: String(localized: "settings.profiles.server_default.name", defaultValue: "服务器默认配置文件"),
                scope: nil,
                engine: serverDefaultEngine,
                generation: serverDefaultGeneration,
                isActive: false,
                compact: true
            )
        }
        .alert(String(localized: "common.not_implemented.title", defaultValue: "尚未实现"),
               isPresented: $showingRefreshNotImpl) {
            Button(String(localized: "common.ok", defaultValue: "好"), role: .cancel) {}
        } message: {
            Text(String(localized: "profile.preset.refresh.not_implemented",
                        defaultValue: "尚未实现：在线预设同步暂未接入，当前使用本地内置最优预设。"))
        }
    }

    @ViewBuilder
    private var detailCard: some View {
        if let target = preview {
            let payload = lookup(target)
            let isTargetActive = draft.activeProfile?.scope == target.scope && draft.activeProfile?.id == target.id
            MIVProfileDetailCard(
                name: payload.name,
                scope: target.scope,
                engine: payload.engine,
                generation: payload.generation,
                isActive: isTargetActive,
                subtitleOverride: payload.subtitle,
                onApply: { applyRef(target) },
                onUpdateFromCurrent: target.scope == .preset ? nil : { updateProfileFromCurrent(target) },
                onDelete: target.scope == .preset ? nil : { deleteRef(target) },
                onClosePreview: { preview = nil }
            )
        } else if let active = draft.activeProfile {
            let payload = lookup(active)
            MIVProfileDetailCard(
                name: payload.name,
                scope: active.scope,
                engine: payload.engine,
                generation: payload.generation,
                isActive: true,
                subtitleOverride: payload.subtitle,
                onUpdateFromCurrent: active.scope == .preset ? nil : { updateProfileFromCurrent(active) },
                onDelete: active.scope == .preset ? nil : { deleteRef(active) }
            )
        } else {
            MIVProfileDetailCard(
                name: String(localized: "profile.banner.defaults.title", defaultValue: "无配置文件"),
                scope: nil,
                engine: draft.engine,
                generation: draft.generation,
                isActive: true,
                subtitleOverride: String(localized: "profile.detail.subtitle.current_model_edits",
                                         defaultValue: "当前模型参数 · 更改会自动保存到此模型")
            )
        }
    }

    private func togglePreview(_ ref: MIVActiveProfileRef) {
        if preview?.scope == ref.scope && preview?.id == ref.id {
            preview = nil
        } else {
            preview = ref
        }
    }

    private func openSaveAs(scope: MIVProfileScope) {
        saveAsScope = scope
        saveAsName = ""
        saveAsOpen = true
    }

    private func commitSaveAs() {
        do {
            let trimmed = saveAsName.trimmingCharacters(in: .whitespacesAndNewlines)
            switch saveAsScope {
            case .model:
                let saved = try MIVModelPresetStore.saveModelProfile(
                    name: trimmed,
                    engine: draft.engine,
                    generation: draft.generation,
                    into: &draft.modelProfiles
                )
                draft.activeProfile = MIVActiveProfileRef(scope: .model, id: saved.id, name: saved.name)
                onPersistModel()
                onMessage(String(format: String(localized: "settings.miv.preset.saved_msg",
                                                defaultValue: "已保存自定义预设「%@」。"),
                                 saved.name))
            case .global:
                let updated = try MIVModelPresetStore.save(
                    name: trimmed,
                    engine: draft.engine,
                    generation: draft.generation,
                    to: defaults
                )
                globalProfiles = updated
                if let saved = updated.first(where: { $0.name == trimmed }) {
                    draft.activeProfile = MIVActiveProfileRef(scope: .global, id: saved.id, name: saved.name)
                    onPersistModel()
                }
                onMessage(String(format: String(localized: "settings.miv.preset.saved_msg",
                                                defaultValue: "已保存自定义预设「%@」。"),
                                 trimmed))
            case .preset:
                break
            }
            saveAsName = ""
            saveAsOpen = false
        } catch {
            onMessage(error.localizedDescription)
        }
    }

    private func applyRef(_ ref: MIVActiveProfileRef) {
        let modelHint = [draft.apiID, URL(fileURLWithPath: draft.directory).lastPathComponent]
            .filter { !$0.isEmpty }
            .joined(separator: " ")
        switch ref.scope {
        case .preset:
            if let preset = MIVBuiltInPreset.lookup(id: ref.id,
                                                    family: modelFamily,
                                                    preferredDraftDir: preferredCompanionDraftDir,
                                                    hasEmbeddedMTP: hasEmbeddedMTP) {
                preset.apply(to: &draft.engine,
                             inherited: inheritedEngine,
                             preferredDraftDir: preferredCompanionDraftDir,
                             modelName: modelHint)
                draft.activeProfile = MIVActiveProfileRef(scope: .preset, id: preset.id, name: preset.chipTitle)
                onPersistModel()
                onMessage(String(format: String(localized: "settings.miv.kv_accel.preset.applied_msg",
                                                defaultValue: "已填入「%@」预设，保存并重新加载模型后生效。"),
                                 preset.chipTitle))
            } else if let legacy = MIVModelPreset(rawValue: ref.id) {
                legacy.apply(to: &draft.engine,
                             inherited: inheritedEngine,
                             preferredDraftDir: preferredCompanionDraftDir,
                             nativeContextTokens: nativeContextTokens,
                             hasEmbeddedMTP: hasEmbeddedMTP,
                             modelName: modelHint)
                draft.activeProfile = MIVActiveProfileRef(scope: .preset, id: legacy.rawValue, name: legacy.chipTitle)
                onPersistModel()
                onMessage(String(format: String(localized: "settings.miv.kv_accel.preset.applied_msg",
                                                defaultValue: "已填入「%@」预设，保存并重新加载模型后生效。"),
                                 legacy.chipTitle))
            } else {
                return
            }
        case .model:
            guard let profile = draft.modelProfiles.first(where: { $0.id == ref.id }) else { return }
            profile.apply(to: &draft)
            draft.activeProfile = MIVActiveProfileRef(scope: .model, id: profile.id, name: profile.name)
            onPersistModel()
            onMessage(String(format: String(localized: "settings.miv.preset.custom.applied_msg",
                                            defaultValue: "已应用自定义预设「%@」，保存并重新加载模型后生效。"),
                             profile.name))
        case .global:
            guard let profile = globalProfiles.first(where: { $0.id == ref.id }) else { return }
            profile.apply(to: &draft)
            draft.activeProfile = MIVActiveProfileRef(scope: .global, id: profile.id, name: profile.name)
            onPersistModel()
            onMessage(String(format: String(localized: "settings.miv.preset.custom.applied_msg",
                                            defaultValue: "已应用自定义预设「%@」，保存并重新加载模型后生效。"),
                             profile.name))
        }
        preview = nil
    }

    private func updateProfileFromCurrent(_ ref: MIVActiveProfileRef) {
        do {
            switch ref.scope {
            case .model:
                let updated = try MIVModelPresetStore.updateModelProfile(
                    id: ref.id, engine: draft.engine, generation: draft.generation, in: &draft.modelProfiles
                )
                onPersistModel()
                onMessage(String(format: String(localized: "settings.miv.preset.saved_msg",
                                                defaultValue: "已保存自定义预设「%@」。"),
                                 updated.name))
            case .global:
                globalProfiles = try MIVModelPresetStore.update(
                    id: ref.id, engine: draft.engine, generation: draft.generation, in: defaults
                )
                onMessage(String(format: String(localized: "settings.miv.preset.saved_msg",
                                                defaultValue: "已保存自定义预设「%@」。"),
                                 ref.name))
            case .preset:
                break
            }
        } catch {
            onMessage(error.localizedDescription)
        }
    }

    private func renameModelProfile(_ id: String, _ newName: String) {
        do {
            let renamed = try MIVModelPresetStore.renameModelProfile(id: id, to: newName, in: &draft.modelProfiles)
            if draft.activeProfile?.scope == .model && draft.activeProfile?.id == id {
                draft.activeProfile?.name = renamed.name
            }
            if preview?.scope == .model && preview?.id == id {
                preview?.name = renamed.name
            }
            onPersistModel()
        } catch {
            onMessage(error.localizedDescription)
        }
    }

    private func renameGlobalProfile(_ id: String, _ newName: String) {
        do {
            globalProfiles = try MIVModelPresetStore.rename(id: id, to: newName, in: defaults)
            if let renamed = globalProfiles.first(where: { $0.id == id }) {
                if draft.activeProfile?.scope == .global && draft.activeProfile?.id == id {
                    draft.activeProfile?.name = renamed.name
                    onPersistModel()
                }
                if preview?.scope == .global && preview?.id == id {
                    preview?.name = renamed.name
                }
            }
        } catch {
            onMessage(error.localizedDescription)
        }
    }

    private func deleteRef(_ ref: MIVActiveProfileRef) {
        switch ref.scope {
        case .model:
            MIVModelPresetStore.deleteModelProfile(id: ref.id, from: &draft.modelProfiles)
            if draft.activeProfile?.scope == .model && draft.activeProfile?.id == ref.id {
                draft.activeProfile = nil
            }
            onPersistModel()
            onMessage(String(format: String(localized: "settings.miv.preset.deleted_msg",
                                            defaultValue: "已删除自定义预设「%@」。"),
                             ref.name))
        case .global:
            globalProfiles = MIVModelPresetStore.delete(id: ref.id, from: defaults)
            if draft.activeProfile?.scope == .global && draft.activeProfile?.id == ref.id {
                draft.activeProfile = nil
                onPersistModel()
            }
            onMessage(String(format: String(localized: "settings.miv.preset.deleted_msg",
                                            defaultValue: "已删除自定义预设「%@」。"),
                             ref.name))
        case .preset:
            break
        }
        if preview?.scope == ref.scope && preview?.id == ref.id {
            preview = nil
        }
    }

    private func lookup(_ ref: MIVActiveProfileRef) -> (name: String, engine: [String: String], generation: [String: String], subtitle: String?) {
        switch ref.scope {
        case .preset:
            if let preset = MIVBuiltInPreset.lookup(id: ref.id,
                                                    family: modelFamily,
                                                    preferredDraftDir: preferredCompanionDraftDir,
                                                    hasEmbeddedMTP: hasEmbeddedMTP) {
                return (preset.chipTitle,
                        preset.previewEngine(preferredDraftDir: preferredCompanionDraftDir),
                        [:],
                        preset.subtitle)
            }
            if let legacy = MIVModelPreset(rawValue: ref.id) {
                return (legacy.chipTitle,
                        legacy.previewEngine(preferredDraftDir: preferredCompanionDraftDir,
                                             nativeContextTokens: nativeContextTokens,
                                             hasEmbeddedMTP: hasEmbeddedMTP),
                        [:],
                        legacy.subtitle)
            }
            return (ref.name, [:], [:], nil)
        case .model:
            if let p = draft.modelProfiles.first(where: { $0.id == ref.id }) {
                return (p.name, p.engine, p.generation, nil)
            }
            return (ref.name, draft.engine, draft.generation, nil)
        case .global:
            if let p = globalProfiles.first(where: { $0.id == ref.id }) {
                return (p.name, p.engine, p.generation, nil)
            }
            return (ref.name, draft.engine, draft.generation, nil)
        }
    }
}

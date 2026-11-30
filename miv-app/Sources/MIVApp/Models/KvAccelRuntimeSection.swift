import SwiftUI

struct KvAccelRuntimeSection: View {
    let model: CoreModel

    @Environment(\.omlxTheme) private var theme

    var body: some View {
        let arch = model.kvArchAdapter.flatMap { $0.isEmpty ? nil : $0 }
        let requested = model.kvAccelMode.flatMap(MIVKVAccelMode.reported)
        let effective = model.kvAccelModeEffective.flatMap(MIVKVAccelMode.reported)
        let reason = model.kvAccelInactiveReason ?? ""
        let ropeModeLabel = model.ropeScalingMode.flatMap(MIVRopeScalingMode.reported)
        let hasYarnFactorRow = model.ropeYarnFactorEffective != nil || model.ropeYarnActive != nil
        let hasPoolRow = model.kvPhysicalPoolPages != nil || model.kvLogicalMaxPages != nil
        let hasCounters = model.kvActivePages != nil
            || model.kvEvictedPagesTotal != nil
            || model.kvmemOffloadedBytes != nil
            || model.kvmemRecalledPagesTotal != nil
            || model.kvmemSessionRestoresTotal != nil
        let hasTelemetry = arch != nil || requested != nil || effective != nil || model.kvAccelActive != nil || !reason.isEmpty
            || ropeModeLabel != nil || hasYarnFactorRow || hasPoolRow || hasCounters

        SectionHeader(String(localized: "settings.miv.kv_accel.runtime.section", defaultValue: "KV 加速运行状态"))
        ListGroup {
            if !hasTelemetry {
                Row(label: String(localized: "settings.miv.kv_accel.runtime.status", defaultValue: "运行状态"), isLast: true) {
                    Text(Self.unreportedLabel)
                        .foregroundStyle(theme.textSecondary)
                }
            } else {
                let rows = Self.counterRows(for: model)
                let hasReason = !reason.isEmpty
                let hasTailAfterReason = ropeModeLabel != nil || hasYarnFactorRow || hasPoolRow || !rows.isEmpty

                if let arch {
                    Row(label: String(localized: "settings.miv.kv_accel.runtime.arch", defaultValue: "架构适配")) {
                        Text(Self.architectureLabel(arch))
                            .font(.omlxText(DesignTokens.FontSize.subheadline))
                            .foregroundStyle(theme.text)
                            .multilineTextAlignment(.trailing)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                if let requested {
                    Row(label: String(localized: "settings.miv.kv_accel.runtime.requested_mode", defaultValue: "本次加载模式")) {
                        Text(requested)
                    }
                }
                Row(label: String(localized: "settings.miv.kv_accel.runtime.effective_mode", defaultValue: "实际生效模式")) {
                    Text(effective ?? Self.unreportedLabel)
                }
                Row(label: String(localized: "settings.miv.kv_accel.runtime.active_status", defaultValue: "加速状态"),
                    isLast: !hasReason && !hasTailAfterReason) {
                    if let active = model.kvAccelActive {
                        StatusPill(status: .custom(
                            color: active ? theme.greenDot : theme.textSecondary,
                            label: active
                                ? String(localized: "settings.miv.kv_accel.runtime.active", defaultValue: "已激活（active）")
                                : String(localized: "settings.miv.kv_accel.runtime.idle", defaultValue: "未激活（idle）"),
                            fillBg: true
                        ))
                    } else {
                        Text(Self.unreportedLabel)
                            .foregroundStyle(theme.textSecondary)
                    }
                }
                if hasReason {
                    Row(label: String(localized: "settings.miv.kv_accel.runtime.inactive_reason", defaultValue: "未激活或回退原因"),
                        isLast: !hasTailAfterReason) {
                        Text(Self.reasonLabel(reason))
                            .multilineTextAlignment(.trailing)
                            .fixedSize(horizontal: false, vertical: true)
                            .textSelection(.enabled)
                    }
                }
                if let ropeModeLabel {
                    Row(label: String(localized: "settings.miv.kv_accel.runtime.rope_mode", defaultValue: "RoPE 扩展模式"),
                        isLast: !hasYarnFactorRow && !hasPoolRow && rows.isEmpty) {
                        Text(ropeModeLabel)
                    }
                }
                if hasYarnFactorRow {
                    let factor = model.ropeYarnFactorEffective ?? 1.0
                    let yarnActive = model.ropeYarnActive ?? (factor > 1.005)
                    Row(label: String(localized: "settings.miv.kv_accel.runtime.yarn_factor", defaultValue: "当前 YaRN 倍率"),
                        isLast: !hasPoolRow && rows.isEmpty) {
                        StatusPill(status: .custom(
                            color: yarnActive ? theme.accent : theme.textSecondary,
                            label: Self.formatYarnFactor(factor, active: yarnActive),
                            fillBg: true
                        ))
                    }
                }
                if hasPoolRow {
                    let isDecoupled: Bool = {
                        guard let phys = model.kvPhysicalPoolPages, let log = model.kvLogicalMaxPages else { return false }
                        return phys > 0 && log > phys
                    }()
                    Row(label: String(localized: "settings.miv.kv_accel.runtime.pool_capacity", defaultValue: "物理 KV 池 / 逻辑上限"),
                        sublabel: isDecoupled
                            ? String(localized: "settings.miv.kv_accel.runtime.pool_decoupled_hint",
                                     defaultValue: "物理 UMA 池已与逻辑上下文上限解耦，支持小内存流式扩展。")
                            : nil,
                        isLast: rows.isEmpty) {
                        Text(Self.formatPoolCapacity(physicalPages: model.kvPhysicalPoolPages,
                                                     logicalMaxPages: model.kvLogicalMaxPages))
                            .font(.omlxMono(DesignTokens.FontSize.callout))
                            .foregroundStyle(theme.text)
                            .multilineTextAlignment(.trailing)
                    }
                }
                ForEach(Array(rows.enumerated()), id: \.offset) { idx, item in
                    Row(label: item.label, isLast: idx == rows.count - 1) {
                        Text(item.value)
                            .font(.omlxMono(DesignTokens.FontSize.callout))
                            .foregroundStyle(theme.text)
                    }
                }
            }
        }
    }

    private static var unreportedLabel: String {
        String(localized: "settings.miv.kv_accel.runtime.unreported", defaultValue: "核心未报告")
    }

    private static func counterRows(for model: CoreModel) -> [(label: String, value: String)] {
        var result: [(String, String)] = []
        if let activePages = model.kvActivePages {
            result.append((
                String(localized: "settings.miv.kv_accel.runtime.active_pages", defaultValue: "当前活跃 KV 页"),
                formatPageCount(activePages)
            ))
        }
        if let evictedPages = model.kvEvictedPagesTotal {
            result.append((
                String(localized: "settings.miv.kv_accel.runtime.evicted_pages", defaultValue: "累计淘汰页数"),
                formatPageCount(evictedPages)
            ))
        }
        if let offloadedBytes = model.kvmemOffloadedBytes {
            result.append((
                String(localized: "settings.miv.kv_accel.runtime.offloaded_bytes", defaultValue: "NVMe 冷归档体积"),
                formatBytes(offloadedBytes)
            ))
        }
        if let recalledPages = model.kvmemRecalledPagesTotal {
            result.append((
                String(localized: "settings.miv.kv_accel.runtime.recalled_pages", defaultValue: "累计冷页召回"),
                formatPageCount(recalledPages)
            ))
        }
        if let restores = model.kvmemSessionRestoresTotal {
            result.append((
                String(localized: "settings.miv.kv_accel.runtime.session_restores", defaultValue: "整会话恢复次数"),
                formatCount(restores)
            ))
        }
        return result
    }

    static func architectureLabel(_ arch: String) -> String {
        switch arch {
        case "hybrid_gdn_full_attn":
            String(localized: "settings.miv.kv_accel.arch.hybrid_gdn_full_attn",
                   defaultValue: "混合架构：GDN 状态免淘汰 / Full-Attn 启用页级淘汰 + GDN 整会话 NVMe 归档")
        case "full_attention":
            String(localized: "settings.miv.kv_accel.arch.full_attention",
                   defaultValue: "纯 Full-Attn：全层启用")
        case "mla_latent":
            String(localized: "settings.miv.kv_accel.arch.mla_latent",
                   defaultValue: "MLA 潜变量：按潜变量页启用")
        default:
            arch
        }
    }

    static func reasonLabel(_ reason: String) -> String {
        switch reason {
        case "no_evictable_attention_layers":
            String(localized: "settings.miv.kv_accel.reason.no_evictable_attention_layers",
                   defaultValue: "未检测到可参与页级淘汰的注意力层")
        case "unsupported_kv_storage_format":
            String(localized: "settings.miv.kv_accel.reason.unsupported_kv_storage_format",
                   defaultValue: "当前 KV 存储格式不支持该加速路径，已安全回退")
        case "mla_paged_latent_unavailable":
            String(localized: "settings.miv.kv_accel.reason.mla_paged_latent_unavailable",
                   defaultValue: "当前 MLA 模型未启用分页潜变量缓存，已安全回退关闭")
        case "mla_subpath_unsupported":
            String(localized: "settings.miv.kv_accel.reason.mla_subpath_unsupported",
                   defaultValue: "当前 MLA 子路径暂不支持页级淘汰，已安全回退关闭")
        case "nvme_disk_disabled":
            String(localized: "settings.miv.kv_accel.reason.nvme_disk_disabled",
                   defaultValue: "NVMe 冷归档配额为 0 或未启用磁盘层")
        case "nvme_init_failed":
            String(localized: "settings.miv.kv_accel.reason.nvme_init_failed",
                   defaultValue: "NVMe 冷归档目录初始化失败，已降级运行")
        case "invalid_kv_accel_config":
            String(localized: "settings.miv.kv_accel.reason.invalid_kv_accel_config",
                   defaultValue: "KV 加速参数无效，已回退关闭")
        case "mode_off", "off", "disabled":
            String(localized: "settings.miv.kv_accel.reason.mode_off",
                   defaultValue: "KV 加速已关闭（无损模式）")
        default:
            reason
        }
    }

    static func formatYarnFactor(_ factor: Double, active: Bool) -> String {
        let clamped = factor.isFinite && factor > 0 ? factor : 1.0
        let rounded1 = (clamped * 10).rounded() / 10
        let multiplier = abs(clamped - rounded1) < 0.005
            ? String(format: "%.1fx", clamped)
            : String(format: "%.2fx", clamped)
        if active {
            return String(format: String(localized: "settings.miv.kv_accel.runtime.yarn_active_fmt", defaultValue: "%@（已激活）"),
                          multiplier)
        }
        if abs(clamped - 1.0) < 0.005 {
            return String(format: String(localized: "settings.miv.kv_accel.runtime.yarn_native_fmt", defaultValue: "%@（原生无损）"),
                          multiplier)
        }
        return String(format: String(localized: "settings.miv.kv_accel.runtime.yarn_idle_fmt", defaultValue: "%@（未激活）"),
                      multiplier)
    }

    static func formatTokenCount(_ tokens: UInt64) -> String {
        let oneM: UInt64 = 1_048_576
        let oneK: UInt64 = 1_024
        if tokens >= oneM {
            if tokens % oneM == 0 { return "\(tokens / oneM)M" }
            return String(format: "%.2fM", Double(tokens) / Double(oneM))
        }
        if tokens >= oneK {
            if tokens % oneK == 0 { return "\(tokens / oneK)K" }
            return String(format: "%.1fK", Double(tokens) / Double(oneK))
        }
        return "\(tokens)"
    }

    static func formatPoolCapacity(physicalPages: UInt64?, logicalMaxPages: UInt64?, pageTokens: UInt64 = 64) -> String {
        if let phys = physicalPages, let log = logicalMaxPages {
            let physTokens = formatTokenCount(phys &* pageTokens)
            let logTokens = formatTokenCount(log &* pageTokens)
            return String(
                format: String(localized: "settings.miv.kv_accel.runtime.pool_pair_fmt",
                               defaultValue: "%@ / %@ 页（%@ / %@ tokens）"),
                phys.formatted(.number),
                log.formatted(.number),
                physTokens,
                logTokens
            )
        }
        if let phys = physicalPages {
            return String(
                format: String(localized: "settings.miv.kv_accel.runtime.pool_single_fmt",
                               defaultValue: "%@ 页（%@ tokens）"),
                phys.formatted(.number),
                formatTokenCount(phys &* pageTokens)
            )
        }
        if let log = logicalMaxPages {
            return String(
                format: String(localized: "settings.miv.kv_accel.runtime.pool_logical_only_fmt",
                               defaultValue: "— / %@ 页（%@ tokens）"),
                log.formatted(.number),
                formatTokenCount(log &* pageTokens)
            )
        }
        return unreportedLabel
    }

    static func formatCount(_ count: UInt64) -> String {
        count.formatted(.number)
    }

    static func formatPageCount(_ count: UInt64) -> String {
        String(format: String(localized: "settings.miv.kv_accel.runtime.pages_fmt", defaultValue: "%@ 页"),
               count.formatted(.number))
    }

    static func formatBytes(_ bytes: UInt64) -> String {
        let value = Double(bytes)
        if value >= 1024 * 1024 * 1024 * 1024 {
            return String(format: "%.2f TB", value / (1024 * 1024 * 1024 * 1024))
        }
        if value >= 1024 * 1024 * 1024 {
            return String(format: "%.2f GB", value / (1024 * 1024 * 1024))
        }
        if value >= 1024 * 1024 {
            return String(format: "%.1f MB", value / (1024 * 1024))
        }
        if value >= 1024 {
            return String(format: "%.0f KB", value / 1024)
        }
        return "\(bytes) B"
    }
}

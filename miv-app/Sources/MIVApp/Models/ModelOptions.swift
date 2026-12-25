import Foundation

enum MIVPhaseTemperature: String, CaseIterable, Identifiable {
    case thinking = "temp_phase_thinking"
    case answer = "temp_phase_answer"
    case toolCall = "temp_phase_tool_call"

    static let legacyRouteKeys = [
        "temp_route_thinking_tools",
        "temp_route_thinking_chat",
        "temp_route_direct_tools",
        "temp_route_direct_chat"
    ]

    var id: String { rawValue }

    var label: String {
        switch self {
        case .thinking:
            String(localized: "settings.miv.phase_temp.thinking.label",
                   defaultValue: "Thinking Temperature")
        case .answer:
            String(localized: "settings.miv.phase_temp.answer.label",
                   defaultValue: "Answer Temperature")
        case .toolCall:
            String(localized: "settings.miv.phase_temp.tool_call.label",
                   defaultValue: "Tool Call Temperature")
        }
    }

    var detail: String {
        switch self {
        case .thinking:
            String(localized: "settings.miv.phase_temp.thinking.detail",
                   defaultValue: "Sampling temperature inside <think>...</think> reasoning blocks (default 0.65).")
        case .answer:
            String(localized: "settings.miv.phase_temp.answer.detail",
                   defaultValue: "Sampling temperature for responses outside <think> and <tool_call> (default 0.4).")
        case .toolCall:
            String(localized: "settings.miv.phase_temp.tool_call.detail",
                   defaultValue: "Sampling temperature inside <tool_call>...</tool_call> blocks; also enables lossless Auto PLD when <= 0.25 (default 0.2).")
        }
    }

    var recommendedValue: String {
        switch self {
        case .thinking: "0.65"
        case .answer: "0.4"
        case .toolCall: "0.2"
        }
    }

    var field: ModelField {
        ModelField(rawValue, label, detail, .number)
    }

    @discardableResult
    static func migrateLegacyRoutes(in generation: inout [String: String]) -> Bool {
        guard legacyRouteKeys.contains(where: { generation[$0] != nil }) else {
            return false
        }
        func nonEmpty(_ key: String) -> String? {
            let trimmed = generation[key]?.trimmingCharacters(in: .whitespacesAndNewlines)
            return (trimmed?.isEmpty == false) ? trimmed : nil
        }
        if nonEmpty(Self.thinking.rawValue) == nil,
           let migrated = nonEmpty("temp_route_thinking_chat") ?? nonEmpty("temp_route_thinking_tools") {
            generation[Self.thinking.rawValue] = migrated
        }
        if nonEmpty(Self.answer.rawValue) == nil,
           let migrated = nonEmpty("temp_route_direct_chat") ?? nonEmpty("temp_route_thinking_tools") {
            generation[Self.answer.rawValue] = migrated
        }
        if nonEmpty(Self.toolCall.rawValue) == nil,
           let migrated = nonEmpty("temp_route_direct_tools") {
            generation[Self.toolCall.rawValue] = migrated
        }
        for key in legacyRouteKeys {
            generation.removeValue(forKey: key)
        }
        return true
    }

    static func populateMissingDefaults(in generation: inout [String: String]) {
        _ = migrateLegacyRoutes(in: &generation)
        for phase in allCases {
            if generation[phase.rawValue]?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty != false {
                generation[phase.rawValue] = phase.recommendedValue
            }
        }
    }

    static func applyRecommendedDefaults(to generation: inout [String: String]) {
        for key in legacyRouteKeys {
            generation.removeValue(forKey: key)
        }
        for phase in allCases {
            generation[phase.rawValue] = phase.recommendedValue
        }
    }

    static func summary(in generation: [String: String]) -> String {
        var resolved = generation
        _ = migrateLegacyRoutes(in: &resolved)
        return allCases.map { phase in
            let raw = resolved[phase.rawValue]?.trimmingCharacters(in: .whitespacesAndNewlines)
            return (raw?.isEmpty == false) ? raw! : phase.recommendedValue
        }.joined(separator: " / ")
    }
}

enum MIVANEMode: String, CaseIterable {
    case off, auto
    case compactInt8 = "compact_int8"
    case ultraFP16SwiGLU = "ultra_fp16_swiglu"

    static let key = "prefill_ane_mode"
    static let legacyKey = "prefill_ane_offload"

    var label: String {
        switch self {
        case .off: "关闭（仅 GPU）"
        case .auto: "自动选择"
        case .compactInt8: "紧凑 INT8"
        case .ultraFP16SwiGLU: "Ultra FP16 SwiGLU"
        }
    }

    // An explicit mode takes precedence, including an empty selection for inheritance.
    static func selection(in engine: [String: String]) -> String? {
        if let mode = engine[key] { return mode.isEmpty ? nil : mode }
        guard let old = engine[legacyKey], !old.isEmpty else { return nil }
        switch old {
        case "true", "on": return MIVANEMode.auto.rawValue
        case "false", "off": return MIVANEMode.off.rawValue
        default: return old
        }
    }

    static func reported(_ raw: String) -> String? {
        raw.isEmpty ? nil : (MIVANEMode(rawValue: raw)?.label ?? raw)
    }
}

enum MIVSpecBackend: String, CaseIterable, Identifiable {
    case none
    case mtp
    case dflash2

    static let key = "spec_backend"
    var id: Self { self }

    var label: String {
        switch self {
        case .none:
            String(localized: "settings.miv.spec.mode.none", defaultValue: "关闭（空）")
        case .mtp:
            String(localized: "settings.miv.spec.mode.mtp", defaultValue: "MTP（多 Token 预测）")
        case .dflash2:
            String(localized: "settings.miv.spec.mode.dflash2", defaultValue: "DFlash2（草稿模型）")
        }
    }

    var shortLabel: String {
        switch self {
        case .none:
            String(localized: "settings.miv.spec.mode.short.none", defaultValue: "关闭")
        case .mtp:
            String(localized: "settings.miv.spec.mode.short.mtp", defaultValue: "MTP")
        case .dflash2:
            String(localized: "settings.miv.spec.mode.short.dflash2", defaultValue: "DFlash2")
        }
    }

    /// Resolves any stored or inherited `spec_backend` value into one of the 3 strict UI modes.
    static func resolved(from raw: String?) -> MIVSpecBackend {
        let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return MIVSpecBackend(rawValue: trimmed) ?? .none
    }

    /// Exact field IDs visible in the Speculative Decoding subpage for this mode.
    var visibleFieldIDs: [String] {
        switch self {
        case .none:
            [Self.key]
        case .mtp:
            [Self.key, "draft_tokens", "mtp_artifact"]
        case .dflash2:
            [Self.key, "draft_dir", "draft_artifact", "draft_tokens"]
        }
    }
}

/// Qwen4-35B-A3B dual-draft policy (strictly scoped to `qwen4_35b_a3b`).
enum MIVQwen4DraftPolicy: String, CaseIterable, Identifiable, Sendable {
    static let key = "draft_policy"

    case auto
    case v1
    case v2

    var id: Self { self }

    var label: String {
        switch self {
        case .auto:
            String(localized: "settings.miv.spec.qwen4_policy.auto.label", defaultValue: "自动（按负载择优）")
        case .v1:
            String(localized: "settings.miv.spec.qwen4_policy.v1.label", defaultValue: "v1 · 代码与并发")
        case .v2:
            String(localized: "settings.miv.spec.qwen4_policy.v2.label", defaultValue: "v2 · Thinking")
        }
    }

    var shortLabel: String {
        switch self {
        case .auto:
            String(localized: "settings.miv.spec.qwen4_policy.auto.short", defaultValue: "自动")
        case .v1:
            String(localized: "settings.miv.spec.qwen4_policy.v1.short", defaultValue: "v1 · 代码/并发")
        case .v2:
            String(localized: "settings.miv.spec.qwen4_policy.v2.short", defaultValue: "v2 · Thinking")
        }
    }

    static func resolved(from raw: String?) -> MIVQwen4DraftPolicy {
        let trimmed = raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        return MIVQwen4DraftPolicy(rawValue: trimmed) ?? .auto
    }
}

enum MIVPrefillPreset: String, CaseIterable, Identifiable {
    case routeA
    case routeB
    case aneW4A8
    case nativeOff

    var id: Self { self }

    var title: String {
        switch self {
        case .routeA:
            String(localized: "settings.miv.kv_accel.prefill_preset.route_a.title",
                   defaultValue: "路线 A（NAX + W4A8）")
        case .routeB:
            String(localized: "settings.miv.kv_accel.prefill_preset.route_b.title",
                   defaultValue: "路线 B（Sage2 + MInference）")
        case .aneW4A8:
            String(localized: "settings.miv.kv_accel.prefill_preset.ane_w4a8.title",
                   defaultValue: "ANE 协同（W4A8 + Dual-ANE）")
        case .nativeOff:
            String(localized: "settings.miv.kv_accel.prefill_preset.native_off.title",
                   defaultValue: "原生关闭（BF16）")
        }
    }

    var shortTitle: String {
        switch self {
        case .routeA:
            String(localized: "settings.miv.kv_accel.prefill_preset.route_a.short",
                   defaultValue: "路线 A")
        case .routeB:
            String(localized: "settings.miv.kv_accel.prefill_preset.route_b.short",
                   defaultValue: "路线 B")
        case .aneW4A8:
            String(localized: "settings.miv.kv_accel.prefill_preset.ane_w4a8.short",
                   defaultValue: "ANE 协同")
        case .nativeOff:
            String(localized: "settings.miv.kv_accel.prefill_preset.native_off.short",
                   defaultValue: "原生 BF16")
        }
    }

    var subtitle: String {
        switch self {
        case .routeA:
            String(localized: "settings.miv.kv_accel.prefill_preset.route_a.sub",
                   defaultValue: "W4A8 线性加速 + 精确 NAX 注意力，高速且保持无损注意精度。")
        case .routeB:
            String(localized: "settings.miv.kv_accel.prefill_preset.route_b.sub",
                   defaultValue: "Sage2 低位注意力 + MInference 动态块稀疏，适合超长提示词。")
        case .aneW4A8:
            String(localized: "settings.miv.kv_accel.prefill_preset.ane_w4a8.sub",
                   defaultValue: "W4A8 线性加速 + 精确 NAX + Dual-ANE 自动协同卸载。")
        case .nativeOff:
            String(localized: "settings.miv.kv_accel.prefill_preset.native_off.sub",
                   defaultValue: "纯 GPU BF16 精确预填充与精确 NAX，关闭稀疏与 ANE。")
        }
    }

    func apply(to engine: inout [String: String]) {
        switch self {
        case .routeA:
            engine["prefill_linear_mode"] = "w4a8"
            engine["prefill_attention_mode"] = "exact_nax"
            engine["prefill_sparse_minference"] = "false"
            engine[MIVANEMode.key] = MIVANEMode.off.rawValue
        case .routeB:
            engine["prefill_linear_mode"] = "auto"
            engine["prefill_attention_mode"] = "sage2"
            engine["prefill_sparse_minference"] = "true"
            engine[MIVANEMode.key] = MIVANEMode.off.rawValue
        case .aneW4A8:
            engine["prefill_linear_mode"] = "w4a8"
            engine["prefill_attention_mode"] = "exact_nax"
            engine["prefill_sparse_minference"] = "false"
            engine[MIVANEMode.key] = MIVANEMode.auto.rawValue
        case .nativeOff:
            engine["prefill_linear_mode"] = "bf16"
            engine["prefill_attention_mode"] = "exact_nax"
            engine["prefill_sparse_minference"] = "false"
            engine[MIVANEMode.key] = MIVANEMode.off.rawValue
        }
    }

    static func matching(engine: [String: String], inherited: [String: String] = [:]) -> MIVPrefillPreset? {
        func val(_ key: String) -> String? {
            if let explicit = engine[key]?.trimmingCharacters(in: .whitespacesAndNewlines), !explicit.isEmpty {
                return explicit
            }
            if let base = inherited[key]?.trimmingCharacters(in: .whitespacesAndNewlines), !base.isEmpty {
                return base
            }
            return nil
        }
        let linear = val("prefill_linear_mode") ?? "auto"
        let attn = val("prefill_attention_mode") ?? "exact_nax"
        let minf = val("prefill_sparse_minference") ?? "false"
        let ane = MIVANEMode.selection(in: engine) ?? MIVANEMode.selection(in: inherited) ?? MIVANEMode.off.rawValue

        if attn == "sage2" && minf == "true" && ane == MIVANEMode.off.rawValue {
            return .routeB
        }
        if linear == "w4a8" && attn == "exact_nax" && minf == "false" && ane == MIVANEMode.auto.rawValue {
            return .aneW4A8
        }
        if linear == "w4a8" && attn == "exact_nax" && minf == "false" && ane == MIVANEMode.off.rawValue {
            return .routeA
        }
        if linear == "bf16" && attn == "exact_nax" && minf == "false" && ane == MIVANEMode.off.rawValue {
            return .nativeOff
        }
        return nil
    }
}

/// Quick prefill combination buttons shown at the top of the Prefill Acceleration section:
/// GPU Full Speed (Route A + Route B), Full Speed + ANE Collaboration, and Lossless Off (BF16).
enum MIVPrefillQuickMode: String, CaseIterable, Identifiable {
    case fullSpeed
    case fullSpeedWithANE
    case losslessOff

    var id: Self { self }

    var title: String {
        switch self {
        case .fullSpeed:
            String(localized: "settings.miv.kv_accel.prefill_quick.full_speed.title",
                   defaultValue: "全速（GPU 全速）")
        case .fullSpeedWithANE:
            String(localized: "settings.miv.kv_accel.prefill_quick.full_speed_ane.title",
                   defaultValue: "全速 + ANE 协同")
        case .losslessOff:
            String(localized: "settings.miv.kv_accel.prefill_quick.lossless_off.title",
                   defaultValue: "无损关闭（BF16）")
        }
    }

    var subtitle: String {
        switch self {
        case .fullSpeed:
            String(localized: "settings.miv.kv_accel.prefill_quick.full_speed.sub",
                   defaultValue: "路线 A（W4A8）+ 路线 B（Sage2 + MInference），纯 GPU 全速预填。")
        case .fullSpeedWithANE:
            String(localized: "settings.miv.kv_accel.prefill_quick.full_speed_ane.sub",
                   defaultValue: "路线 A + 路线 B + Dual-ANE 协同全开，极致预填吞吐。")
        case .losslessOff:
            String(localized: "settings.miv.kv_accel.prefill_quick.lossless_off.sub",
                   defaultValue: "关闭路线 A、路线 B 与 ANE 协同，纯 GPU BF16 + 精确 NAX 无损预填。")
        }
    }

    func apply(to engine: inout [String: String], inherited: [String: String] = [:]) {
        switch self {
        case .fullSpeed:
            engine["prefill_linear_mode"] = "w4a8"
            engine["prefill_attention_mode"] = "sage2"
            engine["prefill_sparse_minference"] = "true"
            engine[MIVANEMode.key] = MIVANEMode.off.rawValue
        case .fullSpeedWithANE:
            engine["prefill_linear_mode"] = "w4a8"
            engine["prefill_attention_mode"] = "sage2"
            engine["prefill_sparse_minference"] = "true"
            let current = MIVANEMode.selection(in: engine) ?? MIVANEMode.selection(in: inherited)
            if let current, current != MIVANEMode.off.rawValue {
                engine[MIVANEMode.key] = current
            } else {
                engine[MIVANEMode.key] = MIVANEMode.auto.rawValue
            }
        case .losslessOff:
            engine["prefill_linear_mode"] = "bf16"
            engine["prefill_attention_mode"] = "exact_nax"
            engine["prefill_sparse_minference"] = "false"
            engine[MIVANEMode.key] = MIVANEMode.off.rawValue
        }
    }

    static func matching(engine: [String: String], inherited: [String: String] = [:]) -> MIVPrefillQuickMode? {
        let state = MIVPrefillSwitchState(engine: engine, inherited: inherited)
        if state.routeA && state.routeB && !state.ane { return .fullSpeed }
        if state.routeA && state.routeB && state.ane { return .fullSpeedWithANE }
        if !state.routeA && !state.routeB && !state.ane { return .losslessOff }
        return nil
    }
}

/// Resolved orthogonal switch state for Prefill Route A (W4A8 linear),
/// Route B (Sage2 attention + MInference), and Dual-ANE collaboration.
struct MIVPrefillSwitchState: Equatable {
    let routeA: Bool
    let routeAIsAuto: Bool
    let routeB: Bool
    let sparseMInference: Bool
    let ane: Bool
    let aneModeRaw: String

    init(engine: [String: String], inherited: [String: String] = [:]) {
        func val(_ key: String) -> String? {
            if let explicit = engine[key]?.trimmingCharacters(in: .whitespacesAndNewlines), !explicit.isEmpty {
                return explicit
            }
            if let base = inherited[key]?.trimmingCharacters(in: .whitespacesAndNewlines), !base.isEmpty {
                return base
            }
            return nil
        }
        let linear = val("prefill_linear_mode") ?? "auto"
        self.routeA = linear != "bf16"
        self.routeAIsAuto = linear == "auto"
        let attn = val("prefill_attention_mode") ?? "exact_nax"
        self.routeB = attn == "sage2"
        self.sparseMInference = (val("prefill_sparse_minference") ?? "false") == "true"
        let aneRaw = MIVANEMode.selection(in: engine) ?? MIVANEMode.selection(in: inherited) ?? MIVANEMode.off.rawValue
        self.aneModeRaw = aneRaw
        self.ane = aneRaw != MIVANEMode.off.rawValue
    }

    static func setRouteA(_ enabled: Bool, in engine: inout [String: String]) {
        engine["prefill_linear_mode"] = enabled ? "w4a8" : "bf16"
    }

    static func setRouteB(_ enabled: Bool, in engine: inout [String: String]) {
        if enabled {
            engine["prefill_attention_mode"] = "sage2"
            engine["prefill_sparse_minference"] = "true"
        } else {
            engine["prefill_attention_mode"] = "exact_nax"
            engine["prefill_sparse_minference"] = "false"
        }
    }

    static func setANE(_ enabled: Bool, in engine: inout [String: String], inherited: [String: String] = [:]) {
        if enabled {
            let current = MIVANEMode.selection(in: engine) ?? MIVANEMode.selection(in: inherited)
            if let current, current != MIVANEMode.off.rawValue {
                engine[MIVANEMode.key] = current
            } else {
                engine[MIVANEMode.key] = MIVANEMode.auto.rawValue
            }
        } else {
            engine[MIVANEMode.key] = MIVANEMode.off.rawValue
        }
    }
}

enum MIVKVAccelMode: String, CaseIterable {
    case off
    case actkvLite = "actkv_lite"
    case kvmem
    case kvmemActkv = "kvmem_actkv"

    static let key = "kv_accel_mode"

    var label: String {
        switch self {
        case .off:
            String(localized: "settings.miv.kv_accel.mode.off", defaultValue: "关闭（严格无损）")
        case .actkvLite:
            String(localized: "settings.miv.kv_accel.mode.actkv_lite", defaultValue: "ActKV-Lite（页级动态淘汰）")
        case .kvmem:
            String(localized: "settings.miv.kv_accel.mode.kvmem", defaultValue: "KVMem（NVMe 冷归档）")
        case .kvmemActkv:
            String(localized: "settings.miv.kv_accel.mode.kvmem_actkv", defaultValue: "KVMem + ActKV-Lite（两者相加）")
        }
    }

    var shortLabel: String {
        switch self {
        case .off:
            String(localized: "settings.miv.kv_accel.mode.short.off", defaultValue: "关闭")
        case .actkvLite:
            String(localized: "settings.miv.kv_accel.mode.short.actkv_lite", defaultValue: "ActKV-Lite")
        case .kvmem:
            String(localized: "settings.miv.kv_accel.mode.short.kvmem", defaultValue: "KVMem")
        case .kvmemActkv:
            String(localized: "settings.miv.kv_accel.mode.short.kvmem_actkv", defaultValue: "KVMem + ActKV-Lite")
        }
    }

    static func reported(_ raw: String) -> String? {
        raw.isEmpty ? nil : (MIVKVAccelMode(rawValue: raw)?.label ?? raw)
    }
}

enum MIVRopeScalingMode: String, CaseIterable {
    case off
    case dynamicYarn = "dynamic_yarn"
    case staticYarn = "static_yarn"

    static let key = "rope_scaling_mode"

    var label: String {
        switch self {
        case .off:
            String(localized: "settings.miv.kv_accel.rope.mode.off", defaultValue: "关闭（原生上下文）")
        case .dynamicYarn:
            String(localized: "settings.miv.kv_accel.rope.mode.dynamic_yarn", defaultValue: "Dynamic YaRN（动态分档扩展）")
        case .staticYarn:
            String(localized: "settings.miv.kv_accel.rope.mode.static_yarn", defaultValue: "Static YaRN（固定倍率扩展）")
        }
    }

    var shortLabel: String {
        switch self {
        case .off:
            String(localized: "settings.miv.kv_accel.rope.mode.short.off", defaultValue: "原生")
        case .dynamicYarn:
            String(localized: "settings.miv.kv_accel.rope.mode.short.dynamic_yarn", defaultValue: "Dynamic YaRN")
        case .staticYarn:
            String(localized: "settings.miv.kv_accel.rope.mode.short.static_yarn", defaultValue: "Static YaRN")
        }
    }

    static func reported(_ raw: String) -> String? {
        raw.isEmpty ? nil : (MIVRopeScalingMode(rawValue: raw)?.label ?? raw)
    }
}

private let mivPresetTransientKVRopeKeys: [String] = [
    "actkv_budget_tokens",
    "actkv_reserve_tokens",
    "actkv_sink_pages",
    "actkv_adaptive_budget",
    "actkv_lrfu_decay",
    "kvmem_disk_gb",
    "kvmem_recall_top_pages",
    "rolling_prefix_cache",
    "rope_yarn_factor",
    "rope_yarn_original_max_position_embeddings",
    "rope_yarn_beta_fast",
    "rope_yarn_beta_slow",
    "rope_yarn_mscale"
]

private func clearPresetTransientKVRopeKeys(in engine: inout [String: String]) {
    for key in mivPresetTransientKVRopeKeys {
        engine.removeValue(forKey: key)
    }
}

enum MIVContextExtensionPreset: String, CaseIterable, Identifiable {
    case native256K
    case dynamic512K
    case dynamic1MKvMem

    var id: Self { self }

    var maxContextTokens: Int {
        switch self {
        case .native256K: 262_144
        case .dynamic512K: 524_288
        case .dynamic1MKvMem: 1_048_576
        }
    }

    func resolvedMaxContextTokens(nativeContextTokens: Int? = nil) -> Int {
        switch self {
        case .native256K:
            (nativeContextTokens ?? 0) > 0 ? nativeContextTokens! : 262_144
        case .dynamic512K, .dynamic1MKvMem:
            maxContextTokens
        }
    }

    var ropeMode: MIVRopeScalingMode {
        switch self {
        case .native256K: .off
        case .dynamic512K, .dynamic1MKvMem: .dynamicYarn
        }
    }

    var kvMode: MIVKVAccelMode {
        switch self {
        case .native256K: .off
        case .dynamic512K: .actkvLite
        case .dynamic1MKvMem: .kvmemActkv
        }
    }

    var title: String {
        switch self {
        case .native256K:
            String(localized: "settings.miv.kv_accel.ctx_preset.native_256k.title",
                   defaultValue: "256K 原生无损")
        case .dynamic512K:
            String(localized: "settings.miv.kv_accel.ctx_preset.dynamic_512k.title",
                   defaultValue: "512K 动态扩展")
        case .dynamic1MKvMem:
            String(localized: "settings.miv.kv_accel.ctx_preset.dynamic_1m_kvmem.title",
                   defaultValue: "1M 动态扩展 + KVMem")
        }
    }

    var subtitle: String {
        switch self {
        case .native256K:
            String(localized: "settings.miv.kv_accel.ctx_preset.native_256k.sub",
                   defaultValue: "上下文 262,144 · 关闭 YaRN 与页级淘汰，保持 100% 原生无损精度。")
        case .dynamic512K:
            String(localized: "settings.miv.kv_accel.ctx_preset.dynamic_512k.sub",
                   defaultValue: "上下文 524,288 · Dynamic YaRN（≤256K 自动 1.0x 无损）+ ActKV-Lite UMA 自适应预算。")
        case .dynamic1MKvMem:
            String(localized: "settings.miv.kv_accel.ctx_preset.dynamic_1m_kvmem.sub",
                   defaultValue: "上下文 1,048,576 · Dynamic YaRN 自动分档 + ActKV-Lite UMA 自适应预算 + 自动 (共享 SSD 池) NVMe 冷归档。")
        }
    }

    func apply(to engine: inout [String: String], nativeContextTokens: Int? = nil) {
        clearPresetTransientKVRopeKeys(in: &engine)
        engine["max_context"] = String(resolvedMaxContextTokens(nativeContextTokens: nativeContextTokens))
        engine[MIVRopeScalingMode.key] = ropeMode.rawValue
        engine["rope_yarn_factor"] = "0"
        switch self {
        case .native256K:
            engine[MIVKVAccelMode.key] = MIVKVAccelMode.off.rawValue
        case .dynamic512K:
            engine[MIVKVAccelMode.key] = MIVKVAccelMode.actkvLite.rawValue
            engine["actkv_budget_tokens"] = "0"
            engine["actkv_reserve_tokens"] = "2048"
            engine["actkv_sink_pages"] = "2"
            engine["actkv_adaptive_budget"] = "true"
            engine["actkv_lrfu_decay"] = "0.95"
        case .dynamic1MKvMem:
            engine[MIVKVAccelMode.key] = MIVKVAccelMode.kvmemActkv.rawValue
            engine["rolling_prefix_cache"] = "true"
            engine["actkv_budget_tokens"] = "0"
            engine["actkv_reserve_tokens"] = "2048"
            engine["actkv_sink_pages"] = "2"
            engine["actkv_adaptive_budget"] = "true"
            engine["actkv_lrfu_decay"] = "0.95"
            engine["kvmem_disk_gb"] = "-1"
            engine["kvmem_recall_top_pages"] = "16"
        }
    }
}

enum MIVKVAccelPreset: String, CaseIterable, Identifiable {
    case strictLossless
    case actkvLite
    case kvmemActkv

    var id: Self { self }

    var mode: MIVKVAccelMode {
        switch self {
        case .strictLossless: .off
        case .actkvLite: .actkvLite
        case .kvmemActkv: .kvmemActkv
        }
    }

    var title: String {
        switch self {
        case .strictLossless:
            String(localized: "settings.miv.kv_accel.preset.strict_lossless.title",
                   defaultValue: "严格无损（关闭）")
        case .actkvLite:
            String(localized: "settings.miv.kv_accel.preset.actkv_lite.title",
                   defaultValue: "长轨迹省带宽（ActKV-Lite）")
        case .kvmemActkv:
            String(localized: "settings.miv.kv_accel.preset.kvmem_actkv.title",
                   defaultValue: "超长上下文 / 小内存（KVMem + ActKV-Lite）")
        }
    }

    var subtitle: String {
        switch self {
        case .strictLossless:
            String(localized: "settings.miv.kv_accel.preset.strict_lossless.sub",
                   defaultValue: "关闭页级淘汰与 NVMe 冷归档，保持 100% 原始无损路径。")
        case .actkvLite:
            String(localized: "settings.miv.kv_accel.preset.actkv_lite.sub",
                   defaultValue: "自动预算 + 2048 保留尾窗 + 2 Sink 页 + LRFU 0.95，降低长轨迹解码带宽。")
        case .kvmemActkv:
            String(localized: "settings.miv.kv_accel.preset.kvmem_actkv.sub",
                   defaultValue: "结合页级动态淘汰、滚动前缀复用与自动 (共享 SSD 池) NVMe 冷归档（单轮最多召回 16 页）。")
        }
    }

    func apply(to engine: inout [String: String]) {
        switch self {
        case .strictLossless:
            engine[MIVKVAccelMode.key] = MIVKVAccelMode.off.rawValue
        case .actkvLite:
            engine[MIVKVAccelMode.key] = MIVKVAccelMode.actkvLite.rawValue
            engine["actkv_budget_tokens"] = "0"
            engine["actkv_reserve_tokens"] = "2048"
            engine["actkv_sink_pages"] = "2"
            engine["actkv_adaptive_budget"] = "true"
            engine["actkv_lrfu_decay"] = "0.95"
        case .kvmemActkv:
            engine[MIVKVAccelMode.key] = MIVKVAccelMode.kvmemActkv.rawValue
            engine["rolling_prefix_cache"] = "true"
            engine["actkv_budget_tokens"] = "0"
            engine["actkv_reserve_tokens"] = "2048"
            engine["actkv_sink_pages"] = "2"
            engine["actkv_adaptive_budget"] = "true"
            engine["actkv_lrfu_decay"] = "0.95"
            engine["kvmem_disk_gb"] = "-1"
            engine["kvmem_recall_top_pages"] = "16"
        }
    }
}

/// Verified optimal whole-model presets surfaced in the top-level oMLX-style preset bar.
enum MIVModelPreset: String, CaseIterable, Identifiable {
    case fullSpeedDFlash2
    case fullSpeedMTP
    case longContext512K
    case extreme1MKvMem
    case strictNativeLossless

    var id: Self { self }

    static let heroDefaults: [MIVModelPreset] = [.fullSpeedDFlash2, .fullSpeedMTP]

    var title: String {
        switch self {
        case .fullSpeedDFlash2:
            String(localized: "settings.miv.preset.full_speed_dflash2.title",
                   defaultValue: "全速 DFlash2（256K）")
        case .fullSpeedMTP:
            String(localized: "settings.miv.preset.full_speed_mtp.title",
                   defaultValue: "全速 MTP（256K）")
        case .longContext512K:
            String(localized: "settings.miv.preset.long_512k.title",
                   defaultValue: "512K 长上下文高效（Dynamic YaRN + ActKV-Lite + 路线A+B）")
        case .extreme1MKvMem:
            String(localized: "settings.miv.preset.extreme_1m_kvmem.title",
                   defaultValue: "1M 极限上下文（Dynamic YaRN + KVMem + ActKV-Lite）")
        case .strictNativeLossless:
            String(localized: "settings.miv.preset.strict_native_lossless.title",
                   defaultValue: "严格原生无损（全关 / BF16）")
        }
    }

    var chipTitle: String {
        switch self {
        case .fullSpeedDFlash2:
            String(localized: "settings.miv.preset.chip.full_speed_dflash2",
                   defaultValue: "全速 DFlash2 (256K)")
        case .fullSpeedMTP:
            String(localized: "settings.miv.preset.chip.full_speed_mtp",
                   defaultValue: "全速 MTP (256K)")
        case .longContext512K:
            String(localized: "settings.miv.preset.chip.long_512k",
                   defaultValue: "512K 长上下文")
        case .extreme1MKvMem:
            String(localized: "settings.miv.preset.chip.extreme_1m_kvmem",
                   defaultValue: "1M 极限上下文")
        case .strictNativeLossless:
            String(localized: "settings.miv.preset.chip.strict_native_lossless",
                   defaultValue: "严格原生无损 (BF16)")
        }
    }

    func previewEngine(preferredDraftDir: String? = nil,
                       nativeContextTokens: Int? = nil,
                       hasEmbeddedMTP: Bool = false) -> [String: String] {
        var eng: [String: String] = [:]
        apply(to: &eng,
              inherited: [:],
              preferredDraftDir: preferredDraftDir,
              nativeContextTokens: nativeContextTokens,
              hasEmbeddedMTP: hasEmbeddedMTP)
        return eng
    }

    var subtitle: String {
        switch self {
        case .fullSpeedDFlash2:
            String(localized: "settings.miv.preset.full_speed_dflash2.sub",
                   defaultValue: "256K · 全速预填（路线A+B）· Affine4 KV · DFlash2（D=7，自动匹配草稿），KVMem / ActKV-Lite / YaRN 默认关闭可按需开启。")
        case .fullSpeedMTP:
            String(localized: "settings.miv.preset.full_speed_mtp.sub",
                   defaultValue: "256K · 全速预填（路线A+B）· Affine4 KV · 内置 MTP（自适应深度，无需外部草稿），KVMem / ActKV-Lite / YaRN 默认关闭可按需开启。")
        case .longContext512K:
            String(localized: "settings.miv.preset.long_512k.sub",
                   defaultValue: "512K Dynamic YaRN + ActKV-Lite（16K 预算 / 2K 尾窗）+ 路线 A+B，兼顾超长上下文与吞吐。")
        case .extreme1MKvMem:
            String(localized: "settings.miv.preset.extreme_1m_kvmem.sub",
                   defaultValue: "1M Dynamic YaRN + KVMem 自动 (共享 SSD 池) NVMe 冷归档 + ActKV-Lite 16K 预算 + 路线 A+B。")
        case .strictNativeLossless:
            String(localized: "settings.miv.preset.strict_native_lossless.sub",
                   defaultValue: "BF16 KV + BF16 精确预填，关闭 YaRN、页级淘汰、稀疏与 ANE。")
        }
    }

    /// Checks whether a candidate `draft_dir` belongs to a compatible model family
    /// so cross-family drafts (e.g. `Qwen3.8-27B` onto `Flash-Next`) are rejected.
    static func isDraftDirectoryCompatible(forModelName modelName: String,
                                           draftDirectory: String) -> Bool {
        let targetFamily = MIVPresetModelFamily.detect(modelID: modelName)
        let draftFamily = MIVPresetModelFamily.detect(modelID: "", directory: draftDirectory)
        if targetFamily != .generic && draftFamily != .generic && targetFamily != draftFamily {
            return false
        }
        return true
    }

    /// Picks the best companion DFlash2 draft directory when `draft_dir` is empty.
    /// Requires matching model family and ranks draft format by target family:
    /// - Qwen4-35B-A3B: Q8 > BF16 > MIVFP4, preferring `v1` over `v2` in single-draft fallback
    /// - Qwen3.8-Flash-Next: Q8 > BF16 > MIVFP4
    /// - Qwen3.8-27B & generic: MIVFP4 > Q8 > BF16
    static func preferredDraftDirectory(forModelName modelName: String,
                                        candidates: [(name: String, directory: String)]) -> String? {
        guard !candidates.isEmpty else { return nil }
        let baseLower = modelName.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let baseTokens = baseLower.split(separator: "-").prefix(2)
        let targetFamily = MIVPresetModelFamily.detect(modelID: modelName)
        let prefersQ8First = (targetFamily == .qwen4_35b_a3b || targetFamily == .qwen38_flash_next)

        func rank(_ item: (name: String, directory: String)) -> (family: Int, format: Int, version: Int, prefix: Int) {
            let nameLower = item.name.lowercased()
            let dirLower = URL(fileURLWithPath: item.directory).lastPathComponent.lowercased()
            let candFamily = MIVPresetModelFamily.detect(modelID: item.name, directory: item.directory)
            let prefixHit = !baseLower.isEmpty && (nameLower.hasPrefix(baseLower) || dirLower.hasPrefix(baseLower))
            let family: Int
            if targetFamily != .generic {
                family = (candFamily == targetFamily) ? 2 : 0
            } else if candFamily != .generic {
                family = 0
            } else if prefixHit {
                family = 2
            } else if !baseTokens.isEmpty && baseTokens.allSatisfy({ nameLower.contains($0) || dirLower.contains($0) }) {
                family = 1
            } else {
                family = 0
            }

            func formatScore(_ text: String) -> Int {
                if let r = text.range(of: "dflash") {
                    let tail = String(text[r.upperBound...])
                    if prefersQ8First {
                        if tail.contains("q8") { return 3 }
                        if tail.contains("mivfp4") { return 1 }
                        return 2 // BF16 (e.g. -DFlash2)
                    } else {
                        if tail.contains("mivfp4") { return 3 }
                        if tail.contains("q8") { return 2 }
                        return 1 // BF16 (e.g. -DFlash2)
                    }
                }
                if targetFamily == .muse_glimmer_15_30b && text.contains("assistant") {
                    return 1 // Official Meta BF16 assistant draft
                }
                return 0
            }
            func isV2(_ text: String) -> Bool {
                if text.contains("thinkdistill") { return true }
                guard let r = text.range(of: "dflash") else { return false }
                let tail = String(text[r.upperBound...])
                return tail.contains("-v2") || tail.contains("_v2") || tail.hasSuffix("v2")
            }
            func isV1(_ text: String) -> Bool {
                guard let r = text.range(of: "dflash") else { return false }
                let tail = String(text[r.upperBound...])
                return tail.contains("-v1") || tail.contains("_v1") || tail.hasSuffix("v1")
            }
            func versionScore(_ text: String) -> Int {
                if targetFamily == .qwen4_35b_a3b {
                    // Single-draft fallback defaults to v1 (code/no-think/T=0/B>=2).
                    if isV2(text) { return 0 }
                    if isV1(text) { return 2 }
                    return 1
                }
                if isV2(text) { return 1 }
                return 0
            }
            let format = max(formatScore(nameLower), formatScore(dirLower))
            let version = (targetFamily == .qwen4_35b_a3b)
                ? ((isV2(nameLower) || isV2(dirLower)) ? 0 : ((isV1(nameLower) || isV1(dirLower)) ? 2 : 1))
                : max(versionScore(nameLower), versionScore(dirLower))
            return (family, format, version, prefixHit ? 1 : 0)
        }

        let ranked = candidates
            .map { (item: $0, score: rank($0)) }
            .filter { $0.score.family > 0 && $0.score.format > 0 }
            .sorted { lhs, rhs in
                if lhs.score.family != rhs.score.family { return lhs.score.family > rhs.score.family }
                if lhs.score.format != rhs.score.format { return lhs.score.format > rhs.score.format }
                if lhs.score.version != rhs.score.version { return lhs.score.version > rhs.score.version }
                if lhs.score.prefix != rhs.score.prefix { return lhs.score.prefix > rhs.score.prefix }
                return lhs.item.name.localizedStandardCompare(rhs.item.name) == .orderedAscending
            }
        return ranked.first?.item.directory
    }

    /// Discovers `(v1, v2)` companion draft directories for `Qwen4-35B-A3B`.
    static func preferredQwen4DraftDirectories(
        forModelName modelName: String,
        candidates: [(name: String, directory: String)]
    ) -> (v1: String?, v2: String?) {
        guard !candidates.isEmpty,
              MIVPresetModelFamily.detect(modelID: modelName) == .qwen4_35b_a3b else {
            return (nil, nil)
        }
        func isV2(_ item: (name: String, directory: String)) -> Bool {
            for text in [item.name.lowercased(), URL(fileURLWithPath: item.directory).lastPathComponent.lowercased()] {
                if text.contains("thinkdistill") { return true }
                if let r = text.range(of: "dflash") {
                    let tail = String(text[r.upperBound...])
                    if tail.contains("-v2") || tail.contains("_v2") || tail.hasSuffix("v2") {
                        return true
                    }
                }
            }
            return false
        }
        func isV1Explicit(_ item: (name: String, directory: String)) -> Bool {
            for text in [item.name.lowercased(), URL(fileURLWithPath: item.directory).lastPathComponent.lowercased()] {
                if let r = text.range(of: "dflash") {
                    let tail = String(text[r.upperBound...])
                    if tail.contains("-v1") || tail.contains("_v1") || tail.hasSuffix("v1") {
                        return true
                    }
                }
            }
            return false
        }
        func formatScore(_ item: (name: String, directory: String)) -> Int {
            var best = 0
            for text in [item.name.lowercased(), URL(fileURLWithPath: item.directory).lastPathComponent.lowercased()] {
                guard let r = text.range(of: "dflash") else { continue }
                let tail = String(text[r.upperBound...])
                if tail.contains("q8") { best = max(best, 3) }
                else if tail.contains("mivfp4") { best = max(best, 1) }
                else { best = max(best, 2) }
            }
            return best
        }
        let matching = candidates.filter {
            MIVPresetModelFamily.detect(modelID: $0.name, directory: $0.directory) == .qwen4_35b_a3b &&
                formatScore($0) > 0
        }
        let v2Picked = matching
            .filter { isV2($0) }
            .sorted { lhs, rhs in
                let lf = formatScore(lhs), rf = formatScore(rhs)
                if lf != rf { return lf > rf }
                return lhs.name.localizedStandardCompare(rhs.name) == .orderedAscending
            }
            .first?.directory
        let v1Picked = matching
            .filter { !isV2($0) && $0.directory != v2Picked }
            .sorted { lhs, rhs in
                let lf = formatScore(lhs), rf = formatScore(rhs)
                if lf != rf { return lf > rf }
                let lv = isV1Explicit(lhs) ? 1 : 0
                let rv = isV1Explicit(rhs) ? 1 : 0
                if lv != rv { return lv > rv }
                return lhs.name.localizedStandardCompare(rhs.name) == .orderedAscending
            }
            .first?.directory
        return (v1Picked, v2Picked)
    }

    func apply(to engine: inout [String: String],
               inherited: [String: String] = [:],
               preferredDraftDir: String? = nil,
               nativeContextTokens: Int? = nil,
               hasEmbeddedMTP: Bool = false,
               modelName: String? = nil) {
        let resolvedNativeCtx = (nativeContextTokens ?? 0) > 0 ? nativeContextTokens! : 262_144

        func purgeIncompatibleDraftDirIfNeeded() {
            guard let modelName, !modelName.isEmpty,
                  let existing = engine["draft_dir"]?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !existing.isEmpty,
                  !Self.isDraftDirectoryCompatible(forModelName: modelName, draftDirectory: existing) else {
                return
            }
            engine.removeValue(forKey: "draft_dir")
        }

        func applyLongContextSpecDefaults() {
            let explicitSpec = engine[MIVSpecBackend.key]?.trimmingCharacters(in: .whitespacesAndNewlines)
            let inheritedSpec = inherited[MIVSpecBackend.key]?.trimmingCharacters(in: .whitespacesAndNewlines)
            let existingSpec = (explicitSpec?.isEmpty == false ? explicitSpec : nil)
                ?? (inheritedSpec?.isEmpty == false ? inheritedSpec : nil)
            if existingSpec == MIVSpecBackend.mtp.rawValue {
                engine.removeValue(forKey: "draft_dir")
                engine.removeValue(forKey: "draft_artifact")
                if let curDepth = engine["draft_tokens"].flatMap(Int.init), curDepth > 5 {
                    engine["draft_tokens"] = "0"
                }
                return
            }
            if existingSpec == MIVSpecBackend.dflash2.rawValue {
                purgeIncompatibleDraftDirIfNeeded()
                engine.removeValue(forKey: "mtp_artifact")
                return
            }
            if hasEmbeddedMTP {
                engine.removeValue(forKey: "draft_dir")
                engine.removeValue(forKey: "draft_artifact")
                engine[MIVSpecBackend.key] = MIVSpecBackend.mtp.rawValue
                engine["draft_tokens"] = "0"
            } else if let preferredDraftDir,
                      !preferredDraftDir.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                purgeIncompatibleDraftDirIfNeeded()
                engine.removeValue(forKey: "mtp_artifact")
                engine[MIVSpecBackend.key] = MIVSpecBackend.dflash2.rawValue
                engine["draft_tokens"] = "7"
                engine["draft_dir"] = preferredDraftDir
            } else {
                engine.removeValue(forKey: MIVSpecBackend.key)
                engine.removeValue(forKey: "draft_tokens")
                engine.removeValue(forKey: "draft_dir")
                engine.removeValue(forKey: "draft_artifact")
                engine.removeValue(forKey: "mtp_artifact")
            }
        }

        switch self {
        case .fullSpeedDFlash2:
            clearPresetTransientKVRopeKeys(in: &engine)
            purgeIncompatibleDraftDirIfNeeded()
            engine.removeValue(forKey: "mtp_artifact")
            engine["max_context"] = String(resolvedNativeCtx)
            if let modelName, MIVPresetModelFamily.detect(modelID: modelName) == .muse_glimmer_15_30b {
                engine["kv_dtype"] = "bf16"
                engine["prefill_linear_mode"] = "w4a8"
                engine["prefill_attention_mode"] = "exact_nax"
                engine["prefill_sparse_minference"] = "false"
                engine[MIVANEMode.key] = MIVANEMode.off.rawValue
                engine[MIVKVAccelMode.key] = MIVKVAccelMode.off.rawValue
                engine[MIVRopeScalingMode.key] = MIVRopeScalingMode.off.rawValue
                engine["rope_yarn_factor"] = "0"
                engine[MIVSpecBackend.key] = MIVSpecBackend.dflash2.rawValue
                engine["draft_tokens"] = "0"
            } else {
                engine["kv_dtype"] = "affine4_g128"
                engine[MIVKVAccelMode.key] = MIVKVAccelMode.off.rawValue
                engine[MIVRopeScalingMode.key] = MIVRopeScalingMode.off.rawValue
                engine["rope_yarn_factor"] = "0"
                MIVPrefillQuickMode.fullSpeed.apply(to: &engine, inherited: inherited)
                engine[MIVSpecBackend.key] = MIVSpecBackend.dflash2.rawValue
                engine["draft_tokens"] = "7"
            }
            let hasDraftDir = !(engine["draft_dir"]?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
                || !(inherited["draft_dir"]?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
            let hasDraftArtifact = !(engine["draft_artifact"]?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
                || !(inherited["draft_artifact"]?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
            if !hasDraftDir && !hasDraftArtifact, let preferredDraftDir, !preferredDraftDir.isEmpty {
                engine["draft_dir"] = preferredDraftDir
            }
        case .fullSpeedMTP:
            clearPresetTransientKVRopeKeys(in: &engine)
            engine.removeValue(forKey: "draft_dir")
            engine.removeValue(forKey: "draft_artifact")
            engine["max_context"] = String(resolvedNativeCtx)
            engine["kv_dtype"] = "affine4_g128"
            engine[MIVKVAccelMode.key] = MIVKVAccelMode.off.rawValue
            engine[MIVRopeScalingMode.key] = MIVRopeScalingMode.off.rawValue
            engine["rope_yarn_factor"] = "0"
            MIVPrefillQuickMode.fullSpeed.apply(to: &engine, inherited: inherited)
            engine[MIVSpecBackend.key] = MIVSpecBackend.mtp.rawValue
            engine["draft_tokens"] = "0"
        case .longContext512K:
            clearPresetTransientKVRopeKeys(in: &engine)
            MIVContextExtensionPreset.dynamic512K.apply(to: &engine)
            engine["kv_dtype"] = "affine4_g128"
            MIVPrefillQuickMode.fullSpeed.apply(to: &engine, inherited: inherited)
            applyLongContextSpecDefaults()
        case .extreme1MKvMem:
            clearPresetTransientKVRopeKeys(in: &engine)
            MIVContextExtensionPreset.dynamic1MKvMem.apply(to: &engine)
            engine["kv_dtype"] = "affine4_g128"
            MIVPrefillQuickMode.fullSpeed.apply(to: &engine, inherited: inherited)
            applyLongContextSpecDefaults()
        case .strictNativeLossless:
            clearPresetTransientKVRopeKeys(in: &engine)
            engine.removeValue(forKey: "draft_tokens")
            engine.removeValue(forKey: "draft_dir")
            engine.removeValue(forKey: "draft_artifact")
            engine.removeValue(forKey: "mtp_artifact")
            engine["max_context"] = String(resolvedNativeCtx)
            engine[MIVSpecBackend.key] = MIVSpecBackend.none.rawValue
            engine["kv_dtype"] = "bf16"
            engine[MIVKVAccelMode.key] = MIVKVAccelMode.off.rawValue
            engine[MIVRopeScalingMode.key] = MIVRopeScalingMode.off.rawValue
            engine["rope_yarn_factor"] = "0"
            MIVPrefillPreset.nativeOff.apply(to: &engine)
        }
    }

    static func matchingHero(engine: [String: String],
                             inherited: [String: String] = [:],
                             nativeContextTokens: Int? = nil) -> MIVModelPreset? {
        func val(_ key: String) -> String? {
            if let explicit = engine[key]?.trimmingCharacters(in: .whitespacesAndNewlines), !explicit.isEmpty {
                return explicit
            }
            if let base = inherited[key]?.trimmingCharacters(in: .whitespacesAndNewlines), !base.isEmpty {
                return base
            }
            return nil
        }
        let expectedCtx = String((nativeContextTokens ?? 0) > 0 ? nativeContextTokens! : 262_144)
        guard val("max_context") == expectedCtx,
              val("kv_dtype") == "affine4_g128",
              (val(MIVKVAccelMode.key) ?? MIVKVAccelMode.off.rawValue) == MIVKVAccelMode.off.rawValue,
              (val(MIVRopeScalingMode.key) ?? MIVRopeScalingMode.off.rawValue) == MIVRopeScalingMode.off.rawValue,
              MIVPrefillQuickMode.matching(engine: engine, inherited: inherited) == .fullSpeed else {
            return nil
        }
        switch val(MIVSpecBackend.key) {
        case MIVSpecBackend.dflash2.rawValue: return .fullSpeedDFlash2
        case MIVSpecBackend.mtp.rawValue:
            let depth = val("draft_tokens")
            guard depth == nil || depth == "0" || depth == "4" || depth == "5" else { return nil }
            return .fullSpeedMTP
        default: return nil
        }
    }
}

/// Explicit model family table for per-model static presets (zero dynamic context arithmetic).
enum MIVPresetModelFamily: String, CaseIterable, Equatable, Sendable {
    case qwen4_35b_a3b
    case qwen38_flash_next
    case qwen38_27b
    case muse_glimmer_15_30b
    case generic

    static func detect(modelID: String, directory: String = "") -> Self {
        let dirBase = URL(fileURLWithPath: directory).lastPathComponent
        let probe = (modelID + " " + dirBase).lowercased()
        if probe.contains("qwen4-35b") || probe.contains("qwen4_35b") {
            return .qwen4_35b_a3b
        }
        if probe.contains("flash-next") || probe.contains("flash_next") {
            return .qwen38_flash_next
        }
        if probe.contains("qwen3.8-27b") || probe.contains("qwen3_8-27b") || probe.contains("qwen3.8_27b") {
            return .qwen38_27b
        }
        if probe.contains("muse-glimmer") || probe.contains("muse_glimmer") || probe.contains("museglimmer") {
            return .muse_glimmer_15_30b
        }
        return .generic
    }
}

/// Static, explicit built-in preset descriptor scoped to a `MIVPresetModelFamily`.
struct MIVBuiltInPreset: Identifiable, Equatable, Sendable {
    let id: String
    let chipTitle: String
    let subtitle: String
    let staticEngine: [String: String]
    let clearsConcurrency: Bool

    init(id: String,
         chipTitle: String,
         subtitle: String,
         staticEngine: [String: String],
         clearsConcurrency: Bool = false) {
        self.id = id
        self.chipTitle = chipTitle
        self.subtitle = subtitle
        self.staticEngine = staticEngine
        self.clearsConcurrency = clearsConcurrency
    }

    func apply(to engine: inout [String: String],
               inherited: [String: String] = [:],
               preferredDraftDir: String? = nil,
               modelName: String? = nil) {
        clearPresetTransientKVRopeKeys(in: &engine)
        if clearsConcurrency {
            engine.removeValue(forKey: "max_concurrency")
        }
        let targetSpec = staticEngine[MIVSpecBackend.key]
        if targetSpec != MIVSpecBackend.dflash2.rawValue {
            engine.removeValue(forKey: "draft_dir")
            engine.removeValue(forKey: "draft_artifact")
        }
        if targetSpec != MIVSpecBackend.mtp.rawValue {
            engine.removeValue(forKey: "mtp_artifact")
        }
        if targetSpec == MIVSpecBackend.none.rawValue {
            engine.removeValue(forKey: "draft_tokens")
        }
        for (k, v) in staticEngine {
            engine[k] = v
        }
        if targetSpec == MIVSpecBackend.dflash2.rawValue {
            if let modelName, !modelName.isEmpty,
               let existingDraftDir = engine["draft_dir"]?.trimmingCharacters(in: .whitespacesAndNewlines),
               !existingDraftDir.isEmpty,
               !MIVModelPreset.isDraftDirectoryCompatible(forModelName: modelName, draftDirectory: existingDraftDir) {
                engine.removeValue(forKey: "draft_dir")
            }
            let hasDraftDir = !(engine["draft_dir"]?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
                || !(inherited["draft_dir"]?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
            let hasDraftArtifact = !(engine["draft_artifact"]?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
                || !(inherited["draft_artifact"]?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
            if !hasDraftDir && !hasDraftArtifact, let preferredDraftDir, !preferredDraftDir.isEmpty {
                engine["draft_dir"] = preferredDraftDir
            }
        }
    }

    func previewEngine(preferredDraftDir: String? = nil) -> [String: String] {
        var eng: [String: String] = [:]
        apply(to: &eng, inherited: [:], preferredDraftDir: preferredDraftDir)
        return eng
    }

    static func presets(for family: MIVPresetModelFamily,
                        preferredDraftDir: String? = nil,
                        hasEmbeddedMTP: Bool = false) -> [MIVBuiltInPreset] {
        let baseFullSpeedPrefill: [String: String] = [
            "prefill_linear_mode": "w4a8",
            "prefill_attention_mode": "sage2",
            "prefill_sparse_minference": "true",
            MIVANEMode.key: MIVANEMode.off.rawValue
        ]
        func merged(_ dicts: [String: String]...) -> [String: String] {
            var out: [String: String] = [:]
            for d in dicts {
                for (k, v) in d { out[k] = v }
            }
            return out
        }

        switch family {
        case .qwen4_35b_a3b:
            let common1M: [String: String] = [
                "max_context": "1048576",
                "kv_dtype": "affine4_g128",
                MIVRopeScalingMode.key: MIVRopeScalingMode.off.rawValue,
                "rope_yarn_factor": "0",
                "ple_residency": "auto"
            ]
            return [
                MIVBuiltInPreset(
                    id: "qwen4_35b_dflash2_1m",
                    chipTitle: "全速 DFlash2 (原生 1M)",
                    subtitle: "原生 1M 上下文 · DFlash2 (D=7) · Affine4 KV · GPU 全速预填。提示：单槽 1M KV 仅约 5.5 GiB；多模型同驻可在「MIV 核心」将 Engram 切为 SSD 按需读取。",
                    staticEngine: merged(common1M, baseFullSpeedPrefill, [
                        MIVKVAccelMode.key: MIVKVAccelMode.off.rawValue,
                        MIVSpecBackend.key: MIVSpecBackend.dflash2.rawValue,
                        "draft_tokens": "7"
                    ])
                ),
                MIVBuiltInPreset(
                    id: "qwen4_35b_mtp_1m",
                    chipTitle: "全速 MTP (原生 1M)",
                    subtitle: "原生 1M 上下文 · 内置 MTP 自适应深度（免外部草稿模型）· Affine4 KV · GPU 全速预填。",
                    staticEngine: merged(common1M, baseFullSpeedPrefill, [
                        MIVKVAccelMode.key: MIVKVAccelMode.off.rawValue,
                        MIVSpecBackend.key: MIVSpecBackend.mtp.rawValue,
                        "draft_tokens": "0"
                    ])
                ),
                MIVBuiltInPreset(
                    id: "qwen4_35b_dflash2_1m_kvmem",
                    chipTitle: "全速 DFlash2 + KVMem (原生 1M)",
                    subtitle: "原生 1M · DFlash2 (D=7) + KVMem 自动配额 (共享 SSD 池) 会话冷归档（默认不开 ActKV，保持 100% 原生 QSA 精度）。提示：≤96 GiB 小内存机器可在「KV 加速」手动切换为 KVMem + ActKV-Lite。",
                    staticEngine: merged(common1M, baseFullSpeedPrefill, [
                        MIVKVAccelMode.key: MIVKVAccelMode.kvmem.rawValue,
                        "rolling_prefix_cache": "true",
                        "kvmem_disk_gb": "-1",
                        MIVSpecBackend.key: MIVSpecBackend.dflash2.rawValue,
                        "draft_tokens": "7"
                    ])
                )
            ]

        case .qwen38_flash_next:
            let common256K: [String: String] = [
                "max_context": "262144",
                "kv_dtype": "affine4_g128",
                MIVKVAccelMode.key: MIVKVAccelMode.off.rawValue,
                MIVRopeScalingMode.key: MIVRopeScalingMode.off.rawValue,
                "rope_yarn_factor": "0",
                "ple_residency": "auto"
            ]
            return [
                MIVBuiltInPreset(
                    id: "flash_next_dflash2_256k",
                    chipTitle: "全速 DFlash2 (256K)",
                    subtitle: "原生 256K · DFlash2 (D=7) · GPU 全速预填。提示：权重约 109 GiB，≤128 GiB 或多模型同驻建议将 Engram 设为 SSD 按需读取。",
                    staticEngine: merged(common256K, baseFullSpeedPrefill, [
                        MIVSpecBackend.key: MIVSpecBackend.dflash2.rawValue,
                        "draft_tokens": "7"
                    ]),
                    clearsConcurrency: true
                ),
                MIVBuiltInPreset(
                    id: "flash_next_mtp_256k",
                    chipTitle: "全速 MTP (256K)",
                    subtitle: "原生 256K · 内置 MTP 自适应深度 · GPU 全速预填。",
                    staticEngine: merged(common256K, baseFullSpeedPrefill, [
                        MIVSpecBackend.key: MIVSpecBackend.mtp.rawValue,
                        "draft_tokens": "0"
                    ]),
                    clearsConcurrency: true
                ),
                MIVBuiltInPreset(
                    id: "flash_next_dflash2_1m_kvmem",
                    chipTitle: "1M 扩展 DFlash2 + KVMem",
                    subtitle: "Dynamic YaRN 自动分档扩至 1M（≤256K 1x / ≤512K 2x / ≤1M 4x）· 并发收敛为 2 防顶满 UMA · DFlash2 + KVMem 自动配额 (共享 SSD 池)。提示：内存吃紧可手动改为 KVMem + ActKV-Lite 并将 Engram 设为 SSD。",
                    staticEngine: merged(baseFullSpeedPrefill, [
                        "max_context": "1048576",
                        "max_concurrency": "2",
                        "kv_dtype": "affine4_g128",
                        MIVRopeScalingMode.key: MIVRopeScalingMode.dynamicYarn.rawValue,
                        "rope_yarn_factor": "0",
                        MIVKVAccelMode.key: MIVKVAccelMode.kvmem.rawValue,
                        "rolling_prefix_cache": "true",
                        "kvmem_disk_gb": "-1",
                        "ple_residency": "auto",
                        MIVSpecBackend.key: MIVSpecBackend.dflash2.rawValue,
                        "draft_tokens": "7"
                    ])
                )
            ]

        case .muse_glimmer_15_30b:
            let museFullSpeedPrefill: [String: String] = [
                "prefill_linear_mode": "w4a8",
                "prefill_attention_mode": "exact_nax",
                "prefill_sparse_minference": "false",
                MIVANEMode.key: MIVANEMode.off.rawValue
            ]
            return [
                MIVBuiltInPreset(
                    id: "muse_glimmer_15_30b_dflash2_256k",
                    chipTitle: "全速 DFlash2 (256K)",
                    subtitle: "原生 256K · DFlash2 (原生 b=16 自动 K=15 Tree16 + B=4 微树) · 混合精度 KV (39L SWA BF16 + 13L Global Affine4) · W4A8 + Exact NAX 预填。",
                    staticEngine: merged(museFullSpeedPrefill, [
                        "max_context": "262144",
                        "kv_dtype": "bf16",
                        MIVKVAccelMode.key: MIVKVAccelMode.off.rawValue,
                        MIVRopeScalingMode.key: MIVRopeScalingMode.off.rawValue,
                        "rope_yarn_factor": "0",
                        MIVSpecBackend.key: MIVSpecBackend.dflash2.rawValue,
                        "draft_tokens": "0"
                    ])
                ),
                MIVBuiltInPreset(
                    id: "muse_glimmer_15_30b_dflash2_1m_kvmem",
                    chipTitle: "原生 1M DFlash2 + KVMem",
                    subtitle: "原生 1M 上下文（13L Global NoPE 无需 YaRN）· DFlash2 (原生 b=16 自动) · 混合精度 KV · KVMem 自动配额 (共享 SSD 池) 会话冷归档。",
                    staticEngine: merged(museFullSpeedPrefill, [
                        "max_context": "1048576",
                        "kv_dtype": "bf16",
                        MIVKVAccelMode.key: MIVKVAccelMode.kvmem.rawValue,
                        "rolling_prefix_cache": "true",
                        "kvmem_disk_gb": "-1",
                        MIVRopeScalingMode.key: MIVRopeScalingMode.off.rawValue,
                        "rope_yarn_factor": "0",
                        MIVSpecBackend.key: MIVSpecBackend.dflash2.rawValue,
                        "draft_tokens": "0"
                    ])
                ),
                MIVBuiltInPreset(
                    id: "muse_glimmer_15_30b_strict_bf16",
                    chipTitle: "严格原生无损 (BF16)",
                    subtitle: "BF16 KV + BF16 精确预填，关闭投机、YaRN 与 KV 加速，用于精度基线对拍。",
                    staticEngine: [
                        "max_context": "262144",
                        MIVSpecBackend.key: MIVSpecBackend.none.rawValue,
                        "kv_dtype": "bf16",
                        MIVKVAccelMode.key: MIVKVAccelMode.off.rawValue,
                        MIVRopeScalingMode.key: MIVRopeScalingMode.off.rawValue,
                        "rope_yarn_factor": "0",
                        "prefill_linear_mode": "bf16",
                        "prefill_attention_mode": "exact_nax",
                        "prefill_sparse_minference": "false",
                        MIVANEMode.key: MIVANEMode.off.rawValue
                    ]
                )
            ]

        case .qwen38_27b, .generic:
            let hasCompanionDraft = !(preferredDraftDir?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
            let longSpec: [String: String]
            if hasCompanionDraft || !hasEmbeddedMTP {
                longSpec = [
                    MIVSpecBackend.key: MIVSpecBackend.dflash2.rawValue,
                    "draft_tokens": "7"
                ]
            } else {
                longSpec = [
                    MIVSpecBackend.key: MIVSpecBackend.mtp.rawValue,
                    "draft_tokens": "0"
                ]
            }
            let prefix = family == .qwen38_27b ? "qwen38_27b" : "generic"
            let longTitle = (longSpec[MIVSpecBackend.key] == MIVSpecBackend.mtp.rawValue)
                ? "1M 扩展 MTP + KVMem"
                : "1M 扩展 DFlash2 + KVMem"
            return [
                MIVBuiltInPreset(
                    id: "\(prefix)_dflash2_256k",
                    chipTitle: "全速 DFlash2 (256K)",
                    subtitle: "原生 256K · DFlash2 (D=7) · Affine4 KV · GPU 全速预填。",
                    staticEngine: merged(baseFullSpeedPrefill, [
                        "max_context": "262144",
                        "kv_dtype": "affine4_g128",
                        MIVKVAccelMode.key: MIVKVAccelMode.off.rawValue,
                        MIVRopeScalingMode.key: MIVRopeScalingMode.off.rawValue,
                        "rope_yarn_factor": "0",
                        MIVSpecBackend.key: MIVSpecBackend.dflash2.rawValue,
                        "draft_tokens": "7"
                    ])
                ),
                MIVBuiltInPreset(
                    id: "\(prefix)_mtp_256k",
                    chipTitle: "全速 MTP (256K)",
                    subtitle: "原生 256K · 内置 MTP 自适应深度 · Affine4 KV · GPU 全速预填。",
                    staticEngine: merged(baseFullSpeedPrefill, [
                        "max_context": "262144",
                        "kv_dtype": "affine4_g128",
                        MIVKVAccelMode.key: MIVKVAccelMode.off.rawValue,
                        MIVRopeScalingMode.key: MIVRopeScalingMode.off.rawValue,
                        "rope_yarn_factor": "0",
                        MIVSpecBackend.key: MIVSpecBackend.mtp.rawValue,
                        "draft_tokens": "0"
                    ])
                ),
                MIVBuiltInPreset(
                    id: "\(prefix)_1m_kvmem",
                    chipTitle: longTitle,
                    subtitle: "Dynamic YaRN 自动分档扩至 1M + KVMem 自动配额 (共享 SSD 池) 冷归档（默认不开 ActKV）。提示：小内存机器或需降低超长稠密上下文解码带宽时，可在「KV 加速」手动切换为 KVMem + ActKV-Lite。",
                    staticEngine: merged(baseFullSpeedPrefill, longSpec, [
                        "max_context": "1048576",
                        "kv_dtype": "affine4_g128",
                        MIVRopeScalingMode.key: MIVRopeScalingMode.dynamicYarn.rawValue,
                        "rope_yarn_factor": "0",
                        MIVKVAccelMode.key: MIVKVAccelMode.kvmem.rawValue,
                        "rolling_prefix_cache": "true",
                        "kvmem_disk_gb": "-1"
                    ])
                ),
                MIVBuiltInPreset(
                    id: "\(prefix)_strict_bf16",
                    chipTitle: "严格原生无损 (BF16)",
                    subtitle: "BF16 KV + BF16 精确预填，关闭投机、YaRN、KV 加速与稀疏，用于精度基线对拍。",
                    staticEngine: [
                        "max_context": "262144",
                        MIVSpecBackend.key: MIVSpecBackend.none.rawValue,
                        "kv_dtype": "bf16",
                        MIVKVAccelMode.key: MIVKVAccelMode.off.rawValue,
                        MIVRopeScalingMode.key: MIVRopeScalingMode.off.rawValue,
                        "rope_yarn_factor": "0",
                        "prefill_linear_mode": "bf16",
                        "prefill_attention_mode": "exact_nax",
                        "prefill_sparse_minference": "false",
                        MIVANEMode.key: MIVANEMode.off.rawValue
                    ]
                )
            ]
        }
    }

    static func lookup(id: String,
                       family: MIVPresetModelFamily,
                       preferredDraftDir: String? = nil,
                       hasEmbeddedMTP: Bool = false) -> MIVBuiltInPreset? {
        let current = presets(for: family, preferredDraftDir: preferredDraftDir, hasEmbeddedMTP: hasEmbeddedMTP)
        if let hit = current.first(where: { $0.id == id }) {
            return hit
        }
        for other in MIVPresetModelFamily.allCases where other != family {
            if let hit = presets(for: other, preferredDraftDir: preferredDraftDir, hasEmbeddedMTP: hasEmbeddedMTP)
                .first(where: { $0.id == id }) {
                return hit
            }
        }
        return nil
    }
}

/// Static per-model context quick buttons shown in the KV & Prefill Acceleration subpage.
struct MIVModelContextQuickOption: Identifiable, Equatable, Sendable {
    let id: String
    let title: String
    let subtitle: String
    let maxContext: Int
    let ropeMode: MIVRopeScalingMode
    let kvMode: MIVKVAccelMode

    func apply(to engine: inout [String: String]) {
        clearPresetTransientKVRopeKeys(in: &engine)
        engine["max_context"] = String(maxContext)
        engine[MIVRopeScalingMode.key] = ropeMode.rawValue
        engine["rope_yarn_factor"] = "0"
        engine[MIVKVAccelMode.key] = kvMode.rawValue
        if kvMode == .kvmem {
            engine["rolling_prefix_cache"] = "true"
            engine["kvmem_disk_gb"] = "-1"
        }
    }

    static func options(for family: MIVPresetModelFamily) -> [MIVModelContextQuickOption] {
        switch family {
        case .qwen4_35b_a3b:
            return [
                MIVModelContextQuickOption(
                    id: "q4_35b_native_1m",
                    title: "原生 1M 无损",
                    subtitle: "上下文 1,048,576 · 关闭 YaRN 与 KV 加速，保持 100% 原生无损精度。",
                    maxContext: 1_048_576,
                    ropeMode: .off,
                    kvMode: .off
                ),
                MIVModelContextQuickOption(
                    id: "q4_35b_native_1m_kvmem",
                    title: "原生 1M + KVMem",
                    subtitle: "上下文 1,048,576 · 关闭 YaRN · 开启 KVMem 自动 (共享 SSD 池) 会话冷归档（小内存可手动改为 KVMem + ActKV-Lite）。",
                    maxContext: 1_048_576,
                    ropeMode: .off,
                    kvMode: .kvmem
                )
            ]
        case .qwen38_flash_next:
            return [
                MIVModelContextQuickOption(
                    id: "fn_native_256k",
                    title: "256K 原生无损",
                    subtitle: "上下文 262,144 · 关闭 YaRN 与 KV 加速，保持 100% 原生无损精度。",
                    maxContext: 262_144,
                    ropeMode: .off,
                    kvMode: .off
                ),
                MIVModelContextQuickOption(
                    id: "fn_yarn_1m_kvmem",
                    title: "1M 动态扩展 + KVMem",
                    subtitle: "上下文 1,048,576 · Dynamic YaRN 自动分档 + KVMem 自动 (共享 SSD 池) 冷归档（小内存可手动改为 KVMem + ActKV-Lite）。",
                    maxContext: 1_048_576,
                    ropeMode: .dynamicYarn,
                    kvMode: .kvmem
                )
            ]
        case .muse_glimmer_15_30b:
            return [
                MIVModelContextQuickOption(
                    id: "muse15_native_256k",
                    title: "256K 原生无损",
                    subtitle: "上下文 262,144 · 关闭 YaRN 与 KV 加速，保持 100% 原生无损精度。",
                    maxContext: 262_144,
                    ropeMode: .off,
                    kvMode: .off
                ),
                MIVModelContextQuickOption(
                    id: "muse15_native_1m",
                    title: "原生 1M 无损",
                    subtitle: "上下文 1,048,576 · 13L Global NoPE 原生 1M 无需 YaRN，关闭 KV 加速保持原生无损。",
                    maxContext: 1_048_576,
                    ropeMode: .off,
                    kvMode: .off
                ),
                MIVModelContextQuickOption(
                    id: "muse15_native_1m_kvmem",
                    title: "原生 1M + KVMem",
                    subtitle: "上下文 1,048,576 · 13L Global NoPE 原生 1M · 开启 KVMem 自动 (共享 SSD 池) 会话冷归档。",
                    maxContext: 1_048_576,
                    ropeMode: .off,
                    kvMode: .kvmem
                )
            ]
        case .qwen38_27b, .generic:
            return [
                MIVModelContextQuickOption(
                    id: "gen_native_256k",
                    title: "256K 原生无损",
                    subtitle: "上下文 262,144 · 关闭 YaRN 与 KV 加速，保持 100% 原生无损精度。",
                    maxContext: 262_144,
                    ropeMode: .off,
                    kvMode: .off
                ),
                MIVModelContextQuickOption(
                    id: "gen_yarn_512k",
                    title: "512K 动态扩展",
                    subtitle: "上下文 524,288 · Dynamic YaRN（≤256K 自动 1.0x 无损）。",
                    maxContext: 524_288,
                    ropeMode: .dynamicYarn,
                    kvMode: .off
                ),
                MIVModelContextQuickOption(
                    id: "gen_yarn_1m_kvmem",
                    title: "1M 动态扩展 + KVMem",
                    subtitle: "上下文 1,048,576 · Dynamic YaRN 自动分档 + KVMem 自动 (共享 SSD 池) 冷归档（小内存可手动改为 KVMem + ActKV-Lite）。",
                    maxContext: 1_048_576,
                    ropeMode: .dynamicYarn,
                    kvMode: .kvmem
                )
            ]
        }
    }
}

enum MIVProfileScope: String, Codable, CaseIterable, Equatable, Hashable, Sendable {
    case preset
    case model
    case global
}

struct MIVActiveProfileRef: Codable, Equatable, Hashable, Sendable {
    var scope: MIVProfileScope
    var id: String
    var name: String
}

struct MIVCustomConfigPreset: Codable, Equatable, Identifiable, Sendable {
    var id: String
    var name: String
    var engine: [String: String]
    var generation: [String: String]
    var updatedAt: Date

    init(id: String = UUID().uuidString,
         name: String,
         engine: [String: String],
         generation: [String: String] = [:],
         updatedAt: Date = Date()) {
        self.id = id
        self.name = name
        self.engine = engine
        self.generation = generation
        self.updatedAt = updatedAt
    }

    func apply(to model: inout MIVLibraryModel) {
        model.engine = engine
        model.generation = generation
    }
}

enum MIVModelPresetStore {
    static let defaultsKey = "mivModelConfigPresets"

    private static func validateAndClean(name: String,
                                         engine: [String: String],
                                         generation: [String: String]) throws -> (name: String, engine: [String: String], generation: [String: String]) {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw CoreFailure(String(localized: "settings.miv.preset.error.empty_name",
                                     defaultValue: "请输入配置预设名称。"))
        }
        var cleanedEngine = engine.filter { !$0.value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
        if cleanedEngine[MIVSpecBackend.key] == "auto" {
            cleanedEngine.removeValue(forKey: MIVSpecBackend.key)
        }
        var cleanedGeneration = generation.filter { !$0.value.isEmpty && $0.key != "temperature" }
        _ = MIVPhaseTemperature.migrateLegacyRoutes(in: &cleanedGeneration)
        for legacyKey in ["artifact", "metallib_dir", "batch_mode", "sampling_contract"] {
            cleanedEngine.removeValue(forKey: legacyKey)
        }
        _ = try ModelField.typed(cleanedEngine, fields: ModelField.engine)
        _ = try ModelField.typed(cleanedGeneration, fields: ModelField.generationAll)
        if let kvErr = MIVKVAccelValidation.warning(engine: cleanedEngine) {
            throw CoreFailure(kvErr)
        }
        return (trimmed, cleanedEngine, cleanedGeneration)
    }

    // MARK: - Global Profiles (Fallback, UserDefaults-backed)

    static func load(from defaults: UserDefaults) -> [MIVCustomConfigPreset] {
        guard let data = defaults.data(forKey: defaultsKey),
              var decoded = try? JSONDecoder().decode([MIVCustomConfigPreset].self, from: data) else {
            return []
        }
        for idx in decoded.indices {
            _ = MIVPhaseTemperature.migrateLegacyRoutes(in: &decoded[idx].generation)
        }
        return decoded.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    private static func persistGlobalProfiles(_ list: [MIVCustomConfigPreset], to defaults: UserDefaults) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(list)
        if defaults.data(forKey: defaultsKey) != data {
            defaults.set(data, forKey: defaultsKey)
        }
    }

    @discardableResult
    static func save(name: String,
                     engine: [String: String],
                     generation: [String: String] = [:],
                     to defaults: UserDefaults) throws -> [MIVCustomConfigPreset] {
        var existing = load(from: defaults)
        _ = try saveModelProfile(name: name, engine: engine, generation: generation, into: &existing)
        try persistGlobalProfiles(existing, to: defaults)
        return existing
    }

    @discardableResult
    static func update(id: String,
                       engine: [String: String],
                       generation: [String: String] = [:],
                       in defaults: UserDefaults) throws -> [MIVCustomConfigPreset] {
        var existing = load(from: defaults)
        _ = try updateModelProfile(id: id, engine: engine, generation: generation, in: &existing)
        try persistGlobalProfiles(existing, to: defaults)
        return existing
    }

    @discardableResult
    static func rename(id: String,
                       to newName: String,
                       in defaults: UserDefaults) throws -> [MIVCustomConfigPreset] {
        var existing = load(from: defaults)
        _ = try renameModelProfile(id: id, to: newName, in: &existing)
        try persistGlobalProfiles(existing, to: defaults)
        return existing
    }

    @discardableResult
    static func delete(id: String, from defaults: UserDefaults) -> [MIVCustomConfigPreset] {
        var remaining = load(from: defaults)
        deleteModelProfile(id: id, from: &remaining)
        try? persistGlobalProfiles(remaining, to: defaults)
        return remaining
    }

    // MARK: - Per-Model Profiles (PRIMARY, stored on MIVLibraryModel.modelProfiles)

    @discardableResult
    static func saveModelProfile(name: String,
                                 engine: [String: String],
                                 generation: [String: String] = [:],
                                 into list: inout [MIVCustomConfigPreset]) throws -> MIVCustomConfigPreset {
        let cleaned = try validateAndClean(name: name, engine: engine, generation: generation)
        let saved: MIVCustomConfigPreset
        if let idx = list.firstIndex(where: { $0.name == cleaned.name }) {
            saved = MIVCustomConfigPreset(id: list[idx].id,
                                          name: cleaned.name,
                                          engine: cleaned.engine,
                                          generation: cleaned.generation)
            list[idx] = saved
        } else {
            saved = MIVCustomConfigPreset(name: cleaned.name,
                                          engine: cleaned.engine,
                                          generation: cleaned.generation)
            list.append(saved)
        }
        list.sort { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
        return saved
    }

    @discardableResult
    static func updateModelProfile(id: String,
                                   engine: [String: String],
                                   generation: [String: String] = [:],
                                   in list: inout [MIVCustomConfigPreset]) throws -> MIVCustomConfigPreset {
        guard let idx = list.firstIndex(where: { $0.id == id }) else {
            throw CoreFailure(String(localized: "settings.miv.preset.error.not_found",
                                     defaultValue: "未找到指定的配置档。"))
        }
        let cleaned = try validateAndClean(name: list[idx].name, engine: engine, generation: generation)
        let updated = MIVCustomConfigPreset(id: list[idx].id,
                                            name: cleaned.name,
                                            engine: cleaned.engine,
                                            generation: cleaned.generation)
        list[idx] = updated
        return updated
    }

    @discardableResult
    static func renameModelProfile(id: String,
                                   to newName: String,
                                   in list: inout [MIVCustomConfigPreset]) throws -> MIVCustomConfigPreset {
        let trimmed = newName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            throw CoreFailure(String(localized: "settings.miv.preset.error.empty_name",
                                     defaultValue: "请输入配置预设名称。"))
        }
        guard let idx = list.firstIndex(where: { $0.id == id }) else {
            throw CoreFailure(String(localized: "settings.miv.preset.error.not_found",
                                     defaultValue: "未找到指定的配置档。"))
        }
        if list.contains(where: { $0.id != id && $0.name.localizedCaseInsensitiveCompare(trimmed) == .orderedSame }) {
            throw CoreFailure(String(localized: "settings.miv.preset.error.duplicate_name",
                                     defaultValue: "已存在同名配置档，请使用其他名称。"))
        }
        var updated = list[idx]
        updated.name = trimmed
        updated.updatedAt = Date()
        list[idx] = updated
        list.sort { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
        return updated
    }

    static func deleteModelProfile(id: String, from list: inout [MIVCustomConfigPreset]) {
        list.removeAll { $0.id == id }
    }
}

enum MIVKVAdvancedSection: String, CaseIterable, Equatable {
    case actkv
    case kvmem
    case rope
    case prefill
}

struct MIVKVAccelValidationIssue: Equatable {
    let message: String
    let section: MIVKVAdvancedSection?
}

enum MIVKVAccelValidation {
    static let defaultReserveTokens = 2048
    static let defaultRopeBetaFast = 32.0
    static let defaultRopeBetaSlow = 1.0

    /// Validates KV acceleration, RoPE scaling, and Prefill settings in `engine`,
    /// returning both the human-readable error message and which collapsed advanced
    /// section owns the offending field (if any).
    static func detailedWarning(
        engine: [String: String],
        inherited: [String: String] = [:],
        sharedSsdPoolTotalGB: Double? = nil,
        sharedSsdPoolEnabled: Bool = true
    ) -> MIVKVAccelValidationIssue? {
        for (fields, section): ([ModelField], MIVKVAdvancedSection?) in [
            (ModelField.kvPrimary, nil),
            (ModelField.kvActKVAdvanced, .actkv),
            (ModelField.kvMemAdvanced, .kvmem),
            (ModelField.kvRope, .rope),
            (ModelField.kvPrefillAdvanced, .prefill)
        ] {
            for field in fields {
                do {
                    _ = try ModelField.typed(engine, fields: [field])
                } catch {
                    return MIVKVAccelValidationIssue(message: error.localizedDescription, section: section)
                }
            }
        }

        func resolved(_ key: String) -> String? {
            if let explicit = engine[key]?.trimmingCharacters(in: .whitespacesAndNewlines), !explicit.isEmpty {
                return explicit
            }
            if let base = inherited[key]?.trimmingCharacters(in: .whitespacesAndNewlines), !base.isEmpty {
                return base
            }
            return nil
        }

        let effectiveMode = resolved(MIVKVAccelMode.key) ?? MIVKVAccelMode.off.rawValue
        if effectiveMode != MIVKVAccelMode.off.rawValue,
           let budgetRaw = resolved("actkv_budget_tokens"),
           let budget = Int(budgetRaw), budget > 0 {
            let reserve = resolved("actkv_reserve_tokens").flatMap(Int.init) ?? defaultReserveTokens
            if reserve >= budget {
                return MIVKVAccelValidationIssue(
                    message: String(localized: "settings.miv.kv_accel.error.reserve_ge_budget",
                                    defaultValue: "启用 KV 加速且活跃预算 B > 0 时，近期保留尾窗 R 必须小于 B。"),
                    section: .actkv
                )
            }
        }

        let betaFast = resolved("rope_yarn_beta_fast").flatMap(Double.init) ?? defaultRopeBetaFast
        let betaSlow = resolved("rope_yarn_beta_slow").flatMap(Double.init) ?? defaultRopeBetaSlow
        if betaFast <= betaSlow {
            return MIVKVAccelValidationIssue(
                message: String(localized: "settings.miv.kv_accel.error.beta_fast_le_slow",
                                defaultValue: "YaRN beta_fast 必须严格大于 beta_slow（默认 32.0 > 1.0）。"),
                section: .rope
            )
        }

        let effectiveRopeMode = resolved(MIVRopeScalingMode.key) ?? MIVRopeScalingMode.off.rawValue
        if effectiveRopeMode == MIVRopeScalingMode.staticYarn.rawValue,
           let factor = resolved("rope_yarn_factor").flatMap(Double.init),
           factor > 0, factor <= 1.0 {
            return MIVKVAccelValidationIssue(
                message: String(localized: "settings.miv.kv_accel.error.static_yarn_factor_le_one",
                                defaultValue: "Static YaRN 显式倍率必须大于 1.0（填 0 表示自动计算）。"),
                section: .rope
            )
        }

        if let rawDisk = resolved("kvmem_disk_gb")?.trimmingCharacters(in: .whitespacesAndNewlines),
           !rawDisk.isEmpty,
           rawDisk.lowercased() != "auto",
           let diskGB = Double(rawDisk),
           diskGB.isFinite,
           abs(diskGB + 1.0) > 1e-9 {
            if !sharedSsdPoolEnabled, diskGB > 0 {
                return MIVKVAccelValidationIssue(
                    message: String(localized: "settings.miv.kv_accel.error.ssd_pool_off",
                                    defaultValue: "全局共享 SSD 缓存池已关闭，不能为单模型设置 > 0 GiB 的 NVMe 冷归档配额。请将该值设为 -1（auto）或 0，或在「性能 → SSD 冷缓存池」中启用缓存池。"),
                    section: .kvmem
                )
            }
            if sharedSsdPoolEnabled, let poolTotal = sharedSsdPoolTotalGB, poolTotal.isFinite, diskGB > poolTotal + 1e-6 {
                let poolText = poolTotal.truncatingRemainder(dividingBy: 1) == 0
                    ? String(format: "%.0f", poolTotal)
                    : String(format: "%.1f", poolTotal)
                let reqText = diskGB.truncatingRemainder(dividingBy: 1) == 0
                    ? String(format: "%.0f", diskGB)
                    : String(format: "%.1f", diskGB)
                return MIVKVAccelValidationIssue(
                    message: "当前模型的 NVMe 归档配额（\(reqText) GiB）超过全局共享 SSD 缓存池上限（\(poolText) GiB）。请调低单模型配额、设为 -1（自动），或在「性能 → SSD 冷缓存池」扩大总池容量。",
                    section: .kvmem
                )
            }
        }

        return nil
    }

    static func warning(
        engine: [String: String],
        inherited: [String: String] = [:],
        sharedSsdPoolTotalGB: Double? = nil,
        sharedSsdPoolEnabled: Bool = true
    ) -> String? {
        detailedWarning(
            engine: engine,
            inherited: inherited,
            sharedSsdPoolTotalGB: sharedSsdPoolTotalGB,
            sharedSsdPoolEnabled: sharedSsdPoolEnabled
        )?.message
    }
}

struct MIVPleSsdOffloadState: Equatable {
    let explicitValue: String?
    let configuredMode: String // "auto" | "mmap" | "resident"
    let runningEffective: String?

    init(engine: [String: String], inherited: [String: String] = [:], runningEffective: String? = nil) {
        let rawExplicit = engine["ple_residency"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let explicit = (rawExplicit?.isEmpty == false) ? rawExplicit : nil
        let rawInherited = inherited["ple_residency"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let inheritedVal = (rawInherited?.isEmpty == false) ? rawInherited : nil
        self.explicitValue = explicit
        self.configuredMode = explicit ?? inheritedVal ?? "auto"
        let normEff = runningEffective?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        self.runningEffective = (normEff?.isEmpty == false) ? normEff : nil
    }

    var isExplicitOverride: Bool {
        explicitValue == "mmap" || explicitValue == "resident"
    }

    var isOffloadOn: Bool {
        switch configuredMode {
        case "mmap": return true
        case "resident": return false
        default: return runningEffective == "mmap"
        }
    }

    static func setOffload(_ enabled: Bool, in engine: inout [String: String]) {
        engine["ple_residency"] = enabled ? "mmap" : "resident"
    }

    static func restoreAuto(in engine: inout [String: String], inherited: [String: String] = [:]) {
        let inheritedVal = inherited["ple_residency"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
        if inheritedVal == "mmap" || inheritedVal == "resident" {
            engine["ple_residency"] = "auto"
        } else {
            engine.removeValue(forKey: "ple_residency")
        }
    }
}

struct MIVEngramSelectionState: Equatable {
    let defaultCandidate: MIVEngramArtifactCandidate?
    let selectedCandidate: MIVEngramArtifactCandidate?
    let customExternalPath: String?

    init(engine: [String: String], candidates: [MIVEngramArtifactCandidate]) {
        let def = candidates.first(where: { $0.isDefault }) ?? candidates.first
        self.defaultCandidate = def
        let raw = (engine["engram_artifact"] ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if raw.isEmpty {
            self.selectedCandidate = def
            self.customExternalPath = nil
        } else {
            let expanded = (raw as NSString).expandingTildeInPath
            let norm = URL(fileURLWithPath: expanded).standardizedFileURL.path
            if let hit = candidates.first(where: {
                URL(fileURLWithPath: $0.path).standardizedFileURL.path == norm || $0.path == raw
            }) {
                self.selectedCandidate = hit
                self.customExternalPath = nil
            } else {
                self.selectedCandidate = nil
                self.customExternalPath = raw
            }
        }
    }

    var isUsingDefault: Bool {
        guard customExternalPath == nil else { return false }
        guard let selectedCandidate, let defaultCandidate else { return customExternalPath == nil }
        return selectedCandidate.path == defaultCandidate.path
    }

    static func select(_ candidate: MIVEngramArtifactCandidate?, in engine: inout [String: String], candidates: [MIVEngramArtifactCandidate]) {
        guard let candidate else {
            engine.removeValue(forKey: "engram_artifact")
            return
        }
        let def = candidates.first(where: { $0.isDefault }) ?? candidates.first
        if let def, candidate.path == def.path {
            engine.removeValue(forKey: "engram_artifact")
        } else {
            engine["engram_artifact"] = candidate.path
        }
    }
}

struct ModelField: Identifiable {
    enum Kind {
        case integer(ClosedRange<Int>), number, choice([(String, String)]), text, file, directory
    }
    let id, label, detail: String
    let kind: Kind
    init(_ id: String, _ label: String, _ detail: String, _ kind: Kind) {
        self.id = id; self.label = label; self.detail = detail; self.kind = kind
    }
    static let switchValues: Kind = .choice([("true","开启"), ("false","关闭")])
    static let context = ModelField(
        "max_context",
        String(localized: "settings.miv.kv_accel.field.max_context.label", defaultValue: "上下文长度"),
        String(localized: "settings.miv.kv_accel.field.max_context.detail", defaultValue: "提示词和输出共享的最大 token 数（如 262144 / 524288 / 1048576）。"),
        .integer(1...Int(Int32.max))
    )
    static let concurrency = ModelField(
        "max_concurrency",
        String(localized: "settings.miv.field.max_concurrency.label", defaultValue: "并发数（槽位）"),
        String(localized: "settings.miv.field.max_concurrency.detail", defaultValue: "此模型可同时运行的请求槽位数（1–8），直接影响并发吞吐与 KV 缓存显存占用。"),
        .integer(1...8)
    )
    static let memoryBudget = ModelField(
        "memory_budget_gb",
        String(localized: "settings.miv.field.memory_budget_gb.label", defaultValue: "模型内存预算（GiB）"),
        String(localized: "settings.miv.field.memory_budget_gb.detail", defaultValue: "限制加载该模型允许使用的统一内存；0 采用自动预算。"),
        .number
    )
    static let overviewLoading = [concurrency, memoryBudget]

    static let generation = [
        ModelField("top_p", "Top P", "Nucleus sampling probability cutoff in (0, 1] (recommended 0.95).", .number),
        ModelField("min_p", "Min P", "Minimum probability ratio relative to the top token in [0, 1] (recommended 0.05; 0 = off).", .number),
        ModelField("top_k", "Top K", "Keep only the top K candidate tokens; 0 uses core default (recommended 20).", .integer(0...64)),
        ModelField("max_tokens","最大输出","客户端未指定上限时，本次最多生成多少个 token。",.integer(1...Int(Int32.max))),
        ModelField("seed","随机种子","固定采样的随机数种子。",.integer(Int.min...Int.max)),
        ModelField("repetition_penalty","重复惩罚","大于 0；1 表示不调整重复 token 的分数。",.number),
        ModelField("presence_penalty","出现惩罚","按 token 是否已经出现调整分数。",.number),
        ModelField("frequency_penalty","频率惩罚","按 token 已出现的次数调整分数。",.number),
        ModelField("repetition_context_size","惩罚回看长度","用于统计重复 token 的最近上下文长度，最多 4096。",.integer(1...4096)),
        ModelField("enable_thinking","思考模式","通过对话模板的 enable_thinking 控制是否生成思考内容。",switchValues),
        ModelField("thinking_budget","思考预算","最多生成的思考 token 数，0 表示立即结束思考。",.integer(0...Int(Int32.max))),
        ModelField("stop","停止字符串","遇到此文本时结束；多个停止词可填 JSON 字符串数组。",.text),
        ModelField("reasoning_effort","推理强度","将该值提供给对话模板；可用档位取决于模型模板。",.text),
        ModelField("chat_template_kwargs","自定义模板参数","填入 JSON 对象。请求传入的同名模板参数优先。",.text)
    ]

    static let temperatureRouting: [ModelField] = MIVPhaseTemperature.allCases.map(\.field)
    static let generationAll: [ModelField] = generation + temperatureRouting

    static let specBackendField = ModelField(
        MIVSpecBackend.key,
        String(localized: "settings.miv.spec.field.backend.label", defaultValue: "推测解码模式"),
        String(localized: "settings.miv.spec.field.backend.detail", defaultValue: "固定三选一：关闭、MTP 多 Token 预测或 DFlash2 草稿模型。"),
        .choice(MIVSpecBackend.allCases.map { ($0.rawValue, $0.label) })
    )
    static let draftTokensField = ModelField(
        "draft_tokens",
        String(localized: "settings.miv.spec.field.draft_tokens.label", defaultValue: "每轮草稿 Token 数"),
        String(localized: "settings.miv.spec.field.draft_tokens.detail", defaultValue: "0 由核心自动选择；MTP 最多 5，常规 DFlash2 最多 7，原生 block_size=16 草稿（如 Muse-Glimmer）最多 15。"),
        .integer(0...15)
    )
    static let draftDirField = ModelField(
        "draft_dir",
        String(localized: "settings.miv.spec.field.draft_dir.label", defaultValue: "DFlash2 草稿模型目录"),
        String(localized: "settings.miv.spec.field.draft_dir.detail", defaultValue: "选择与主模型匹配的 DFlash2 草稿模型目录（支持 BF16 / Q8 / MIVFP4）。"),
        .directory
    )
    static let draftPolicyField = ModelField(
        MIVQwen4DraftPolicy.key,
        String(localized: "settings.miv.spec.field.draft_policy.label", defaultValue: "Qwen4 草稿路由策略"),
        String(localized: "settings.miv.spec.field.draft_policy.detail", defaultValue: "自动模式：B=1 思考用 v2，代码/非思考/T=0 与 B≥2 并发用 v1。"),
        .choice(MIVQwen4DraftPolicy.allCases.map { ($0.rawValue, $0.label) })
    )
    static let draftDirV1Field = ModelField(
        "draft_dir_v1",
        String(localized: "settings.miv.spec.field.draft_dir_v1.label", defaultValue: "Qwen4 v1 草稿目录"),
        String(localized: "settings.miv.spec.field.draft_dir_v1.detail", defaultValue: "用于代码/非思考/T=0/并发的 DFlash2-Q8 v1 目录。"),
        .directory
    )
    static let draftDirV2Field = ModelField(
        "draft_dir_v2",
        String(localized: "settings.miv.spec.field.draft_dir_v2.label", defaultValue: "Qwen4 v2 草稿目录"),
        String(localized: "settings.miv.spec.field.draft_dir_v2.detail", defaultValue: "用于 B=1 Thinking 的 DFlash2-Q8 v2 目录。"),
        .directory
    )
    static let draftArtifactField = ModelField(
        "draft_artifact",
        String(localized: "settings.miv.spec.field.draft_artifact.label", defaultValue: "DFlash2 权重文件（可选）"),
        String(localized: "settings.miv.spec.field.draft_artifact.detail", defaultValue: "显式指定草稿 .miv 文件；留空自动使用草稿目录内 model.miv。"),
        .file
    )
    static let mtpArtifactField = ModelField(
        "mtp_artifact",
        String(localized: "settings.miv.spec.field.mtp_artifact.label", defaultValue: "MTP 独立预测头（可选）"),
        String(localized: "settings.miv.spec.field.mtp_artifact.detail", defaultValue: "留空使用主模型内置 MTP 权重；也可指定独立 .miv 预测头文件。"),
        .file
    )
    static let acceleration = [
        specBackendField,
        draftTokensField,
        draftDirField,
        draftPolicyField,
        draftDirV1Field,
        draftDirV2Field,
        draftArtifactField,
        mtpArtifactField
    ]

    /// Returns ONLY the conditional parameter fields shown below the mode picker for `mode`.
    static func accelerationFields(for mode: MIVSpecBackend) -> [ModelField] {
        switch mode {
        case .none:
            []
        case .mtp:
            [
                ModelField("draft_tokens",
                           String(localized: "settings.miv.spec.field.mtp_draft_tokens.label", defaultValue: "MTP 每轮预测 Token 数"),
                           String(localized: "settings.miv.spec.field.mtp_draft_tokens.detail", defaultValue: "0 由核心自动选择；MTP 最多 5。"),
                           .integer(0...5)),
                mtpArtifactField
            ]
        case .dflash2:
            [
                draftDirField,
                draftArtifactField,
                ModelField("draft_tokens",
                           String(localized: "settings.miv.spec.field.dflash2_draft_tokens.label", defaultValue: "DFlash2 草稿块大小"),
                           String(localized: "settings.miv.spec.field.dflash2_draft_tokens.detail", defaultValue: "0 由核心自动选择；常规 DFlash2 最多 7，原生 block_size=16 草稿（如 Muse-Glimmer）最多 15。"),
                           .integer(0...15))
            ]
        }
    }

    // MARK: - KV & Prefill Acceleration Fields (Primary + 4 Collapsed Advanced Groups)

    static let kvPrimary = [
        context,
        ModelField(MIVKVAccelMode.key,
                   String(localized: "settings.miv.kv_accel.field.mode.label", defaultValue: "KV 加速模式"),
                   String(localized: "settings.miv.kv_accel.field.mode.detail", defaultValue: "关闭 / ActKV-Lite / KVMem / KVMem + ActKV-Lite（两者相加）；重新加载模型后生效。"),
                   .choice(MIVKVAccelMode.allCases.map { ($0.rawValue, $0.label) })),
        ModelField("kv_dtype",
                   String(localized: "settings.miv.kv_accel.field.kv_dtype.label", defaultValue: "KV 量化方式"),
                   String(localized: "settings.miv.kv_accel.field.kv_dtype.detail", defaultValue: "BF16 保留原始精度（Muse-Glimmer 下自动启用官方 39L SWA BF16 + 13L Global Affine4 混合 KV）；Affine4 (g128) 通用 4 位压缩；FP4 为 DeepSeek-V4.1 官方主 KV 格式。"),
                   .choice([("bf16", "BF16"), ("affine4_g128", String(localized: "settings.miv.kv_accel.choice.affine4_g128", defaultValue: "Affine4 (g128)")), ("fp4", "FP4 (DeepSeek-V4.1)")]))
    ]

    static let kvActKVAdvanced = [
        ModelField("actkv_budget_tokens",
                   String(localized: "settings.miv.kv_accel.field.budget_tokens.label", defaultValue: "活跃 KV 预算 B（tokens）"),
                   String(localized: "settings.miv.kv_accel.field.budget_tokens.detail", defaultValue: "0 表示按模型架构与内存自动计算；设为正数时须大于近期保留尾窗 R。"),
                   .integer(0...Int(Int32.max))),
        ModelField("actkv_reserve_tokens",
                   String(localized: "settings.miv.kv_accel.field.reserve_tokens.label", defaultValue: "近期保留尾窗 R（tokens）"),
                   String(localized: "settings.miv.kv_accel.field.reserve_tokens.detail", defaultValue: "始终免淘汰的最近上下文窗口，默认 2048；当 B > 0 时须小于 B。"),
                   .integer(0...Int(Int32.max))),
        ModelField("actkv_sink_pages",
                   String(localized: "settings.miv.kv_accel.field.sink_pages.label", defaultValue: "Attention Sink 页数"),
                   String(localized: "settings.miv.kv_accel.field.sink_pages.detail", defaultValue: "固定保护的前缀 Sink 页数（每页 64 tokens），默认 2，须 >= 0。"),
                   .integer(0...Int(Int32.max))),
        ModelField("actkv_adaptive_budget",
                   String(localized: "settings.miv.kv_accel.field.adaptive_budget.label", defaultValue: "置信度自适应预算"),
                   String(localized: "settings.miv.kv_accel.field.adaptive_budget.detail", defaultValue: "按解码置信度与熵动态缩放活跃 KV 预算，默认开启。"),
                   switchValues),
        ModelField("actkv_lrfu_decay",
                   String(localized: "settings.miv.kv_accel.field.lrfu_decay.label", defaultValue: "LRFU 衰减系数 λ"),
                   String(localized: "settings.miv.kv_accel.field.lrfu_decay.detail", defaultValue: "动作导向 LRFU 历史热度衰减系数，范围 (0, 1]，默认 0.95。"),
                   .number)
    ]

    static let kvMemAdvanced = [
        ModelField("kvmem_disk_path",
                   String(localized: "settings.miv.kv_accel.field.disk_path.label", defaultValue: "NVMe 冷归档目录"),
                   String(localized: "settings.miv.kv_accel.field.disk_path.detail", defaultValue: "冷 KV 页与整会话归档存放目录；留空使用核心默认缓存目录。"),
                   .directory),
        ModelField("kvmem_disk_gb",
                   String(localized: "settings.miv.kv_accel.field.disk_gb.label", defaultValue: "SSD 冷缓存配额（GiB）"),
                   String(localized: "settings.miv.kv_accel.field.disk_gb.detail", defaultValue: "默认 -1（auto）表示自动使用全局「SSD 冷缓存池」共用空间；手动填写仅作为该模型在共用池中的个人上限，且不可超过公用 SSD 冷缓存池总配额（超出将被拦截）。"),
                   .number),
        ModelField("kvmem_recall_top_pages",
                   String(localized: "settings.miv.kv_accel.field.recall_top_pages.label", defaultValue: "单轮最大语义召回页数"),
                   String(localized: "settings.miv.kv_accel.field.recall_top_pages.detail", defaultValue: "每轮从 NVMe 召回的高相关冷页上限，默认 16，须 >= 0。"),
                   .integer(0...Int(Int32.max))),
        ModelField("rolling_prefix_cache",
                   String(localized: "settings.miv.kv_accel.field.rolling_prefix_cache.label", defaultValue: "滚动前缀缓存"),
                   String(localized: "settings.miv.kv_accel.field.rolling_prefix_cache.detail", defaultValue: "保存已经处理过的前缀状态供后续请求复用。"),
                   switchValues),
        ModelField("prefix_cache_gb",
                   String(localized: "settings.miv.kv_accel.field.prefix_cache_gb.label", defaultValue: "前缀缓存预算（GiB）"),
                   String(localized: "settings.miv.kv_accel.field.prefix_cache_gb.detail", defaultValue: "核心可用于可复用前缀的内存，范围 0 至 128。"),
                   .number)
    ]

    static let kvRope = [
        ModelField(MIVRopeScalingMode.key,
                   String(localized: "settings.miv.kv_accel.field.rope_scaling_mode.label", defaultValue: "RoPE 扩展模式"),
                   String(localized: "settings.miv.kv_accel.field.rope_scaling_mode.detail", defaultValue: "Dynamic YaRN 在原生长度内自动保持 1.0x 无损，超长时按 2x / 4x 动态分档扩展；Static YaRN 固定使用指定倍率。"),
                   .choice(MIVRopeScalingMode.allCases.map { ($0.rawValue, $0.label) })),
        ModelField("rope_yarn_factor",
                   String(localized: "settings.miv.kv_accel.field.rope_yarn_factor.label", defaultValue: "YaRN 扩展倍率"),
                   String(localized: "settings.miv.kv_accel.field.rope_yarn_factor.detail", defaultValue: "0 表示自动分档/计算；Static YaRN 显式指定时须 > 1.0（如 2.0 或 4.0）。"),
                   .number),
        ModelField("rope_yarn_original_max_position_embeddings",
                   String(localized: "settings.miv.kv_accel.field.rope_yarn_orig_max_pos.label", defaultValue: "原始最大位置长度"),
                   String(localized: "settings.miv.kv_accel.field.rope_yarn_orig_max_pos.detail", defaultValue: "0 表示自动从模型 config.json 读取（如 262144）；须 >= 0。"),
                   .integer(0...Int(Int32.max))),
        ModelField("rope_yarn_beta_fast",
                   String(localized: "settings.miv.kv_accel.field.rope_yarn_beta_fast.label", defaultValue: "YaRN 高频边界（beta_fast）"),
                   String(localized: "settings.miv.kv_accel.field.rope_yarn_beta_fast.detail", defaultValue: "高频维度不插值阈值，默认 32.0，须 > 0 且严格大于 beta_slow。"),
                   .number),
        ModelField("rope_yarn_beta_slow",
                   String(localized: "settings.miv.kv_accel.field.rope_yarn_beta_slow.label", defaultValue: "YaRN 低频边界（beta_slow）"),
                   String(localized: "settings.miv.kv_accel.field.rope_yarn_beta_slow.detail", defaultValue: "低频维度完全插值阈值，默认 1.0，须 > 0 且小于 beta_fast。"),
                   .number),
        ModelField("rope_yarn_mscale",
                   String(localized: "settings.miv.kv_accel.field.rope_yarn_mscale.label", defaultValue: "YaRN 注意力温度缩放（mscale）"),
                   String(localized: "settings.miv.kv_accel.field.rope_yarn_mscale.detail", defaultValue: "0 表示自动按 0.1 * ln(factor) + 1.0 计算，须 >= 0。"),
                   .number)
    ]

    static let kvPrefillAdvanced = [
        ModelField("prefill_linear_mode",
                   String(localized: "settings.miv.kv_accel.field.prefill_linear_mode.label", defaultValue: "预填充线性计算"),
                   String(localized: "settings.miv.kv_accel.field.prefill_linear_mode.detail", defaultValue: "自动模式在 MIVFP4 上启用 W4A8 激活量化，解码保持精确 W4A16。"),
                   .choice([("auto", "自动选择（MIVFP4 启用 W4A8）"), ("bf16", "BF16 精确计算"), ("w4a8", "W4A8 激活量化")])),
        ModelField("prefill_attention_mode",
                   String(localized: "settings.miv.kv_accel.field.prefill_attention_mode.label", defaultValue: "预填充注意力"),
                   String(localized: "settings.miv.kv_accel.field.prefill_attention_mode.detail", defaultValue: "精确 NAX 使用原计算；Sage2 使用低位宽 QK 和 FP16 PV。"),
                   .choice([("exact_nax", "精确 NAX"), ("sage2", "Sage2 低位注意力")])),
        ModelField("prefill_sparse_minference",
                   String(localized: "settings.miv.kv_accel.field.prefill_sparse_minference.label", defaultValue: "MInference 稀疏注意力"),
                   String(localized: "settings.miv.kv_accel.field.prefill_sparse_minference.detail", defaultValue: "配合 Sage2 跳过低权重的 KV 块，可改变输出。"),
                   switchValues),
        ModelField(MIVANEMode.key,
                   String(localized: "settings.miv.kv_accel.field.prefill_ane_mode.label", defaultValue: "ANE 协同模式"),
                   String(localized: "settings.miv.kv_accel.field.prefill_ane_mode.detail", defaultValue: "自动模式按硬件在稠密模型（80 核波次对齐 + gdn_z 异步隐藏）与 MoE（共享专家双核卸载）上协同加速；重新加载模型后生效。"),
                   .choice(MIVANEMode.allCases.map { ($0.rawValue, $0.label) })),
        ModelField("prefill_cache_blend",
                   String(localized: "settings.miv.kv_accel.field.prefill_cache_blend.label", defaultValue: "CacheBlend 分段复用"),
                   String(localized: "settings.miv.kv_accel.field.prefill_cache_blend.detail", defaultValue: "尝试复用提示中分散匹配的 KV 和 GDN 状态。"),
                   switchValues)
    ]

    static let kvAccel = kvPrimary + kvActKVAdvanced + kvMemAdvanced + kvRope + kvPrefillAdvanced

    static let advanced = [
        ModelField("lora_adapter","LoRA 适配器目录","加载 Hugging Face PEFT 或 mlx-lm 的本地适配器。",.directory),
        ModelField("lora_mode","LoRA 执行方式","合并在加载时融合权重；旁路在运行时计算低秩残差。",.choice([("merge","加载时合并"),("bypass","运行时旁路")])),
        ModelField("chat_template","对话模板","为此模型指定 Jinja 对话模板文件。",.file)
    ]

    static let engramArtifactField = ModelField(
        "engram_artifact",
        String(localized: "settings.engram.artifact", defaultValue: "Engram 权重文件"),
        String(localized: "settings.engram.artifact.detail", defaultValue: "可选覆盖伴生 Engram .miv 文件（如在 engram.miv 与 engram_q4.miv 间切换）；留空自动加载默认 engram.miv。"),
        .file
    )

    static let miv = [
        ModelField("ple_residency",
                   String(localized: "settings.engram.storage", defaultValue: "Engram 存储位置"),
                   String(localized: "settings.engram.detail", defaultValue: "适用于 Qwen3.8-Flash-Next / Qwen4 等带 PLE Engram 表的模型，重载后生效。SSD 模式默认使用零系统调用 mmap 按需读取。"),
                   .choice([("auto", String(localized: "settings.engram.auto", defaultValue: "自动")),
                            ("mmap", String(localized: "settings.engram.ssd", defaultValue: "SSD 按需读取")),
                            ("resident", String(localized: "settings.engram.resident", defaultValue: "常驻统一内存"))])),
        engramArtifactField
    ]

    static let visionMaxPixelsField = ModelField(
        "vision_max_pixels",
        String(localized: "settings.miv.vision.field.max_pixels.label", defaultValue: "视觉输入最大像素"),
        String(localized: "settings.miv.vision.field.max_pixels.detail", defaultValue: "控制单张图片预处理后的最大像素预算（65,536 – 16,777,216，默认 2,073,600）。像素越低视觉 token 越少、速度越快；越高细节越清晰。"),
        .integer(65536...16777216)
    )
    static let overviewVision = [visionMaxPixelsField]

    static let engine = overviewLoading + overviewVision + acceleration + kvAccel + advanced + miv

    static func typed(_ input: [String: String], fields: [ModelField]) throws -> [String: Any] {
        var result: [String: Any] = [:]
        for field in fields {
            guard let raw = input[field.id], !raw.isEmpty else { continue }
            let text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            let invalid = CoreFailure("「\(field.label)」的值无效。\(field.detail)")
            switch field.kind {
            case .integer(let range):
                guard let n = Int(text), range.contains(n) else { throw invalid }
                result[field.id] = n
            case .number:
                if field.id == "kvmem_disk_gb", text.lowercased() == "auto" {
                    result[field.id] = -1.0
                    continue
                }
                guard let n = Double(text), n.isFinite, abs(n) <= Double(Float.greatestFiniteMagnitude) else { throw invalid }
                switch field.id {
                case "kvmem_disk_gb":
                    guard abs(n + 1.0) <= 1e-9 || n >= 0.0 else { throw invalid }
                case "memory_budget_gb", "rope_yarn_factor", "rope_yarn_mscale":
                    guard n >= 0 else { throw invalid }
                case "temp_phase_thinking", "temp_phase_answer", "temp_phase_tool_call":
                    guard n >= 0, n <= 2 else { throw invalid }
                case "min_p":
                    guard n >= 0, n <= 1 else { throw invalid }
                case "top_p", "actkv_lrfu_decay": guard n > 0, n <= 1 else { throw invalid }
                case "prefix_cache_gb": guard (0...128).contains(n) else { throw invalid }
                case "repetition_penalty", "rope_yarn_beta_fast", "rope_yarn_beta_slow":
                    guard n > 0 else { throw invalid }
                default: break
                }
                result[field.id] = n
            case .choice(let options):
                guard options.contains(where: { $0.0 == text }) else { throw invalid }
                if let boolean = Bool(text) { result[field.id] = boolean }
                else { result[field.id] = text }
            case .file, .directory:
                guard !text.isEmpty else { continue }
                result[field.id] = (text as NSString).expandingTildeInPath
            case .text:
                if field.id == "chat_template_kwargs" {
                    guard let object = (try? JSONSerialization.jsonObject(with: Data(raw.utf8))) as? [String:Any] else { throw invalid }
                    result[field.id] = object
                } else if field.id == "stop", raw.hasPrefix("[") {
                    guard let stops = try? JSONDecoder().decode([String].self, from: Data(raw.utf8)),
                          !stops.isEmpty, stops.allSatisfy({ !$0.isEmpty }) else { throw invalid }
                    result[field.id] = stops
                } else { result[field.id] = raw }
            }
        }
        if result["spec_backend"] as? String == "none" {
            result["draft_tokens"] = 0
            result.removeValue(forKey: "draft_dir")
            result.removeValue(forKey: MIVQwen4DraftPolicy.key)
            result.removeValue(forKey: "draft_dir_v1")
            result.removeValue(forKey: "draft_dir_v2")
            result.removeValue(forKey: "draft_artifact")
            result.removeValue(forKey: "mtp_artifact")
        } else if result["spec_backend"] as? String == "mtp" {
            result.removeValue(forKey: "draft_dir")
            result.removeValue(forKey: MIVQwen4DraftPolicy.key)
            result.removeValue(forKey: "draft_dir_v1")
            result.removeValue(forKey: "draft_dir_v2")
            result.removeValue(forKey: "draft_artifact")
            if let depth = result["draft_tokens"] as? Int, depth > 5 {
                throw CoreFailure("MTP 每轮最多 5 个草稿 token。")
            }
        }
        if (result[MIVKVAccelMode.key] as? String) != MIVKVAccelMode.off.rawValue,
           let budget = result["actkv_budget_tokens"] as? Int, budget > 0,
           let reserve = result["actkv_reserve_tokens"] as? Int, reserve >= budget {
            throw CoreFailure(String(localized: "settings.miv.kv_accel.error.reserve_ge_budget",
                                     defaultValue: "启用 KV 加速且活跃预算 B > 0 时，近期保留尾窗 R 必须小于 B。"))
        }
        if let betaFast = result["rope_yarn_beta_fast"] as? Double,
           let betaSlow = result["rope_yarn_beta_slow"] as? Double,
           betaFast <= betaSlow {
            throw CoreFailure(String(localized: "settings.miv.kv_accel.error.beta_fast_le_slow",
                                     defaultValue: "YaRN beta_fast 必须严格大于 beta_slow（默认 32.0 > 1.0）。"))
        }
        if result[MIVRopeScalingMode.key] as? String == MIVRopeScalingMode.staticYarn.rawValue,
           let factor = result["rope_yarn_factor"] as? Double,
           factor > 0, factor <= 1.0 {
            throw CoreFailure(String(localized: "settings.miv.kv_accel.error.static_yarn_factor_le_one",
                                     defaultValue: "Static YaRN 显式倍率必须大于 1.0（填 0 表示自动计算）。"))
        }
        return result
    }
}

enum MIVVisionMaxPixelsPreset: Int, CaseIterable, Identifiable {
    case p512K = 524_288
    case p1M = 1_048_576
    case p2M = 2_073_600
    case p4M = 4_194_304

    static let defaultPixels = MIVVisionMaxPixelsPreset.p2M.rawValue
    static let validRange = 65_536...16_777_216

    var id: Int { rawValue }

    var title: String {
        switch self {
        case .p512K: return "512K"
        case .p1M: return "1M"
        case .p2M: return "2M（默认）"
        case .p4M: return "4M"
        }
    }

    var stringValue: String { String(rawValue) }
}

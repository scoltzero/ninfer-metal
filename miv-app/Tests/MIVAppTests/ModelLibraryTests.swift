import CryptoKit
import Foundation
import XCTest
@testable import MIVApp

final class ModelLibraryTests: XCTestCase {
    @MainActor func testEditingOneTOMLVariantPreservesSiblingAndGlobalDefaults() throws {
        let suite = UUID().uuidString, dir = "/models/weights"
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        let service = CoreService(defaults: defaults)
        service.configuredModels = ["variant-a", "variant-b"].map {
            .init(id: $0, directory: dir, max_context: 4096, max_concurrency: 1, kv_dtype: "bf16", spec_backend: "none", engine: nil)
        }
        try service.setGlobalGeneration(["max_tokens":"21", "enable_thinking":"false"])
        try service.applyMeasuredContext(8192, modelID: "variant-b")
        let restored = CoreService(defaults: defaults)
        XCTAssertEqual(restored.modelLibrary.map(\.sourceID), ["variant-b"])
        XCTAssertEqual(restored.globalGeneration["max_tokens"], "21")
        let overlay = try XCTUnwrap(try restored.writeModelOverlay())
        defer { try? FileManager.default.removeItem(at: overlay.deletingLastPathComponent()) }
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: overlay)) as? [String:Any])
        XCTAssertEqual((json["defaults"] as? [String:Any])?["enable_thinking"] as? Bool, false)
        let record = try XCTUnwrap((json["models"] as? [[String:Any]])?.first)
        XCTAssertEqual(record["source_id"] as? String, "variant-b")
        XCTAssertNil(record["enabled"])
        XCTAssertEqual(record["engine"] as? [String:Int], ["max_context":8192])
    }

    @MainActor func testLegacyANESettingsMigrateAndCanReturnToInheritance() throws {
        let suite = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let key = MIVANEMode.key
        let oldKey = MIVANEMode.legacyKey
        for (old, expected) in [("false", "off"), ("true", "auto")] {
            var oldModel = MIVLibraryModel(directory: "/models/dense")
            oldModel.engine = [oldKey: old, "prefill_attention_mode": "sage2"]
            defaults.set(try JSONEncoder().encode([oldModel]), forKey: "modelLibrary")
            let service = CoreService(defaults: defaults)
            var edited = try XCTUnwrap(service.modelLibrary.first)
            XCTAssertEqual(edited.engine[key], expected)
            XCTAssertNil(edited.engine[oldKey])
            for mode in MIVANEMode.allCases {
                edited.engine[key] = mode.rawValue
                try service.saveModel(edited)
                let restored = try XCTUnwrap(CoreService(defaults: defaults).modelLibrary.first)
                let overlay = try XCTUnwrap(try restored.overlay()["engine"] as? [String: Any])
                XCTAssertEqual(overlay[key] as? String, mode.rawValue)
                XCTAssertNil(overlay[oldKey])
            }
            edited.engine[key] = ""
            try service.saveModel(edited)
            let restored = try XCTUnwrap(CoreService(defaults: defaults).modelLibrary.first)
            XCTAssertEqual(restored.engine, ["prefill_attention_mode": "sage2"])
            XCTAssertEqual(try restored.overlay()["engine"] as? [String: String], ["prefill_attention_mode": "sage2"])
        }
        XCTAssertEqual(MIVANEMode.selection(in: [key: "compact_int8", oldKey: "false"]), "compact_int8")
        XCTAssertNil(MIVANEMode.selection(in: [key: "", oldKey: "true"]))
        XCTAssertEqual(MIVANEMode.allCases.map(\.rawValue), ["off", "auto", "compact_int8", "ultra_fp16_swiglu"])
    }

    func testModelOptionsRejectInvalidNumbersAndPreserveInheritedFields() throws {
        XCTAssertThrowsError(try ModelField.typed(["temp_phase_thinking":"nan"], fields: ModelField.generationAll))
        XCTAssertThrowsError(try ModelField.typed(["temp_phase_answer":"2.5"], fields: ModelField.generationAll))
        XCTAssertThrowsError(try ModelField.typed(["temp_phase_tool_call":"-0.1"], fields: ModelField.generationAll))
        XCTAssertThrowsError(try ModelField.typed(["min_p":"-0.01"], fields: ModelField.generation))
        XCTAssertThrowsError(try ModelField.typed(["min_p":"1.01"], fields: ModelField.generation))
        XCTAssertEqual(try ModelField.typed(["min_p":"0"], fields: ModelField.generation)["min_p"] as? Double, 0.0)
        XCTAssertEqual(try ModelField.typed(["min_p":"0.05"], fields: ModelField.generation)["min_p"] as? Double, 0.05)
        XCTAssertThrowsError(try ModelField.typed(["top_p":"0"], fields: ModelField.generation))
        XCTAssertThrowsError(try ModelField.typed(["repetition_context_size":"4097"], fields: ModelField.generation))
        XCTAssertEqual(try ModelField.typed(["spec_backend":"mtp","draft_tokens":"5"], fields: ModelField.engine)["draft_tokens"] as? Int, 5)
        XCTAssertThrowsError(try ModelField.typed(["spec_backend":"mtp","draft_tokens":"6"], fields: ModelField.engine))
        XCTAssertThrowsError(try ModelField.typed(["prefix_cache_gb":"129"], fields: ModelField.engine))
        let typed = try ModelField.typed(["draft_tokens":"", "prefill_sparse_minference":"false",
                                        "prefill_attention_mode":"sage2", "prefix_cache_gb":"3.5"], fields: ModelField.engine)
        XCTAssertNil(typed["draft_tokens"])
        XCTAssertEqual(typed["prefill_sparse_minference"] as? Bool, false)
        XCTAssertEqual(typed["prefix_cache_gb"] as? Double, 3.5)
    }

    func testEveryModelFieldRoundTripsThroughItsControlType() throws {
        for field in ModelField.engine + ModelField.generation {
            let choices: [String]
            switch field.kind {
            case .choice(let values): choices = values.map(\.0)
            case .text: choices = field.id == "chat_template_kwargs" ? ["{}", #"{"style":"plain"}"#] : ["END"]
            case .file, .directory: choices = ["/tmp/model A"]
            case .integer(let range): choices = [String(range.lowerBound)]
            case .number: choices = ["1"]
            }
            for choice in choices {
                let value = try ModelField.typed([field.id:choice], fields: [field])
                XCTAssertNotNil(value[field.id], field.id)
            }
        }
    }

    func testKvAccelFieldsAreConsolidatedWithZeroDuplicatesAcrossPages() {
        // ModelPage.memory ("内存与缓存") has been deleted; memory_budget_gb sits on outer overview.
        XCTAssertFalse(ModelPage.allCases.map(\.rawValue).contains("内存与缓存"))
        XCTAssertEqual(ModelPage.allCases, [.overview, .acceleration, .kvAccel, .advanced, .miv, .profiles])

        let pageGroups: [[ModelField]] = [
            ModelField.overviewLoading,
            ModelField.overviewVision,
            ModelField.acceleration,
            ModelField.kvPrimary,
            ModelField.kvActKVAdvanced,
            ModelField.kvMemAdvanced,
            ModelField.kvRope,
            ModelField.kvPrefillAdvanced,
            ModelField.advanced,
            ModelField.miv
        ]
        let allIDs = pageGroups.flatMap { $0.map(\.id) }
        XCTAssertEqual(allIDs.count, Set(allIDs).count, "Duplicate ModelField IDs across pages")
        XCTAssertEqual(allIDs.count, ModelField.engine.count)

        XCTAssertEqual(ModelField.overviewLoading.map(\.id), ["max_concurrency", "memory_budget_gb"])
        XCTAssertEqual(ModelField.kvPrimary.map(\.id), ["max_context", "kv_accel_mode", "kv_dtype"])
        XCTAssertEqual(Set(ModelField.kvActKVAdvanced.map(\.id)),
                       Set(["actkv_budget_tokens", "actkv_reserve_tokens",
                            "actkv_sink_pages", "actkv_adaptive_budget", "actkv_lrfu_decay"]))
        XCTAssertEqual(Set(ModelField.kvMemAdvanced.map(\.id)),
                       Set(["kvmem_disk_path", "kvmem_disk_gb", "kvmem_recall_top_pages",
                            "rolling_prefix_cache", "prefix_cache_gb"]))
        XCTAssertEqual(Set(ModelField.kvRope.map(\.id)),
                       Set(["rope_scaling_mode", "rope_yarn_factor",
                            "rope_yarn_original_max_position_embeddings",
                            "rope_yarn_beta_fast", "rope_yarn_beta_slow", "rope_yarn_mscale"]))
        XCTAssertEqual(Set(ModelField.kvPrefillAdvanced.map(\.id)),
                       Set(["prefill_linear_mode", "prefill_attention_mode",
                            "prefill_sparse_minference", MIVANEMode.key, "prefill_cache_blend"]))

        // MIV Core tab retains Engram storage and companion artifact selection in engine fields; legacy debug/path fields are retired.
        XCTAssertEqual(Set(ModelField.miv.map(\.id)), Set(["ple_residency", "engram_artifact"]))
        for retiredKey in ["artifact", "metallib_dir", "batch_mode", "sampling_contract",
                           "prefill_linear_mode", "prefill_attention_mode", "prefill_sparse_minference",
                           "prefill_cache_blend", MIVANEMode.key] {
            XCTAssertFalse(ModelField.miv.contains { $0.id == retiredKey },
                           "Field \(retiredKey) must not appear in ModelField.miv")
        }
        XCTAssertFalse(ModelField.generation.contains { $0.id == "temperature" },
                       "Scalar temperature must be removed from generation defaults in favor of Dynamic Temperature Routing")
        XCTAssertEqual(Array(ModelField.generation.prefix(3).map(\.id)),
                       ["top_p", "min_p", "top_k"])
        XCTAssertEqual(Array(ModelField.generation.prefix(3).map(\.label)),
                       ["Top P", "Min P", "Top K"])
        XCTAssertEqual(MIVPhaseTemperature.allCases.map(\.rawValue),
                       ["temp_phase_thinking", "temp_phase_answer", "temp_phase_tool_call"])
        XCTAssertEqual(MIVPhaseTemperature.allCases.map(\.recommendedValue),
                       ["0.65", "0.4", "0.2"])
        XCTAssertEqual(MIVPhaseTemperature.allCases.map(\.label),
                       ["Thinking Temperature", "Answer Temperature", "Tool Call Temperature"])

        if case .directory = ModelField.kvMemAdvanced.first(where: { $0.id == "kvmem_disk_path" })?.kind {
            // Expected directory picker control.
        } else {
            XCTFail("kvmem_disk_path must use .directory picker control")
        }
    }

    func testKvAccelTypedParsingAndValidationRules() throws {
        let validInput: [String: String] = [
            "kv_accel_mode": "kvmem_actkv",
            "actkv_budget_tokens": "8192",
            "actkv_reserve_tokens": "2048",
            "actkv_sink_pages": "2",
            "actkv_adaptive_budget": "true",
            "actkv_lrfu_decay": "0.95",
            "kvmem_disk_path": "~/kvmem-cache",
            "kvmem_disk_gb": "32.5",
            "kvmem_recall_top_pages": "16"
        ]
        let typed = try ModelField.typed(validInput, fields: ModelField.engine)
        XCTAssertEqual(typed["kv_accel_mode"] as? String, "kvmem_actkv")
        XCTAssertEqual(typed["actkv_budget_tokens"] as? Int, 8192)
        XCTAssertEqual(typed["actkv_reserve_tokens"] as? Int, 2048)
        XCTAssertEqual(typed["actkv_sink_pages"] as? Int, 2)
        XCTAssertEqual(typed["actkv_adaptive_budget"] as? Bool, true)
        XCTAssertEqual(typed["actkv_lrfu_decay"] as? Double, 0.95)
        XCTAssertEqual(typed["kvmem_disk_path"] as? String, ("~/kvmem-cache" as NSString).expandingTildeInPath)
        XCTAssertEqual(typed["kvmem_disk_gb"] as? Double, 32.5)
        XCTAssertEqual(typed["kvmem_recall_top_pages"] as? Int, 16)

        // Boundary values: budget=0 (auto), decay=1, disk_gb=0, sink=0, recall=0.
        let boundary = try ModelField.typed([
            "kv_accel_mode": "actkv_lite",
            "actkv_budget_tokens": "0",
            "actkv_reserve_tokens": "2048",
            "actkv_sink_pages": "0",
            "actkv_lrfu_decay": "1",
            "kvmem_disk_gb": "0",
            "kvmem_recall_top_pages": "0"
        ], fields: ModelField.engine)
        XCTAssertEqual(boundary["actkv_budget_tokens"] as? Int, 0)
        XCTAssertEqual(boundary["actkv_lrfu_decay"] as? Double, 1.0)

        // Disabled mode allows stale reserve >= budget so user can always turn KV accel off.
        let disabled = try ModelField.typed([
            "kv_accel_mode": "off",
            "actkv_budget_tokens": "1024",
            "actkv_reserve_tokens": "2048"
        ], fields: ModelField.engine)
        XCTAssertEqual(disabled["kv_accel_mode"] as? String, "off")

        // Enabled modes reject reserve >= budget when budget > 0.
        for mode in ["actkv_lite", "kvmem", "kvmem_actkv"] {
            XCTAssertThrowsError(try ModelField.typed([
                "kv_accel_mode": mode,
                "actkv_budget_tokens": "2048",
                "actkv_reserve_tokens": "2048"
            ], fields: ModelField.engine))
            XCTAssertThrowsError(try ModelField.typed([
                "kv_accel_mode": mode,
                "actkv_budget_tokens": "1024",
                "actkv_reserve_tokens": "2048"
            ], fields: ModelField.engine))
        }

        // Invalid mode and out-of-range numeric fields.
        XCTAssertThrowsError(try ModelField.typed(["kv_accel_mode": "turbo"], fields: ModelField.engine))
        for badDecay in ["0", "-0.1", "1.01", "nan", "inf"] {
            XCTAssertThrowsError(try ModelField.typed(["actkv_lrfu_decay": badDecay], fields: ModelField.engine), badDecay)
        }
        XCTAssertThrowsError(try ModelField.typed(["kvmem_disk_gb": "-0.5"], fields: ModelField.engine))
        XCTAssertThrowsError(try ModelField.typed(["kvmem_disk_gb": "nan"], fields: ModelField.engine))
        XCTAssertThrowsError(try ModelField.typed(["actkv_sink_pages": "-1"], fields: ModelField.engine))
        XCTAssertThrowsError(try ModelField.typed(["kvmem_recall_top_pages": "-1"], fields: ModelField.engine))
        XCTAssertThrowsError(try ModelField.typed(["actkv_budget_tokens": "-64"], fields: ModelField.engine))
        XCTAssertThrowsError(try ModelField.typed(["actkv_reserve_tokens": "-64"], fields: ModelField.engine))
    }

    func testKvAccelPresetsAndInheritedValidation() throws {
        XCTAssertEqual(MIVKVAccelMode.allCases.map(\.rawValue), ["off", "actkv_lite", "kvmem", "kvmem_actkv"])
        XCTAssertEqual(MIVKVAccelPreset.allCases.count, 3)

        for preset in MIVKVAccelPreset.allCases {
            var model = MIVLibraryModel(directory: "/models/qwen")
            preset.apply(to: &model.engine)
            XCTAssertEqual(model.engine[MIVKVAccelMode.key], preset.mode.rawValue)
            XCTAssertNil(MIVKVAccelValidation.warning(engine: model.engine))
            let overlay = try model.overlay()
            let engine = try XCTUnwrap(overlay["engine"] as? [String: Any])
            XCTAssertEqual(engine[MIVKVAccelMode.key] as? String, preset.mode.rawValue)
        }

        // Default reserve (2048) triggers warning when budget <= 2048 and enabled.
        XCTAssertNotNil(MIVKVAccelValidation.warning(
            engine: ["kv_accel_mode": "actkv_lite", "actkv_budget_tokens": "1024"]
        ))
        // Inherited smaller reserve satisfies reserve < budget.
        XCTAssertNil(MIVKVAccelValidation.warning(
            engine: ["kv_accel_mode": "actkv_lite", "actkv_budget_tokens": "1024"],
            inherited: ["actkv_reserve_tokens": "512"]
        ))
        // Inherited enabled mode with explicit budget <= inherited reserve triggers warning.
        XCTAssertNotNil(MIVKVAccelValidation.warning(
            engine: ["actkv_budget_tokens": "2048"],
            inherited: ["kv_accel_mode": "kvmem_actkv", "actkv_reserve_tokens": "2048"]
        ))
        // Explicit off suppresses cross-field budget warning even if inherited mode was enabled.
        XCTAssertNil(MIVKVAccelValidation.warning(
            engine: ["kv_accel_mode": "off", "actkv_budget_tokens": "1024", "actkv_reserve_tokens": "2048"],
            inherited: ["kv_accel_mode": "actkv_lite"]
        ))
    }

    func testKvAccelRuntimeFormattingAndSettingsSearchIndexing() {
        XCTAssertTrue(KvAccelRuntimeSection.architectureLabel("hybrid_gdn_full_attn").contains("GDN"))
        XCTAssertTrue(KvAccelRuntimeSection.architectureLabel("full_attention").contains("Full-Attn"))
        XCTAssertTrue(KvAccelRuntimeSection.architectureLabel("mla_latent").contains("MLA"))
        XCTAssertEqual(KvAccelRuntimeSection.architectureLabel("custom_arch"), "custom_arch")

        let canonicalReasons = [
            "no_evictable_attention_layers",
            "unsupported_kv_storage_format",
            "mla_paged_latent_unavailable",
            "mla_subpath_unsupported",
            "nvme_disk_disabled",
            "nvme_init_failed",
            "invalid_kv_accel_config",
            "mode_off"
        ]
        for code in canonicalReasons {
            let rendered = KvAccelRuntimeSection.reasonLabel(code)
            XCTAssertFalse(rendered.isEmpty, code)
            XCTAssertNotEqual(rendered, code, "Canonical reason \(code) should map to human-readable text")
        }
        XCTAssertEqual(KvAccelRuntimeSection.reasonLabel("unknown_future_reason"), "unknown_future_reason")

        XCTAssertEqual(KvAccelRuntimeSection.formatBytes(0), "0 B")
        XCTAssertEqual(KvAccelRuntimeSection.formatBytes(512), "512 B")
        XCTAssertEqual(KvAccelRuntimeSection.formatBytes(4096), "4 KB")
        XCTAssertEqual(KvAccelRuntimeSection.formatBytes(10 * 1024 * 1024), "10.0 MB")
        XCTAssertEqual(KvAccelRuntimeSection.formatBytes(3 * 1024 * 1024 * 1024), "3.00 GB")

        XCTAssertTrue(KvAccelRuntimeSection.formatYarnFactor(1.0, active: false).contains("1.0x"))
        XCTAssertTrue(KvAccelRuntimeSection.formatYarnFactor(1.0, active: false).contains("原生无损"))
        XCTAssertTrue(KvAccelRuntimeSection.formatYarnFactor(2.0, active: true).contains("2.0x"))
        XCTAssertTrue(KvAccelRuntimeSection.formatYarnFactor(4.0, active: true).contains("4.0x"))
        XCTAssertTrue(KvAccelRuntimeSection.formatYarnFactor(1.25, active: true).contains("1.25x"))

        XCTAssertEqual(KvAccelRuntimeSection.formatTokenCount(512), "512")
        XCTAssertEqual(KvAccelRuntimeSection.formatTokenCount(20_480), "20K")
        XCTAssertEqual(KvAccelRuntimeSection.formatTokenCount(262_144), "256K")
        XCTAssertEqual(KvAccelRuntimeSection.formatTokenCount(524_288), "512K")
        XCTAssertEqual(KvAccelRuntimeSection.formatTokenCount(1_048_576), "1M")

        let pair = KvAccelRuntimeSection.formatPoolCapacity(physicalPages: 320, logicalMaxPages: 16_384)
        XCTAssertTrue(pair.contains("320"))
        XCTAssertTrue(pair.contains("16,384"))
        XCTAssertTrue(pair.contains("20K"))
        XCTAssertTrue(pair.contains("1M"))
        let physOnly = KvAccelRuntimeSection.formatPoolCapacity(physicalPages: 256, logicalMaxPages: nil)
        XCTAssertTrue(physOnly.contains("256"))
        XCTAssertTrue(physOnly.contains("16K"))
        let logOnly = KvAccelRuntimeSection.formatPoolCapacity(physicalPages: nil, logicalMaxPages: 8_192)
        XCTAssertTrue(logOnly.contains("8,192"))
        XCTAssertTrue(logOnly.contains("512K"))

        for query in [
            "KV 加速", "KV Acceleration", "ActKV-Lite", "KVMem",
            "max_context", "kv_dtype", "rolling_prefix_cache", "prefix_cache_gb", "prefill_cache_blend",
            "kv_accel_mode", "actkv_budget_tokens", "actkv_reserve_tokens",
            "actkv_sink_pages", "actkv_adaptive_budget", "actkv_lrfu_decay",
            "kvmem_disk_path", "kvmem_disk_gb", "kvmem_recall_top_pages",
            "RoPE", "Dynamic YaRN", "Static YaRN", "256K", "512K", "1M",
            "rope_scaling_mode", "rope_yarn_factor",
            "rope_yarn_original_max_position_embeddings",
            "rope_yarn_beta_fast", "rope_yarn_beta_slow", "rope_yarn_mscale",
            "路线 A", "路线 B", "prefill_linear_mode", "prefill_attention_mode",
            "prefill_sparse_minference", "prefill_ane_mode", "Sage2", "MInference", "W4A8"
        ] {
            let matches = SettingsSearch.results(for: query).filter {
                $0.section == .models && $0.modelPage == ModelPage.kvAccel.rawValue
            }
            XCTAssertFalse(matches.isEmpty, "SettingsSearch should index \(query) -> KV Acceleration")
        }

        // Verify memory_budget_gb, concurrency, and hero presets route to outer overview; profiles route to profiles; zero deleted 内存与缓存 page entries.
        for overviewQuery in ["memory_budget_gb", "并发数", "全速 DFlash2", "全速 MTP"] {
            XCTAssertFalse(SettingsSearch.results(for: overviewQuery).filter {
                $0.section == .models && $0.modelPage == ModelPage.overview.rawValue
            }.isEmpty, "SettingsSearch should index \(overviewQuery) -> overview")
        }
        for profileQuery in ["配置档", "Profiles", "模型配置文件", "全局配置文件"] {
            XCTAssertFalse(SettingsSearch.results(for: profileQuery).filter {
                $0.section == .models && $0.modelPage == ModelPage.profiles.rawValue
            }.isEmpty, "SettingsSearch should index \(profileQuery) -> profiles")
        }
        XCTAssertTrue(SettingsSearch.results(for: "内存与缓存").filter {
            $0.modelPage == "内存与缓存"
        }.isEmpty)
        XCTAssertFalse(SettingsSearch.results(for: "DFlash2").filter {
            $0.section == .models && $0.modelPage == ModelPage.acceleration.rawValue
        }.isEmpty)
        XCTAssertFalse(SettingsSearch.results(for: "模型温度路由").filter {
            $0.section == .models && $0.modelPage == ModelPage.miv.rawValue
        }.isEmpty)
    }

    func testRopeYarnTypedParsingValidationAndContextExtensionPresets() throws {
        XCTAssertEqual(MIVRopeScalingMode.allCases.map(\.rawValue), ["off", "dynamic_yarn", "static_yarn"])
        XCTAssertEqual(MIVContextExtensionPreset.allCases.count, 3)

        let validRope = try ModelField.typed([
            "rope_scaling_mode": "static_yarn",
            "rope_yarn_factor": "4.0",
            "rope_yarn_original_max_position_embeddings": "262144",
            "rope_yarn_beta_fast": "32.0",
            "rope_yarn_beta_slow": "1.0",
            "rope_yarn_mscale": "1.1386"
        ], fields: ModelField.engine)
        XCTAssertEqual(validRope["rope_scaling_mode"] as? String, "static_yarn")
        XCTAssertEqual(validRope["rope_yarn_factor"] as? Double, 4.0)
        XCTAssertEqual(validRope["rope_yarn_original_max_position_embeddings"] as? Int, 262_144)
        XCTAssertEqual(validRope["rope_yarn_beta_fast"] as? Double, 32.0)
        XCTAssertEqual(validRope["rope_yarn_beta_slow"] as? Double, 1.0)
        XCTAssertEqual(validRope["rope_yarn_mscale"] as? Double, 1.1386)

        // Auto zero values are valid across modes, including static_yarn with factor = 0 (auto).
        let autoRope = try ModelField.typed([
            "rope_scaling_mode": "static_yarn",
            "rope_yarn_factor": "0",
            "rope_yarn_original_max_position_embeddings": "0",
            "rope_yarn_mscale": "0"
        ], fields: ModelField.engine)
        XCTAssertEqual(autoRope["rope_yarn_factor"] as? Double, 0.0)
        XCTAssertEqual(autoRope["rope_yarn_original_max_position_embeddings"] as? Int, 0)
        XCTAssertEqual(autoRope["rope_yarn_mscale"] as? Double, 0.0)

        // Reject invalid mode, negative/non-finite bounds, beta_fast <= beta_slow, static_yarn 0 < factor <= 1.
        XCTAssertThrowsError(try ModelField.typed(["rope_scaling_mode": "linear"], fields: ModelField.engine))
        for badFactor in ["-1", "-0.1", "nan", "inf"] {
            XCTAssertThrowsError(try ModelField.typed(["rope_yarn_factor": badFactor], fields: ModelField.engine), badFactor)
        }
        for badStaticFactor in ["0.5", "1", "1.0"] {
            XCTAssertThrowsError(try ModelField.typed([
                "rope_scaling_mode": "static_yarn",
                "rope_yarn_factor": badStaticFactor
            ], fields: ModelField.engine), badStaticFactor)
        }
        XCTAssertThrowsError(try ModelField.typed(["rope_yarn_original_max_position_embeddings": "-1"], fields: ModelField.engine))
        for badBeta in ["0", "-1", "nan", "inf"] {
            XCTAssertThrowsError(try ModelField.typed(["rope_yarn_beta_fast": badBeta], fields: ModelField.engine), badBeta)
            XCTAssertThrowsError(try ModelField.typed(["rope_yarn_beta_slow": badBeta], fields: ModelField.engine), badBeta)
        }
        XCTAssertThrowsError(try ModelField.typed([
            "rope_yarn_beta_fast": "1.0",
            "rope_yarn_beta_slow": "1.0"
        ], fields: ModelField.engine))
        XCTAssertThrowsError(try ModelField.typed([
            "rope_yarn_beta_fast": "2.0",
            "rope_yarn_beta_slow": "4.0"
        ], fields: ModelField.engine))
        XCTAssertThrowsError(try ModelField.typed(["rope_yarn_mscale": "-0.1"], fields: ModelField.engine))
        XCTAssertThrowsError(try ModelField.typed(["rope_yarn_mscale": "nan"], fields: ModelField.engine))

        // Inherited cross-field validation in MIVKVAccelValidation.
        XCTAssertNotNil(MIVKVAccelValidation.warning(engine: ["rope_yarn_beta_fast": "0.5"]))
        XCTAssertNil(MIVKVAccelValidation.warning(
            engine: ["rope_yarn_beta_fast": "0.5"],
            inherited: ["rope_yarn_beta_slow": "0.25"]
        ))
        XCTAssertNotNil(MIVKVAccelValidation.warning(engine: ["rope_yarn_beta_slow": "32.0"]))
        XCTAssertNotNil(MIVKVAccelValidation.warning(
            engine: ["rope_yarn_factor": "1.0"],
            inherited: ["rope_scaling_mode": "static_yarn"]
        ))
        XCTAssertNil(MIVKVAccelValidation.warning(
            engine: ["rope_yarn_factor": "0"],
            inherited: ["rope_scaling_mode": "static_yarn"]
        ))

        // Verify 256K / 512K / 1M context-extension presets.
        let expectedContexts: [(MIVContextExtensionPreset, Int, String, String)] = [
            (.native256K, 262_144, "off", "off"),
            (.dynamic512K, 524_288, "dynamic_yarn", "actkv_lite"),
            (.dynamic1MKvMem, 1_048_576, "dynamic_yarn", "kvmem_actkv")
        ]
        for (preset, expectedCtx, expectedRope, expectedKv) in expectedContexts {
            var model = MIVLibraryModel(directory: "/models/qwen3.8-27b")
            preset.apply(to: &model.engine)
            XCTAssertEqual(model.engine["max_context"], String(expectedCtx))
            XCTAssertEqual(model.engine["rope_scaling_mode"], expectedRope)
            XCTAssertEqual(model.engine["kv_accel_mode"], expectedKv)
            XCTAssertNil(MIVKVAccelValidation.warning(engine: model.engine))
            let overlay = try model.overlay()
            let engine = try XCTUnwrap(overlay["engine"] as? [String: Any])
            XCTAssertEqual(engine["max_context"] as? Int, expectedCtx)
            XCTAssertEqual(engine["rope_scaling_mode"] as? String, expectedRope)
            XCTAssertEqual(engine["kv_accel_mode"] as? String, expectedKv)
        }
    }

    func testBuiltInAndCustomModelPresetsSaveApplyAndDelete() throws {
        XCTAssertEqual(MIVModelPreset.allCases, [
            .fullSpeedDFlash2,
            .fullSpeedMTP,
            .longContext512K,
            .extreme1MKvMem,
            .strictNativeLossless
        ])
        XCTAssertEqual(MIVModelPreset.heroDefaults, [.fullSpeedDFlash2, .fullSpeedMTP])

        // All 5 built-in verified optimal presets validate and serialize cleanly.
        for preset in MIVModelPreset.allCases {
            var model = MIVLibraryModel(directory: "/models/Qwen3.8-27B-MIVFP4e")
            preset.apply(to: &model.engine)
            XCTAssertNil(MIVKVAccelValidation.detailedWarning(engine: model.engine), preset.rawValue)
            _ = try model.overlay()
        }

        // Companion draft directory auto-selection matches model family and ranks format by family:
        // - Qwen3.8-27B (Original & Heretic): MIVFP4 > Q8 > BF16
        let draftBF16 = (name: "Qwen3.8-27B-MIVFP4e-DFlash2", directory: "/Volumes/p44pro/models/Qwen3.8-27B-MIVFP4e-DFlash2")
        let draftQ8 = (name: "Qwen3.8-27B-MIVFP4e-DFlash2-Q8", directory: "/Volumes/p44pro/models/Qwen3.8-27B-MIVFP4e-DFlash2-Q8")
        let draftMIVFP4 = (name: "Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4", directory: "/Volumes/p44pro/models/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4")
        let unrelatedMIVFP4 = (name: "OtherModel-70B-DFlash2-MIVFP4", directory: "/Volumes/p44pro/models/OtherModel-70B-DFlash2-MIVFP4")

        for model27B in ["Qwen3.8-27B-MIVFP4e", "Qwen3.8-27B-MIVFP4e-heretic-mlx"] {
            XCTAssertEqual(
                MIVModelPreset.preferredDraftDirectory(forModelName: model27B,
                                                       candidates: [draftBF16, draftQ8, draftMIVFP4, unrelatedMIVFP4]),
                draftMIVFP4.directory
            )
            XCTAssertEqual(
                MIVModelPreset.preferredDraftDirectory(forModelName: model27B,
                                                       candidates: [draftBF16, draftQ8, unrelatedMIVFP4]),
                draftQ8.directory
            )
            XCTAssertEqual(
                MIVModelPreset.preferredDraftDirectory(forModelName: model27B,
                                                       candidates: [draftBF16, unrelatedMIVFP4]),
                draftBF16.directory
            )
        }
        XCTAssertNil(MIVModelPreset.preferredDraftDirectory(forModelName: "Qwen3.8-27B-MIVFP4e", candidates: []))

        // - Qwen4-35B-A3B (Original & Heretic): single-draft fallback prefers v1 over v2 (Q8-v1 > Q8 > Q8-v2 > BF16-v1 > BF16 > BF16-v2 > MIVFP4)
        let qwen4DraftBF16 = (name: "Qwen4-35B-A3B-DFlash2", directory: "/models/Qwen4-35B-A3B-DFlash2")
        let qwen4DraftBF16v2 = (name: "Qwen4-35B-A3B-DFlash2-v2", directory: "/models/Qwen4-35B-A3B-DFlash2-v2")
        let qwen4DraftQ8 = (name: "Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8", directory: "/models/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8")
        let qwen4DraftQ8v1 = (name: "Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1", directory: "/models/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1")
        let qwen4DraftQ8v2 = (name: "Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2", directory: "/models/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2")
        let qwen4DraftQ8PrefixV2Target = (name: "Qwen4-35B-A3B-MIVFP4e-v2-DFlash2-Q8", directory: "/models/Qwen4-35B-A3B-MIVFP4e-v2-DFlash2-Q8")
        let qwen4DraftMIVFP4 = (name: "Qwen4-35B-A3B-MIVFP4e-DFlash2-MIVFP4", directory: "/models/Qwen4-35B-A3B-MIVFP4e-DFlash2-MIVFP4")
        for modelQwen4 in ["Qwen4-35B-A3B-MIVFP4e", "Qwen4-35B-A3B-MIVFP4e-v2", "Qwen4-35B-A3B-MIVFP4e-heretic-mlx", "Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33"] {
            XCTAssertEqual(MIVPresetModelFamily.detect(modelID: modelQwen4), .qwen4_35b_a3b)
            XCTAssertEqual(
                MIVModelPreset.preferredDraftDirectory(forModelName: modelQwen4,
                                                       candidates: [qwen4DraftBF16, qwen4DraftBF16v2, qwen4DraftQ8, qwen4DraftQ8v1, qwen4DraftQ8PrefixV2Target, qwen4DraftQ8v2, qwen4DraftMIVFP4, draftMIVFP4]),
                qwen4DraftQ8v1.directory
            )
            XCTAssertEqual(
                MIVModelPreset.preferredDraftDirectory(forModelName: modelQwen4,
                                                       candidates: [qwen4DraftBF16, qwen4DraftBF16v2, qwen4DraftQ8, qwen4DraftQ8v2, qwen4DraftMIVFP4, draftMIVFP4]),
                qwen4DraftQ8.directory
            )
            XCTAssertEqual(
                MIVModelPreset.preferredDraftDirectory(forModelName: modelQwen4,
                                                       candidates: [qwen4DraftBF16, qwen4DraftBF16v2, qwen4DraftQ8, qwen4DraftQ8PrefixV2Target, qwen4DraftQ8v2, qwen4DraftMIVFP4, draftMIVFP4]),
                modelQwen4 == "Qwen4-35B-A3B-MIVFP4e-v2" ? qwen4DraftQ8PrefixV2Target.directory : qwen4DraftQ8.directory
            )
            XCTAssertEqual(
                MIVModelPreset.preferredDraftDirectory(forModelName: modelQwen4,
                                                       candidates: [qwen4DraftBF16, qwen4DraftBF16v2, qwen4DraftQ8v2, qwen4DraftMIVFP4, draftMIVFP4]),
                qwen4DraftQ8v2.directory
            )
            XCTAssertEqual(
                MIVModelPreset.preferredDraftDirectory(forModelName: modelQwen4,
                                                       candidates: [qwen4DraftBF16, qwen4DraftBF16v2, qwen4DraftMIVFP4, draftMIVFP4]),
                qwen4DraftBF16.directory
            )
            XCTAssertEqual(
                MIVModelPreset.preferredDraftDirectory(forModelName: modelQwen4,
                                                       candidates: [qwen4DraftBF16v2, qwen4DraftMIVFP4, draftMIVFP4]),
                qwen4DraftBF16v2.directory
            )
            XCTAssertEqual(
                MIVModelPreset.preferredDraftDirectory(forModelName: modelQwen4,
                                                       candidates: [qwen4DraftMIVFP4, draftMIVFP4]),
                qwen4DraftMIVFP4.directory
            )
            let pair = MIVModelPreset.preferredQwen4DraftDirectories(
                forModelName: modelQwen4,
                candidates: [qwen4DraftBF16, qwen4DraftBF16v2, qwen4DraftQ8, qwen4DraftQ8v1, qwen4DraftQ8v2, qwen4DraftMIVFP4, draftMIVFP4]
            )
            XCTAssertEqual(pair.v1, qwen4DraftQ8v1.directory)
            XCTAssertEqual(pair.v2, qwen4DraftQ8v2.directory)
        }

        // Qwen4 dual-draft overlay emission across auto / v1 / v2 and single-draft fallback.
        let q4Base = MIVLibraryModel(directory: "/models/Qwen4-35B-A3B-MIVFP4e")
        let q4AutoBoth = q4Base.resolvingCompanionDraft(
            preferredDraftDir: qwen4DraftQ8v1.directory,
            preferredV1DraftDir: qwen4DraftQ8v1.directory,
            preferredV2DraftDir: qwen4DraftQ8v2.directory,
            isDraft: false
        )
        XCTAssertEqual(q4AutoBoth.engine[MIVQwen4DraftPolicy.key], "auto")
        XCTAssertEqual(q4AutoBoth.engine["draft_dir_v1"], qwen4DraftQ8v1.directory)
        XCTAssertEqual(q4AutoBoth.engine["draft_dir_v2"], qwen4DraftQ8v2.directory)
        XCTAssertEqual(q4AutoBoth.engine["draft_dir"], qwen4DraftQ8v1.directory)
        XCTAssertEqual(q4AutoBoth.engine[MIVSpecBackend.key], MIVSpecBackend.dflash2.rawValue)

        var q4PolicyV2 = q4Base
        q4PolicyV2.engine[MIVQwen4DraftPolicy.key] = "v2"
        let q4ResolvedV2 = q4PolicyV2.resolvingCompanionDraft(
            preferredDraftDir: qwen4DraftQ8v1.directory,
            preferredV1DraftDir: qwen4DraftQ8v1.directory,
            preferredV2DraftDir: qwen4DraftQ8v2.directory,
            isDraft: false
        )
        XCTAssertEqual(q4ResolvedV2.engine[MIVQwen4DraftPolicy.key], "v2")
        XCTAssertEqual(q4ResolvedV2.engine["draft_dir"], qwen4DraftQ8v2.directory)

        // Flagship downloads catalog covers all 4 supported models with MIVFP4e, BF16, and drafts.
        let catalog = MIVSupportedDownloadCatalog.models
        XCTAssertEqual(catalog.map(\.title), ["Qwen4-35B-A3B", "Qwen3.8-27B", "Muse-Glimmer-1.5-30B", "Qwen3.8-Flash-Next"])
        XCTAssertEqual(catalog[0].items.compactMap(\.repoId), [
            "scoltzero/Qwen4-35B-A3B-MIVFP4e",
            "scoltzero/Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33",
            "Qwen/Qwen4-35B-A3B",
            "scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1",
            "scoltzero/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v2",
            "incoai/Qwen4-35B-A3B-DFlash2",
            "scoltzero/Qwen4-35B-A3B-DFlash2-v2",
        ])
        XCTAssertEqual(catalog[1].items.compactMap(\.repoId), [
            "scoltzero/Qwen3.8-27B-MIVFP4e",
            "Qwen/Qwen3.8-27B",
            "scoltzero/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4",
            "z-lab/Qwen3.8-27B-DFlash2",
        ])
        XCTAssertEqual(catalog[2].items.compactMap(\.repoId), [
            "scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e",
            "meta-models/Muse-Glimmer-1.5-30B",
            "scoltzero/Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-MIVFP4",
            "meta-models/Muse-Glimmer-1.5-30B-assistant",
        ])
        XCTAssertEqual(catalog[3].items.compactMap(\.repoId), [
            "Qwen/Qwen3.8-Flash-Next",
            "incoai/Qwen3.8-Flash-Next-DFlash2",
        ])

        // - Qwen3.8-Flash-Next (Original & Heretic): Q8 > BF16 > MIVFP4
        let flashDraftBF16 = (name: "Qwen3.8-Flash-Next-DFlash2", directory: "/models/Qwen3.8-Flash-Next-DFlash2")
        let flashDraftQ8 = (name: "Qwen3.8-Flash-Next-DFlash2-Q8", directory: "/models/Qwen3.8-Flash-Next-DFlash2-Q8")
        let flashNextDraft = (name: "Qwen3.8-Flash-Next-DFlash2-MIVFP4", directory: "/models/Qwen3.8-Flash-Next-DFlash2-MIVFP4")
        for modelFlash in ["Qwen3.8-Flash-Next-MIVFP4e-P3", "Qwen3.8-Flash-Next-MIVFP4e-heretic-mlx"] {
            XCTAssertEqual(
                MIVModelPreset.preferredDraftDirectory(forModelName: modelFlash,
                                                       candidates: [flashDraftBF16, flashDraftQ8, flashNextDraft, draftMIVFP4]),
                flashDraftQ8.directory
            )
            XCTAssertEqual(
                MIVModelPreset.preferredDraftDirectory(forModelName: modelFlash,
                                                       candidates: [flashDraftBF16, flashNextDraft, draftMIVFP4]),
                flashDraftBF16.directory
            )
            XCTAssertEqual(
                MIVModelPreset.preferredDraftDirectory(forModelName: modelFlash,
                                                       candidates: [flashNextDraft, draftMIVFP4]),
                flashNextDraft.directory
            )
        }

        // Rejects cross-family companion drafts (e.g. 27B draft must never be picked for Flash-Next or Qwen4-35B).
        XCTAssertNil(
            MIVModelPreset.preferredDraftDirectory(forModelName: "Qwen3.8-Flash-Next-MIVFP4e-P3",
                                                   candidates: [draftMIVFP4, unrelatedMIVFP4])
        )
        XCTAssertNil(
            MIVModelPreset.preferredDraftDirectory(forModelName: "Qwen4-35B-A3B-MIVFP4e",
                                                   candidates: [draftMIVFP4, flashNextDraft])
        )

        // Overlay companion-draft resolution attaches preferredDraftDir when unset/auto/dflash2,
        // while respecting explicit none/mtp, explicit draft_dir/draft_artifact, and draft models.
        let unsetModel = MIVLibraryModel(directory: "/models/Qwen4-35B-A3B-MIVFP4e-heretic-mlx")
        let resolvedUnset = unsetModel.resolvingCompanionDraft(preferredDraftDir: qwen4DraftQ8.directory, isDraft: false)
        XCTAssertEqual(resolvedUnset.engine["draft_dir"], qwen4DraftQ8.directory)
        XCTAssertEqual(resolvedUnset.engine[MIVSpecBackend.key], MIVSpecBackend.dflash2.rawValue)

        var autoModel = MIVLibraryModel(directory: "/models/Qwen4-35B-A3B-MIVFP4e")
        autoModel.engine[MIVSpecBackend.key] = "auto"
        let resolvedAuto = autoModel.resolvingCompanionDraft(preferredDraftDir: qwen4DraftQ8.directory, isDraft: false)
        XCTAssertEqual(resolvedAuto.engine["draft_dir"], qwen4DraftQ8.directory)
        XCTAssertEqual(resolvedAuto.engine[MIVSpecBackend.key], MIVSpecBackend.dflash2.rawValue)

        var dflashEmptyDirModel = MIVLibraryModel(directory: "/models/Qwen4-35B-A3B-MIVFP4e")
        dflashEmptyDirModel.engine[MIVSpecBackend.key] = MIVSpecBackend.dflash2.rawValue
        let resolvedDFlash = dflashEmptyDirModel.resolvingCompanionDraft(preferredDraftDir: qwen4DraftQ8.directory, isDraft: false)
        XCTAssertEqual(resolvedDFlash.engine["draft_dir"], qwen4DraftQ8.directory)
        XCTAssertEqual(resolvedDFlash.engine[MIVSpecBackend.key], MIVSpecBackend.dflash2.rawValue)

        var noneModel = MIVLibraryModel(directory: "/models/Qwen4-35B-A3B-MIVFP4e")
        noneModel.engine[MIVSpecBackend.key] = MIVSpecBackend.none.rawValue
        XCTAssertNil(noneModel.resolvingCompanionDraft(preferredDraftDir: qwen4DraftQ8.directory, isDraft: false).engine["draft_dir"])

        var mtpModel = MIVLibraryModel(directory: "/models/Qwen4-35B-A3B-MIVFP4e")
        mtpModel.engine[MIVSpecBackend.key] = MIVSpecBackend.mtp.rawValue
        XCTAssertNil(mtpModel.resolvingCompanionDraft(preferredDraftDir: qwen4DraftQ8.directory, isDraft: false).engine["draft_dir"])

        var explicitDraftDirModel = MIVLibraryModel(directory: "/models/Qwen4-35B-A3B-MIVFP4e")
        explicitDraftDirModel.engine["draft_dir"] = qwen4DraftMIVFP4.directory
        XCTAssertEqual(
            explicitDraftDirModel.resolvingCompanionDraft(preferredDraftDir: qwen4DraftQ8.directory, isDraft: false).engine["draft_dir"],
            qwen4DraftMIVFP4.directory
        )

        var explicitDraftArtifactModel = MIVLibraryModel(directory: "/models/Qwen4-35B-A3B-MIVFP4e")
        explicitDraftArtifactModel.engine["draft_artifact"] = "/models/custom-draft.miv"
        XCTAssertNil(
            explicitDraftArtifactModel.resolvingCompanionDraft(preferredDraftDir: qwen4DraftQ8.directory, isDraft: false).engine["draft_dir"]
        )

        let draftItself = MIVLibraryModel(directory: qwen4DraftQ8.directory)
        XCTAssertNil(draftItself.resolvingCompanionDraft(preferredDraftDir: qwen4DraftQ8.directory, isDraft: true).engine["draft_dir"])
        XCTAssertNil(unsetModel.resolvingCompanionDraft(preferredDraftDir: nil, isDraft: false).engine["draft_dir"])

        // Re-applying a built-in DFlash2 preset heals stale cross-family draft_dir values.
        var mismatchedFlash = MIVLibraryModel(directory: "/models/Qwen3.8-Flash-Next-MIVFP4e-P3")
        mismatchedFlash.engine["draft_dir"] = draftMIVFP4.directory
        if let preset = MIVBuiltInPreset.lookup(id: "flash_next_dflash2_1m_kvmem",
                                                family: .qwen38_flash_next,
                                                preferredDraftDir: flashNextDraft.directory) {
            preset.apply(to: &mismatchedFlash.engine,
                         preferredDraftDir: flashNextDraft.directory,
                         modelName: "Qwen3.8-Flash-Next-MIVFP4e-P3")
            XCTAssertEqual(mismatchedFlash.engine["draft_dir"], flashNextDraft.directory)

            var clearedFlash = MIVLibraryModel(directory: "/models/Qwen3.8-Flash-Next-MIVFP4e-P3")
            clearedFlash.engine["draft_dir"] = draftMIVFP4.directory
            preset.apply(to: &clearedFlash.engine,
                         preferredDraftDir: nil,
                         modelName: "Qwen3.8-Flash-Next-MIVFP4e-P3")
            XCTAssertNil(clearedFlash.engine["draft_dir"])
        } else {
            XCTFail("Expected flash_next_dflash2_1m_kvmem preset")
        }

        // Preset 1: Full-Speed DFlash2 (256K) — auto-fills preferred draft_dir when empty.
        var fullDFlash = MIVLibraryModel(directory: "/models/Qwen3.8-27B-MIVFP4e")
        MIVModelPreset.fullSpeedDFlash2.apply(to: &fullDFlash.engine, preferredDraftDir: draftMIVFP4.directory)
        XCTAssertEqual(fullDFlash.engine["max_context"], "262144")
        XCTAssertEqual(fullDFlash.engine["kv_dtype"], "affine4_g128")
        XCTAssertEqual(fullDFlash.engine["kv_accel_mode"], "off")
        XCTAssertEqual(fullDFlash.engine["rope_scaling_mode"], "off")
        XCTAssertEqual(fullDFlash.engine["rope_yarn_factor"], "0")
        XCTAssertEqual(fullDFlash.engine["prefill_linear_mode"], "w4a8")
        XCTAssertEqual(fullDFlash.engine["prefill_attention_mode"], "sage2")
        XCTAssertEqual(fullDFlash.engine["prefill_sparse_minference"], "true")
        XCTAssertEqual(fullDFlash.engine[MIVANEMode.key], "off")
        XCTAssertEqual(fullDFlash.engine["spec_backend"], "dflash2")
        XCTAssertEqual(fullDFlash.engine["draft_tokens"], "7")
        XCTAssertEqual(fullDFlash.engine["draft_dir"], draftMIVFP4.directory)
        XCTAssertEqual(MIVModelPreset.matchingHero(engine: fullDFlash.engine), .fullSpeedDFlash2)

        // Preserves user-selected draft_dir instead of overwriting with preferredDraftDir.
        var customDraft = MIVLibraryModel(directory: "/models/Qwen3.8-27B-MIVFP4e")
        customDraft.engine["draft_dir"] = draftQ8.directory
        MIVModelPreset.fullSpeedDFlash2.apply(to: &customDraft.engine, preferredDraftDir: draftMIVFP4.directory)
        XCTAssertEqual(customDraft.engine["draft_dir"], draftQ8.directory)

        // Preset 2: Full-Speed MTP (256K) — same 256K full-speed GPU prefill + built-in MTP (adaptive depth = 0).
        var fullMTP = MIVLibraryModel(directory: "/models/Qwen3.8-27B-MIVFP4e")
        fullMTP.engine["draft_dir"] = draftMIVFP4.directory
        fullMTP.engine["draft_artifact"] = "/models/draft.miv"
        MIVModelPreset.fullSpeedMTP.apply(to: &fullMTP.engine)
        XCTAssertEqual(fullMTP.engine["max_context"], "262144")
        XCTAssertEqual(fullMTP.engine["kv_dtype"], "affine4_g128")
        XCTAssertEqual(fullMTP.engine["kv_accel_mode"], "off")
        XCTAssertEqual(fullMTP.engine["rope_scaling_mode"], "off")
        XCTAssertEqual(fullMTP.engine["rope_yarn_factor"], "0")
        XCTAssertEqual(fullMTP.engine["prefill_linear_mode"], "w4a8")
        XCTAssertEqual(fullMTP.engine["prefill_attention_mode"], "sage2")
        XCTAssertEqual(fullMTP.engine["prefill_sparse_minference"], "true")
        XCTAssertEqual(fullMTP.engine[MIVANEMode.key], "off")
        XCTAssertEqual(fullMTP.engine["spec_backend"], "mtp")
        XCTAssertEqual(fullMTP.engine["draft_tokens"], "0")
        XCTAssertNil(fullMTP.engine["draft_dir"])
        XCTAssertNil(fullMTP.engine["draft_artifact"])
        XCTAssertEqual(MIVModelPreset.matchingHero(engine: fullMTP.engine), .fullSpeedMTP)
        for compatibleDepth in ["0", "4", "5", ""] {
            var variant = fullMTP.engine
            variant["draft_tokens"] = compatibleDepth
            XCTAssertEqual(MIVModelPreset.matchingHero(engine: variant), .fullSpeedMTP, "depth=\(compatibleDepth)")
        }
        var nilDepthVariant = fullMTP.engine
        nilDepthVariant.removeValue(forKey: "draft_tokens")
        XCTAssertEqual(MIVModelPreset.matchingHero(engine: nilDepthVariant), .fullSpeedMTP)

        // Turning KVMem/ActKV-Lite ON clears hero active match cleanly.
        var optedIn = fullMTP.engine
        optedIn["kv_accel_mode"] = "actkv_lite"
        XCTAssertNil(MIVModelPreset.matchingHero(engine: optedIn))

        // Custom preset save / reload / overwrite / apply / delete persistence.
        let suite = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        XCTAssertThrowsError(try MIVModelPresetStore.save(name: "   ", engine: [:], to: defaults))
        XCTAssertThrowsError(try MIVModelPresetStore.save(
            name: "Bad",
            engine: ["kv_accel_mode": "actkv_lite", "actkv_budget_tokens": "1024", "actkv_reserve_tokens": "2048"],
            to: defaults
        ))

        let saved = try MIVModelPresetStore.save(
            name: "Daily Coding 256K",
            engine: fullDFlash.engine,
            generation: ["temp_route_direct_tools": "0.2", "max_tokens": "4096"],
            to: defaults
        )
        XCTAssertEqual(saved.count, 1)
        let loaded = MIVModelPresetStore.load(from: defaults)
        XCTAssertEqual(loaded.count, 1)
        XCTAssertEqual(loaded.first?.name, "Daily Coding 256K")

        var target = MIVLibraryModel(directory: "/models/other")
        loaded[0].apply(to: &target)
        XCTAssertEqual(target.engine["max_context"], "262144")
        XCTAssertEqual(target.engine["spec_backend"], "dflash2")
        XCTAssertEqual(target.generation["temp_phase_tool_call"], "0.2")
        XCTAssertNil(target.generation["temp_route_direct_tools"])

        // Overwrite by same name keeps single entry.
        let updated = try MIVModelPresetStore.save(
            name: "Daily Coding 256K",
            engine: ["max_context": "524288", "kv_accel_mode": "actkv_lite"],
            generation: [:],
            to: defaults
        )
        XCTAssertEqual(updated.count, 1)
        XCTAssertEqual(updated.first?.engine["max_context"], "524288")

        // Delete removes preset cleanly.
        let afterDelete = MIVModelPresetStore.delete(id: updated[0].id, from: defaults)
        XCTAssertTrue(afterDelete.isEmpty)
        XCTAssertTrue(MIVModelPresetStore.load(from: defaults).isEmpty)
    }

    func testSpeculativeDecodingStrictThreeModesAndConditionalVisibility() throws {
        XCTAssertEqual(MIVSpecBackend.allCases.map(\.rawValue), ["none", "mtp", "dflash2"])
        XCTAssertEqual(MIVSpecBackend.resolved(from: nil), .none)
        XCTAssertEqual(MIVSpecBackend.resolved(from: ""), .none)
        XCTAssertEqual(MIVSpecBackend.resolved(from: "auto"), .none)
        XCTAssertEqual(MIVSpecBackend.resolved(from: "mtp"), .mtp)
        XCTAssertEqual(MIVSpecBackend.resolved(from: "dflash2"), .dflash2)

        // Strict conditional UI visibility: none hides all, mtp hides DFlash2, dflash2 hides MTP.
        XCTAssertTrue(ModelField.accelerationFields(for: .none).isEmpty)
        XCTAssertEqual(ModelField.accelerationFields(for: .mtp).map(\.id), ["draft_tokens", "mtp_artifact"])
        XCTAssertEqual(ModelField.accelerationFields(for: .dflash2).map(\.id), ["draft_dir", "draft_artifact", "draft_tokens"])

        // ModelField.typed enforces the strict 3 choices (rejects legacy "auto").
        XCTAssertThrowsError(try ModelField.typed(["spec_backend": "auto"], fields: ModelField.engine))
        for valid in ["none", "mtp", "dflash2"] {
            let typed = try ModelField.typed(["spec_backend": valid], fields: ModelField.engine)
            XCTAssertEqual(typed["spec_backend"] as? String, valid)
        }

        // Legacy saved models with spec_backend == "auto" migrate cleanly without breaking overlay().
        var legacy = MIVLibraryModel(directory: "/models/legacy")
        legacy.engine["spec_backend"] = "auto"
        let migrated = legacy.migratingLegacyANE
        XCTAssertNil(migrated.engine["spec_backend"])
        _ = try legacy.overlay()
    }

    func testPrefillPresetsAndCollapsedSectionValidationDiagnostics() throws {
        XCTAssertEqual(MIVPrefillPreset.allCases, [.routeA, .routeB, .aneW4A8, .nativeOff])

        for preset in MIVPrefillPreset.allCases {
            var engine: [String: String] = [:]
            preset.apply(to: &engine)
            XCTAssertEqual(MIVPrefillPreset.matching(engine: engine), preset, preset.rawValue)
            let typed = try ModelField.typed(engine, fields: ModelField.engine)
            XCTAssertNotNil(typed["prefill_linear_mode"])
            XCTAssertNotNil(typed["prefill_attention_mode"])
            XCTAssertNotNil(typed["prefill_sparse_minference"])
            XCTAssertNotNil(typed[MIVANEMode.key])
        }

        // Route A exact values
        var routeA: [String: String] = [:]
        MIVPrefillPreset.routeA.apply(to: &routeA)
        XCTAssertEqual(routeA["prefill_linear_mode"], "w4a8")
        XCTAssertEqual(routeA["prefill_attention_mode"], "exact_nax")
        XCTAssertEqual(routeA["prefill_sparse_minference"], "false")
        XCTAssertEqual(routeA[MIVANEMode.key], "off")

        // Route B exact values
        var routeB: [String: String] = [:]
        MIVPrefillPreset.routeB.apply(to: &routeB)
        XCTAssertEqual(routeB["prefill_attention_mode"], "sage2")
        XCTAssertEqual(routeB["prefill_sparse_minference"], "true")

        // ANE W4A8 exact values
        var ane: [String: String] = [:]
        MIVPrefillPreset.aneW4A8.apply(to: &ane)
        XCTAssertEqual(ane["prefill_linear_mode"], "w4a8")
        XCTAssertEqual(ane[MIVANEMode.key], "auto")

        // Orthogonal Prefill switches (Route A = W4A8, Route B = Sage2 + MInference default true, ANE = Dual-ANE)
        // + Full Speed / Full Speed + ANE / Lossless Off quick modes.
        var eng: [String: String] = [:]
        MIVPrefillQuickMode.losslessOff.apply(to: &eng)
        XCTAssertEqual(MIVPrefillQuickMode.matching(engine: eng), .losslessOff)
        var sw = MIVPrefillSwitchState(engine: eng)
        XCTAssertFalse(sw.routeA)
        XCTAssertFalse(sw.routeB)
        XCTAssertFalse(sw.ane)
        XCTAssertFalse(sw.sparseMInference)

        // Toggle Route A ON independently (sets w4a8, keeps Route B & ANE off).
        MIVPrefillSwitchState.setRouteA(true, in: &eng)
        sw = MIVPrefillSwitchState(engine: eng)
        XCTAssertTrue(sw.routeA)
        XCTAssertFalse(sw.routeAIsAuto)
        XCTAssertFalse(sw.routeB)
        XCTAssertFalse(sw.ane)
        XCTAssertEqual(eng["prefill_linear_mode"], "w4a8")
        XCTAssertNil(MIVPrefillQuickMode.matching(engine: eng))

        // Toggle Route B ON -> sets sage2 + prefill_sparse_minference = "true"; now matches Full Speed!
        MIVPrefillSwitchState.setRouteB(true, in: &eng)
        sw = MIVPrefillSwitchState(engine: eng)
        XCTAssertTrue(sw.routeA)
        XCTAssertTrue(sw.routeB)
        XCTAssertTrue(sw.sparseMInference)
        XCTAssertFalse(sw.ane)
        XCTAssertEqual(eng["prefill_attention_mode"], "sage2")
        XCTAssertEqual(eng["prefill_sparse_minference"], "true")
        XCTAssertEqual(MIVPrefillQuickMode.matching(engine: eng), .fullSpeed)

        // Toggle ANE ON -> sets auto; now matches Full Speed + ANE!
        MIVPrefillSwitchState.setANE(true, in: &eng)
        sw = MIVPrefillSwitchState(engine: eng)
        XCTAssertTrue(sw.ane)
        XCTAssertEqual(eng[MIVANEMode.key], "auto")
        XCTAssertEqual(MIVPrefillQuickMode.matching(engine: eng), .fullSpeedWithANE)

        // Dense Sage2 (manual override of prefill_sparse_minference = false in Advanced) keeps Route B ON.
        eng["prefill_sparse_minference"] = "false"
        sw = MIVPrefillSwitchState(engine: eng)
        XCTAssertTrue(sw.routeB)
        XCTAssertFalse(sw.sparseMInference)

        // Preserves custom non-off ANE mode when applying Full Speed + ANE.
        eng[MIVANEMode.key] = MIVANEMode.ultraFP16SwiGLU.rawValue
        MIVPrefillQuickMode.fullSpeedWithANE.apply(to: &eng)
        XCTAssertEqual(eng[MIVANEMode.key], MIVANEMode.ultraFP16SwiGLU.rawValue)
        XCTAssertEqual(eng["prefill_linear_mode"], "w4a8")
        XCTAssertEqual(eng["prefill_attention_mode"], "sage2")
        XCTAssertEqual(eng["prefill_sparse_minference"], "true")

        // Turning Route B OFF clears sage2 -> exact_nax and sparse -> false without touching Route A or ANE.
        MIVPrefillSwitchState.setRouteB(false, in: &eng)
        XCTAssertEqual(eng["prefill_attention_mode"], "exact_nax")
        XCTAssertEqual(eng["prefill_sparse_minference"], "false")
        XCTAssertEqual(eng["prefill_linear_mode"], "w4a8")
        XCTAssertEqual(eng[MIVANEMode.key], MIVANEMode.ultraFP16SwiGLU.rawValue)

        // Quick Full Speed turns ANE off and turns Route A + Route B + MInference on.
        MIVPrefillQuickMode.fullSpeed.apply(to: &eng)
        XCTAssertEqual(eng["prefill_linear_mode"], "w4a8")
        XCTAssertEqual(eng["prefill_attention_mode"], "sage2")
        XCTAssertEqual(eng["prefill_sparse_minference"], "true")
        XCTAssertEqual(eng[MIVANEMode.key], "off")
        XCTAssertEqual(MIVPrefillQuickMode.matching(engine: eng), .fullSpeed)

        // Detailed validation pinpoints which collapsed DisclosureGroup has an error.
        XCTAssertEqual(
            MIVKVAccelValidation.detailedWarning(engine: [
                "kv_accel_mode": "actkv_lite",
                "actkv_budget_tokens": "1024",
                "actkv_reserve_tokens": "2048"
            ])?.section,
            .actkv
        )
        XCTAssertEqual(
            MIVKVAccelValidation.detailedWarning(engine: ["kvmem_disk_gb": "-5"])?.section,
            .kvmem
        )
        XCTAssertEqual(
            MIVKVAccelValidation.detailedWarning(engine: [
                "rope_scaling_mode": "static_yarn",
                "rope_yarn_factor": "1.0"
            ])?.section,
            .rope
        )
        XCTAssertEqual(
            MIVKVAccelValidation.detailedWarning(engine: ["prefill_attention_mode": "invalid"])?.section,
            .prefill
        )
        XCTAssertNil(
            MIVKVAccelValidation.detailedWarning(engine: ["max_context": "-1"])?.section
        )
        XCTAssertNotNil(
            MIVKVAccelValidation.detailedWarning(engine: ["max_context": "-1"])
        )
    }

    @MainActor func testModelProfilesGlobalFallbackCRUDAndResetToDefaults() throws {
        let suite = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        var model = MIVLibraryModel(directory: "/models/Qwen3.8-27B-MIVFP4e")
        model.displayName = "Qwen 3.8 27B"
        model.alias = "qwen-fast"
        model.favorite = true
        model.pinned = true
        MIVModelPreset.fullSpeedDFlash2.apply(to: &model.engine)
        model.generation = ["temp_route_thinking_tools": "0.4", "top_p": "0.9", "max_tokens": "4096"]

        // Model-specific profiles (PRIMARY): add, rename, duplicate rejection, update, apply, delete, persist.
        let p1 = try MIVModelPresetStore.saveModelProfile(
            name: "Coding Fast",
            engine: model.engine,
            generation: model.generation,
            into: &model.modelProfiles
        )
        let p2 = try MIVModelPresetStore.saveModelProfile(
            name: "Creative",
            engine: ["max_context": "262144", "kv_dtype": "affine4_g128"],
            generation: ["temp_route_direct_chat": "0.8"],
            into: &model.modelProfiles
        )
        XCTAssertEqual(model.modelProfiles.map(\.name), ["Coding Fast", "Creative"])

        let renamed = try MIVModelPresetStore.renameModelProfile(id: p1.id, to: "Coding 256K", in: &model.modelProfiles)
        XCTAssertEqual(renamed.name, "Coding 256K")
        XCTAssertThrowsError(try MIVModelPresetStore.renameModelProfile(id: p1.id, to: "creative", in: &model.modelProfiles))

        let updated = try MIVModelPresetStore.updateModelProfile(
            id: p2.id,
            engine: ["max_context": "524288", "kv_dtype": "affine4_g128"],
            generation: ["temp_route_direct_chat": "0.85"],
            in: &model.modelProfiles
        )
        XCTAssertEqual(updated.engine["max_context"], "524288")
        XCTAssertEqual(updated.generation["temp_phase_answer"], "0.85")
        XCTAssertNil(updated.generation["temp_route_direct_chat"])

        model.activeProfile = MIVActiveProfileRef(scope: .model, id: p1.id, name: renamed.name)

        // Persist through CoreService and verify JSON round-trip preserves modelProfiles + activeProfile.
        let service = CoreService(defaults: defaults)
        try service.saveModel(model)
        let restored = try XCTUnwrap(CoreService(defaults: defaults).modelLibrary.first)
        XCTAssertEqual(restored.modelProfiles.count, 2)
        XCTAssertEqual(restored.activeProfile, MIVActiveProfileRef(scope: .model, id: p1.id, name: "Coding 256K"))

        // Global fallback profiles: save, rename, update, delete.
        let globals = try MIVModelPresetStore.save(
            name: "Global Default",
            engine: ["max_context": "262144"],
            generation: ["temp_route_direct_chat": "0.7"],
            to: defaults
        )
        let gid = try XCTUnwrap(globals.first?.id)
        let renamedGlobals = try MIVModelPresetStore.rename(id: gid, to: "Global Balanced", in: defaults)
        XCTAssertEqual(renamedGlobals.first?.name, "Global Balanced")
        let updatedGlobals = try MIVModelPresetStore.update(
            id: gid,
            engine: ["max_context": "524288"],
            generation: ["temp_route_direct_chat": "0.65"],
            in: defaults
        )
        XCTAssertEqual(updatedGlobals.first?.engine["max_context"], "524288")
        XCTAssertTrue(MIVModelPresetStore.delete(id: gid, from: defaults).isEmpty)

        // Delete model profile + resetToDefaults restores clean defaults & detaches activeProfile.
        var editable = restored
        MIVModelPresetStore.deleteModelProfile(id: p2.id, from: &editable.modelProfiles)
        XCTAssertEqual(editable.modelProfiles.count, 1)

        editable.resetToDefaults()
        XCTAssertEqual(editable.directory, "/models/Qwen3.8-27B-MIVFP4e")
        XCTAssertEqual(editable.alias, "")
        XCTAssertEqual(editable.displayName, "")
        XCTAssertFalse(editable.favorite)
        XCTAssertFalse(editable.pinned)
        XCTAssertTrue(editable.engine.isEmpty)
        XCTAssertTrue(editable.generation.isEmpty)
        XCTAssertNil(editable.activeProfile)
        XCTAssertEqual(editable.modelProfiles.count, 1)
    }

    func testModelIconTileMatchesOMLX084TaxonomyWithoutEyeOrHare() {
        XCTAssertEqual(ModelIconTile.symbol(for: "vlm"), "text.below.photo")
        XCTAssertEqual(ModelIconTile.symbol(for: "llm"), "text.alignleft")
        XCTAssertEqual(ModelIconTile.symbol(for: "draft"), "text.alignleft")
        XCTAssertEqual(ModelIconTile.symbol(for: "embedding"), "square.stack.3d.up")
        XCTAssertEqual(ModelIconTile.symbol(for: "reranker"), "text.line.first.and.arrowtriangle.forward")
        XCTAssertEqual(ModelIconTile.symbol(for: "decision"), "arrow.triangle.branch")
        XCTAssertEqual(ModelIconTile.symbol(for: "audio_stt"), "waveform.and.mic")
        XCTAssertEqual(ModelIconTile.symbol(for: "audio_tts"), "waveform")
        XCTAssertEqual(ModelIconTile.symbol(for: "audio_sts"), "person.wave.2")
        XCTAssertEqual(ModelIconTile.symbol(for: nil), "text.alignleft")

        // MIVModelMetadata.systemSymbol must delegate to ModelIconTile.symbol(for:) — NEVER "eye" or "hare".
        var vlm = MIVModelMetadata()
        vlm.modelType = "vlm"
        XCTAssertEqual(vlm.systemSymbol, "text.below.photo")
        XCTAssertNotEqual(vlm.systemSymbol, "eye")

        var draft = MIVModelMetadata()
        draft.isDraft = true
        draft.modelType = "draft"
        XCTAssertEqual(draft.systemSymbol, "text.alignleft")
        XCTAssertNotEqual(draft.systemSymbol, "hare")

        var llm = MIVModelMetadata()
        llm.modelType = "llm"
        XCTAssertEqual(llm.systemSymbol, "text.alignleft")
    }

    @MainActor func testNavigationStatePersistsModelDetailSelectionAcrossViewBranchTransitions() {
        let nav = NavigationState()
        XCTAssertFalse(nav.modelDetailActive)
        XCTAssertNil(nav.selectedModel)
        XCTAssertNil(nav.inspectedModelID)

        let model = MIVLibraryModel(directory: "/Volumes/p44pro/models/Qwen3.8-27B-MIVFP4e")
        nav.openModelDetail(model)
        XCTAssertTrue(nav.modelDetailActive)
        XCTAssertEqual(nav.selectedModel, model)
        XCTAssertNil(nav.inspectedModelID)
        XCTAssertEqual(nav.detailTitle, "Qwen3.8-27B-MIVFP4e")
        XCTAssertNil(nav.detailSubtitle)

        nav.openModelDetail(model, page: ModelPage.profiles.rawValue)
        XCTAssertTrue(nav.modelDetailActive)
        XCTAssertEqual(nav.initialModelPage, ModelPage.profiles.rawValue)

        nav.clearModelDetail()
        XCTAssertFalse(nav.modelDetailActive)
        XCTAssertNil(nav.selectedModel)
        XCTAssertNil(nav.initialModelPage)
        XCTAssertNil(nav.detailTitle)
        XCTAssertNil(nav.detailSubtitle)

        nav.openInspectedModel("external-qwen")
        XCTAssertTrue(nav.modelDetailActive)
        XCTAssertNil(nav.selectedModel)
        XCTAssertEqual(nav.inspectedModelID, "external-qwen")
        XCTAssertEqual(nav.detailTitle, "external-qwen")

        nav.clearModelDetail()
        XCTAssertFalse(nav.modelDetailActive)
        XCTAssertNil(nav.inspectedModelID)
    }

    func testUpdaterBaselineV010IgnoresLegacyV003AndCoreOnlyReleases() {
        XCTAssertEqual(MIVReleasesChecker.normalizedVersion(fromTag: "miv-v0.03"), "0.0.3")
        XCTAssertEqual(MIVReleasesChecker.normalizedVersion(fromTag: "miv-v0.02"), "0.0.2")
        XCTAssertEqual(MIVReleasesChecker.normalizedVersion(fromTag: "miv-v0.01"), "0.0.1")
        XCTAssertEqual(MIVReleasesChecker.normalizedVersion(fromTag: "v0.1.0"), "0.1.0")
        XCTAssertNil(MIVReleasesChecker.normalizedVersion(fromTag: "omlx-extend-v0.8.4"))

        XCTAssertFalse(MIVReleasesChecker.isNewer("0.03", than: "0.1.0"))
        XCTAssertFalse(MIVReleasesChecker.isNewer("miv-v0.03", than: "0.1.0"))
        XCTAssertFalse(MIVReleasesChecker.isNewer("0.0.3", than: "0.1.0"))
        XCTAssertFalse(MIVReleasesChecker.isNewer("0.1.0", than: "0.1.0"))
        XCTAssertTrue(MIVReleasesChecker.isNewer("0.1.1", than: "0.1.0"))
        XCTAssertTrue(MIVReleasesChecker.isNewer("0.2.0", than: "0.1.0"))

        XCTAssertFalse(MIVReleasesChecker.isAtLeastBaseline("0.0.3"))
        XCTAssertTrue(MIVReleasesChecker.isAtLeastBaseline("0.1.0"))
        XCTAssertTrue(MIVReleasesChecker.isAtLeastBaseline("0.1.1"))

        let legacyV003 = MIVReleasesChecker.GitHubRelease(
            tag_name: "miv-v0.03",
            name: "ninfer-metal miv-v0.03",
            body: "",
            html_url: "https://github.com/scoltzero/ninfer-metal/releases/tag/miv-v0.03",
            prerelease: false,
            draft: false,
            published_at: nil,
            assets: [.init(name: "ninfer-metal-miv-v0.03.tar.gz", browser_download_url: "https://example.com/core.tar.gz", size: 100)]
        )
        let currentV010 = MIVReleasesChecker.GitHubRelease(
            tag_name: "v0.1.0",
            name: "MIV v0.1.0",
            body: "",
            html_url: "https://github.com/scoltzero/ninfer-metal/releases/tag/v0.1.0",
            prerelease: false,
            draft: false,
            published_at: nil,
            assets: [.init(name: "MIV-v0.1.0-macos-arm64.dmg", browser_download_url: "https://example.com/MIV-v0.1.0-macos-arm64.dmg", size: 600)]
        )
        let futureCoreOnly = MIVReleasesChecker.GitHubRelease(
            tag_name: "v0.1.1",
            name: "MIV Core v0.1.1",
            body: "",
            html_url: "https://github.com/scoltzero/ninfer-metal/releases/tag/v0.1.1",
            prerelease: false,
            draft: false,
            published_at: nil,
            assets: [.init(name: "miv-core-v0.1.1-macos-arm64.tar.gz", browser_download_url: "https://example.com/core.tar.gz", size: 100)]
        )
        let futureApp = MIVReleasesChecker.GitHubRelease(
            tag_name: "v0.1.2",
            name: "MIV v0.1.2",
            body: "",
            html_url: "https://github.com/scoltzero/ninfer-metal/releases/tag/v0.1.2",
            prerelease: false,
            draft: false,
            published_at: nil,
            assets: [.init(name: "MIV-v0.1.2-macos-arm64.dmg", browser_download_url: "https://example.com/MIV-v0.1.2-macos-arm64.dmg", size: 650)]
        )

        XCTAssertNil(MIVReleasesChecker.selectLatestUpdate(from: [legacyV003, currentV010], currentVersion: "0.1.0", channel: .stable))
        XCTAssertNil(MIVReleasesChecker.selectLatestUpdate(from: [legacyV003, currentV010, futureCoreOnly], currentVersion: "0.1.0", channel: .stable))
        let picked = MIVReleasesChecker.selectLatestUpdate(from: [legacyV003, currentV010, futureCoreOnly, futureApp], currentVersion: "0.1.0", channel: .stable)
        XCTAssertEqual(picked?.version, "0.1.2")
        XCTAssertEqual(picked?.tagName, "v0.1.2")
    }

    func testUpdaterV020PreventsSelfLoopAndPicksNewerV021() {
        let releaseV010 = MIVReleasesChecker.GitHubRelease(
            tag_name: "v0.1.0",
            name: "MIV v0.1.0",
            body: "",
            html_url: "https://github.com/scoltzero/ninfer-metal/releases/tag/v0.1.0",
            prerelease: false,
            draft: false,
            published_at: nil,
            assets: [.init(name: "MIV-v0.1.0-macos-arm64.dmg", browser_download_url: "https://example.com/MIV-v0.1.0-macos-arm64.dmg", size: 600)]
        )
        let releaseV020 = MIVReleasesChecker.GitHubRelease(
            tag_name: "v0.2.0",
            name: "MIV v0.2.0",
            body: "",
            html_url: "https://github.com/scoltzero/ninfer-metal/releases/tag/v0.2.0",
            prerelease: false,
            draft: false,
            published_at: nil,
            assets: [.init(name: "MIV-v0.2.0-macos-arm64.dmg", browser_download_url: "https://example.com/MIV-v0.2.0-macos-arm64.dmg", size: 700)]
        )
        let releaseV021 = MIVReleasesChecker.GitHubRelease(
            tag_name: "v0.2.1",
            name: "MIV v0.2.1",
            body: "",
            html_url: "https://github.com/scoltzero/ninfer-metal/releases/tag/v0.2.1",
            prerelease: false,
            draft: false,
            published_at: nil,
            assets: [.init(name: "MIV-v0.2.1-macos-arm64.dmg", browser_download_url: "https://example.com/MIV-v0.2.1-macos-arm64.dmg", size: 710)]
        )

        let fromV010 = MIVReleasesChecker.selectLatestUpdate(from: [releaseV010, releaseV020], currentVersion: "0.1.0", channel: .stable)
        XCTAssertEqual(fromV010?.version, "0.2.0")
        XCTAssertEqual(fromV010?.tagName, "v0.2.0")

        XCTAssertNil(MIVReleasesChecker.selectLatestUpdate(from: [releaseV010, releaseV020], currentVersion: "0.2.0", channel: .stable))

        let fromV020 = MIVReleasesChecker.selectLatestUpdate(from: [releaseV010, releaseV020, releaseV021], currentVersion: "0.2.0", channel: .stable)
        XCTAssertEqual(fromV020?.version, "0.2.1")
        XCTAssertEqual(fromV020?.tagName, "v0.2.1")

        XCTAssertNil(MIVReleasesChecker.selectLatestUpdate(from: [releaseV010, releaseV020, releaseV021], currentVersion: "0.2.1", channel: .stable))

        let releaseV022 = MIVReleasesChecker.GitHubRelease(
            tag_name: "v0.2.2",
            name: "MIV v0.2.2",
            body: "",
            html_url: "https://github.com/scoltzero/ninfer-metal/releases/tag/v0.2.2",
            prerelease: false,
            draft: false,
            published_at: nil,
            assets: [.init(name: "MIV-v0.2.2-macos-arm64.dmg", browser_download_url: "https://example.com/MIV-v0.2.2-macos-arm64.dmg", size: 720)]
        )
        let fromV021 = MIVReleasesChecker.selectLatestUpdate(from: [releaseV010, releaseV020, releaseV021, releaseV022], currentVersion: "0.2.1", channel: .stable)
        XCTAssertEqual(fromV021?.version, "0.2.2")
        XCTAssertEqual(fromV021?.tagName, "v0.2.2")

        let fromV022Beta2 = MIVReleasesChecker.selectLatestUpdate(from: [releaseV010, releaseV020, releaseV021, releaseV022], currentVersion: "0.2.2-beta2", channel: .dev)
        XCTAssertEqual(fromV022Beta2?.version, "0.2.2")
        XCTAssertEqual(fromV022Beta2?.tagName, "v0.2.2")

        XCTAssertNil(MIVReleasesChecker.selectLatestUpdate(from: [releaseV010, releaseV020, releaseV021, releaseV022], currentVersion: "0.2.2", channel: .stable))

        let releaseV023 = MIVReleasesChecker.GitHubRelease(
            tag_name: "v0.2.3",
            name: "MIV v0.2.3",
            body: "",
            html_url: "https://github.com/scoltzero/ninfer-metal/releases/tag/v0.2.3",
            prerelease: false,
            draft: false,
            published_at: nil,
            assets: [.init(name: "MIV-v0.2.3-macos-arm64.dmg", browser_download_url: "https://example.com/MIV-v0.2.3-macos-arm64.dmg", size: 730)]
        )
        let fromV022 = MIVReleasesChecker.selectLatestUpdate(from: [releaseV010, releaseV020, releaseV021, releaseV022, releaseV023], currentVersion: "0.2.2", channel: .stable)
        XCTAssertEqual(fromV022?.version, "0.2.3")
        XCTAssertEqual(fromV022?.tagName, "v0.2.3")

        let fromV023Beta1 = MIVReleasesChecker.selectLatestUpdate(from: [releaseV010, releaseV020, releaseV021, releaseV022, releaseV023], currentVersion: "0.2.3-beta1", channel: .dev)
        XCTAssertEqual(fromV023Beta1?.version, "0.2.3")
        XCTAssertEqual(fromV023Beta1?.tagName, "v0.2.3")

        XCTAssertNil(MIVReleasesChecker.selectLatestUpdate(from: [releaseV010, releaseV020, releaseV021, releaseV022, releaseV023], currentVersion: "0.2.3", channel: .stable))

        let releaseV024 = MIVReleasesChecker.GitHubRelease(
            tag_name: "v0.2.4",
            name: "MIV v0.2.4",
            body: "",
            html_url: "https://github.com/scoltzero/ninfer-metal/releases/tag/v0.2.4",
            prerelease: false,
            draft: false,
            published_at: nil,
            assets: [.init(name: "MIV-v0.2.4-macos-arm64.dmg", browser_download_url: "https://example.com/MIV-v0.2.4-macos-arm64.dmg", size: 740)]
        )
        let fromV023 = MIVReleasesChecker.selectLatestUpdate(from: [releaseV010, releaseV020, releaseV021, releaseV022, releaseV023, releaseV024], currentVersion: "0.2.3", channel: .stable)
        XCTAssertEqual(fromV023?.version, "0.2.4")
        XCTAssertEqual(fromV023?.tagName, "v0.2.4")

        let fromV024Beta1 = MIVReleasesChecker.selectLatestUpdate(from: [releaseV010, releaseV020, releaseV021, releaseV022, releaseV023, releaseV024], currentVersion: "0.2.4-beta1", channel: .dev)
        XCTAssertEqual(fromV024Beta1?.version, "0.2.4")
        XCTAssertEqual(fromV024Beta1?.tagName, "v0.2.4")

        XCTAssertNil(MIVReleasesChecker.selectLatestUpdate(from: [releaseV010, releaseV020, releaseV021, releaseV022, releaseV023, releaseV024], currentVersion: "0.2.4", channel: .stable))
    }

    func testEngramSearchAliasesAndNativeMivTextClassification() throws {
        for query in ["ple_residency", "Engram", "Engram 存储位置", "SSD Offload"] {
            let matches = SettingsSearch.results(for: query).filter {
                $0.section == .models && $0.modelPage == ModelPage.miv.rawValue
            }
            XCTAssertFalse(matches.isEmpty, "SettingsSearch should index \(query) -> MIV Core")
        }
        XCTAssertFalse(SettingsSearch.results(for: "SSD Offload").filter {
            $0.section == .models && $0.modelPage == ModelPage.overview.rawValue
        }.isEmpty, "SettingsSearch should index SSD Offload -> Model Overview")

        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        let cfg: [String: Any] = [
            "model_type": "qwen4_exp",
            "vision_config": ["hidden_size": 1024],
            "text_config": [
                "model_type": "qwen4_exp_text",
                "num_experts": 512,
                "ple_layer_ids": [2],
                "ple_embed_dim": 2560,
                "ngram_size": 3
            ],
        ]
        try JSONSerialization.data(withJSONObject: cfg).write(to: tmp.appendingPathComponent("config.json"))
        let rawMeta = CoreService.inspectModelDirectory(tmp, isInHFCache: false)
        XCTAssertEqual(rawMeta.modelType, "vlm")
        XCTAssertTrue(rawMeta.hasEngramPLE)

        try Data("miv".utf8).write(to: tmp.appendingPathComponent("model.miv"))
        let mivMeta = CoreService.inspectModelDirectory(tmp, isInHFCache: false)
        XCTAssertTrue(mivMeta.hasNativeMIV)
        XCTAssertEqual(mivMeta.modelType, "vlm")
        XCTAssertFalse(mivMeta.hasEmbeddedMTP)
        XCTAssertTrue(mivMeta.hasEngramPLE)

        // Companion decoupled engram artifacts: default engram.miv (Q6) ordered first, Q4 variant preserved,
        // plus real MIV2 header precision probing and Q4-only / Q6-named fallback priority.
        func writeStubEngramMiv(at url: URL, format: String) throws {
            let manifestObj: [String: Any] = [
                "schema": "miv.artifact/2",
                "container_version": 2,
                "objects": [[
                    "id": 0,
                    "name": "model.language_model.layers.2.ple.ngram_embeddings.0",
                    "format": format,
                    "layout": format.hasSuffix("_row_v1") ? "engram_row_interleaved_v1" : "oq_rowsplit_k32_v1",
                ]]
            ]
            let manifestData = try JSONSerialization.data(withJSONObject: manifestObj, options: [])
            var header = Data("MIV2\0\0\0\0".utf8)
            func appendLE32(_ v: UInt32) {
                var le = v.littleEndian
                header.append(Data(bytes: &le, count: 4))
            }
            func appendLE64(_ v: UInt64) {
                var le = v.littleEndian
                header.append(Data(bytes: &le, count: 8))
            }
            appendLE32(2) // version
            appendLE32(64) // header_bytes
            appendLE64(64) // manifest_offset
            appendLE64(UInt64(manifestData.count)) // manifest_bytes
            appendLE64(64 + UInt64(manifestData.count)) // payload_offset
            appendLE64(0) // payload_bytes
            appendLE32(1) // object_count
            appendLE32(0) // manifest_crc (not verified by UI probe)
            appendLE32(0) // header_crc
            appendLE32(0x8) // flags
            var payload = Data()
            payload.append(header)
            payload.append(manifestData)
            try payload.write(to: url)
        }

        try writeStubEngramMiv(at: tmp.appendingPathComponent("engram_q4.miv"), format: "oq_affine_q4_g32_bf16_row_v1")
        try writeStubEngramMiv(at: tmp.appendingPathComponent("engram.miv"), format: "oq_affine_q6_g32_bf16_row_v1")
        let decoupledMeta = CoreService.inspectModelDirectory(tmp, isInHFCache: false)
        XCTAssertEqual(decoupledMeta.engramArtifacts.map(\.fileName), ["engram.miv", "engram_q4.miv"])
        XCTAssertEqual(decoupledMeta.engramArtifacts.map(\.isDefault), [true, false])
        XCTAssertEqual(decoupledMeta.engramArtifacts.map { $0.precisionTag ?? "" }, ["Q6", "Q4"])
        XCTAssertEqual(decoupledMeta.engramArtifacts.map(\.isRowInterleaved), [true, true])

        var selEngine: [String: String] = [:]
        let defSel = MIVEngramSelectionState(engine: selEngine, candidates: decoupledMeta.engramArtifacts)
        XCTAssertTrue(defSel.isUsingDefault)
        XCTAssertEqual(defSel.selectedCandidate?.fileName, "engram.miv")

        // Selecting Q4 sets explicit engram_artifact; selecting Q6 clears it back to auto default.
        MIVEngramSelectionState.select(decoupledMeta.engramArtifacts[1], in: &selEngine, candidates: decoupledMeta.engramArtifacts)
        XCTAssertEqual(selEngine["engram_artifact"], decoupledMeta.engramArtifacts[1].path)
        let q4Sel = MIVEngramSelectionState(engine: selEngine, candidates: decoupledMeta.engramArtifacts)
        XCTAssertFalse(q4Sel.isUsingDefault)
        XCTAssertEqual(q4Sel.selectedCandidate?.precisionTag, "Q4")

        MIVEngramSelectionState.select(decoupledMeta.engramArtifacts[0], in: &selEngine, candidates: decoupledMeta.engramArtifacts)
        XCTAssertNil(selEngine["engram_artifact"])

        // Explicit Q6 preferred over Q4 when engram.miv is absent.
        let namedTmp = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: namedTmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: namedTmp) }
        try Data("miv".utf8).write(to: namedTmp.appendingPathComponent("model.miv"))
        try writeStubEngramMiv(at: namedTmp.appendingPathComponent("engram_q4.miv"), format: "oq_affine_q4_g32_bf16_row_v1")
        try writeStubEngramMiv(at: namedTmp.appendingPathComponent("engram_q6.miv"), format: "oq_affine_q6_g32_bf16_row_v1")
        let namedMeta = CoreService.inspectModelDirectory(namedTmp, isInHFCache: false)
        XCTAssertEqual(namedMeta.engramArtifacts.map(\.fileName), ["engram_q6.miv", "engram_q4.miv"])
        XCTAssertEqual(namedMeta.engramArtifacts.map(\.isDefault), [true, false])

        // Q4-only download automatically promotes engram_q4.miv to default.
        let q4OnlyTmp = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: q4OnlyTmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: q4OnlyTmp) }
        try Data("miv".utf8).write(to: q4OnlyTmp.appendingPathComponent("model.miv"))
        try writeStubEngramMiv(at: q4OnlyTmp.appendingPathComponent("engram_q4.miv"), format: "oq_affine_q4_g32_bf16_row_v1")
        let q4OnlyMeta = CoreService.inspectModelDirectory(q4OnlyTmp, isInHFCache: false)
        XCTAssertEqual(q4OnlyMeta.engramArtifacts.map(\.fileName), ["engram_q4.miv"])
        XCTAssertEqual(q4OnlyMeta.engramArtifacts.map(\.isDefault), [true])
        XCTAssertEqual(q4OnlyMeta.engramArtifacts.first?.precisionTag, "Q4")

        // Non-PLE dense model does not expose SSD Offload switch.
        let denseTmp = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: denseTmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: denseTmp) }
        try JSONSerialization.data(withJSONObject: ["model_type": "qwen3"]).write(to: denseTmp.appendingPathComponent("config.json"))
        let denseMeta = CoreService.inspectModelDirectory(denseTmp, isInHFCache: false)
        XCTAssertFalse(denseMeta.hasEngramPLE)
        XCTAssertTrue(denseMeta.engramArtifacts.isEmpty)
    }

    func testPerModelSsdOffloadToggleStateAndOverlayEmission() throws {
        var engine: [String: String] = [:]
        let initial = MIVPleSsdOffloadState(engine: engine)
        XCTAssertEqual(initial.configuredMode, "auto")
        XCTAssertFalse(initial.isExplicitOverride)
        XCTAssertFalse(initial.isOffloadOn)

        let autoRunningMmap = MIVPleSsdOffloadState(engine: engine, runningEffective: "mmap")
        XCTAssertFalse(autoRunningMmap.isExplicitOverride)
        XCTAssertTrue(autoRunningMmap.isOffloadOn)

        MIVPleSsdOffloadState.setOffload(true, in: &engine)
        XCTAssertEqual(engine["ple_residency"], "mmap")
        let explicitOn = MIVPleSsdOffloadState(engine: engine)
        XCTAssertTrue(explicitOn.isExplicitOverride)
        XCTAssertTrue(explicitOn.isOffloadOn)

        MIVPleSsdOffloadState.setOffload(false, in: &engine)
        XCTAssertEqual(engine["ple_residency"], "resident")
        let explicitOff = MIVPleSsdOffloadState(engine: engine)
        XCTAssertTrue(explicitOff.isExplicitOverride)
        XCTAssertFalse(explicitOff.isOffloadOn)

        MIVPleSsdOffloadState.restoreAuto(in: &engine)
        XCTAssertNil(engine["ple_residency"])

        var inheritedEngine: [String: String] = ["ple_residency": "resident"]
        MIVPleSsdOffloadState.restoreAuto(in: &inheritedEngine, inherited: ["ple_residency": "mmap"])
        XCTAssertEqual(inheritedEngine["ple_residency"], "auto")

        var model = MIVLibraryModel(directory: "/tmp/models/flash-next-p3v2")
        model.engine["ple_residency"] = "mmap"
        model.engine["engram_artifact"] = "~/models/engram_q4.miv"
        let overlay = try model.overlay()
        let overlayEngine = try XCTUnwrap(overlay["engine"] as? [String: Any])
        XCTAssertEqual(overlayEngine["ple_residency"] as? String, "mmap")
        XCTAssertEqual(overlayEngine["engram_artifact"] as? String,
                       ("~/models/engram_q4.miv" as NSString).expandingTildeInPath)
    }

    func testPresetCrossSwitchingHygieneLongContextRouteABAndMTPRange() throws {
        // (a) 1M -> strictNativeLossless resets max_context (262144 default and 131072 custom),
        // disables spec_backend, clears transient KV/RoPE/spec keys, preserves user-owned keys,
        // and passes MIVKVAccelValidation + ModelField.typed.
        var engine: [String: String] = [
            "max_concurrency": "4",
            "memory_budget_gb": "96",
            "ple_residency": "mmap",
            "lora_adapter": "/models/lora-adapter",
            "kvmem_disk_path": "/Volumes/nvme/kvmem",
            "prefix_cache_gb": "12",
            "draft_dir": "/models/draft",
            "draft_artifact": "/models/draft/model.miv",
            "mtp_artifact": "/models/mtp.miv",
            "rope_yarn_original_max_position_embeddings": "262144",
            "rope_yarn_beta_fast": "24.0",
            "rope_yarn_beta_slow": "1.5",
            "rope_yarn_mscale": "1.1"
        ]
        MIVModelPreset.extreme1MKvMem.apply(to: &engine, hasEmbeddedMTP: true)
        XCTAssertEqual(engine["max_context"], "1048576")
        XCTAssertEqual(engine["kv_accel_mode"], "kvmem_actkv")
        XCTAssertEqual(engine["spec_backend"], "mtp")
        XCTAssertEqual(engine["draft_tokens"], "0")

        MIVModelPreset.strictNativeLossless.apply(to: &engine)
        XCTAssertEqual(engine["max_context"], "262144")
        XCTAssertEqual(engine["spec_backend"], "none")
        XCTAssertEqual(engine["kv_dtype"], "bf16")
        XCTAssertEqual(engine["kv_accel_mode"], "off")
        XCTAssertEqual(engine["rope_scaling_mode"], "off")
        XCTAssertEqual(engine["rope_yarn_factor"], "0")
        XCTAssertEqual(engine["prefill_linear_mode"], "bf16")
        XCTAssertEqual(engine["prefill_attention_mode"], "exact_nax")
        XCTAssertEqual(engine["prefill_sparse_minference"], "false")
        XCTAssertEqual(engine[MIVANEMode.key], "off")
        for cleared in [
            "actkv_budget_tokens", "actkv_reserve_tokens", "actkv_sink_pages",
            "actkv_adaptive_budget", "actkv_lrfu_decay", "kvmem_disk_gb",
            "kvmem_recall_top_pages", "rolling_prefix_cache",
            "rope_yarn_original_max_position_embeddings", "rope_yarn_beta_fast",
            "rope_yarn_beta_slow", "rope_yarn_mscale",
            "draft_tokens", "draft_dir", "draft_artifact", "mtp_artifact"
        ] {
            XCTAssertNil(engine[cleared], "Expected \(cleared) to be cleared")
        }
        XCTAssertEqual(engine["max_concurrency"], "4")
        XCTAssertEqual(engine["memory_budget_gb"], "96")
        XCTAssertEqual(engine["ple_residency"], "mmap")
        XCTAssertEqual(engine["lora_adapter"], "/models/lora-adapter")
        XCTAssertEqual(engine["kvmem_disk_path"], "/Volumes/nvme/kvmem")
        XCTAssertEqual(engine["prefix_cache_gb"], "12")
        XCTAssertNil(MIVKVAccelValidation.warning(engine: engine))
        _ = try ModelField.typed(engine, fields: ModelField.engine)

        // Custom nativeContextTokens = 131072 respected by strictNativeLossless and native256K.
        MIVModelPreset.extreme1MKvMem.apply(to: &engine, hasEmbeddedMTP: true)
        MIVModelPreset.strictNativeLossless.apply(to: &engine, nativeContextTokens: 131_072)
        XCTAssertEqual(engine["max_context"], "131072")
        XCTAssertEqual(engine["spec_backend"], "none")
        XCTAssertNil(MIVKVAccelValidation.warning(engine: engine))
        _ = try ModelField.typed(engine, fields: ModelField.engine)

        var ctxEngine: [String: String] = ["kvmem_disk_path": "/Volumes/nvme/kvmem"]
        MIVContextExtensionPreset.dynamic1MKvMem.apply(to: &ctxEngine)
        MIVContextExtensionPreset.native256K.apply(to: &ctxEngine, nativeContextTokens: 131_072)
        XCTAssertEqual(ctxEngine["max_context"], "131072")
        XCTAssertEqual(ctxEngine["kv_accel_mode"], "off")
        XCTAssertNil(ctxEngine["actkv_budget_tokens"])
        XCTAssertNil(ctxEngine["kvmem_disk_gb"])
        XCTAssertNil(ctxEngine["rolling_prefix_cache"])
        XCTAssertEqual(ctxEngine["kvmem_disk_path"], "/Volumes/nvme/kvmem")

        // (b) 512K & 1M apply full Route A+B + smart MTP / preserved DFlash2 / generic fallback.
        for preset in [MIVModelPreset.longContext512K, MIVModelPreset.extreme1MKvMem] {
            // Embedded MTP auto-selected with adaptive depth 0 when unset or "none".
            var mtpEng: [String: String] = [
                "spec_backend": "none",
                "draft_dir": "/models/stale-draft",
                "draft_artifact": "/models/stale-draft/model.miv"
            ]
            preset.apply(to: &mtpEng, preferredDraftDir: "/models/Draft-MIVFP4", hasEmbeddedMTP: true)
            XCTAssertEqual(mtpEng["kv_dtype"], "affine4_g128")
            XCTAssertEqual(mtpEng["prefill_linear_mode"], "w4a8")
            XCTAssertEqual(mtpEng["prefill_attention_mode"], "sage2")
            XCTAssertEqual(mtpEng["prefill_sparse_minference"], "true")
            XCTAssertEqual(mtpEng[MIVANEMode.key], "off")
            XCTAssertEqual(mtpEng["spec_backend"], "mtp")
            XCTAssertEqual(mtpEng["draft_tokens"], "0")
            XCTAssertNil(mtpEng["draft_dir"])
            XCTAssertNil(mtpEng["draft_artifact"])
            XCTAssertNil(MIVKVAccelValidation.warning(engine: mtpEng))
            _ = try ModelField.typed(mtpEng, fields: ModelField.engine)

            // Existing DFlash2 is preserved (both explicit and inherited).
            var dflashEng: [String: String] = [
                "spec_backend": "dflash2",
                "draft_tokens": "7",
                "draft_dir": "/models/Custom-DFlash2"
            ]
            preset.apply(to: &dflashEng, preferredDraftDir: "/models/Other-DFlash2", hasEmbeddedMTP: true)
            XCTAssertEqual(dflashEng["spec_backend"], "dflash2")
            XCTAssertEqual(dflashEng["draft_tokens"], "7")
            XCTAssertEqual(dflashEng["draft_dir"], "/models/Custom-DFlash2")

            var inheritedDFlashEng: [String: String] = [:]
            preset.apply(to: &inheritedDFlashEng,
                         inherited: ["spec_backend": "dflash2"],
                         hasEmbeddedMTP: true)
            XCTAssertNil(inheritedDFlashEng["spec_backend"])

            // Model without embedded MTP falls back to preferredDraftDir DFlash2 when available.
            var fallbackDraftEng: [String: String] = [:]
            preset.apply(to: &fallbackDraftEng, preferredDraftDir: "/models/Companion-DFlash2", hasEmbeddedMTP: false)
            XCTAssertEqual(fallbackDraftEng["spec_backend"], "dflash2")
            XCTAssertEqual(fallbackDraftEng["draft_tokens"], "7")
            XCTAssertEqual(fallbackDraftEng["draft_dir"], "/models/Companion-DFlash2")

            // Generic model without MTP or DFlash2 clears spec_backend & draft_tokens cleanly.
            var genericEng: [String: String] = ["spec_backend": "none", "draft_tokens": "4"]
            preset.apply(to: &genericEng, preferredDraftDir: nil, hasEmbeddedMTP: false)
            XCTAssertNil(genericEng["spec_backend"])
            XCTAssertNil(genericEng["draft_tokens"])
            XCTAssertNil(MIVKVAccelValidation.warning(engine: genericEng))
            _ = try ModelField.typed(genericEng, fields: ModelField.engine)

            let preview = preset.previewEngine(preferredDraftDir: nil, nativeContextTokens: 262_144, hasEmbeddedMTP: true)
            XCTAssertEqual(preview["spec_backend"], "mtp")
            XCTAssertEqual(preview["draft_tokens"], "0")
            XCTAssertEqual(preview["prefill_attention_mode"], "sage2")
            XCTAssertEqual(preview["prefill_sparse_minference"], "true")
        }

        // (c) MTP draft_tokens accepts 0...5 and rejects 6 in both engine and MTP-conditional fields.
        let mtpFields = ModelField.accelerationFields(for: .mtp)
        XCTAssertEqual(try ModelField.typed(["draft_tokens": "5"], fields: mtpFields)["draft_tokens"] as? Int, 5)
        XCTAssertThrowsError(try ModelField.typed(["draft_tokens": "6"], fields: mtpFields))
        XCTAssertEqual(
            try ModelField.typed(["spec_backend": "mtp", "draft_tokens": "5"], fields: ModelField.engine)["draft_tokens"] as? Int,
            5
        )
        XCTAssertThrowsError(
            try ModelField.typed(["spec_backend": "mtp", "draft_tokens": "6"], fields: ModelField.engine)
        )

        // (d) inspectModelDirectory detects embedded MTP from config.json and standalone mtp.miv / mtp.omlxm5.
        let cases: [(name: String, cfg: [String: Any]?, file: String?, expected: Bool)] = [
            ("top_mtp", ["mtp_num_hidden_layers": 1, "max_position_embeddings": 262_144], nil, true),
            ("nested_mtp", ["text_config": ["mtp_num_hidden_layers": 1, "max_position_embeddings": 262_144]], nil, true),
            ("nextn", ["text_config": ["num_nextn_predict_layers": 1]], nil, true),
            ("mtp_miv", ["max_position_embeddings": 131_072], "mtp.miv", true),
            ("mtp_omlxm5", nil, "mtp.omlxm5", true),
            ("none", ["max_position_embeddings": 131_072], nil, false)
        ]
        for item in cases {
            let dir = FileManager.default.temporaryDirectory.appendingPathComponent("miv-mtp-\(item.name)-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: dir) }
            if let cfg = item.cfg {
                try JSONSerialization.data(withJSONObject: cfg).write(to: dir.appendingPathComponent("config.json"))
            }
            if let file = item.file {
                try Data("mtp".utf8).write(to: dir.appendingPathComponent(file))
            }
            let meta = CoreService.inspectModelDirectory(dir, isInHFCache: false)
            XCTAssertEqual(meta.hasEmbeddedMTP, item.expected, item.name)
        }
    }

    func testQwen4MoeMivFP4eWeightFormatLabelAndMetadata() throws {
        let baseTmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("miv-qwen4-moe-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: baseTmp, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: baseTmp) }

        // 1) Qwen4-35B-A3B-MIVFP4e with quantization.bits=4, group_size=64, mode="mivfp4e"
        //    must display "MIVFP4e" (not "oQ4 (g64)"), even when directory name is neutral.
        let vlmDir = baseTmp.appendingPathComponent("neutral-qwen4-artifact")
        try FileManager.default.createDirectory(at: vlmDir, withIntermediateDirectories: true)
        let vlmCfg: [String: Any] = [
            "model_type": "qwen4_moe",
            "vision_config": ["hidden_size": 1024],
            "text_config": [
                "model_type": "qwen4_moe_text",
                "num_experts": 256,
                "mtp_num_hidden_layers": 1,
                "max_position_embeddings": 262_144
            ],
            "quantization": [
                "bits": 4,
                "group_size": 64,
                "mode": "mivfp4e"
            ]
        ]
        try JSONSerialization.data(withJSONObject: vlmCfg).write(to: vlmDir.appendingPathComponent("config.json"))
        try Data("miv".utf8).write(to: vlmDir.appendingPathComponent("model.miv"))

        let vlmMeta = CoreService.inspectModelDirectory(vlmDir, isInHFCache: false)
        XCTAssertEqual(vlmMeta.weightFormat, "MIVFP4e")
        XCTAssertTrue(vlmMeta.hasNativeMIV)
        XCTAssertTrue(vlmMeta.hasEmbeddedMTP)
        XCTAssertEqual(vlmMeta.modelType, "vlm")
        XCTAssertEqual(vlmMeta.capability, .ready)

        // 2) Standard MIVFP4 (non-e) mode displays "MIVFP4" and text-only qwen4_moe classifies as "llm".
        let textOnlyDir = baseTmp.appendingPathComponent("neutral-qwen4-textonly")
        try FileManager.default.createDirectory(at: textOnlyDir, withIntermediateDirectories: true)
        let textCfg: [String: Any] = [
            "model_type": "qwen4_moe",
            "text_config": [
                "model_type": "qwen4_moe_text",
                "num_experts": 256,
                "mtp_num_hidden_layers": 1
            ],
            "quantization": [
                "bits": 4,
                "group_size": 64,
                "mode": "mivfp4"
            ]
        ]
        try JSONSerialization.data(withJSONObject: textCfg).write(to: textOnlyDir.appendingPathComponent("config.json"))
        try Data("miv".utf8).write(to: textOnlyDir.appendingPathComponent("model.miv"))

        let textMeta = CoreService.inspectModelDirectory(textOnlyDir, isInHFCache: false)
        XCTAssertEqual(textMeta.weightFormat, "MIVFP4")
        XCTAssertEqual(textMeta.modelType, "llm")
        XCTAssertTrue(textMeta.hasNativeMIV)
        XCTAssertTrue(textMeta.hasEmbeddedMTP)

        // 3) Affine quantization still renders "oQ4 (g64)".
        let oqDir = baseTmp.appendingPathComponent("neutral-qwen4-oq4")
        try FileManager.default.createDirectory(at: oqDir, withIntermediateDirectories: true)
        let oqCfg: [String: Any] = [
            "model_type": "qwen4_moe",
            "quantization": [
                "bits": 4,
                "group_size": 64,
                "mode": "affine"
            ]
        ]
        try JSONSerialization.data(withJSONObject: oqCfg).write(to: oqDir.appendingPathComponent("config.json"))
        try Data("miv".utf8).write(to: oqDir.appendingPathComponent("model.miv"))

        let oqMeta = CoreService.inspectModelDirectory(oqDir, isInHFCache: false)
        XCTAssertEqual(oqMeta.weightFormat, "oQ4 (g64)")
    }

    func testPerModelStaticBuiltInPresetsAndContextQuickOptions() throws {
        // 1) Explicit model-family detection.
        XCTAssertEqual(
            MIVPresetModelFamily.detect(modelID: "Qwen4-35B-A3B-MIVFP4e", directory: "/models/Qwen4-35B-A3B-MIVFP4e"),
            .qwen4_35b_a3b
        )
        XCTAssertEqual(
            MIVPresetModelFamily.detect(modelID: "Qwen3.8-Flash-Next-MIVFP4e-P3", directory: "/models/Qwen3.8-Flash-Next-MIVFP4e-P3"),
            .qwen38_flash_next
        )
        XCTAssertEqual(
            MIVPresetModelFamily.detect(modelID: "Qwen3.8-27B-MIVFP4e", directory: "/models/Qwen3.8-27B-MIVFP4e"),
            .qwen38_27b
        )
        XCTAssertEqual(
            MIVPresetModelFamily.detect(modelID: "Other-Model", directory: "/models/Other-Model"),
            .generic
        )

        // 2) Qwen4-35B-A3B: static 3 presets, all native 1M (rope=off), KVMem preset keeps ActKV OFF.
        let q4Presets = MIVBuiltInPreset.presets(
            for: .qwen4_35b_a3b,
            preferredDraftDir: "/models/Qwen4-35B-A3B-Dflash2-MIVFP4",
            hasEmbeddedMTP: true
        )
        XCTAssertEqual(q4Presets.map(\.id), [
            "qwen4_35b_dflash2_1m",
            "qwen4_35b_mtp_1m",
            "qwen4_35b_dflash2_1m_kvmem"
        ])
        for preset in q4Presets {
            var eng: [String: String] = ["actkv_budget_tokens": "32768"]
            preset.apply(to: &eng, preferredDraftDir: "/models/Qwen4-35B-A3B-Dflash2-MIVFP4")
            XCTAssertEqual(eng["max_context"], "1048576", preset.id)
            XCTAssertEqual(eng["rope_scaling_mode"], "off", preset.id)
            XCTAssertNil(eng["actkv_budget_tokens"], preset.id)
            XCTAssertNil(MIVKVAccelValidation.detailedWarning(engine: eng), preset.id)
            _ = try ModelField.typed(eng, fields: ModelField.engine)
        }
        var q4KvMem: [String: String] = [:]
        q4Presets[2].apply(to: &q4KvMem, preferredDraftDir: "/models/Qwen4-35B-A3B-Dflash2-MIVFP4")
        XCTAssertEqual(q4KvMem["kv_accel_mode"], "kvmem")
        XCTAssertEqual(q4KvMem["rolling_prefix_cache"], "true")
        XCTAssertEqual(q4KvMem["kvmem_disk_gb"], "-1")
        XCTAssertEqual(q4KvMem["spec_backend"], "dflash2")
        XCTAssertEqual(q4KvMem["draft_dir"], "/models/Qwen4-35B-A3B-Dflash2-MIVFP4")
        XCTAssertEqual(MIVModelContextQuickOption.options(for: .qwen4_35b_a3b).map(\.id), ["q4_35b_native_1m", "q4_35b_native_1m_kvmem"])

        // 3) Qwen3.8-Flash-Next: static 3 presets (256K DFlash2, 256K MTP, 1M Dynamic YaRN + KVMem + concurrency=2).
        let fnPresets = MIVBuiltInPreset.presets(
            for: .qwen38_flash_next,
            preferredDraftDir: "/models/Qwen3.8-Flash-Next-DFlash2-MIVFP4",
            hasEmbeddedMTP: true
        )
        XCTAssertEqual(fnPresets.map(\.id), [
            "flash_next_dflash2_256k",
            "flash_next_mtp_256k",
            "flash_next_dflash2_1m_kvmem"
        ])
        var fnEng: [String: String] = [:]
        fnPresets[2].apply(to: &fnEng, preferredDraftDir: "/models/Qwen3.8-Flash-Next-DFlash2-MIVFP4")
        XCTAssertEqual(fnEng["max_context"], "1048576")
        XCTAssertEqual(fnEng["max_concurrency"], "2")
        XCTAssertEqual(fnEng["rope_scaling_mode"], "dynamic_yarn")
        XCTAssertEqual(fnEng["kv_accel_mode"], "kvmem")
        XCTAssertNil(fnEng["actkv_budget_tokens"])
        XCTAssertNil(MIVKVAccelValidation.detailedWarning(engine: fnEng))
        _ = try ModelField.typed(fnEng, fields: ModelField.engine)
        // Switching back to 256K clears max_concurrency="2" cleanly.
        fnPresets[0].apply(to: &fnEng, preferredDraftDir: "/models/Qwen3.8-Flash-Next-DFlash2-MIVFP4")
        XCTAssertEqual(fnEng["max_context"], "262144")
        XCTAssertEqual(fnEng["rope_scaling_mode"], "off")
        XCTAssertEqual(fnEng["kv_accel_mode"], "off")
        XCTAssertNil(fnEng["max_concurrency"])

        // 4) Qwen3.8-27B: static 4 presets, 1M uses KVMem + Dynamic YaRN + DFlash2 when draft exists.
        let q27Presets = MIVBuiltInPreset.presets(
            for: .qwen38_27b,
            preferredDraftDir: "/models/Qwen3.8-27B-DFlash2-MIVFP4",
            hasEmbeddedMTP: true
        )
        XCTAssertEqual(q27Presets.map(\.id), [
            "qwen38_27b_dflash2_256k",
            "qwen38_27b_mtp_256k",
            "qwen38_27b_1m_kvmem",
            "qwen38_27b_strict_bf16"
        ])
        var q27Long: [String: String] = [:]
        q27Presets[2].apply(to: &q27Long, preferredDraftDir: "/models/Qwen3.8-27B-DFlash2-MIVFP4")
        XCTAssertEqual(q27Long["max_context"], "1048576")
        XCTAssertEqual(q27Long["rope_scaling_mode"], "dynamic_yarn")
        XCTAssertEqual(q27Long["kv_accel_mode"], "kvmem")
        XCTAssertEqual(q27Long["spec_backend"], "dflash2")
        XCTAssertNil(MIVKVAccelValidation.detailedWarning(engine: q27Long))
        _ = try ModelField.typed(q27Long, fields: ModelField.engine)
    }

    @MainActor func testDynamicPhaseTemperatureEnglishSamplingAndLegacy4To3Migration() throws {
        // 1) English sampling top ordering & recommendations
        let topThree = Array(ModelField.generation.prefix(3))
        XCTAssertEqual(topThree.map(\.id), ["top_p", "min_p", "top_k"])
        XCTAssertEqual(topThree.map(\.label), ["Top P", "Min P", "Top K"])
        XCTAssertTrue(topThree[0].detail.contains("0.95"))
        XCTAssertTrue(topThree[1].detail.contains("0.05"))
        XCTAssertTrue(topThree[2].detail.contains("20"))

        // 2) MIVPhaseTemperature defaults, summary, and typed validation
        var gen: [String: String] = [:]
        XCTAssertEqual(MIVPhaseTemperature.summary(in: gen), "0.65 / 0.4 / 0.2")
        MIVPhaseTemperature.populateMissingDefaults(in: &gen)
        XCTAssertEqual(gen["temp_phase_thinking"], "0.65")
        XCTAssertEqual(gen["temp_phase_answer"], "0.4")
        XCTAssertEqual(gen["temp_phase_tool_call"], "0.2")
        let typed = try ModelField.typed(
            ["temp_phase_thinking": "0.65", "temp_phase_answer": "0.4", "temp_phase_tool_call": "0.2",
             "top_p": "0.95", "min_p": "0.05", "top_k": "20"],
            fields: ModelField.generationAll
        )
        XCTAssertEqual(typed["temp_phase_thinking"] as? Double ?? -1, 0.65, accuracy: 1e-6)
        XCTAssertEqual(typed["temp_phase_answer"] as? Double ?? -1, 0.4, accuracy: 1e-6)
        XCTAssertEqual(typed["temp_phase_tool_call"] as? Double ?? -1, 0.2, accuracy: 1e-6)
        XCTAssertEqual(typed["min_p"] as? Double ?? -1, 0.05, accuracy: 1e-6)
        XCTAssertEqual(typed["top_k"] as? Int, 20)

        // 3) 4->3 legacy fallback migration rules:
        //    thinking <- thinking_chat ?? thinking_tools
        //    answer   <- direct_chat   ?? thinking_tools
        //    toolCall <- direct_tools
        var legacyAll: [String: String] = [
            "temp_route_thinking_tools": "0.35",
            "temp_route_thinking_chat": "0.55",
            "temp_route_direct_tools": "0.15",
            "temp_route_direct_chat": "0.75"
        ]
        XCTAssertTrue(MIVPhaseTemperature.migrateLegacyRoutes(in: &legacyAll))
        XCTAssertEqual(legacyAll["temp_phase_thinking"], "0.55")
        XCTAssertEqual(legacyAll["temp_phase_answer"], "0.75")
        XCTAssertEqual(legacyAll["temp_phase_tool_call"], "0.15")
        for key in MIVPhaseTemperature.legacyRouteKeys {
            XCTAssertNil(legacyAll[key])
        }

        var legacyToolsFallback: [String: String] = [
            "temp_route_thinking_tools": "0.42"
        ]
        XCTAssertTrue(MIVPhaseTemperature.migrateLegacyRoutes(in: &legacyToolsFallback))
        XCTAssertEqual(legacyToolsFallback["temp_phase_thinking"], "0.42")
        XCTAssertEqual(legacyToolsFallback["temp_phase_answer"], "0.42")
        XCTAssertNil(legacyToolsFallback["temp_phase_tool_call"])
        XCTAssertNil(legacyToolsFallback["temp_route_thinking_tools"])

        // Explicit new phase keys win over legacy route keys when both exist.
        var mixed: [String: String] = [
            "temp_phase_thinking": "0.68",
            "temp_route_thinking_chat": "0.50",
            "temp_route_direct_tools": "0.18"
        ]
        XCTAssertTrue(MIVPhaseTemperature.migrateLegacyRoutes(in: &mixed))
        XCTAssertEqual(mixed["temp_phase_thinking"], "0.68")
        XCTAssertEqual(mixed["temp_phase_tool_call"], "0.18")
        XCTAssertNil(mixed["temp_route_thinking_chat"])
        XCTAssertNil(mixed["temp_route_direct_tools"])

        // 4) MIVLibraryModel.migratingLegacyANE & CoreService overlay round-trip
        let suite = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let service = CoreService(defaults: defaults)
        try service.setGlobalGeneration(["temp_route_thinking_chat": "0.62", "min_p": "0.05"])
        XCTAssertEqual(service.globalGeneration["temp_phase_thinking"], "0.62")
        XCTAssertNil(service.globalGeneration["temp_route_thinking_chat"])

        var legacyModel = MIVLibraryModel(directory: "/models/legacy-phase")
        legacyModel.generation = [
            "temp_route_thinking_chat": "0.60",
            "temp_route_direct_chat": "0.45",
            "temp_route_direct_tools": "0.22",
            "min_p": "0.05"
        ]
        let migratedModel = legacyModel.migratingLegacyANE
        XCTAssertEqual(migratedModel.generation["temp_phase_thinking"], "0.60")
        XCTAssertEqual(migratedModel.generation["temp_phase_answer"], "0.45")
        XCTAssertEqual(migratedModel.generation["temp_phase_tool_call"], "0.22")
        let overlayGen = try XCTUnwrap(try legacyModel.overlay()["generation"] as? [String: Any])
        XCTAssertEqual(overlayGen["temp_phase_thinking"] as? Double ?? -1, 0.60, accuracy: 1e-6)
        XCTAssertEqual(overlayGen["temp_phase_answer"] as? Double ?? -1, 0.45, accuracy: 1e-6)
        XCTAssertEqual(overlayGen["temp_phase_tool_call"] as? Double ?? -1, 0.22, accuracy: 1e-6)
        XCTAssertEqual(overlayGen["min_p"] as? Double ?? -1, 0.05, accuracy: 1e-6)

        // 5) SettingsSearch finds new English phase temperature & sampling terms
        for query in ["Dynamic Temperature Routing", "Thinking Temperature", "Answer Temperature",
                      "Tool Call Temperature", "temp_phase_thinking", "min_p", "Min P", "Top P", "Top K"] {
            XCTAssertFalse(SettingsSearch.results(for: query).isEmpty, "SettingsSearch missed \(query)")
        }
    }

    func testVisionMaxPixelsValidationPresetsAndOverlayPersistence() throws {
        XCTAssertEqual(MIVVisionMaxPixelsPreset.defaultPixels, 2_073_600)
        XCTAssertEqual(MIVVisionMaxPixelsPreset.p512K.rawValue, 524_288)
        XCTAssertEqual(MIVVisionMaxPixelsPreset.p1M.rawValue, 1_048_576)
        XCTAssertEqual(MIVVisionMaxPixelsPreset.p2M.rawValue, 2_073_600)
        XCTAssertEqual(MIVVisionMaxPixelsPreset.p4M.rawValue, 4_194_304)

        for valid in ["65536", "524288", "2073600", "16777216"] {
            let typed = try ModelField.typed(["vision_max_pixels": valid], fields: ModelField.engine)
            XCTAssertEqual(typed["vision_max_pixels"] as? Int, Int(valid))
        }
        for invalid in ["65535", "16777217", "0", "-1", "abc"] {
            XCTAssertThrowsError(
                try ModelField.typed(["vision_max_pixels": invalid], fields: ModelField.engine),
                "Expected invalid vision_max_pixels '\(invalid)' to throw"
            )
        }

        var model = MIVLibraryModel(directory: "/models/qwen4-vlm")
        model.engine["vision_max_pixels"] = "1048576"
        let overlayEng = try XCTUnwrap(try model.overlay()["engine"] as? [String: Any])
        XCTAssertEqual(overlayEng["vision_max_pixels"] as? Int, 1_048_576)
        XCTAssertFalse(SettingsSearch.results(for: "vision_max_pixels").isEmpty)
        XCTAssertFalse(SettingsSearch.results(for: "视觉").isEmpty)
    }

    func testPinnedOverlaySerializesBooleanField() throws {
        var unpinned = MIVLibraryModel(directory: "/models/worker")
        XCTAssertEqual(try unpinned.overlay()["pinned"] as? Bool, false)

        unpinned.pinned = true
        XCTAssertEqual(try unpinned.overlay()["pinned"] as? Bool, true)
    }

    func testKvMemDiskGbAutoAndSharedPoolValidation() throws {
        let negOne = try ModelField.typed(["kvmem_disk_gb": "-1"], fields: ModelField.engine)
        XCTAssertEqual(negOne["kvmem_disk_gb"] as? Double, -1.0)

        let autoVal = try ModelField.typed(["kvmem_disk_gb": "auto"], fields: ModelField.engine)
        XCTAssertEqual(autoVal["kvmem_disk_gb"] as? Double, -1.0)

        XCTAssertThrowsError(try ModelField.typed(["kvmem_disk_gb": "-0.5"], fields: ModelField.engine))
        XCTAssertThrowsError(try ModelField.typed(["kvmem_disk_gb": "-2"], fields: ModelField.engine))

        XCTAssertNil(
            MIVKVAccelValidation.detailedWarning(
                engine: ["kv_accel_mode": "kvmem", "kvmem_disk_gb": "-1"],
                sharedSsdPoolTotalGB: 100.0,
                sharedSsdPoolEnabled: true
            )
        )
        XCTAssertNil(
            MIVKVAccelValidation.detailedWarning(
                engine: ["kv_accel_mode": "kvmem", "kvmem_disk_gb": "auto"],
                sharedSsdPoolTotalGB: 100.0,
                sharedSsdPoolEnabled: true
            )
        )
        XCTAssertNil(
            MIVKVAccelValidation.detailedWarning(
                engine: ["kv_accel_mode": "kvmem", "kvmem_disk_gb": "100"],
                sharedSsdPoolTotalGB: 100.0,
                sharedSsdPoolEnabled: true
            )
        )

        let overPool = MIVKVAccelValidation.detailedWarning(
            engine: ["kv_accel_mode": "kvmem", "kvmem_disk_gb": "101"],
            sharedSsdPoolTotalGB: 100.0,
            sharedSsdPoolEnabled: true
        )
        XCTAssertEqual(overPool?.section, .kvmem)
        XCTAssertNotNil(overPool?.message)

        let poolOffPos = MIVKVAccelValidation.detailedWarning(
            engine: ["kv_accel_mode": "kvmem", "kvmem_disk_gb": "10"],
            sharedSsdPoolTotalGB: nil,
            sharedSsdPoolEnabled: false
        )
        XCTAssertEqual(poolOffPos?.section, .kvmem)

        XCTAssertNil(
            MIVKVAccelValidation.detailedWarning(
                engine: ["kv_accel_mode": "kvmem", "kvmem_disk_gb": "-1"],
                sharedSsdPoolTotalGB: nil,
                sharedSsdPoolEnabled: false
            )
        )
        XCTAssertNil(
            MIVKVAccelValidation.detailedWarning(
                engine: ["kv_accel_mode": "kvmem", "kvmem_disk_gb": "0"],
                sharedSsdPoolTotalGB: nil,
                sharedSsdPoolEnabled: false
            )
        )

        XCTAssertFalse(SettingsSearch.results(for: "SSD").isEmpty)
        XCTAssertFalse(SettingsSearch.results(for: "冷缓存").isEmpty)
        XCTAssertFalse(SettingsSearch.results(for: "弹性上限").isEmpty)
        XCTAssertFalse(SettingsSearch.results(for: "清空冷缓存").isEmpty)

        let kvDiskField = try XCTUnwrap(ModelField.engine.first(where: { $0.id == "kvmem_disk_gb" }))
        XCTAssertTrue(kvDiskField.detail.contains("共用"))
        XCTAssertTrue(kvDiskField.detail.contains("超过"))
    }

    func testP2InspectModelDirectoryFlagsMissingOrEmptyShards() throws {
        let fm = FileManager.default
        let tmpDir = fm.temporaryDirectory.appendingPathComponent("miv-shard-check-\(UUID().uuidString)")
        try fm.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: tmpDir) }

        let config = #"{"architectures":["Qwen3_5ForConditionalGeneration"],"model_type":"qwen3_5"}"#
        try config.write(to: tmpDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        let index = #"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#
        try index.write(to: tmpDir.appendingPathComponent("model.safetensors.index.json"), atomically: true, encoding: .utf8)
        try Data([1, 2, 3, 4]).write(to: tmpDir.appendingPathComponent("model-00001-of-00002.safetensors"))

        let missingMeta = CoreService.inspectModelDirectory(tmpDir, isInHFCache: false)
        XCTAssertTrue(missingMeta.isIncomplete)
        XCTAssertEqual(missingMeta.missingFiles, ["model-00002-of-00002.safetensors"])
        XCTAssertEqual(missingMeta.capability, .unsupported)

        // Present as 0-byte file must also be flagged incomplete.
        fm.createFile(atPath: tmpDir.appendingPathComponent("model-00002-of-00002.safetensors").path, contents: Data())
        let zeroByteMeta = CoreService.inspectModelDirectory(tmpDir, isInHFCache: false)
        XCTAssertTrue(zeroByteMeta.isIncomplete)
        XCTAssertEqual(zeroByteMeta.capability, .unsupported)

        // Non-empty second shard makes it valid.
        try Data([5, 6, 7, 8]).write(to: tmpDir.appendingPathComponent("model-00002-of-00002.safetensors"))
        let completeMeta = CoreService.inspectModelDirectory(tmpDir, isInHFCache: false)
        XCTAssertFalse(completeMeta.isIncomplete)
        XCTAssertTrue(completeMeta.missingFiles.isEmpty)
        XCTAssertEqual(completeMeta.capability, .needsRepack)
    }

    @MainActor func testMissingEnabledStartupModelIsDisabledAndExcludedFromOverlay() throws {
        let fm = FileManager.default
        let suite = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        let existingDir = fm.temporaryDirectory.appendingPathComponent("miv-existing-\(UUID().uuidString)")
        try fm.createDirectory(at: existingDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: existingDir) }
        let missingDir = fm.temporaryDirectory.appendingPathComponent("miv-missing-\(UUID().uuidString)")
        let tomlFakeDir = "/models/toml-override-\(UUID().uuidString)"

        let service = CoreService(defaults: defaults)
        var existing = MIVLibraryModel(directory: existingDir.path)
        existing.enabled = true
        var missing = MIVLibraryModel(directory: missingDir.path)
        missing.enabled = true
        missing.engine = ["max_context": "65536"]
        var tomlOverride = MIVLibraryModel(directory: tomlFakeDir, sourceID: "toml-variant")
        tomlOverride.enabled = nil

        try service.saveModel(existing)
        try service.saveModel(missing)
        try service.saveModel(tomlOverride)

        // Overlay must force enabled=false on missing enabled model, keep existing enabled=true, and leave nil untouched.
        let overlayURL = try XCTUnwrap(try service.writeModelOverlay())
        defer { try? fm.removeItem(at: overlayURL.deletingLastPathComponent()) }
        let overlayJSON = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: overlayURL)) as? [String: Any])
        let overlayModels = try XCTUnwrap(overlayJSON["models"] as? [[String: Any]])
        let byDir = Dictionary(uniqueKeysWithValues: overlayModels.compactMap { rec in
            (rec["directory"] as? String).map { ($0, rec) }
        })
        XCTAssertEqual(byDir[missingDir.path]?["enabled"] as? Bool, false)
        XCTAssertEqual(byDir[existingDir.path]?["enabled"] as? Bool, true)
        XCTAssertNil(byDir[tomlFakeDir]?["enabled"])

        // disableMissingStartupModels persists enabled=false on missing entry while preserving its settings and sibling entries.
        let skipped = service.disableMissingStartupModels()
        XCTAssertEqual(skipped.map(\.directory), [missingDir.path])

        let restored = CoreService(defaults: defaults)
        let restoredMissing = try XCTUnwrap(restored.modelLibrary.first(where: { $0.directory == missingDir.path }))
        let restoredExisting = try XCTUnwrap(restored.modelLibrary.first(where: { $0.directory == existingDir.path }))
        let restoredTOML = try XCTUnwrap(restored.modelLibrary.first(where: { $0.directory == tomlFakeDir }))
        XCTAssertEqual(restoredMissing.enabled, false)
        XCTAssertEqual(restoredMissing.engine["max_context"], "65536")
        XCTAssertEqual(restoredExisting.enabled, true)
        XCTAssertNil(restoredTOML.enabled)
    }

    func testLibraryPartitionSeparatesDraftModelsAndHidesBF16() {
        func makeItem(_ name: String) -> MIVLibraryModel {
            MIVLibraryModel(directory: "/models/\(name)")
        }

        let mainMIV = makeItem("Qwen3.5-27B-MIVFP4e")
        let mainOQ4 = makeItem("Qwen3-32B-oQ4")
        let mainFP8 = makeItem("DeepSeek-FP8")
        let mainQuantFromBF16 = makeItem("Qwen3-MIVFP4e-from-BF16")
        let draftQ8 = makeItem("Qwen3.5-27B-DFlash2-Q8")
        let draftBF16 = makeItem("Qwen4-35B-A3B-DFlash2")
        let bf16Raw = makeItem("Qwen3.5-27B")
        let bf16Packed = makeItem("Qwen3.5-27B-BF16")

        let metaByDir: [String: MIVModelMetadata] = [
            mainMIV.directory: MIVModelMetadata(weightFormat: "MIVFP4e", hasNativeMIV: true),
            mainOQ4.directory: MIVModelMetadata(weightFormat: "oQ4 (g64)"),
            mainFP8.directory: MIVModelMetadata(weightFormat: "FP8"),
            mainQuantFromBF16.directory: MIVModelMetadata(weightFormat: "MIVFP4e", hasNativeMIV: true),
            draftQ8.directory: MIVModelMetadata(weightFormat: "DFlash2 Q8 (.miv)", hasNativeMIV: true, isDraft: true),
            draftBF16.directory: MIVModelMetadata(weightFormat: "BF16", isDraft: false),
            bf16Raw.directory: MIVModelMetadata(weightFormat: "BF16"),
            bf16Packed.directory: MIVModelMetadata(weightFormat: ".miv", hasNativeMIV: true),
        ]

        let rows = [mainMIV, mainOQ4, mainFP8, mainQuantFromBF16, draftQ8, draftBF16, bf16Raw, bf16Packed]
        let partition = CoreService.partitionLibraryRows(rows) { metaByDir[$0.directory] ?? MIVModelMetadata() }

        XCTAssertEqual(
            partition.mainModels.map(\.apiID),
            ["Qwen3.5-27B-MIVFP4e", "Qwen3-32B-oQ4", "DeepSeek-FP8", "Qwen3-MIVFP4e-from-BF16"]
        )
        XCTAssertEqual(
            partition.draftModels.map(\.apiID),
            ["Qwen3.5-27B-DFlash2-Q8", "Qwen4-35B-A3B-DFlash2"]
        )
        XCTAssertEqual(partition.hiddenBF16Count, 2)
    }

    func testSupportedDownloadCatalogMultiTierMatching() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("miv-catalog-test-\(UUID().uuidString)")
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        func item(_ id: String) -> MIVSupportedDownloadItem {
            let hit = MIVSupportedDownloadCatalog.models.flatMap(\.items).first { $0.id == id }
            return hit!
        }

        func makeMIV2Data(manifestJSON: String) -> Data {
            let manifest = Data(manifestJSON.utf8)
            var header = Data(count: 64)
            let magic = Data("MIV2\0\0\0\0".utf8)
            header.replaceSubrange(0..<8, with: magic)
            var offset: UInt64 = 64
            var length: UInt64 = UInt64(manifest.count)
            header.replaceSubrange(16..<24, with: Data(bytes: &offset, count: 8))
            header.replaceSubrange(24..<32, with: Data(bytes: &length, count: 8))
            return header + manifest
        }

        func makeSafetensorsData(headerJSON: String) -> Data {
            let hdr = Data(headerJSON.utf8)
            var len: UInt64 = UInt64(hdr.count)
            return Data(bytes: &len, count: 8) + hdr + Data(repeating: 0, count: 16)
        }

        func sha16(_ data: Data) -> String {
            SHA256.hash(data: data).prefix(8).map { String(format: "%02x", $0) }.joined()
        }

        func writeJSON(_ obj: [String: Any], to url: URL) throws {
            let data = try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
            try data.write(to: url)
        }

        func makeDir(_ name: String) throws -> URL {
            let dir = root.appendingPathComponent(name, isDirectory: true)
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            return dir
        }

        let qwen4Config: [String: Any] = [
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": [
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "num_experts": 256,
                "ple_layer_ids": [0, 1],
            ],
        ]
        let qwen4Pack: [String: Any] = [
            "schema": "ninfer-metal-model-pack-v1",
            "quant_format": "mivfp4e",
            "engram_artifact": "engram.miv",
            "mtp_artifact": "mtp.miv",
        ]
        let qwen4DraftConfig: [String: Any] = [
            "model_type": "qwen3",
            "architectures": ["DFlash2DraftModel"],
            "num_hidden_layers": 5,
            "hidden_size": 2048,
            "dflash_config": ["target_layer_ids": [19, 23, 27, 31, 35]],
        ]
        let qwen38_27bDraftConfig: [String: Any] = [
            "model_type": "qwen3",
            "architectures": ["DFlash2DraftModel"],
            "num_hidden_layers": 5,
            "hidden_size": 5120,
            "dflash_config": ["target_layer_ids": [5, 19, 33, 47, 61]],
        ]

        // 1. Qwen4-35B-A3B-MIVFP4e-v2 with engram_q4.miv ONLY (+ miv_rotation_basis.safetensors)
        let q4OnlyQ4 = try makeDir("Qwen4-35B-A3B-MIVFP4e-v2-q4only")
        try writeJSON(qwen4Config, to: q4OnlyQ4.appendingPathComponent("config.json"))
        try writeJSON(qwen4Pack, to: q4OnlyQ4.appendingPathComponent("model_pack.json"))
        try makeMIV2Data(manifestJSON: #"{"objects":[]}"#).write(to: q4OnlyQ4.appendingPathComponent("model.miv"))
        try makeMIV2Data(manifestJSON: #"{"objects":[{"format":"oq_affine_q4_g32_bf16_row_v1"}]}"#).write(to: q4OnlyQ4.appendingPathComponent("engram_q4.miv"))
        try makeSafetensorsData(headerJSON: #"{"basis":{}}"#).write(to: q4OnlyQ4.appendingPathComponent("miv_rotation_basis.safetensors"))
        let q4OnlyQ4Meta = CoreService.inspectModelDirectory(q4OnlyQ4, isInHFCache: false)
        XCTAssertFalse(q4OnlyQ4Meta.identity.hasWeightSafetensors)
        XCTAssertTrue(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-mivfp4e"), row: MIVLibraryModel(directory: q4OnlyQ4.path), meta: q4OnlyQ4Meta))
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-bf16"), row: MIVLibraryModel(directory: q4OnlyQ4.path), meta: q4OnlyQ4Meta))

        // 2. Qwen4-35B-A3B-MIVFP4e-v2 with engram.miv (q6) ONLY
        let q4OnlyQ6 = try makeDir("Qwen4-35B-A3B-MIVFP4e-v2")
        try writeJSON(qwen4Config, to: q4OnlyQ6.appendingPathComponent("config.json"))
        try writeJSON(qwen4Pack, to: q4OnlyQ6.appendingPathComponent("model_pack.json"))
        try makeMIV2Data(manifestJSON: #"{"objects":[]}"#).write(to: q4OnlyQ6.appendingPathComponent("model.miv"))
        try makeMIV2Data(manifestJSON: #"{"objects":[{"format":"oq_affine_q6_g32_bf16_row_v1"}]}"#).write(to: q4OnlyQ6.appendingPathComponent("engram.miv"))
        let q4OnlyQ6Meta = CoreService.inspectModelDirectory(q4OnlyQ6, isInHFCache: false)
        XCTAssertTrue(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-mivfp4e"), row: MIVLibraryModel(directory: q4OnlyQ6.path), meta: q4OnlyQ6Meta))

        // 3. Qwen4-35B-A3B-MIVFP4e-v2 missing BOTH engrams -> must NOT match
        let q4NoEngram = try makeDir("Qwen4-35B-A3B-MIVFP4e-v2-no-engram")
        try writeJSON(qwen4Config, to: q4NoEngram.appendingPathComponent("config.json"))
        try writeJSON(qwen4Pack, to: q4NoEngram.appendingPathComponent("model_pack.json"))
        try makeMIV2Data(manifestJSON: #"{"objects":[]}"#).write(to: q4NoEngram.appendingPathComponent("model.miv"))
        let q4NoEngramMeta = CoreService.inspectModelDirectory(q4NoEngram, isInHFCache: false)
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-mivfp4e"), row: MIVLibraryModel(directory: q4NoEngram.path), meta: q4NoEngramMeta))

        // 4. Arbitrarily renamed directory matched via content/manifest metadata
        let q4Renamed = try makeDir("my-renamed-qwen4")
        try writeJSON(qwen4Config, to: q4Renamed.appendingPathComponent("config.json"))
        try writeJSON(qwen4Pack, to: q4Renamed.appendingPathComponent("model_pack.json"))
        let manifestStr = #"{"objects":[{"name":"w"}]}"#
        try makeMIV2Data(manifestJSON: manifestStr).write(to: q4Renamed.appendingPathComponent("model.miv"))
        try makeMIV2Data(manifestJSON: #"{"objects":[{"format":"oq_affine_q4_g32_bf16_row_v1"}]}"#).write(to: q4Renamed.appendingPathComponent("engram_q4.miv"))
        let q4RenamedMeta = CoreService.inspectModelDirectory(q4Renamed, isInHFCache: false)
        XCTAssertEqual(q4RenamedMeta.identity.mivManifestSHA16, sha16(Data(manifestStr.utf8)))
        XCTAssertTrue(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-mivfp4e"), row: MIVLibraryModel(directory: q4Renamed.path), meta: q4RenamedMeta))

        // 5. Derivative variant (heretic-mlx) excluded both by folder name AND reproduce/reproduce.json
        let hereticNamed = try makeDir("Qwen4-35B-A3B-MIVFP4e-heretic-mlx")
        try writeJSON(qwen4Config, to: hereticNamed.appendingPathComponent("config.json"))
        try writeJSON(qwen4Pack, to: hereticNamed.appendingPathComponent("model_pack.json"))
        try makeMIV2Data(manifestJSON: #"{"objects":[]}"#).write(to: hereticNamed.appendingPathComponent("model.miv"))
        try makeMIV2Data(manifestJSON: #"{"objects":[{"format":"oq_affine_q6_g32_bf16_row_v1"}]}"#).write(to: hereticNamed.appendingPathComponent("engram.miv"))
        let hereticNamedMeta = CoreService.inspectModelDirectory(hereticNamed, isInHFCache: false)
        XCTAssertTrue(hereticNamedMeta.identity.isDerivativeVariant)
        XCTAssertEqual(hereticNamedMeta.capability, .ready)
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-mivfp4e"), row: MIVLibraryModel(directory: hereticNamed.path), meta: hereticNamedMeta))

        let hereticRenamed = try makeDir("my-custom-export")
        try writeJSON(qwen4Config, to: hereticRenamed.appendingPathComponent("config.json"))
        try writeJSON(qwen4Pack, to: hereticRenamed.appendingPathComponent("model_pack.json"))
        try makeMIV2Data(manifestJSON: #"{"objects":[]}"#).write(to: hereticRenamed.appendingPathComponent("model.miv"))
        try makeMIV2Data(manifestJSON: #"{"objects":[{"format":"oq_affine_q6_g32_bf16_row_v1"}]}"#).write(to: hereticRenamed.appendingPathComponent("engram.miv"))
        let reproDir = hereticRenamed.appendingPathComponent("reproduce", isDirectory: true)
        try fm.createDirectory(at: reproDir, withIntermediateDirectories: true)
        try writeJSON(["variant": "heretic-trial-38"], to: reproDir.appendingPathComponent("reproduce.json"))
        let hereticRenamedMeta = CoreService.inspectModelDirectory(hereticRenamed, isInHFCache: false)
        XCTAssertTrue(hereticRenamedMeta.identity.isDerivativeVariant)
        XCTAssertEqual(hereticRenamedMeta.capability, .ready)
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-mivfp4e"), row: MIVLibraryModel(directory: hereticRenamed.path), meta: hereticRenamedMeta))

        // 6. ThinkDistill-BF16 and renamed my-draft-v2 match BF16 v2 (NOT v1)
        let stHeader = #"{"t":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#
        let thinkDistill = try makeDir("Qwen4-35B-A3B-DFlash2-ThinkDistill-BF16")
        try writeJSON(qwen4DraftConfig, to: thinkDistill.appendingPathComponent("config.json"))
        try makeSafetensorsData(headerJSON: stHeader).write(to: thinkDistill.appendingPathComponent("model.safetensors"))
        try "# Qwen4-35B-A3B-DFlash2-v2\n\nSelf-distilled BF16 checkpoint.".write(to: thinkDistill.appendingPathComponent("README.md"), atomically: true, encoding: .utf8)
        let thinkDistillMeta = CoreService.inspectModelDirectory(thinkDistill, isInHFCache: false)
        XCTAssertEqual(thinkDistillMeta.identity.safetensorsHeaderSHA16, sha16(Data(stHeader.utf8)))
        XCTAssertTrue(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-draft-bf16-v2"), row: MIVLibraryModel(directory: thinkDistill.path), meta: thinkDistillMeta))
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-draft-bf16-v1"), row: MIVLibraryModel(directory: thinkDistill.path), meta: thinkDistillMeta))

        let renamedDraftV2 = try makeDir("my-draft-v2")
        try writeJSON(qwen4DraftConfig, to: renamedDraftV2.appendingPathComponent("config.json"))
        try makeSafetensorsData(headerJSON: stHeader).write(to: renamedDraftV2.appendingPathComponent("model.safetensors"))
        try "# Qwen4-35B-A3B-DFlash2-v2\n".write(to: renamedDraftV2.appendingPathComponent("README.md"), atomically: true, encoding: .utf8)
        let renamedDraftV2Meta = CoreService.inspectModelDirectory(renamedDraftV2, isInHFCache: false)
        XCTAssertTrue(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-draft-bf16-v2"), row: MIVLibraryModel(directory: renamedDraftV2.path), meta: renamedDraftV2Meta))
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-draft-bf16-v1"), row: MIVLibraryModel(directory: renamedDraftV2.path), meta: renamedDraftV2Meta))

        // 7. incoai v1 matches BF16 v1 (NOT v2)
        let incoaiV1 = try makeDir("Qwen4-35B-A3B-DFlash2")
        try writeJSON(qwen4DraftConfig, to: incoaiV1.appendingPathComponent("config.json"))
        try makeSafetensorsData(headerJSON: stHeader).write(to: incoaiV1.appendingPathComponent("model.safetensors"))
        try "# Qwen4-35B-A3B-DFlash2\n".write(to: incoaiV1.appendingPathComponent("README.md"), atomically: true, encoding: .utf8)
        let incoaiV1Meta = CoreService.inspectModelDirectory(incoaiV1, isInHFCache: false)
        XCTAssertTrue(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-draft-bf16-v1"), row: MIVLibraryModel(directory: incoaiV1.path), meta: incoaiV1Meta))
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-draft-bf16-v2"), row: MIVLibraryModel(directory: incoaiV1.path), meta: incoaiV1Meta))

        // 8. DFlash2-Q8 v1 vs v2 distinguished by conversion metadata / manifest SHA-16 even when renamed
        let q8v1 = try makeDir("alpha-draft-a")
        try writeJSON(qwen4DraftConfig, to: q8v1.appendingPathComponent("config.json"))
        try writeJSON(["quant_format": "dflash2_q8", "dflash2_quant": "q8"], to: q8v1.appendingPathComponent("model_pack.json"))
        try makeMIV2Data(manifestJSON: #"{"objects":[]}"#).write(to: q8v1.appendingPathComponent("model.miv"))
        try writeJSON(["artifact_sha256": "74215685f319004c934802042b80f922", "source_repo": "incoai/Qwen4-35B-A3B-DFlash2"], to: q8v1.appendingPathComponent("model.miv.conversion.json"))
        let q8v1Meta = CoreService.inspectModelDirectory(q8v1, isInHFCache: false)
        XCTAssertTrue(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-draft-q8-v1"), row: MIVLibraryModel(directory: q8v1.path), meta: q8v1Meta))
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-draft-q8-v2"), row: MIVLibraryModel(directory: q8v1.path), meta: q8v1Meta))

        let q8v2 = try makeDir("beta-draft-b")
        try writeJSON(qwen4DraftConfig, to: q8v2.appendingPathComponent("config.json"))
        try writeJSON(["quant_format": "dflash2_q8", "dflash2_quant": "q8"], to: q8v2.appendingPathComponent("model_pack.json"))
        try makeMIV2Data(manifestJSON: #"{"objects":[]}"#).write(to: q8v2.appendingPathComponent("model.miv"))
        try writeJSON(["artifact_sha256": "f73919e41e2bbe984a67e178915c070d", "source_repo": "Qwen4-35B-A3B-DFlash2-ThinkDistill-BF16"], to: q8v2.appendingPathComponent("model.miv.conversion.json"))
        let q8v2Meta = CoreService.inspectModelDirectory(q8v2, isInHFCache: false)
        XCTAssertTrue(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-draft-q8-v2"), row: MIVLibraryModel(directory: q8v2.path), meta: q8v2Meta))
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-draft-q8-v1"), row: MIVLibraryModel(directory: q8v2.path), meta: q8v2Meta))

        // 9. In-place repacked BF16 draft (model.safetensors + model.miv dflash2_bf16)
        let zlabRepacked = try makeDir("Qwen3.8-27B-DFlash2")
        try writeJSON(qwen38_27bDraftConfig, to: zlabRepacked.appendingPathComponent("config.json"))
        try writeJSON(["quant_format": "dflash2_bf16", "dflash2_quant": "bf16"], to: zlabRepacked.appendingPathComponent("model_pack.json"))
        try makeSafetensorsData(headerJSON: stHeader).write(to: zlabRepacked.appendingPathComponent("model.safetensors"))
        try makeMIV2Data(manifestJSON: #"{"objects":[]}"#).write(to: zlabRepacked.appendingPathComponent("model.miv"))
        let zlabMeta = CoreService.inspectModelDirectory(zlabRepacked, isInHFCache: false)
        XCTAssertTrue(MIVSupportedDownloadCatalog.matches(item("qwen38-27b-draft-bf16"), row: MIVLibraryModel(directory: zlabRepacked.path), meta: zlabMeta))
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("qwen38-27b-draft-mivfp4"), row: MIVLibraryModel(directory: zlabRepacked.path), meta: zlabMeta))

        // 10. HF cache snapshot directory matched via sourceRepoID
        var hfMeta = MIVModelMetadata(weightFormat: "BF16")
        hfMeta.identity.hasWeightSafetensors = true
        hfMeta.identity.sourceRepoID = "Qwen/Qwen3.8-27B"
        XCTAssertTrue(MIVSupportedDownloadCatalog.matches(
            item("qwen38-27b-bf16"),
            row: MIVLibraryModel(directory: "/cache/models--Qwen--Qwen3.8-27B/snapshots/0123456789abcdef"),
            meta: hfMeta
        ))

        // 11. Incomplete download never matches
        var incompleteMeta = q4OnlyQ6Meta
        incompleteMeta.isIncomplete = true
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-mivfp4e"), row: MIVLibraryModel(directory: q4OnlyQ6.path), meta: incompleteMeta))

        // 12. MIV00001 header SHA-16 & Engram Q6/Q4 format inspection + heretic-mlx trial33 mutual exclusion
        func makeMIV0Data(manifestJSON: String) -> Data {
            let manifest = Data(manifestJSON.utf8)
            var header = Data(count: 64)
            let magic = Data("MIV00001".utf8)
            header.replaceSubrange(0..<8, with: magic)
            var offset: UInt64 = 64
            var length: UInt64 = UInt64(manifest.count)
            header.replaceSubrange(16..<24, with: Data(bytes: &offset, count: 8))
            header.replaceSubrange(24..<32, with: Data(bytes: &length, count: 8))
            return header + manifest
        }

        let trial33Named = try makeDir("Qwen4-35B-A3B-MIVFP4e-heretic-mlx-trial33")
        try writeJSON(qwen4Config, to: trial33Named.appendingPathComponent("config.json"))
        try writeJSON(qwen4Pack, to: trial33Named.appendingPathComponent("model_pack.json"))
        let t33Manifest = #"{"objects":[{"name":"heretic_t33"}]}"#
        try makeMIV0Data(manifestJSON: t33Manifest).write(to: trial33Named.appendingPathComponent("model.miv"))
        try makeMIV0Data(manifestJSON: #"{"objects":[{"format":"oq_affine_q6_g32_bf16_row_v1"}]}"#).write(to: trial33Named.appendingPathComponent("engram.miv"))
        try makeMIV0Data(manifestJSON: #"{"objects":[{"format":"oq_affine_q4_g32_bf16_row_v1"}]}"#).write(to: trial33Named.appendingPathComponent("engram_q4.miv"))
        let t33Meta = CoreService.inspectModelDirectory(trial33Named, isInHFCache: false)
        XCTAssertEqual(t33Meta.identity.mivManifestSHA16, sha16(Data(t33Manifest.utf8)))
        XCTAssertEqual(t33Meta.engramArtifacts.first(where: { $0.fileName == "engram.miv" })?.precisionTag, "Q6")
        XCTAssertEqual(t33Meta.engramArtifacts.first(where: { $0.fileName == "engram.miv" })?.isRowInterleaved, true)
        XCTAssertEqual(t33Meta.engramArtifacts.first(where: { $0.fileName == "engram_q4.miv" })?.precisionTag, "Q4")
        XCTAssertEqual(t33Meta.engramArtifacts.first(where: { $0.fileName == "engram_q4.miv" })?.isRowInterleaved, true)
        XCTAssertTrue(t33Meta.identity.isDerivativeVariant)
        XCTAssertEqual(t33Meta.identity.derivativeFamily, "heretic-mlx")
        XCTAssertEqual(t33Meta.identity.derivativeTrialID, 33)
        XCTAssertEqual(t33Meta.capability, .ready)
        XCTAssertTrue(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-mivfp4e-heretic-trial33"), row: MIVLibraryModel(directory: trial33Named.path), meta: t33Meta))
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-mivfp4e"), row: MIVLibraryModel(directory: trial33Named.path), meta: t33Meta))
        let t33Partition = CoreService.partitionLibraryRows([MIVLibraryModel(directory: trial33Named.path)]) { _ in t33Meta }
        XCTAssertEqual(t33Partition.mainModels.count, 1)
        XCTAssertTrue(t33Partition.draftModels.isEmpty)

        // Renamed trial33 matched via reproduce/reproduce.json selected_trial=33
        let trial33Renamed = try makeDir("my-renamed-uncensored-export")
        try writeJSON(qwen4Config, to: trial33Renamed.appendingPathComponent("config.json"))
        try writeJSON(qwen4Pack, to: trial33Renamed.appendingPathComponent("model_pack.json"))
        try makeMIV0Data(manifestJSON: #"{"objects":[]}"#).write(to: trial33Renamed.appendingPathComponent("model.miv"))
        try makeMIV0Data(manifestJSON: #"{"objects":[{"format":"oq_affine_q6_g32_bf16_row_v1"}]}"#).write(to: trial33Renamed.appendingPathComponent("engram.miv"))
        let t33ReproDir = trial33Renamed.appendingPathComponent("reproduce", isDirectory: true)
        try fm.createDirectory(at: t33ReproDir, withIntermediateDirectories: true)
        try writeJSON(["format_version": "heretic-mlx-1", "selected_trial": 33], to: t33ReproDir.appendingPathComponent("reproduce.json"))
        let t33RenamedMeta = CoreService.inspectModelDirectory(trial33Renamed, isInHFCache: false)
        XCTAssertTrue(t33RenamedMeta.identity.isDerivativeVariant)
        XCTAssertEqual(t33RenamedMeta.identity.derivativeFamily, "heretic-mlx")
        XCTAssertEqual(t33RenamedMeta.identity.derivativeTrialID, 33)
        XCTAssertTrue(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-mivfp4e-heretic-trial33"), row: MIVLibraryModel(directory: trial33Renamed.path), meta: t33RenamedMeta))
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-mivfp4e"), row: MIVLibraryModel(directory: trial33Renamed.path), meta: t33RenamedMeta))

        // Original Qwen4 must NOT match heretic trial33; other heretic trials match neither
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-mivfp4e-heretic-trial33"), row: MIVLibraryModel(directory: q4OnlyQ6.path), meta: q4OnlyQ6Meta))
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-mivfp4e-heretic-trial33"), row: MIVLibraryModel(directory: hereticNamed.path), meta: hereticNamedMeta))
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("qwen4-35b-mivfp4e-heretic-trial33"), row: MIVLibraryModel(directory: hereticRenamed.path), meta: hereticRenamedMeta))
    }

    func testMuseGlimmer15FamilyPresetsDraftsAndCatalogMatching() throws {
        // 1. Family detection
        for name in ["Muse-Glimmer-1.5-30B-MIVFP4e", "Muse-Glimmer-1.5-30B-MIVFP4e-Text", "Muse-Glimmer-1.5-30B-assistant"] {
            XCTAssertEqual(MIVPresetModelFamily.detect(modelID: name), .muse_glimmer_15_30b, name)
        }

        // 2. Companion draft ranking: MIVFP4 > Q8 > BF16 / -assistant, rejecting cross-family drafts
        let museMIVFP4 = (name: "Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-MIVFP4", directory: "/models/Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-MIVFP4")
        let museQ8 = (name: "Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-Q8", directory: "/models/Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-Q8")
        let museBF16 = (name: "Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-BF16", directory: "/models/Muse-Glimmer-1.5-30B-MIVFP4e-DFlash2-BF16")
        let museAssistant = (name: "Muse-Glimmer-1.5-30B-assistant", directory: "/models/Muse-Glimmer-1.5-30B-assistant")
        let q27bDraft = (name: "Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4", directory: "/models/Qwen3.8-27B-MIVFP4e-DFlash2-MIVFP4")
        let q4Draft = (name: "Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1", directory: "/models/Qwen4-35B-A3B-MIVFP4e-DFlash2-Q8-v1")

        XCTAssertEqual(
            MIVModelPreset.preferredDraftDirectory(forModelName: "Muse-Glimmer-1.5-30B-MIVFP4e",
                                                   candidates: [museAssistant, museBF16, museQ8, museMIVFP4, q27bDraft, q4Draft]),
            museMIVFP4.directory
        )
        XCTAssertEqual(
            MIVModelPreset.preferredDraftDirectory(forModelName: "Muse-Glimmer-1.5-30B-MIVFP4e",
                                                   candidates: [museAssistant, museBF16, museQ8, q27bDraft]),
            museQ8.directory
        )
        XCTAssertEqual(
            MIVModelPreset.preferredDraftDirectory(forModelName: "Muse-Glimmer-1.5-30B-MIVFP4e",
                                                   candidates: [museAssistant, q27bDraft, q4Draft]),
            museAssistant.directory
        )
        XCTAssertNil(
            MIVModelPreset.preferredDraftDirectory(forModelName: "Muse-Glimmer-1.5-30B-MIVFP4e",
                                                   candidates: [q27bDraft, q4Draft])
        )

        // 3. Built-in presets & context quick options (no dead MTP preset, hybrid KV via bf16, draft_tokens=0 auto)
        let presets = MIVBuiltInPreset.presets(for: .muse_glimmer_15_30b, preferredDraftDir: museMIVFP4.directory, hasEmbeddedMTP: false)
        XCTAssertEqual(presets.map(\.id), [
            "muse_glimmer_15_30b_dflash2_256k",
            "muse_glimmer_15_30b_dflash2_1m_kvmem",
            "muse_glimmer_15_30b_strict_bf16"
        ])
        for preset in presets {
            var model = MIVLibraryModel(directory: "/models/Muse-Glimmer-1.5-30B-MIVFP4e")
            preset.apply(to: &model.engine, preferredDraftDir: museMIVFP4.directory, modelName: "Muse-Glimmer-1.5-30B-MIVFP4e")
            XCTAssertEqual(model.engine["kv_dtype"], "bf16")
            XCTAssertEqual(model.engine["prefill_attention_mode"], "exact_nax")
            XCTAssertEqual(model.engine["rope_scaling_mode"], "off")
            if preset.id != "muse_glimmer_15_30b_strict_bf16" {
                XCTAssertEqual(model.engine["draft_tokens"], "0")
                XCTAssertEqual(model.engine["draft_dir"], museMIVFP4.directory)
            }
            XCTAssertNil(MIVKVAccelValidation.detailedWarning(engine: model.engine))
            _ = try model.overlay()
        }

        let quickOpts = MIVModelContextQuickOption.options(for: .muse_glimmer_15_30b)
        XCTAssertEqual(quickOpts.map(\.id), ["muse15_native_256k", "muse15_native_1m", "muse15_native_1m_kvmem"])
        XCTAssertTrue(quickOpts.allSatisfy { $0.ropeMode == .off })

        // Legacy hero preset preserves Muse bf16/exact_nax/draft_tokens=0 contract
        var legacyMuse = MIVLibraryModel(directory: "/models/Muse-Glimmer-1.5-30B-MIVFP4e")
        MIVModelPreset.fullSpeedDFlash2.apply(to: &legacyMuse.engine,
                                              preferredDraftDir: museMIVFP4.directory,
                                              modelName: "Muse-Glimmer-1.5-30B-MIVFP4e")
        XCTAssertEqual(legacyMuse.engine["kv_dtype"], "bf16")
        XCTAssertEqual(legacyMuse.engine["prefill_attention_mode"], "exact_nax")
        XCTAssertEqual(legacyMuse.engine["draft_tokens"], "0")

        // 4. draft_tokens=15 allowed for DFlash2, MTP still capped at 5
        XCTAssertEqual(try ModelField.typed(["spec_backend": "dflash2", "draft_tokens": "15"], fields: ModelField.engine)["draft_tokens"] as? Int, 15)
        XCTAssertThrowsError(try ModelField.typed(["spec_backend": "dflash2", "draft_tokens": "16"], fields: ModelField.engine))
        XCTAssertThrowsError(try ModelField.typed(["spec_backend": "mtp", "draft_tokens": "6"], fields: ModelField.engine))

        // 5. Partition classifies -assistant as draft even without config inspection
        let mainMuse = MIVLibraryModel(directory: "/models/Muse-Glimmer-1.5-30B-MIVFP4e")
        let assistantRow = MIVLibraryModel(directory: museAssistant.directory)
        let part = CoreService.partitionLibraryRows([mainMuse, assistantRow]) { row in
            row.directory == mainMuse.directory
                ? MIVModelMetadata(weightFormat: "MIVFP4e", hasNativeMIV: true)
                : MIVModelMetadata(weightFormat: "BF16", isDraft: false)
        }
        XCTAssertEqual(part.mainModels.map(\.apiID), ["Muse-Glimmer-1.5-30B-MIVFP4e"])
        XCTAssertEqual(part.draftModels.map(\.apiID), ["Muse-Glimmer-1.5-30B-assistant"])

        // 6. 3-tier catalog matching for Muse main, -Text, BF16, DFlash2-MIVFP4, and -assistant
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent("miv-muse-catalog-\(UUID().uuidString)")
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        func item(_ id: String) -> MIVSupportedDownloadItem {
            MIVSupportedDownloadCatalog.models.flatMap(\.items).first { $0.id == id }!
        }
        func makeMIV2Data(manifestJSON: String) -> Data {
            let manifest = Data(manifestJSON.utf8)
            var header = Data(count: 64)
            header.replaceSubrange(0..<8, with: Data("MIV2\0\0\0\0".utf8))
            var offset: UInt64 = 64
            var length: UInt64 = UInt64(manifest.count)
            header.replaceSubrange(16..<24, with: Data(bytes: &offset, count: 8))
            header.replaceSubrange(24..<32, with: Data(bytes: &length, count: 8))
            return header + manifest
        }
        func makeSafetensorsData(headerJSON: String) -> Data {
            let hdr = Data(headerJSON.utf8)
            var len: UInt64 = UInt64(hdr.count)
            return Data(bytes: &len, count: 8) + hdr + Data(repeating: 0, count: 16)
        }
        func writeJSON(_ obj: [String: Any], to url: URL) throws {
            try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]).write(to: url)
        }
        func makeDir(_ name: String) throws -> URL {
            let dir = root.appendingPathComponent(name, isDirectory: true)
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            return dir
        }

        let museConfig: [String: Any] = [
            "model_type": "muse_glimmer",
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "text_config": ["num_hidden_layers": 52, "hidden_size": 6656],
        ]
        let museDraftConfig: [String: Any] = [
            "model_type": "qwen3",
            "architectures": ["DFlash2DraftModel"],
            "num_hidden_layers": 5,
            "hidden_size": 6656,
            "dflash_config": ["target_layer_ids": [1, 13, 25, 37, 49]],
        ]

        let renamedMain = try makeDir("my-muse-main")
        try writeJSON(museConfig, to: renamedMain.appendingPathComponent("config.json"))
        try writeJSON(["quant_format": "mivfp4e"], to: renamedMain.appendingPathComponent("model_pack.json"))
        try makeMIV2Data(manifestJSON: #"{"objects":[]}"#).write(to: renamedMain.appendingPathComponent("model.miv"))
        let renamedMainMeta = CoreService.inspectModelDirectory(renamedMain, isInHFCache: false)
        XCTAssertTrue(MIVSupportedDownloadCatalog.matches(item("muse15-30b-mivfp4e"), row: MIVLibraryModel(directory: renamedMain.path), meta: renamedMainMeta))
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("muse15-30b-bf16"), row: MIVLibraryModel(directory: renamedMain.path), meta: renamedMainMeta))

        let textOnly = try makeDir("Muse-Glimmer-1.5-30B-MIVFP4e-Text")
        try writeJSON(museConfig, to: textOnly.appendingPathComponent("config.json"))
        try writeJSON(["quant_format": "mivfp4e"], to: textOnly.appendingPathComponent("model_pack.json"))
        try makeMIV2Data(manifestJSON: #"{"objects":[]}"#).write(to: textOnly.appendingPathComponent("model.miv"))
        let textOnlyMeta = CoreService.inspectModelDirectory(textOnly, isInHFCache: false)
        XCTAssertTrue(MIVSupportedDownloadCatalog.matches(item("muse15-30b-mivfp4e"), row: MIVLibraryModel(directory: textOnly.path), meta: textOnlyMeta))

        let rawBF16 = try makeDir("muse-raw-bf16")
        try writeJSON(museConfig, to: rawBF16.appendingPathComponent("config.json"))
        try makeSafetensorsData(headerJSON: #"{"w":{}}"#).write(to: rawBF16.appendingPathComponent("model.safetensors"))
        let rawBF16Meta = CoreService.inspectModelDirectory(rawBF16, isInHFCache: false)
        XCTAssertTrue(MIVSupportedDownloadCatalog.matches(item("muse15-30b-bf16"), row: MIVLibraryModel(directory: rawBF16.path), meta: rawBF16Meta))
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("muse15-30b-mivfp4e"), row: MIVLibraryModel(directory: rawBF16.path), meta: rawBF16Meta))

        let draftM4 = try makeDir("my-muse-draft-fp4")
        try writeJSON(museDraftConfig, to: draftM4.appendingPathComponent("config.json"))
        try writeJSON(["quant_format": "dflash2_mivfp4", "dflash2_quant": "mivfp4"], to: draftM4.appendingPathComponent("model_pack.json"))
        try makeMIV2Data(manifestJSON: #"{"objects":[]}"#).write(to: draftM4.appendingPathComponent("model.miv"))
        let draftM4Meta = CoreService.inspectModelDirectory(draftM4, isInHFCache: false)
        XCTAssertTrue(MIVSupportedDownloadCatalog.matches(item("muse15-30b-draft-mivfp4"), row: MIVLibraryModel(directory: draftM4.path), meta: draftM4Meta))
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("muse15-30b-draft-bf16"), row: MIVLibraryModel(directory: draftM4.path), meta: draftM4Meta))

        let draftBF16 = try makeDir("Muse-Glimmer-1.5-30B-assistant")
        try writeJSON(museDraftConfig, to: draftBF16.appendingPathComponent("config.json"))
        try makeSafetensorsData(headerJSON: #"{"w":{}}"#).write(to: draftBF16.appendingPathComponent("model.safetensors"))
        let draftBF16Meta = CoreService.inspectModelDirectory(draftBF16, isInHFCache: false)
        XCTAssertTrue(MIVSupportedDownloadCatalog.matches(item("muse15-30b-draft-bf16"), row: MIVLibraryModel(directory: draftBF16.path), meta: draftBF16Meta))
        XCTAssertFalse(MIVSupportedDownloadCatalog.matches(item("muse15-30b-draft-mivfp4"), row: MIVLibraryModel(directory: draftBF16.path), meta: draftBF16Meta))
    }
}

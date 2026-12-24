import Foundation
import XCTest
@testable import MIVApp

final class QuantizationScreenVMTests: XCTestCase {
    @MainActor func testSourceDetectionRoutesAllThreePathsAndDFlash2() {
        let vm = QuantizationScreenVM()

        // 1) BF16 / FP8 -> MIVFP4 Quantize path
        vm.selectedModelPath = "/models/qwen-bf16"
        vm.inspectedCapabilities["/models/qwen-bf16"] = MIVModelCapabilityDTO(
            path: "/models/qwen-bf16",
            status: "needs_quantize",
            isDraft: false,
            formatLabel: "BF16",
            sourceKind: "full_precision",
            canQuantize: true,
            canRepack: true,
            hasMiv: false,
            reason: ""
        )
        XCTAssertTrue(vm.isSelectedQuantizableMain)
        XCTAssertFalse(vm.isSelectedTranscode)
        XCTAssertFalse(vm.isSelectedDFlash2)
        XCTAssertFalse(vm.mivfp4IsOQAffineBlocked)
        XCTAssertTrue(vm.mivfp4CanStart)
        XCTAssertEqual(vm.mivfp4Tier, "mivfp4e")

        // 2) NVFP4 / MXFP4 -> Lossless Transcode path
        vm.selectedModelPath = "/models/qwen-nvfp4"
        vm.inspectedCapabilities["/models/qwen-nvfp4"] = MIVModelCapabilityDTO(
            path: "/models/qwen-nvfp4",
            status: "needs_repack",
            isDraft: false,
            formatLabel: "NVFP4",
            sourceKind: "nvfp4",
            canQuantize: false,
            canRepack: true,
            hasMiv: false,
            reason: ""
        )
        XCTAssertTrue(vm.isSelectedTranscode)
        XCTAssertTrue(vm.mivfp4CanStart)
        XCTAssertEqual(vm.mivfp4Tier, "transcode")

        // 3) oQ -> Blocked from secondary quantization (UI offers direct 1-click repack)
        vm.selectedModelPath = "/models/qwen-oq4e"
        vm.inspectedCapabilities["/models/qwen-oq4e"] = MIVModelCapabilityDTO(
            path: "/models/qwen-oq4e",
            status: "needs_repack",
            isDraft: false,
            formatLabel: "oQ4 (g64)",
            sourceKind: "oq_affine",
            canQuantize: false,
            canRepack: true,
            hasMiv: false,
            reason: ""
        )
        XCTAssertTrue(vm.mivfp4IsOQAffineBlocked)
        XCTAssertFalse(vm.mivfp4CanStart)

        // 4) Standalone DFlash2 -> DFlash2 precision branch (default Q8 recommended)
        vm.selectedModelPath = "/models/qwen-dflash2"
        vm.inspectedCapabilities["/models/qwen-dflash2"] = MIVModelCapabilityDTO(
            path: "/models/qwen-dflash2",
            status: "needs_repack",
            isDraft: true,
            formatLabel: "DFlash2",
            sourceKind: "dflash2",
            canQuantize: false,
            canRepack: true,
            hasMiv: false,
            reason: ""
        )
        XCTAssertTrue(vm.isSelectedDFlash2)
        XCTAssertTrue(vm.mivfp4CanStart)
        XCTAssertEqual(vm.dflash2Quant, "q8")
        XCTAssertEqual(vm.mivfp4Tier, "dflash2_q8")
        vm.dflash2Quant = "mivfp4"
        XCTAssertEqual(vm.mivfp4Tier, "dflash2_mivfp4")

        // Pack card standalone DFlash2 detection
        vm.packModelPath = "/models/qwen-dflash2"
        XCTAssertTrue(vm.isPackDFlash2)
        XCTAssertEqual(vm.packDFlash2Quant, "q8")
    }

    func testDTOsEncodeDFlash2QuantInSnakeCase() throws {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase

        let startReq = MIVFP4StartRequest(
            modelPath: "/models/qwen",
            tier: "mivfp4e",
            closedLoop: true,
            fwht64: true,
            preserveMtp: false,
            sensitivityModelPath: "",
            dflash2ModelPath: "/models/qwen-dflash2",
            dflash2Quant: "q8"
        )
        let startObj = try XCTUnwrap(
            JSONSerialization.jsonObject(with: try encoder.encode(startReq)) as? [String: Any]
        )
        XCTAssertEqual(startObj["dflash2_quant"] as? String, "q8")
        XCTAssertEqual(startObj["dflash2_model_path"] as? String, "/models/qwen-dflash2")
        XCTAssertEqual(startObj["closed_loop"] as? Bool, true)

        let packReq = MIVPackStartRequest(
            modelPath: "/models/qwen-dflash2",
            targetFormat: "nax_pretile",
            dflash2Quant: "mivfp4"
        )
        let packObj = try XCTUnwrap(
            JSONSerialization.jsonObject(with: try encoder.encode(packReq)) as? [String: Any]
        )
        XCTAssertEqual(packObj["dflash2_quant"] as? String, "mivfp4")
        XCTAssertEqual(packObj["target_format"] as? String, "nax_pretile")
    }

    @MainActor func testDeepSeekV41MIVT25eRoutingAndSnakeCaseEncoding() throws {
        let vm = QuantizationScreenVM()
        vm.selectedModelPath = "/models/DeepSeek-V4.1-Flash-1214"
        vm.inspectedCapabilities["/models/DeepSeek-V4.1-Flash-1214"] = MIVModelCapabilityDTO(
            path: "/models/DeepSeek-V4.1-Flash-1214",
            status: "needs_quantize",
            isDraft: false,
            formatLabel: "FP8",
            sourceKind: "fp8",
            canQuantize: true,
            canRepack: false,
            hasMiv: false,
            reason: "",
            isDeepseekV41: true
        )
        XCTAssertTrue(vm.isSelectedDeepSeekV41)
        vm.quantTarget = "mivt25e"
        vm.engramFormat = "q6"
        vm.mivtResume = true
        XCTAssertEqual(vm.mivfp4Tier, "mivt25e")
        XCTAssertTrue(vm.mivfp4CanStart)

        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        let req = MIVFP4StartRequest(
            modelPath: vm.selectedModelPath,
            tier: vm.mivfp4Tier,
            closedLoop: true,
            fwht64: true,
            preserveMtp: false,
            sensitivityModelPath: "",
            dflash2ModelPath: "",
            dflash2Quant: "q8",
            engramFormat: vm.engramFormat,
            resume: vm.mivtResume
        )
        let obj = try XCTUnwrap(
            JSONSerialization.jsonObject(with: try encoder.encode(req)) as? [String: Any]
        )
        XCTAssertEqual(obj["tier"] as? String, "mivt25e")
        XCTAssertEqual(obj["engram_format"] as? String, "q6")
        XCTAssertEqual(obj["resume"] as? Bool, true)
    }

    func testDeepSeekV41WiredLimitRecommendationFor256GiBHost() throws {
        let low = try XCTUnwrap(
            MIVManagement.deepseekV41WiredLimitRecommendationMB(totalGB: 256.0, metalCapGB: 192.0)
        )
        XCTAssertEqual(low.targetMB, 256000)
        XCTAssertEqual(low.recommendedGB, 250.0)

        let balanced = try XCTUnwrap(
            MIVManagement.deepseekV41WiredLimitRecommendationMB(totalGB: 256.0, metalCapGB: 243.0)
        )
        XCTAssertEqual(balanced.targetMB, 256000)

        XCTAssertNil(
            MIVManagement.deepseekV41WiredLimitRecommendationMB(totalGB: 256.0, metalCapGB: 250.0)
        )
    }
}

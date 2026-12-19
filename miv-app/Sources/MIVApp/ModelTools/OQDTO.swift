// PR 12 — oQ Quantization DTOs.
//
// Mirrors omlx/admin/oq_manager.py:QuantTask.to_dict (line 79-98) and the
// /admin/api/oq/* responses defined in omlx/admin/routes.py:4881-4992.
//
// The client uses `convertFromSnakeCase` so snake_case server keys map to
// camelCase Swift fields automatically (e.g. `output_size_formatted` →
// `outputSizeFormatted`).

import Foundation

// MARK: - Model listing

/// One row in the source-model list. Quantizable rows come from
/// `source_models` (added `numLayers`, `numExperts`, `memoryStreaming`); the
/// sensitivity picker pulls from `allModels` (no extra fields needed).
struct OQModelInfo: Codable, Equatable, Sendable, Identifiable {
    let path: String
    let name: String
    let sourceRepoId: String?
    let size: Int64
    let sizeFormatted: String
    let modelType: String
    let isQuantized: Bool
    let isVlm: Bool
    let hasMtpHeads: Bool
    let oqhSupported: Bool?
    /// oQh levels must stay below this one (DeepSeek V4.1: 4).
    let oqhMaxLevel: Double?

    // Only populated on `source_models` rows.
    let numLayers: Int?
    let numExperts: Int?
    let memoryStreaming: OQMemoryEstimate?

    // MIVFP4 source classification & companion DFlash2 metadata.
    let mivfp4SourceKind: String?
    let mivfp4RecommendedTier: String?
    let mivfp4AllowQuantize: Bool?
    let mivfp4AllowTranscode: Bool?
    let mivfp4Reason: String?
    let dflash2CompanionPath: String?

    var id: String { path }
}

/// Streaming-memory estimate attached to each source model (oq.py:1427).
struct OQMemoryEstimate: Codable, Equatable, Sendable {
    let peakBytes: Int64
    let peakFormatted: String
}

struct OQModelsResponse: Codable, Sendable {
    let models: [OQModelInfo]
    let allModels: [OQModelInfo]
}

// MARK: - Estimate

/// Response from `GET /admin/api/oq/estimate`. The Python side may also
/// include `memory_streaming_formatted` so we surface it as optional.
struct OQEstimateResponse: Codable, Equatable, Sendable {
    let effectiveBpw: Double
    let outputSizeBytes: Int64
    let outputSizeFormatted: String
    let memoryStreamingFormatted: String?
}

// MARK: - Start quantization

/// Body for `POST /admin/api/oq/start`. Field names match
/// `OQStartRequest` (routes.py:288) and rely on the client's
/// `convertToSnakeCase` encoder.
struct OQStartRequest: Encodable, Sendable {
    let modelPath: String
    let oqLevel: Double
    let groupSize: Int
    let sensitivityModelPath: String
    let textOnly: Bool
    let dtype: String
    let preserveMtp: Bool
    let preserveNgramTable: Bool
    let enhanced: Bool
    let hadamard: Bool
    let imatrixCachePath: String
    let imatrixReuseCache: Bool
    let imatrixStrict: Bool
}

struct OQStartResponse: Decodable, Sendable {
    let success: Bool
    let task: OQTaskDTO?
}

struct MIVFP4EstimateResponse: Codable, Equatable, Sendable {
    let sourceKind: String
    let recommendedTier: String
    let effectiveTier: String
    let effectiveBpw: Double
    let outputSizeBytes: Int64
    let outputSizeFormatted: String
    let memoryStreamingBytes: Int64?
    let memoryStreamingFormatted: String?
    let dflash2Quant: String?
    let engramFormat: String?
    let modelMivBytes: Int64?
    let mtpMivBytes: Int64?
    let engramMivBytes: Int64?
    let t3RatioPct: Double?
    let t2p5RatioPct: Double?
    let isDeepseekV41: Bool?
}

struct MIVFP4StartRequest: Encodable, Sendable {
    let modelPath: String
    let tier: String
    let closedLoop: Bool
    let fwht64: Bool
    let preserveMtp: Bool
    let sensitivityModelPath: String
    let dflash2ModelPath: String
    let dflash2Quant: String
    let engramFormat: String?
    let resume: Bool?

    init(
        modelPath: String,
        tier: String,
        closedLoop: Bool,
        fwht64: Bool,
        preserveMtp: Bool,
        sensitivityModelPath: String,
        dflash2ModelPath: String,
        dflash2Quant: String = "q8",
        engramFormat: String? = nil,
        resume: Bool? = nil
    ) {
        self.modelPath = modelPath
        self.tier = tier
        self.closedLoop = closedLoop
        self.fwht64 = fwht64
        self.preserveMtp = preserveMtp
        self.sensitivityModelPath = sensitivityModelPath
        self.dflash2ModelPath = dflash2ModelPath
        self.dflash2Quant = dflash2Quant
        self.engramFormat = engramFormat
        self.resume = resume
    }
}

struct MIVInspectModelsRequest: Encodable, Sendable {
    let paths: [String]
}

struct MIVModelCapabilityDTO: Codable, Sendable, Equatable {
    let path: String
    let status: String // "ready" | "needs_repack" | "needs_quantize" | "unsupported"
    let isDraft: Bool
    let formatLabel: String
    let sourceKind: String
    let canQuantize: Bool
    let canRepack: Bool
    let hasMiv: Bool
    let reason: String
    let isDeepseekV41: Bool?

    init(
        path: String,
        status: String,
        isDraft: Bool,
        formatLabel: String,
        sourceKind: String,
        canQuantize: Bool,
        canRepack: Bool,
        hasMiv: Bool,
        reason: String,
        isDeepseekV41: Bool? = nil
    ) {
        self.path = path
        self.status = status
        self.isDraft = isDraft
        self.formatLabel = formatLabel
        self.sourceKind = sourceKind
        self.canQuantize = canQuantize
        self.canRepack = canRepack
        self.hasMiv = hasMiv
        self.reason = reason
        self.isDeepseekV41 = isDeepseekV41
    }
}

struct MIVInspectModelsResponse: Codable, Sendable {
    let models: [String: MIVModelCapabilityDTO]
}

// MARK: - Tasks

/// Mirrors `QuantTask.to_dict` (oq_manager.py:79). The `status` field is a
/// string in the JSON; we expose `statusEnum` for callers that switch on it.
struct OQTaskDTO: Codable, Equatable, Sendable, Identifiable {
    let taskId: String
    let modelName: String
    let modelPath: String
    let oqLevel: Double
    let outputName: String
    let outputPath: String
    let status: String
    let progress: Double
    let phase: String
    let error: String
    let createdAt: Double
    let startedAt: Double
    let completedAt: Double
    let sourceSize: Int64
    let outputSize: Int64
    let dtype: String

    var id: String { taskId }

    enum Status: String {
        case pending, loading, quantizing, saving, completed, failed, cancelled
    }

    var statusEnum: Status? { Status(rawValue: status) }

    /// True while the task occupies the quantization slot (and the screen
    /// should keep polling).
    var isActive: Bool {
        switch statusEnum {
        case .pending, .loading, .quantizing, .saving: return true
        default: return false
        }
    }
}

struct MIVPackStartRequest: Codable, Sendable {
    let modelPath: String
    let targetFormat: String
    let dflash2Quant: String?

    init(modelPath: String, targetFormat: String, dflash2Quant: String? = nil) {
        self.modelPath = modelPath
        self.targetFormat = targetFormat
        self.dflash2Quant = dflash2Quant
    }
}

struct OQTasksResponse: Codable, Sendable {
    let tasks: [OQTaskDTO]
}

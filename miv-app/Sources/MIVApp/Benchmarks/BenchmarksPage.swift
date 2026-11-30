import AppKit
import Darwin
import Metal
import SwiftUI

struct BenchmarksPage: View {
    let section: AppSection
    @ObservedObject var service: CoreService

    var body: some View {
        switch section {
        case .throughputBench: MIVThroughputBenchScreen(service: service)
        case .accuracyBench: MIVAccuracyBenchScreen(service: service)
        case .contextBench: MIVContextBenchScreen(service: service)
        default: EmptyView()
        }
    }
}

// MARK: - Device info helper (Apple Silicon chip / RAM / GPU cores)

private enum LocalDeviceInfo {
    static var chipName: String {
        var size = 0
        sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        guard size > 0 else { return "Apple Silicon" }
        var buf = [CChar](repeating: 0, count: size)
        sysctlbyname("machdep.cpu.brand_string", &buf, &size, nil, 0)
        return String(cString: buf)
    }

    static var memoryGB: Int {
        Int((Double(ProcessInfo.processInfo.physicalMemory) / Double(1 << 30)).rounded())
    }

    static var gpuName: String? {
        MTLCreateSystemDefaultDevice()?.name
    }

    static var summaryLabel: String {
        var parts = [chipName]
        if let gpu = gpuName, !gpu.isEmpty, gpu != chipName {
            parts = [gpu]
        }
        parts.append(String(localized: "bench.throughput.device.memory", defaultValue: "\(memoryGB) GB"))
        return parts.joined(separator: " · ")
    }
}

// MARK: - 1. Throughput Benchmark Screen (1:1 oMLX)

private struct MIVThroughputBenchScreen: View {
    @ObservedObject var service: CoreService
    @ObservedObject private var queue = BenchmarkQueue.shared
    @Environment(\.omlxTheme) private var theme

    @State private var selectedModelId = ""
    @State private var contextProfile = "code_mixed"
    @State private var warmupMode = "quick"
    @State private var alignPromptToAne = false
    @State private var promptLengths: Set<Int> = [512, 2048]
    @State private var genLength = "128"
    @State private var batchSizes: Set<Int> = [1, 2]
    @State private var advancedOpen = false
    @State private var externalEnabled = false
    @State private var externalBaseUrl = ""
    @State private var externalApiKey = ""
    @State private var externalModel = ""
    @State private var exportOpen = false
    @State private var copiedExport = false
    @State private var errorMessage: String?

    private static let promptLengthOptions = [512, 1024, 2048, 4096, 8192, 16384, 32768]
    private static let batchSizeOptions = [1, 2, 4, 8]

    private var isRunning: Bool { queue.active?.kind == "throughput" }
    private var latestRecord: BenchmarkRecord? { queue.results.first(where: { $0.job.kind == "throughput" }) }

    private var parsedRows: [ThroughputRow] {
        guard let record = latestRecord,
              let obj = try? JSONSerialization.jsonObject(with: record.result) as? [String: Any],
              let list = obj["measurements"] as? [[String: Any]] else { return [] }
        return list.map { r in
            ThroughputRow(
                input: r["input"] as? Int ?? 0,
                batch: r["batch"] as? Int ?? 1,
                output: r["output"] as? Int ?? 0,
                seconds: r["seconds"] as? Double ?? 0,
                ttftMs: r["ttft_ms"] as? Double ?? 0,
                prefillTps: r["prefill_tps"] as? Double ?? 0,
                decodeTps: r["decode_tps"] as? Double ?? 0,
                outputTps: r["output_tps"] as? Double ?? 0
            )
        }
    }

    private var singleRows: [ThroughputRow] { parsedRows.filter { $0.batch == 1 } }
    private var batchRows: [ThroughputRow] { parsedRows.filter { $0.batch > 1 } }

    private var canRun: Bool {
        if isRunning { return false }
        let targetModel = externalEnabled ? externalModel.trimmingCharacters(in: .whitespaces) : selectedModelId
        guard !targetModel.isEmpty, !promptLengths.isEmpty else { return false }
        guard let gen = Int(genLength.trimmingCharacters(in: .whitespaces)), gen > 0 else { return false }
        if externalEnabled { return !externalBaseUrl.trimmingCharacters(in: .whitespaces).isEmpty }
        return service.models.contains(where: { $0.id == selectedModelId })
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ScreenHeader(
                eyebrow: String(localized: "bench.throughput.header.eyebrow", defaultValue: "Throughput Benchmark"),
                title: String(localized: "bench.throughput.header.title", defaultValue: "Measure inference speed"),
                subtitle: String(localized: "bench.throughput.header.subtitle",
                                 defaultValue: "Single-request TTFT/TPOT + continuous-batching TPS, swept across context lengths and batch sizes.")
            )

            // Device chip
            HStack(spacing: 6) {
                Image(systemName: "cpu")
                    .font(.system(size: 10.5))
                    .foregroundStyle(theme.textTertiary)
                Text(LocalDeviceInfo.summaryLabel)
                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textSecondary)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 14)
            .padding(.top, 2)
            .padding(.bottom, 8)

            // Configuration
            SectionHeader(
                String(localized: "bench.throughput.section.configuration", defaultValue: "Configuration"),
                subtitle: String(localized: "bench.throughput.subtitle.model_count", defaultValue: "Models available: \(service.models.count)")
            )
            ListGroup {
                Row(label: String(localized: "bench.throughput.row.model.label", defaultValue: "Model"),
                    sublabel: String(localized: "bench.throughput.row.model.sub", defaultValue: "Select a loaded model to benchmark")) {
                    Popup(selection: $selectedModelId, width: .controlWide, options: modelOptions)
                        .disabled(isRunning || externalEnabled)
                }

                Row(label: String(localized: "bench.throughput.row.context.label", defaultValue: "Benchmark Context"),
                    sublabel: String(localized: "bench.throughput.row.context.sub", defaultValue: "Only affects results when speculative features such as MTP or DFlash are enabled.")) {
                    Popup(selection: $contextProfile, width: .controlMedium, options: [
                        ("code_mixed", String(localized: "bench.throughput.context.code_mixed", defaultValue: "Code (Mixed)")),
                        ("code_python", String(localized: "bench.throughput.context.code_python", defaultValue: "Code (Python)")),
                        ("novel_en", String(localized: "bench.throughput.context.novel_en", defaultValue: "Novel (English)")),
                        ("novel_ja", String(localized: "bench.throughput.context.novel_ja", defaultValue: "Novel (Japanese)")),
                        ("novel_ko", String(localized: "bench.throughput.context.novel_ko", defaultValue: "Novel (Korean)")),
                    ])
                    .disabled(isRunning)
                }

                Row(label: String(localized: "bench.throughput.row.warmup.label", defaultValue: "预热"),
                    sublabel: String(localized: "bench.throughput.row.warmup.sub", defaultValue: "完整块会在计时前编译并预热 2,048 Token ANE 预填充路径。")) {
                    Segmented(selection: $warmupMode, options: [
                        ("quick", "快速 · 32"),
                        ("ane2048", "完整 · 2,048"),
                    ])
                    .disabled(isRunning)
                }

                Row(label: String(localized: "bench.throughput.row.ane_alignment.label", defaultValue: "ANE 对齐提示词"),
                    sublabel: String(localized: "bench.throughput.row.ane_alignment.sub", defaultValue: "增加 1 个提示 Token 以对齐 4,096 预填充行。")) {
                    RowSwitch(isOn: $alignPromptToAne)
                        .disabled(isRunning)
                }

                Row(label: String(localized: "bench.throughput.row.context_lengths.title", defaultValue: "Context lengths"),
                    sublabel: String(localized: "bench.throughput.row.context_lengths.sub", defaultValue: "Prompt tokens to feed for each single-request trial")) {
                    BenchChipGroup(options: Self.promptLengthOptions, selection: $promptLengths, format: Self.formatK)
                        .disabled(isRunning)
                }

                Row(label: String(localized: "bench.throughput.row.gen_length.label", defaultValue: "Generation length"),
                    sublabel: String(localized: "bench.throughput.row.gen_length.sub", defaultValue: "Output tokens per single-request trial")) {
                    TextInput(text: $genLength, placeholder: "128", mono: true, width: .controlCompact)
                        .disabled(isRunning)
                }

                Row(label: String(localized: "bench.throughput.row.batch_sizes.title", defaultValue: "Batch sizes"),
                    sublabel: String(localized: "bench.throughput.row.batch_sizes.sub", defaultValue: "Concurrent requests per batch in the continuous-batching phase")) {
                    BenchChipGroup(options: Self.batchSizeOptions, selection: $batchSizes, format: { "\($0)" })
                        .disabled(isRunning)
                }

                FreeRow {
                    DisclosureGroup(isExpanded: $advancedOpen) {
                        VStack(spacing: 0) {
                            Row(label: String(localized: "bench.throughput.advanced.external", defaultValue: "Use external OpenAI-compatible endpoint"),
                                sublabel: String(localized: "bench.throughput.advanced.external_hint", defaultValue: "Test a remote OpenAI-compatible server.")) {
                                RowSwitch(isOn: $externalEnabled).disabled(isRunning)
                            }
                            if externalEnabled {
                                Row(label: String(localized: "bench.throughput.advanced.base_url", defaultValue: "Base URL")) {
                                    TextInput(text: $externalBaseUrl, placeholder: "http://127.0.0.1:8080", mono: true, width: .controlWide)
                                }
                                Row(label: String(localized: "bench.throughput.advanced.api_key", defaultValue: "API Key")) {
                                    TextInput(text: $externalApiKey, placeholder: "sk-…", isSecure: true, mono: true, width: .controlWide)
                                }
                                Row(label: String(localized: "bench.throughput.advanced.model", defaultValue: "Model ID"), isLast: true) {
                                    TextInput(text: $externalModel, placeholder: "model-id", mono: true, width: .controlWide)
                                }
                            }
                        }
                    } label: {
                        Text(String(localized: "bench.throughput.advanced.title", defaultValue: "Advanced options"))
                            .font(.omlxText(DesignTokens.FontSize.callout, weight: .medium))
                            .foregroundStyle(theme.textSecondary)
                    }
                }

                Row(isLast: true) {
                    HStack {
                        Spacer()
                        if isRunning {
                            Button {
                                queue.cancel()
                            } label: {
                                Label(String(localized: "common.cancel", defaultValue: "Cancel"), systemImage: "stop.fill")
                                    .labelStyle(.titleAndIcon)
                            }
                            .buttonStyle(.omlx(.destructive))
                        } else {
                            Button {
                                startThroughput()
                            } label: {
                                Label(String(localized: "bench.throughput.button.run", defaultValue: "Run Benchmark"), systemImage: "play.fill")
                                    .labelStyle(.titleAndIcon)
                            }
                            .buttonStyle(.omlx(.primary))
                            .disabled(!canRun)
                        }
                    }
                }
            }

            if isRunning {
                ListGroup {
                    FreeRow(isLast: true) {
                        HStack(spacing: 10) {
                            ProgressView().controlSize(.small)
                            Text(queue.progress.isEmpty ? String(localized: "bench.throughput.progress.warming_up", defaultValue: "Warming up…") : queue.progress)
                                .font(.omlxText(DesignTokens.FontSize.callout))
                                .foregroundStyle(theme.textSecondary)
                            Spacer()
                        }
                    }
                }
                .padding(.top, 8)
            }

            MessageBanner(error: errorMessage ?? (queue.active == nil ? queue.error : nil))

            if !singleRows.isEmpty {
                SectionHeader(
                    String(localized: "bench.throughput.section.single_results", defaultValue: "Single-Request Results"),
                    subtitle: String(localized: "bench.throughput.single.subtitle", defaultValue: "Trials: \(singleRows.count)")
                ) {
                    Button(String(localized: "bench.accuracy.results.clear_all", defaultValue: "Clear All")) {
                        queue.clear("throughput")
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                }
                ListGroup {
                    FreeRow {
                        HStack(spacing: 8) {
                            Text(String(localized: "bench.throughput.single.col.test", defaultValue: "Test")).frame(width: 96, alignment: .leading)
                            Text(String(localized: "bench.throughput.single.col.ttft", defaultValue: "TTFT (ms)")).frame(maxWidth: .infinity, alignment: .trailing)
                            Text(String(localized: "bench.throughput.single.col.pp_tps", defaultValue: "PP TPS")).frame(maxWidth: .infinity, alignment: .trailing)
                            Text(String(localized: "bench.throughput.single.col.tg_tps", defaultValue: "TG TPS")).frame(maxWidth: .infinity, alignment: .trailing)
                            Text(String(localized: "bench.throughput.single.col.e2e", defaultValue: "E2E (s)")).frame(maxWidth: .infinity, alignment: .trailing)
                            Text(String(localized: "bench.throughput.single.col.throughput", defaultValue: "Throughput")).frame(maxWidth: .infinity, alignment: .trailing)
                        }
                        .font(.omlxText(DesignTokens.FontSize.caption, weight: .semibold))
                        .foregroundStyle(theme.textTertiary)
                    }
                    ForEach(Array(singleRows.enumerated()), id: \.offset) { idx, r in
                        FreeRow(isLast: idx == singleRows.count - 1) {
                            HStack(spacing: 8) {
                                Text("PP \(r.input) / TG \(r.output)").frame(width: 96, alignment: .leading)
                                Text(String(format: "%.1f", r.ttftMs)).frame(maxWidth: .infinity, alignment: .trailing)
                                Text(String(format: "%.1f", r.prefillTps)).frame(maxWidth: .infinity, alignment: .trailing)
                                Text(String(format: "%.1f", r.decodeTps)).frame(maxWidth: .infinity, alignment: .trailing)
                                Text(String(format: "%.2f", r.seconds)).frame(maxWidth: .infinity, alignment: .trailing)
                                Text(String(format: "%.1f", r.outputTps)).frame(maxWidth: .infinity, alignment: .trailing)
                            }
                            .font(.omlxMono(DesignTokens.FontSize.callout))
                            .foregroundStyle(theme.text)
                        }
                    }
                }
            }

            if !batchRows.isEmpty {
                let baseline = singleRows.first?.decodeTps ?? 0
                SectionHeader(
                    String(localized: "bench.throughput.section.batch_results", defaultValue: "Batch Results"),
                    subtitle: String(localized: "bench.throughput.batch.subtitle", defaultValue: "Continuous batching vs 1× baseline")
                )
                ListGroup {
                    FreeRow {
                        HStack(spacing: 8) {
                            Text(String(localized: "bench.throughput.batch.col.batch", defaultValue: "Batch")).frame(width: 90, alignment: .leading)
                            Text(String(localized: "bench.throughput.batch.col.pp_tps", defaultValue: "PP TPS")).frame(maxWidth: .infinity, alignment: .trailing)
                            Text(String(localized: "bench.throughput.batch.col.tg_tps", defaultValue: "TG TPS")).frame(maxWidth: .infinity, alignment: .trailing)
                            Text(String(localized: "bench.throughput.batch.col.avg_ttft", defaultValue: "Avg TTFT (ms)")).frame(maxWidth: .infinity, alignment: .trailing)
                            Text(String(localized: "bench.throughput.batch.col.e2e", defaultValue: "E2E (s)")).frame(maxWidth: .infinity, alignment: .trailing)
                            Text(String(localized: "bench.throughput.batch.col.speedup", defaultValue: "Speedup")).frame(maxWidth: .infinity, alignment: .trailing)
                        }
                        .font(.omlxText(DesignTokens.FontSize.caption, weight: .semibold))
                        .foregroundStyle(theme.textTertiary)
                    }
                    ForEach(Array(batchRows.enumerated()), id: \.offset) { idx, r in
                        let speedup = baseline > 0 ? String(format: "%.2f×", r.decodeTps / baseline) : "—"
                        FreeRow(isLast: idx == batchRows.count - 1) {
                            HStack(spacing: 8) {
                                Text("\(r.batch)× (PP \(r.input))").frame(width: 90, alignment: .leading)
                                Text(String(format: "%.1f", r.prefillTps)).frame(maxWidth: .infinity, alignment: .trailing)
                                Text(String(format: "%.1f", r.decodeTps)).frame(maxWidth: .infinity, alignment: .trailing)
                                Text(String(format: "%.1f", r.ttftMs)).frame(maxWidth: .infinity, alignment: .trailing)
                                Text(String(format: "%.2f", r.seconds)).frame(maxWidth: .infinity, alignment: .trailing)
                                Text(speedup).foregroundStyle(theme.greenDot).frame(maxWidth: .infinity, alignment: .trailing)
                            }
                            .font(.omlxMono(DesignTokens.FontSize.callout))
                            .foregroundStyle(theme.text)
                        }
                    }
                }
            }

            if !parsedRows.isEmpty {
                SectionHeader(String(localized: "bench.throughput.text_export.title", defaultValue: "Text Export")) {
                    Button(copiedExport ? String(localized: "bench.accuracy.text_export.copied", defaultValue: "Copied")
                           : String(localized: "common.copy", defaultValue: "Copy")) {
                        NSPasteboard.general.clearContents()
                        NSPasteboard.general.setString(exportText, forType: .string)
                        copiedExport = true
                        DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { copiedExport = false }
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                }
                ListGroup {
                    FreeRow(isLast: true) {
                        Text(exportText)
                            .font(.omlxMono(11.5))
                            .foregroundStyle(theme.text)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
            }
        }
        .onAppear { pickDefaultModel() }
        .onChange(of: service.models.map(\.id)) { _, _ in pickDefaultModel() }
    }

    private var modelOptions: [PopupOption<String>] {
        var opts = [PopupOption(value: "", label: String(localized: "bench.throughput.model.placeholder", defaultValue: "Select a model…"))]
        opts += service.models.map { PopupOption(value: $0.id, label: "\($0.id) • 已加载") }
        return opts
    }

    private var exportText: String {
        let model = latestRecord?.job.model ?? selectedModelId
        let header = "# MIV Throughput Benchmark — \(model)\nDevice: \(LocalDeviceInfo.summaryLabel)\n"
        let lines = parsedRows.map { r in
            String(format: "PP=%d TG=%d B=%d | TTFT=%.1fms | PP=%.1f tok/s | TG=%.1f tok/s | E2E=%.2fs",
                   r.input, r.output, r.batch, r.ttftMs, r.prefillTps, r.decodeTps, r.seconds)
        }
        return header + lines.joined(separator: "\n")
    }

    private func pickDefaultModel() {
        if selectedModelId.isEmpty || !service.models.contains(where: { $0.id == selectedModelId }) {
            selectedModelId = service.models.first?.id ?? ""
        }
    }

    private func startThroughput() {
        guard let out = Int(genLength.trimmingCharacters(in: .whitespaces)), out > 0 else {
            errorMessage = "生成长度须为正整数。"
            return
        }
        let base = externalEnabled ? externalBaseUrl.trimmingCharacters(in: .whitespaces) : (service.browserURL?.absoluteString ?? "")
        let model = externalEnabled ? externalModel.trimmingCharacters(in: .whitespaces) : selectedModelId
        guard !base.isEmpty, !model.isEmpty else { return }
        var job = BenchmarkJob(kind: "throughput", model: model, base: base)
        let adjustedLengths = promptLengths.sorted().map { alignPromptToAne ? ($0 + 1) : $0 }
        job.lengths = adjustedLengths
        job.output = out
        let sortedBatches = batchSizes.isEmpty ? [1] : batchSizes.sorted()
        job.batch = sortedBatches.last ?? 1
        job.batchSizes = sortedBatches
        errorMessage = nil
        queue.enqueue(job, service: service)
    }

    private static func formatK(_ v: Int) -> String {
        v >= 1024 ? "\(v / 1024)K" : "\(v)"
    }
}

private struct ThroughputRow {
    let input: Int
    let batch: Int
    let output: Int
    let seconds: Double
    let ttftMs: Double
    let prefillTps: Double
    let decodeTps: Double
    let outputTps: Double
}

private struct BenchChipGroup: View {
    let options: [Int]
    @Binding var selection: Set<Int>
    let format: (Int) -> String
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        HStack(spacing: 5) {
            ForEach(options, id: \.self) { value in
                let selected = selection.contains(value)
                Button {
                    if selected {
                        if selection.count > 1 { selection.remove(value) }
                    } else {
                        selection.insert(value)
                    }
                } label: {
                    Text(format(value))
                        .font(.omlxMono(11.5, weight: selected ? .semibold : .regular))
                        .foregroundStyle(selected ? Color.white : theme.text)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(selected ? theme.accent : theme.controlBg, in: RoundedRectangle(cornerRadius: 6, style: .continuous))
                        .overlay(RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(selected ? Color.clear : theme.groupBorder, lineWidth: 0.5))
                }
                .buttonStyle(.plain)
            }
        }
    }
}

// MARK: - 2. Accuracy Benchmark Screen (1:1 oMLX)

private struct BenchmarkCatalogEntry: Hashable, Identifiable {
    let key: String
    let displayName: String
    let category: String
    var id: String { key }
}

private struct MIVAccuracyBenchScreen: View {
    @ObservedObject var service: CoreService
    @ObservedObject private var queue = BenchmarkQueue.shared
    @Environment(\.omlxTheme) private var theme

    @State private var selectedModelId = ""
    @State private var batchSize = 4
    @State private var enableThinking = false
    @State private var selectedBenchmarks: Set<String> = ["mmlu"]
    @State private var sampleSizes: [String: Int] = ["mmlu": 100]
    @State private var showExportText = false
    @State private var copiedExport = false
    @State private var errorMessage: String?

    private var catalog: [BenchmarkCatalogEntry] {
        let knowledge = String(localized: "bench.accuracy.category.knowledge", defaultValue: "Knowledge")
        let reasoning = String(localized: "bench.accuracy.category.reasoning", defaultValue: "Reasoning")
        let math = String(localized: "bench.accuracy.category.math", defaultValue: "Math")
        let code = String(localized: "bench.accuracy.category.code", defaultValue: "Code")
        let safety = String(localized: "bench.accuracy.category.safety", defaultValue: "Safety")
        return [
            .init(key: "mmlu", displayName: "MMLU", category: knowledge),
            .init(key: "mmlu_pro", displayName: "MMLU-Pro", category: knowledge),
            .init(key: "kmmlu", displayName: String(localized: "bench.accuracy.dataset.kmmlu", defaultValue: "KMMLU (Korean)"), category: knowledge),
            .init(key: "cmmlu", displayName: String(localized: "bench.accuracy.dataset.cmmlu", defaultValue: "CMMLU (Chinese)"), category: knowledge),
            .init(key: "jmmlu", displayName: String(localized: "bench.accuracy.dataset.jmmlu", defaultValue: "JMMLU (Japanese)"), category: knowledge),
            .init(key: "hellaswag", displayName: "HellaSwag", category: reasoning),
            .init(key: "truthfulqa", displayName: "TruthfulQA", category: reasoning),
            .init(key: "arc_challenge", displayName: "ARC-Challenge", category: reasoning),
            .init(key: "winogrande", displayName: "WinoGrande", category: reasoning),
            .init(key: "gsm8k", displayName: "GSM8K", category: math),
            .init(key: "mathqa", displayName: "MathQA", category: math),
            .init(key: "humaneval", displayName: "HumanEval", category: code),
            .init(key: "mbpp", displayName: "MBPP", category: code),
            .init(key: "livecodebench", displayName: "LiveCodeBench", category: code),
            .init(key: "bbq", displayName: "BBQ", category: safety),
            .init(key: "safetybench", displayName: "SafetyBench", category: safety),
        ]
    }

    private var accuracyRecords: [BenchmarkRecord] { queue.results.filter { $0.job.kind == "accuracy" } }
    private var accuracyWaiting: [BenchmarkJob] { queue.waiting.filter { $0.kind == "accuracy" } }
    private var activeAccuracy: BenchmarkJob? { queue.active?.kind == "accuracy" ? queue.active : nil }
    private var canSubmit: Bool {
        !selectedModelId.isEmpty && !selectedBenchmarks.isEmpty && service.models.contains(where: { $0.id == selectedModelId })
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ScreenHeader(
                eyebrow: String(localized: "bench.accuracy.header.eyebrow", defaultValue: "Accuracy Benchmark"),
                title: String(localized: "bench.accuracy.header.title", defaultValue: "Measure model accuracy"),
                subtitle: String(localized: "bench.accuracy.header.subtitle",
                                 defaultValue: "Queue benchmarks across models. Results accumulate until you reset them.")
            )

            SectionHeader(
                String(localized: "bench.accuracy.section.configuration", defaultValue: "Configuration"),
                subtitle: String(localized: "bench.accuracy.subtitle.selected_count", defaultValue: "Benchmarks selected: \(selectedBenchmarks.count)")
            )
            ListGroup {
                Row(label: String(localized: "bench.accuracy.row.model.label", defaultValue: "Model"),
                    sublabel: String(localized: "bench.accuracy.row.model.sub", defaultValue: "Loaded models are listed first")) {
                    Popup(selection: $selectedModelId, width: .controlWide, options: modelOptions)
                }

                Row(label: String(localized: "bench.accuracy.row.batch_size.label", defaultValue: "Batch size"),
                    sublabel: String(localized: "bench.accuracy.row.batch_size.sub", defaultValue: "Higher batches finish faster but use more memory")) {
                    Segmented(selection: $batchSize, options: [(1, "1"), (2, "2"), (4, "4"), (8, "8")])
                }

                Row(label: String(localized: "bench.accuracy.row.thinking.label", defaultValue: "Extended thinking"),
                    sublabel: String(localized: "bench.accuracy.row.thinking.sub", defaultValue: "Enable per-question reasoning traces (slower)")) {
                    RowSwitch(isOn: $enableThinking)
                }

                FreeRow {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack(spacing: 6) {
                            Text(String(localized: "bench.accuracy.benchmarks.title", defaultValue: "Benchmarks"))
                                .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                                .foregroundStyle(theme.text)
                            Text(selectedBenchmarks.isEmpty
                                 ? String(localized: "bench.accuracy.benchmarks.subtitle.empty", defaultValue: "Tap to select. 0 = full dataset.")
                                 : String(localized: "bench.accuracy.benchmarks.subtitle.count", defaultValue: "\(selectedBenchmarks.count) selected"))
                                .font(.omlxText(11.5))
                                .foregroundStyle(theme.textSecondary)
                            Spacer(minLength: 0)
                        }
                        LazyVGrid(columns: [GridItem(.adaptive(minimum: 185), spacing: 8)], alignment: .leading, spacing: 8) {
                            ForEach(catalog) { entry in
                                AccuracyBenchmarkCard(
                                    entry: entry,
                                    isSelected: selectedBenchmarks.contains(entry.key),
                                    sampleSize: Binding(
                                        get: { sampleSizes[entry.key] ?? 100 },
                                        set: { sampleSizes[entry.key] = $0 }
                                    ),
                                    onToggle: {
                                        if selectedBenchmarks.contains(entry.key) {
                                            selectedBenchmarks.remove(entry.key)
                                        } else {
                                            selectedBenchmarks.insert(entry.key)
                                            if sampleSizes[entry.key] == nil { sampleSizes[entry.key] = 100 }
                                        }
                                    }
                                )
                            }
                        }
                    }
                }

                Row(isLast: true) {
                    HStack {
                        Spacer()
                        Button {
                            enqueueAccuracy()
                        } label: {
                            Label(String(localized: "bench.accuracy.button.add", defaultValue: "Add to Queue & Run"), systemImage: "play.fill")
                                .labelStyle(.titleAndIcon)
                        }
                        .buttonStyle(.omlx(.primary))
                        .disabled(!canSubmit)
                    }
                }
            }

            // Queue
            if activeAccuracy != nil || !accuracyWaiting.isEmpty {
                SectionHeader(
                    String(localized: "bench.accuracy.section.queue", defaultValue: "Queue"),
                    subtitle: activeAccuracy != nil
                        ? String(localized: "bench.accuracy.queue.subtitle.with_running", defaultValue: "\(accuracyWaiting.count) queued · 1 running")
                        : String(localized: "bench.accuracy.queue.subtitle.queued", defaultValue: "\(accuracyWaiting.count) queued")
                )
                ListGroup {
                    if let active = activeAccuracy {
                        FreeRow(isLast: accuracyWaiting.isEmpty) {
                            HStack(spacing: 10) {
                                ProgressView().controlSize(.small)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(active.model)
                                        .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                                        .foregroundStyle(theme.text)
                                    Text(queue.progress.isEmpty ? String(localized: "bench.accuracy.queue.running.placeholder", defaultValue: "Running…") : queue.progress)
                                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                                        .foregroundStyle(theme.textSecondary)
                                }
                                Spacer()
                                Button(String(localized: "common.cancel", defaultValue: "Cancel")) { queue.cancel() }
                                    .buttonStyle(.omlx(.destructive, size: .small))
                            }
                        }
                    }
                    ForEach(Array(accuracyWaiting.enumerated()), id: \.element.id) { idx, job in
                        FreeRow(isLast: idx == accuracyWaiting.count - 1) {
                            HStack(spacing: 10) {
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(job.model).font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                                    Text(job.suites.map { $0.uppercased() }.joined(separator: ", "))
                                        .font(.omlxText(DesignTokens.FontSize.subheadline))
                                        .foregroundStyle(theme.textSecondary)
                                }
                                Spacer()
                                Button { queue.remove(job.id) } label: { Image(systemName: "xmark") }
                                    .buttonStyle(.omlx(.plain, size: .small))
                                    .help(String(localized: "bench.accuracy.queue.remove.help", defaultValue: "Remove from queue"))
                            }
                        }
                    }
                }
            }

            MessageBanner(error: errorMessage ?? queue.error)

            // Results
            if !accuracyRecords.isEmpty {
                SectionHeader(
                    String(localized: "bench.accuracy.section.results", defaultValue: "Results"),
                    subtitle: String(localized: "bench.accuracy.results.subtitle", defaultValue: "Results: \(accuracyRecords.count)")
                ) {
                    Button(String(localized: "bench.accuracy.results.clear_all", defaultValue: "Clear All")) {
                        queue.clear("accuracy")
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                }
                ListGroup {
                    ForEach(Array(accuracyRecords.enumerated()), id: \.element.id) { idx, record in
                        AccuracyResultCard(record: record, isLast: idx == accuracyRecords.count - 1, onExport: {
                            exportJSONL(record)
                        })
                    }
                }

                SectionHeader(String(localized: "bench.accuracy.section.text_export", defaultValue: "Text Export")) {
                    HStack(spacing: 6) {
                        Button(showExportText
                               ? String(localized: "bench.accuracy.text_export.hide", defaultValue: "Hide text dump")
                               : String(localized: "bench.accuracy.text_export.show", defaultValue: "Show text dump")) {
                            showExportText.toggle()
                        }
                        .buttonStyle(.omlx(.plain, size: .small))
                        Button(copiedExport
                               ? String(localized: "bench.accuracy.text_export.copied", defaultValue: "Copied")
                               : String(localized: "common.copy", defaultValue: "Copy")) {
                            NSPasteboard.general.clearContents()
                            NSPasteboard.general.setString(accuracyExportText, forType: .string)
                            copiedExport = true
                            DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { copiedExport = false }
                        }
                        .buttonStyle(.omlx(.normal, size: .small))
                    }
                }
                if showExportText {
                    ListGroup {
                        FreeRow(isLast: true) {
                            Text(accuracyExportText)
                                .font(.omlxMono(11.5))
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                }
            }
        }
        .onAppear { pickDefaultModel() }
        .onChange(of: service.models.map(\.id)) { _, _ in pickDefaultModel() }
    }

    private var modelOptions: [PopupOption<String>] {
        var opts = [PopupOption(value: "", label: String(localized: "bench.accuracy.model.placeholder", defaultValue: "Select a model…"))]
        opts += service.models.map {
            PopupOption(value: $0.id, label: $0.id + String(localized: "bench.accuracy.model.loaded_badge", defaultValue: " • loaded"))
        }
        return opts
    }

    private var accuracyExportText: String {
        accuracyRecords.flatMap { rec -> [String] in
            guard let obj = try? JSONSerialization.jsonObject(with: rec.result) as? [String: Any],
                  let scores = obj["scores"] as? [[String: Any]] else { return [] }
            return scores.map { row in
                let suite = (row["suite"] as? String ?? "").uppercased()
                let c = row["correct"] as? Int ?? 0
                let t = row["total"] as? Int ?? 0
                let pct = t > 0 ? 100.0 * Double(c) / Double(t) : 0
                return String(format: "%@ | %@ | %.1f%% (%d/%d)", rec.job.model, suite, pct, c, t)
            }
        }.joined(separator: "\n")
    }

    private func pickDefaultModel() {
        if selectedModelId.isEmpty || !service.models.contains(where: { $0.id == selectedModelId }) {
            selectedModelId = service.models.first?.id ?? ""
        }
    }

    private func enqueueAccuracy() {
        guard let base = service.browserURL?.absoluteString, canSubmit else { return }
        var job = BenchmarkJob(kind: "accuracy", model: selectedModelId, base: base)
        job.batch = batchSize
        job.suites = selectedBenchmarks.sorted()
        job.sampleCounts = Dictionary(uniqueKeysWithValues: selectedBenchmarks.map { ($0, sampleSizes[$0] ?? 100) })
        job.samples = 100
        job.thinking = enableThinking
        errorMessage = nil
        queue.enqueue(job, service: service)
    }

    private func exportJSONL(_ record: BenchmarkRecord) {
        let reportURL = queue.report(record.id)
        guard FileManager.default.isReadableFile(atPath: reportURL.path) else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "MIV-" + record.job.model.replacingOccurrences(of: "/", with: "-") + ".jsonl"
        if panel.runModal() == .OK, let dst = panel.url {
            do { try Data(contentsOf: reportURL, options: .mappedIfSafe).write(to: dst, options: .atomic) }
            catch { errorMessage = error.localizedDescription }
        }
    }
}

private struct AccuracyBenchmarkCard: View {
    let entry: BenchmarkCatalogEntry
    let isSelected: Bool
    @Binding var sampleSize: Int
    let onToggle: () -> Void
    @Environment(\.omlxTheme) private var theme

    private static let sampleOptions: [(Int, String)] = [
        (0, String(localized: "bench.accuracy.sample_size.full", defaultValue: "Full")),
        (50, "50"), (100, "100"), (200, "200"), (500, "500"), (1000, "1000"),
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: isSelected ? "checkmark.circle.fill" : "circle")
                    .font(.system(size: 13))
                    .foregroundStyle(isSelected ? theme.accent : theme.textTertiary)
                Text(entry.displayName)
                    .font(.omlxText(DesignTokens.FontSize.callout, weight: .semibold))
                    .foregroundStyle(theme.text)
                    .lineLimit(1)
                Spacer(minLength: 2)
                Text(entry.category)
                    .font(.omlxText(10, weight: .medium))
                    .foregroundStyle(theme.textTertiary)
            }
            if isSelected {
                HStack(spacing: 4) {
                    Text(String(localized: "bench.accuracy.card.samples_label", defaultValue: "Samples:"))
                        .font(.omlxText(11))
                        .foregroundStyle(theme.textSecondary)
                    Popup(selection: $sampleSize, width: .controlNarrow, options: Self.sampleOptions)
                }
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(isSelected ? theme.selBg : theme.codeBg, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 8, style: .continuous).strokeBorder(isSelected ? theme.accent.opacity(0.6) : theme.groupBorder, lineWidth: isSelected ? 1 : 0.5))
        .contentShape(Rectangle())
        .onTapGesture(perform: onToggle)
    }
}

private struct AccuracyResultCard: View {
    let record: BenchmarkRecord
    let isLast: Bool
    let onExport: () -> Void
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        let obj = (try? JSONSerialization.jsonObject(with: record.result) as? [String: Any]) ?? [:]
        let scores = obj["scores"] as? [[String: Any]] ?? []
        FreeRow(isLast: isLast) {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Text(record.job.model)
                        .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                        .foregroundStyle(theme.text)
                    if record.job.thinking {
                        Text(String(localized: "bench.accuracy.result.thinking_pill", defaultValue: "Extended Thinking"))
                            .font(.omlxText(10.5, weight: .semibold))
                            .foregroundStyle(theme.accent)
                            .padding(.horizontal, 6)
                            .padding(.vertical, 2)
                            .background(theme.accent.opacity(0.14), in: Capsule())
                    }
                    Spacer()
                    Text(record.date.formatted(date: .abbreviated, time: .shortened))
                        .font(.omlxText(DesignTokens.FontSize.caption))
                        .foregroundStyle(theme.textTertiary)
                    Button("导出 JSONL…", action: onExport)
                        .buttonStyle(.omlx(.normal, size: .small))
                }
                ForEach(Array(scores.enumerated()), id: \.offset) { _, row in
                    let suite = (row["suite"] as? String ?? "").uppercased()
                    let c = row["correct"] as? Int ?? 0
                    let t = row["total"] as? Int ?? 0
                    let pct = t > 0 ? 100.0 * Double(c) / Double(t) : 0
                    let secs = row["seconds"] as? Double ?? 0
                    HStack(spacing: 10) {
                        Text(suite)
                            .font(.omlxMono(DesignTokens.FontSize.callout, weight: .semibold))
                            .frame(width: 110, alignment: .leading)
                        Text(String(format: "%.1f%%", pct))
                            .font(.omlxText(16, weight: .bold))
                            .foregroundStyle(pct >= 70 ? theme.greenDot : theme.text)
                            .monospacedDigit()
                        Text("\(c) / \(t) · \(String(format: "%.1fs", secs))")
                            .font(.omlxMono(DesignTokens.FontSize.subheadline))
                            .foregroundStyle(theme.textSecondary)
                        Spacer()
                    }
                }
            }
        }
    }
}

// MARK: - 3. Context Benchmark Screen (1:1 oMLX)

private struct MIVContextBenchScreen: View {
    @ObservedObject var service: CoreService
    @ObservedObject private var queue = BenchmarkQueue.shared
    @Environment(\.omlxTheme) private var theme

    @State private var selectedModelId = ""
    @State private var targetTokens = 131072
    @State private var prefillPriority = MIVManagement.settings.prefillPriority
    @State private var appliedNotice: String?
    @State private var errorMessage: String?

    private static let targetOptions = [16384, 32768, 65536, 131072, 262144, 524288]

    private var isRunning: Bool { queue.active?.kind == "context" }
    private var latestRecord: BenchmarkRecord? { queue.results.first(where: { $0.job.kind == "context" }) }
    private var canRun: Bool { !isRunning && service.models.contains(where: { $0.id == selectedModelId }) }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ScreenHeader(
                eyebrow: String(localized: "bench.context.header.eyebrow", defaultValue: "Context Benchmark"),
                title: String(localized: "bench.context.header.title", defaultValue: "Measure usable context"),
                subtitle: String(localized: "bench.context.header.subtitle",
                                 defaultValue: "Finds the largest context window this machine can actually prefill for a model, then applies it to the model's Context Window setting.")
            )

            SectionHeader(
                String(localized: "bench.context.section.configuration", defaultValue: "Configuration"),
                subtitle: String(localized: "bench.context.subtitle.model_count", defaultValue: "Models available: \(service.models.count)")
            )
            ListGroup {
                Row(label: String(localized: "bench.context.row.model.label", defaultValue: "Model"),
                    sublabel: String(localized: "bench.context.row.model.sub", defaultValue: "Select a loaded model to verify its maximum usable context")) {
                    Popup(selection: $selectedModelId, width: .controlWide, options: modelOptions)
                        .disabled(isRunning)
                }

                Row(label: String(localized: "bench.context.row.target.label", defaultValue: "Maximum context to test"),
                    sublabel: String(localized: "bench.context.row.target.sub", defaultValue: "The search stops at this size; larger targets take longer to verify")) {
                    Segmented(selection: $targetTokens, options: Self.targetOptions.map { ($0, "\($0 / 1024)k") })
                        .disabled(isRunning)
                }

                Row(label: String(localized: "bench.context.row.priority.label", defaultValue: "Long Prompt Handling"),
                    sublabel: String(localized: "bench.context.row.priority.sub",
                                     defaultValue: "Mirrors the global setting and saves immediately — serving uses the same mode, so the measured value stays valid")) {
                    Segmented(
                        selection: Binding(get: { prefillPriority }, set: { next in
                            prefillPriority = next
                            var s = MIVManagement.settings; s.prefillPriority = next; MIVManagement.settings = s
                        }),
                        options: [
                            ("context", String(localized: "prefill_priority.option.max_context", defaultValue: "Max Context")),
                            ("speed", String(localized: "prefill_priority.option.speed", defaultValue: "Full Speed")),
                        ],
                        icons: ["arrow.up.left.and.arrow.down.right", "speedometer"]
                    )
                    .disabled(isRunning)
                }

                FreeRow {
                    HStack(alignment: .top, spacing: 8) {
                        Image(systemName: "exclamationmark.triangle")
                            .foregroundStyle(theme.amberDot)
                            .font(.system(size: 11))
                            .padding(.top, 1)
                        VStack(alignment: .leading, spacing: 4) {
                            Text(String(localized: "bench.context.warning.title", defaultValue: "Before you start"))
                                .font(.omlxText(DesignTokens.FontSize.callout, weight: .semibold))
                                .foregroundStyle(theme.text)
                            Text(String(localized: "bench.context.warning.body",
                                        defaultValue: "This benchmark can take a long time — verification prefills a real prompt at the measured size, which may take many minutes for large models."))
                                .font(.omlxText(DesignTokens.FontSize.subheadline))
                                .foregroundStyle(theme.textSecondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer(minLength: 0)
                    }
                    .padding(10)
                    .background(theme.amberDot.opacity(0.10), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                }

                Row(isLast: true) {
                    HStack {
                        Spacer()
                        if isRunning {
                            Button {
                                queue.cancel()
                            } label: {
                                Label(String(localized: "common.cancel", defaultValue: "Cancel"), systemImage: "stop.fill")
                                    .labelStyle(.titleAndIcon)
                            }
                            .buttonStyle(.omlx(.destructive))
                        } else {
                            Button {
                                startContext()
                            } label: {
                                Label(String(localized: "bench.context.button.run", defaultValue: "Start Benchmark"), systemImage: "play.fill")
                                    .labelStyle(.titleAndIcon)
                            }
                            .buttonStyle(.omlx(.primary))
                            .disabled(!canRun)
                        }
                    }
                }
            }

            if isRunning {
                ListGroup {
                    FreeRow(isLast: true) {
                        HStack(spacing: 10) {
                            ProgressView().controlSize(.small)
                            Text(queue.progress.isEmpty ? String(localized: "bench.context.progress.starting", defaultValue: "Starting…") : queue.progress)
                                .font(.omlxText(DesignTokens.FontSize.callout))
                                .foregroundStyle(theme.textSecondary)
                            Spacer()
                        }
                    }
                }
                .padding(.top, 8)
            }

            MessageBanner(error: errorMessage ?? queue.error, success: appliedNotice)

            if let record = latestRecord,
               let obj = try? JSONSerialization.jsonObject(with: record.result) as? [String: Any],
               let verified = obj["verified_context"] as? Int {
                let limit = obj["configured_limit"] as? Int ?? verified
                let meas = obj["measurement"] as? [String: Any]
                let ppTps = meas?["prefill_tps"] as? Double
                let secs = meas?["seconds"] as? Double
                SectionHeader(String(localized: "bench.context.section.result", defaultValue: "Result"), subtitle: record.job.model) {
                    Button(String(localized: "bench.accuracy.results.clear_all", defaultValue: "Clear All")) {
                        queue.clear("context")
                    }
                    .buttonStyle(.omlx(.plain, size: .small))
                }
                ListGroup {
                    FreeRow {
                        HStack(alignment: .firstTextBaseline, spacing: 6) {
                            Text(verified.formatted())
                                .font(.omlxText(DesignTokens.FontSize.largeTitle, weight: .bold))
                                .foregroundStyle(theme.text)
                                .monospacedDigit()
                            Text(String(localized: "bench.context.result.tokens_label", defaultValue: "tokens verified"))
                                .font(.omlxText(DesignTokens.FontSize.callout))
                                .foregroundStyle(theme.textSecondary)
                            Spacer()
                            if service.settings.mode == .managed {
                                Button("应用到模型上下文") {
                                    do {
                                        try service.applyMeasuredContext(verified, modelID: record.job.model)
                                        appliedNotice = String(localized: "bench.context.result.applied_note", defaultValue: "已应用到此模型的上下文窗口设置，下次加载时生效。")
                                        errorMessage = nil
                                    } catch {
                                        errorMessage = error.localizedDescription
                                    }
                                }
                                .buttonStyle(.omlx(.primary, size: .small))
                            }
                        }
                    }
                    Row(label: String(localized: "bench.context.result.verified", defaultValue: "Verified prefill")) {
                        Text(verified.formatted()).font(.omlxMono(DesignTokens.FontSize.callout))
                    }
                    Row(label: String(localized: "bench.context.result.measured", defaultValue: "Admission boundary")) {
                        Text(limit.formatted()).font(.omlxMono(DesignTokens.FontSize.callout))
                    }
                    if let ppTps {
                        Row(label: String(localized: "bench.context.result.prefill_tps", defaultValue: "Prefill speed")) {
                            Text(String(format: "%.1f tok/s", ppTps)).font(.omlxMono(DesignTokens.FontSize.callout))
                        }
                    }
                    Row(label: String(localized: "bench.context.result.duration", defaultValue: "Duration"), isLast: true) {
                        Text(secs.map { String(format: "%.1f s", $0) } ?? "—").font(.omlxMono(DesignTokens.FontSize.callout))
                    }
                }
            }
        }
        .onAppear { pickDefaultModel() }
        .onChange(of: service.models.map(\.id)) { _, _ in pickDefaultModel() }
    }

    private var modelOptions: [PopupOption<String>] {
        var opts = [PopupOption(value: "", label: String(localized: "bench.context.model.placeholder", defaultValue: "Select a model…"))]
        opts += service.models.map { PopupOption(value: $0.id, label: "\($0.id) • 已加载") }
        return opts
    }

    private func pickDefaultModel() {
        if selectedModelId.isEmpty || !service.models.contains(where: { $0.id == selectedModelId }) {
            selectedModelId = service.models.first?.id ?? ""
        }
    }

    private func startContext() {
        guard let base = service.browserURL?.absoluteString, canSubmitContext else { return }
        var job = BenchmarkJob(kind: "context", model: selectedModelId, base: base)
        job.limit = targetTokens
        errorMessage = nil
        appliedNotice = nil
        queue.enqueue(job, service: service)
    }

    private var canSubmitContext: Bool { canRun && targetTokens > 1 }
}

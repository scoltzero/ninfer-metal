import SwiftUI

// Tracks live throughput, last-request speed (Session), and cumulative
// active-time average speed (All Time). Idle wall-clock time is NEVER added
// to any speed denominator.
@MainActor final class DashboardActivity: ObservableObject {
    struct Usage: Codable, Equatable {
        var prompt = 0.0, output = 0.0, cached = 0.0, requests = 0.0, uncachedPrompt = 0.0

        init() {}

        init(_ metrics: [String: Double]) {
            prompt = metrics["ninfer_metal_prompt_tokens_total"] ?? 0
            output = metrics["ninfer_metal_generated_tokens_total"] ?? 0
            cached = metrics["ninfer_metal_prefix_cache_restored_tokens_total"] ?? 0
            requests = metrics["ninfer_metal_requests_total"] ?? 0
            uncachedPrompt = metrics["ninfer_metal_uncached_prompt_tokens_total"] ?? max(0, prompt - cached)
        }

        enum CodingKeys: String, CodingKey {
            case prompt, output, cached, requests, uncachedPrompt
        }

        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            prompt = try c.decodeIfPresent(Double.self, forKey: .prompt) ?? 0
            output = try c.decodeIfPresent(Double.self, forKey: .output) ?? 0
            cached = try c.decodeIfPresent(Double.self, forKey: .cached) ?? 0
            requests = try c.decodeIfPresent(Double.self, forKey: .requests) ?? 0
            uncachedPrompt = try c.decodeIfPresent(Double.self, forKey: .uncachedPrompt) ?? max(0, prompt - cached)
        }

        mutating func add(_ values: Usage) {
            prompt += values.prompt
            output += values.output
            cached += values.cached
            requests += values.requests
            uncachedPrompt += values.uncachedPrompt
        }

        func since(_ previous: Usage) -> Usage {
            var delta = Usage()
            delta.prompt = max(0, prompt - previous.prompt)
            delta.output = max(0, output - previous.output)
            delta.cached = max(0, cached - previous.cached)
            delta.requests = max(0, requests - previous.requests)
            delta.uncachedPrompt = max(0, uncachedPrompt - previous.uncachedPrompt)
            return delta
        }
    }

    struct Record: Codable {
        var usage = Usage()
        var activePromptSeconds = 0.0
        var activeGenerationSeconds = 0.0
        // Kept for backward-compatible decoding of older snapshots only; never accumulates idle time.
        var seconds = 0.0

        init() {}

        enum CodingKeys: String, CodingKey {
            case usage, activePromptSeconds, activeGenerationSeconds, seconds
        }

        init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            usage = try c.decodeIfPresent(Usage.self, forKey: .usage) ?? Usage()
            activePromptSeconds = try c.decodeIfPresent(Double.self, forKey: .activePromptSeconds) ?? 0
            activeGenerationSeconds = try c.decodeIfPresent(Double.self, forKey: .activeGenerationSeconds) ?? 0
            seconds = try c.decodeIfPresent(Double.self, forKey: .seconds) ?? 0
        }

        var rates: MetricRates? {
            let hasPrompt = activePromptSeconds > 0
            let hasGen = activeGenerationSeconds > 0
            guard hasPrompt || hasGen else { return nil }
            return MetricRates(
                promptTps: hasPrompt ? usage.uncachedPrompt / activePromptSeconds : 0,
                generationTps: hasGen ? usage.output / activeGenerationSeconds : 0
            )
        }
    }

    @Published private(set) var system = SystemStatsSnapshot()
    @Published private(set) var served = Usage()
    private var baseline = Usage()
    @Published private(set) var session = Record()
    @Published private(set) var sessionLast: MetricRates?
    @Published private(set) var lifetime = Record()
    @Published private(set) var live: MetricRates?
    let graph = MenubarMetricsStore()
    /// Live chart history (prefill/decode speed, GPU, temperature).
    let history = LiveHistory()
    @Published private(set) var temperature: Double?
    /// Per-tick chart speeds: prefill uses the server's latest per-request
    /// prefill speed on ticks where new prompt tokens were processed,
    /// decode is the aggregate wall-clock generation throughput.
    private(set) var tickPrefill: Double?
    private(set) var tickDecode: Double?
    private let sampler = SystemStatsSampler()
    private lazy var thermometer = TemperatureSensor()
    private let defaults: UserDefaults
    private var records: [String: Record]
    private var origin: String?
    private var previous: (TimeInterval, Usage)?
    private var previousActiveSeconds: (prompt: Double, generation: Double)?
    private var sessionCleared = false
    @Published private(set) var savedHours: [Int: UsageHour] = [:]
    @Published private(set) var recording = true
    private var hourlyByOrigin: [String: [Int: UsageHour]]
    private var lastModelCounters: [String: (requests: Double, output: Double)] = [:]
    private var historyDirty = false
    private var recordsDirty = false
    private var lastSave = ProcessInfo.processInfo.systemUptime
    private static let key = "dashboard.observedUsage.v1"

    private static func makeSortedEncoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return encoder
    }

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        hourlyByOrigin = defaults.data(forKey: "dashboard.hours.v1").flatMap { try? JSONDecoder().decode([String:[Int:UsageHour]].self, from: $0) } ?? [:]
        let oldestHour = Int(Date().timeIntervalSince1970 / 3600) - 400 * 24
        hourlyByOrigin = hourlyByOrigin.mapValues { $0.filter { $0.key >= oldestHour } }
        records = defaults.data(forKey: Self.key).flatMap { try? JSONDecoder().decode([String: Record].self, from: $0) } ?? [:]
    }

    func sample(service: CoreService) {
        system = sampler.sample()
        graph.dashboardAvailable = service.dashboardAvailable
        observe(endpoint: service.browserURL?.absoluteString, running: service.health != nil, metrics: service.metrics,
                modelCounters: service.modelUsageCounters, record: MIVManagement.settings.recordUsage,
                now: ProcessInfo.processInfo.systemUptime)
        temperature = thermometer.read()
        history.append(LiveSample(t: Date(), prefill: tickPrefill, decode: tickDecode,
                                  gpu: system.gpuUsage, temp: temperature))
    }

    func observe(endpoint next: String?, running: Bool, metrics: [String: Double], modelCounters: CoreConnection.UsageCounters,
                 record: Bool, now: TimeInterval) {
        let wasRecording = recording
        recording = record
        if origin != next {
            save()
            origin = next
            session = Record()
            sessionLast = nil
            sessionCleared = false
            baseline = Usage()
            served = Usage()
            lifetime = next.flatMap { records[$0] } ?? Record()
            previous = nil
            previousActiveSeconds = nil
            lastModelCounters = [:]
            savedHours = next.flatMap { hourlyByOrigin[$0] } ?? [:]
            graph.resetHistory()
        }
        tickPrefill = nil
        tickDecode = nil
        guard let origin, running, metrics["ninfer_metal_prompt_tokens_total"] != nil else {
            live = nil
            previous = nil
            previousActiveSeconds = nil
            graph.markServerStopped()
            return
        }

        let sample = Usage(metrics)
        let hasServerLastMetrics = metrics["ninfer_metal_last_prompt_tps"] != nil
            || metrics["ninfer_metal_last_generation_tps"] != nil
        let serverLastPrompt = max(0, metrics["ninfer_metal_last_prompt_tps"] ?? 0)
        let serverLastGen = max(0, metrics["ninfer_metal_last_generation_tps"] ?? 0)
        let hasServerActiveTime = metrics["ninfer_metal_active_prompt_seconds_total"] != nil
            || metrics["ninfer_metal_active_generation_seconds_total"] != nil
        let serverActivePromptSec = max(0, metrics["ninfer_metal_active_prompt_seconds_total"] ?? 0)
        let serverActiveGenSec = max(0, metrics["ninfer_metal_active_generation_seconds_total"] ?? 0)

        live = nil
        var hadActivity = false

        if let (before, counts) = previous, sample.prompt >= counts.prompt, sample.output >= counts.output,
           sample.requests >= counts.requests, now > before, now - before < 20 {
            let delta = sample.since(counts)
            let wallSeconds = now - before
            let activePromptDelta: Double
            let activeGenDelta: Double
            if hasServerActiveTime, let prevActive = previousActiveSeconds,
               serverActivePromptSec >= prevActive.prompt, serverActiveGenSec >= prevActive.generation {
                activePromptDelta = max(0, serverActivePromptSec - prevActive.prompt)
                activeGenDelta = max(0, serverActiveGenSec - prevActive.generation)
            } else if hasServerActiveTime {
                activePromptDelta = 0
                activeGenDelta = 0
            } else {
                // Fallback for older servers without active-time counters:
                // only count this tick's duration when tokens actually progressed.
                activePromptDelta = delta.uncachedPrompt > 0 ? wallSeconds : 0
                activeGenDelta = delta.output > 0 ? wallSeconds : 0
            }

            hadActivity = delta != Usage() || activePromptDelta > 0 || activeGenDelta > 0

            if hadActivity {
                session.usage.add(delta)
                session.activePromptSeconds += activePromptDelta
                session.activeGenerationSeconds += activeGenDelta
            }

            if recording && wasRecording {
                if hadActivity {
                    lifetime.usage.add(delta)
                    lifetime.activePromptSeconds += activePromptDelta
                    lifetime.activeGenerationSeconds += activeGenDelta
                    records[origin] = lifetime
                    recordsDirty = true
                }
                if delta != Usage() {
                    let hour = Int(Date().timeIntervalSince1970 / 3600)
                    var bucket = savedHours[hour] ?? UsageHour()
                    bucket.all.add(delta)
                    for (model, counters) in modelCounters {
                        guard let prevModel = lastModelCounters[model] else { continue }
                        var modelDelta = Usage()
                        modelDelta.requests = max(0, counters.requests - prevModel.requests)
                        modelDelta.output = max(0, counters.output - prevModel.output)
                        if modelDelta != Usage() { bucket.models[model, default: Usage()].add(modelDelta) }
                    }
                    if savedHours[hour] == nil { savedHours = savedHours.filter { $0.key >= hour - 400 * 24 } }
                    savedHours[hour] = bucket
                    historyDirty = true
                }
            }

            live = MetricRates(promptTps: delta.uncachedPrompt / wallSeconds,
                               generationTps: delta.output / wallSeconds)
            tickDecode = delta.output / wallSeconds
            if delta.uncachedPrompt > 0 {
                tickPrefill = hasServerLastMetrics && serverLastPrompt > 0
                    ? serverLastPrompt : delta.uncachedPrompt / wallSeconds
            } else {
                tickPrefill = 0
            }

            if !hasServerLastMetrics {
                if delta.uncachedPrompt > 0 || delta.output > 0 {
                    sessionCleared = false
                    let promptRate = delta.uncachedPrompt > 0
                        ? delta.uncachedPrompt / wallSeconds
                        : (sessionLast?.promptTps ?? 0)
                    let genRate = delta.output > 0
                        ? delta.output / wallSeconds
                        : (sessionLast?.generationTps ?? 0)
                    sessionLast = MetricRates(promptTps: promptRate, generationTps: genRate)
                } else if sessionLast == nil {
                    sessionLast = MetricRates(promptTps: 0, generationTps: 0)
                }
            }

            if (historyDirty || recordsDirty) && now - lastSave > 30 {
                save()
                lastSave = now
            }
        } else if let (_, counts) = previous, sample.prompt < counts.prompt || sample.output < counts.output {
            tickPrefill = 0
            tickDecode = 0
            // Core restarted and monotonic counters reset.
            session = Record()
            sessionCleared = false
            sessionLast = hasServerLastMetrics
                ? MetricRates(promptTps: serverLastPrompt, generationTps: serverLastGen)
                : MetricRates(promptTps: 0, generationTps: 0)
        }

        if hasServerLastMetrics {
            if !sessionCleared || hadActivity {
                sessionCleared = false
                sessionLast = MetricRates(promptTps: serverLastPrompt, generationTps: serverLastGen)
            }
        } else if sessionLast == nil {
            sessionLast = MetricRates(promptTps: 0, generationTps: 0)
        }

        if sample.requests < baseline.requests || sample.output < baseline.output || sample.prompt < baseline.prompt {
            baseline = Usage()
        }
        served = sample.since(baseline)
        lastModelCounters = modelCounters
        previous = (now, sample)
        previousActiveSeconds = hasServerActiveTime ? (serverActivePromptSec, serverActiveGenSec) : nil

        let avgReading = sessionLast ?? MetricRates(promptTps: 0, generationTps: 0)
        let allReading = lifetime.rates ?? MetricRates(promptTps: 0, generationTps: 0)
        graph.applyTick(live: live, average: avgReading, alltime: allReading, serverRunning: true)
    }

    func clear(allTime: Bool) {
        if allTime {
            lifetime = Record()
            savedHours = [:]
            historyDirty = true
            if let origin {
                records[origin] = lifetime
                recordsDirty = true
            }
            save()
        } else {
            baseline = previous?.1 ?? Usage()
            served = Usage()
            session = Record()
            sessionLast = MetricRates(promptTps: 0, generationTps: 0)
            sessionCleared = true
        }
        if previous != nil {
            let avgReading = sessionLast ?? MetricRates(promptTps: 0, generationTps: 0)
            let allReading = lifetime.rates ?? MetricRates(promptTps: 0, generationTps: 0)
            graph.applyTick(live: live, average: avgReading, alltime: allReading, serverRunning: true)
        }
    }

    func save() {
        let encoder = Self.makeSortedEncoder()
        if historyDirty, let origin {
            hourlyByOrigin[origin] = savedHours
            if let data = try? encoder.encode(hourlyByOrigin) {
                if defaults.data(forKey: "dashboard.hours.v1") != data {
                    defaults.set(data, forKey: "dashboard.hours.v1")
                }
                historyDirty = false
            }
        }
        if recordsDirty {
            if let data = try? encoder.encode(records) {
                if defaults.data(forKey: Self.key) != data {
                    defaults.set(data, forKey: Self.key)
                }
                recordsDirty = false
            }
        }
    }
}

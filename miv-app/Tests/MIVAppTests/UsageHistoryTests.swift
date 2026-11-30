import XCTest
@testable import MIVApp

final class UsageHistoryTests: XCTestCase {
    func testNativeHTTPLogThresholdFiltersTableAndRawView() {
        let lines = LogLevel.allCases.map { "[ninfer-metal-serve] " + $0.rawValue + " GET /health" }
        let text = lines.joined(separator: "\n")
        let records = LogParser.parse(text, totalLines: lines.count)
        XCTAssertEqual(records.compactMap(\.level), LogLevel.allCases)
        XCTAssertEqual(LogParser.rows(records, minLevel: .info).count, 4)
        XCTAssertEqual(LogParser.filter(text, minLevel: .debug), lines.dropFirst().joined(separator: "\n"))
    }

    @MainActor func testHourlyDeltasRemainSeparateAcrossModelsEndpointsAndRecordingGaps() throws {
        let domain = "io.ninfer.miv.historytest." + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: domain))
        defer { defaults.removePersistentDomain(forName: domain) }
        let activity = DashboardActivity(defaults: defaults)
        func tick(_ time: Double, _ count: Double, endpoint: String = "first", record: Bool = true) {
            activity.observe(endpoint: endpoint, running: true,
                metrics: ["ninfer_metal_prompt_tokens_total": count * 2,
                          "ninfer_metal_generated_tokens_total": count,
                          "ninfer_metal_requests_total": count],
                modelCounters: ["model": (requests: count, output: count)], record: record, now: time)
        }
        tick(100, 20)
        tick(102, 26)
        XCTAssertEqual(activity.live?.generationTps, 3)
        XCTAssertEqual(activity.savedHours.values.first?.models["model"]?.output, 6)
        tick(104, 35, record: false)
        tick(106, 40)
        tick(108, 41)
        XCTAssertEqual(activity.savedHours.values.first?.all.prompt, 14)
        XCTAssertEqual(activity.lifetime.usage.output, 7)
        tick(110, 90, endpoint: "other")
        XCTAssertTrue(activity.savedHours.isEmpty)
        XCTAssertNil(activity.live)
        tick(112, 41)
        XCTAssertEqual(activity.savedHours.values.first?.all.output, 7)
        activity.clear(allTime: false)
        tick(114, 44)
        XCTAssertEqual(activity.served.output, 3)
        activity.save()
        let restored = DashboardActivity(defaults: defaults)
        restored.observe(endpoint: "first", running: false, metrics: [:], modelCounters: [:], record: false, now: 120)
        XCTAssertEqual(restored.savedHours.values.first?.all.output, 10)
        restored.clear(allTime: true)
        XCTAssertTrue(restored.savedHours.isEmpty)
    }

    @MainActor func testLastRequestAndCumulativeActiveTimeSpeedFreezeWhenIdle() throws {
        let domain = "io.ninfer.miv.speedtest." + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: domain))
        defer { defaults.removePersistentDomain(forName: domain) }
        let activity = DashboardActivity(defaults: defaults)

        func observeServer(
            now: Double,
            prompt: Double,
            cached: Double,
            uncached: Double,
            output: Double,
            requests: Double,
            lastPromptTps: Double,
            lastGenTps: Double,
            activePromptSec: Double,
            activeGenSec: Double
        ) {
            activity.observe(
                endpoint: "http://127.0.0.1:8080",
                running: true,
                metrics: [
                    "ninfer_metal_prompt_tokens_total": prompt,
                    "ninfer_metal_prefix_cache_restored_tokens_total": cached,
                    "ninfer_metal_uncached_prompt_tokens_total": uncached,
                    "ninfer_metal_generated_tokens_total": output,
                    "ninfer_metal_requests_total": requests,
                    "ninfer_metal_last_prompt_tps": lastPromptTps,
                    "ninfer_metal_last_generation_tps": lastGenTps,
                    "ninfer_metal_active_prompt_seconds_total": activePromptSec,
                    "ninfer_metal_active_generation_seconds_total": activeGenSec,
                ],
                modelCounters: [:],
                record: true,
                now: now
            )
        }

        // Initial idle baseline before any request.
        observeServer(now: 10, prompt: 0, cached: 0, uncached: 0, output: 0, requests: 0,
                      lastPromptTps: 0, lastGenTps: 0, activePromptSec: 0, activeGenSec: 0)
        XCTAssertEqual(activity.sessionLast, MetricRates(promptTps: 0, generationTps: 0))
        XCTAssertNil(activity.lifetime.rates)

        // Request 1 completes: 1000 uncached prompt in 0.5s (2000 tok/s), 200 gen in 2.0s (100 tok/s).
        observeServer(now: 13, prompt: 1500, cached: 500, uncached: 1000, output: 200, requests: 1,
                      lastPromptTps: 2000, lastGenTps: 100, activePromptSec: 0.5, activeGenSec: 2.0)
        XCTAssertEqual(activity.sessionLast?.promptTps ?? -1, 2000, accuracy: 0.001)
        XCTAssertEqual(activity.sessionLast?.generationTps ?? -1, 100, accuracy: 0.001)
        XCTAssertEqual(activity.lifetime.rates?.promptTps ?? -1, 2000, accuracy: 0.001)
        XCTAssertEqual(activity.lifetime.rates?.generationTps ?? -1, 100, accuracy: 0.001)

        // 10 idle ticks must NEVER degrade sessionLast or lifetime cumulative active speed!
        for step in 1...10 {
            observeServer(now: 13 + Double(step), prompt: 1500, cached: 500, uncached: 1000, output: 200, requests: 1,
                          lastPromptTps: 2000, lastGenTps: 100, activePromptSec: 0.5, activeGenSec: 2.0)
            XCTAssertEqual(activity.live, MetricRates(promptTps: 0, generationTps: 0))
            XCTAssertEqual(activity.sessionLast?.promptTps ?? -1, 2000, accuracy: 0.001)
            XCTAssertEqual(activity.sessionLast?.generationTps ?? -1, 100, accuracy: 0.001)
            XCTAssertEqual(activity.lifetime.rates?.promptTps ?? -1, 2000, accuracy: 0.001)
            XCTAssertEqual(activity.lifetime.rates?.generationTps ?? -1, 100, accuracy: 0.001)
            XCTAssertEqual(activity.graph.rates[.average]?.generationTps ?? -1, 100, accuracy: 0.001)
            XCTAssertEqual(activity.graph.rates[.alltime]?.generationTps ?? -1, 100, accuracy: 0.001)
        }

        // Request 2 completes: +1000 uncached in 1.0s (1000 tok/s), +400 gen in 2.0s (200 tok/s).
        // Session shows LAST request (1000 / 200); All-Time shows cumulative active speed (2000/1.5 = 1333.33, 600/4.0 = 150).
        observeServer(now: 26, prompt: 2500, cached: 500, uncached: 2000, output: 600, requests: 2,
                      lastPromptTps: 1000, lastGenTps: 200, activePromptSec: 1.5, activeGenSec: 4.0)
        XCTAssertEqual(activity.sessionLast?.promptTps ?? -1, 1000, accuracy: 0.001)
        XCTAssertEqual(activity.sessionLast?.generationTps ?? -1, 200, accuracy: 0.001)
        XCTAssertEqual(activity.lifetime.rates?.promptTps ?? -1, 2000.0 / 1.5, accuracy: 0.01)
        XCTAssertEqual(activity.lifetime.rates?.generationTps ?? -1, 150.0, accuracy: 0.01)

        // Clearing Session zeroes sessionLast and stays 0.0 across subsequent idle scrapes.
        activity.clear(allTime: false)
        XCTAssertEqual(activity.sessionLast, MetricRates(promptTps: 0, generationTps: 0))
        observeServer(now: 27, prompt: 2500, cached: 500, uncached: 2000, output: 600, requests: 2,
                      lastPromptTps: 1000, lastGenTps: 200, activePromptSec: 1.5, activeGenSec: 4.0)
        XCTAssertEqual(activity.sessionLast, MetricRates(promptTps: 0, generationTps: 0))
        XCTAssertEqual(activity.lifetime.rates?.generationTps ?? -1, 150.0, accuracy: 0.01)

        // Fallback for older servers without the 5 new metrics also freezes when idle.
        let legacy = DashboardActivity(defaults: defaults)
        legacy.observe(endpoint: "http://legacy:8080", running: true,
                       metrics: ["ninfer_metal_prompt_tokens_total": 100, "ninfer_metal_generated_tokens_total": 50, "ninfer_metal_requests_total": 1],
                       modelCounters: [:], record: true, now: 100)
        legacy.observe(endpoint: "http://legacy:8080", running: true,
                       metrics: ["ninfer_metal_prompt_tokens_total": 300, "ninfer_metal_generated_tokens_total": 150, "ninfer_metal_requests_total": 2],
                       modelCounters: [:], record: true, now: 102)
        XCTAssertEqual(legacy.sessionLast?.promptTps ?? -1, 100, accuracy: 0.001)
        XCTAssertEqual(legacy.sessionLast?.generationTps ?? -1, 50, accuracy: 0.001)
        for step in 1...5 {
            legacy.observe(endpoint: "http://legacy:8080", running: true,
                           metrics: ["ninfer_metal_prompt_tokens_total": 300, "ninfer_metal_generated_tokens_total": 150, "ninfer_metal_requests_total": 2],
                           modelCounters: [:], record: true, now: 102 + Double(step))
            XCTAssertEqual(legacy.sessionLast?.generationTps ?? -1, 50, accuracy: 0.001)
            XCTAssertEqual(legacy.lifetime.rates?.generationTps ?? -1, 50, accuracy: 0.001)
        }
    }
}

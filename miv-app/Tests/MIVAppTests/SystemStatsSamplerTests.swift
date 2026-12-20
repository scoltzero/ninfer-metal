import Darwin
import XCTest
@testable import MIVApp

final class SystemStatsSamplerTests: XCTestCase {
    func testBinaryMemoryFormatting() {
        let oneKiB: UInt64 = 1024
        let oneMiB: UInt64 = 1024 * 1024
        let oneGiB: UInt64 = 1024 * 1024 * 1024

        XCTAssertEqual(SystemStatsSampler.formatTotalBytes(256 * oneGiB), "256 GB")
        XCTAssertEqual(SystemStatsSampler.formatBytes(256 * oneGiB), "256.00 GB")
        XCTAssertEqual(SystemStatsSampler.formatBytes(oneGiB), "1.00 GB")
        XCTAssertEqual(SystemStatsSampler.formatBytes(512 * oneMiB), "512 MB")
        XCTAssertEqual(SystemStatsSampler.formatBytes(0), "0 MB")
        XCTAssertEqual(SystemStatsSampler.formatBytes(512 * oneKiB), "512 KB")
        XCTAssertEqual(SystemStatsSampler.formatTotalBytes(0), "—")
    }

    @MainActor func testSampleSeparatesUMAFromSwap() {
        let snapshot = SystemStatsSampler().sample()
        XCTAssertEqual(snapshot.memory.totalBytes, ProcessInfo.processInfo.physicalMemory)
        XCTAssertEqual(snapshot.memory.usedBytes + snapshot.memory.freeBytes, snapshot.memory.totalBytes)
        XCTAssertLessThanOrEqual(snapshot.memory.swapUsedBytes, snapshot.memory.swapTotalBytes)
    }

    func testNetworkInterfaceFilterExcludesLoopbackAndVirtualTunnels() {
        let up = IFF_UP
        let upLoopback = IFF_UP | IFF_LOOPBACK

        XCTAssertTrue(SystemStatsSampler.isCountedNetworkInterface(name: "en0", flags: up))
        XCTAssertTrue(SystemStatsSampler.isCountedNetworkInterface(name: "en1", flags: up))
        XCTAssertTrue(SystemStatsSampler.isCountedNetworkInterface(name: "bridge0", flags: up))
        XCTAssertTrue(SystemStatsSampler.isCountedNetworkInterface(name: "pdp_ip0", flags: up))

        XCTAssertFalse(SystemStatsSampler.isCountedNetworkInterface(name: "lo0", flags: upLoopback))
        XCTAssertFalse(SystemStatsSampler.isCountedNetworkInterface(name: "utun0", flags: up))
        XCTAssertFalse(SystemStatsSampler.isCountedNetworkInterface(name: "awdl0", flags: up))
        XCTAssertFalse(SystemStatsSampler.isCountedNetworkInterface(name: "llw0", flags: up))
        XCTAssertFalse(SystemStatsSampler.isCountedNetworkInterface(name: "anpi0", flags: up))
        XCTAssertFalse(SystemStatsSampler.isCountedNetworkInterface(name: "ap1", flags: up))
        XCTAssertFalse(SystemStatsSampler.isCountedNetworkInterface(name: "en0", flags: 0))
        XCTAssertFalse(SystemStatsSampler.isCountedNetworkInterface(name: "en0", flags: upLoopback))
    }

    func testNetworkThroughputDeltaAndInterfaceResetHandling() {
        let prev: [String: SystemStatsSampler.NetworkBytes] = [
            "en0": .init(rxBytes: 1_000, txBytes: 500),
            "bridge0": .init(rxBytes: 10_000, txBytes: 20_000),
            "en5": .init(rxBytes: 4_000, txBytes: 2_000),
        ]
        let cur: [String: SystemStatsSampler.NetworkBytes] = [
            "en0": .init(rxBytes: 3_048, txBytes: 1_524),      // +2048 rx, +1024 tx
            "bridge0": .init(rxBytes: 200, txBytes: 100),      // reset → contributes 0
            "en9": .init(rxBytes: 9_999, txBytes: 9_999),      // newly appeared → skipped until next tick
        ]

        let rates = SystemStatsSampler.networkThroughput(previous: prev, current: cur, elapsed: 2.0)
        XCTAssertNotNil(rates)
        XCTAssertEqual(rates?.downBytesPerSec ?? -1, 1_024, accuracy: 0.001)
        XCTAssertEqual(rates?.upBytesPerSec ?? -1, 512, accuracy: 0.001)

        XCTAssertNil(SystemStatsSampler.networkThroughput(previous: prev, current: cur, elapsed: 0.05))
        XCTAssertNil(SystemStatsSampler.networkThroughput(previous: prev, current: cur, elapsed: 0))
        XCTAssertNil(SystemStatsSampler.networkThroughput(previous: [:], current: cur, elapsed: 1.0))
        XCTAssertNil(SystemStatsSampler.networkThroughput(previous: prev, current: [:], elapsed: 1.0))
    }

    func testNetworkSpeedFormattingAndGlyphRendering() {
        XCTAssertEqual(MenubarMetricGlyph.formatNetworkSpeed(nil), "–")
        XCTAssertEqual(MenubarMetricGlyph.formatNetworkSpeed(.nan), "–")
        XCTAssertEqual(MenubarMetricGlyph.formatNetworkSpeed(0), "0B/s")
        XCTAssertEqual(MenubarMetricGlyph.formatNetworkSpeed(512), "512B/s")
        XCTAssertEqual(MenubarMetricGlyph.formatNetworkSpeed(12.4 * 1024), "12.4KB/s")
        XCTAssertEqual(MenubarMetricGlyph.formatNetworkSpeed(150 * 1024), "150KB/s")
        XCTAssertEqual(MenubarMetricGlyph.formatNetworkSpeed(98.6 * 1024 * 1024), "98.6MB/s")
        XCTAssertEqual(MenubarMetricGlyph.formatNetworkSpeed(120 * 1024 * 1024), "120MB/s")
        XCTAssertEqual(MenubarMetricGlyph.formatNetworkSpeed(1.2 * 1024 * 1024 * 1024), "1.2GB/s")

        XCTAssertEqual(StatsFormat.networkSpeed(nil), "–")
        XCTAssertEqual(StatsFormat.networkSpeed(0), "0 B/s")
        XCTAssertEqual(StatsFormat.networkSpeed(12.4 * 1024), "12.4 KB/s")
        XCTAssertEqual(StatsFormat.networkSpeed(98.6 * 1024 * 1024), "98.6 MB/s")
        XCTAssertEqual(StatsFormat.networkSpeed(1.25 * 1024 * 1024 * 1024), "1.25 GB/s")

        let imgIdle = MenubarMetricGlyph.networkImage(upValue: "0B/s", downValue: "0B/s", darkMenubar: true)
        let imgBusy = MenubarMetricGlyph.networkImage(upValue: "12.4MB/s", downValue: "98.6MB/s", darkMenubar: false)
        XCTAssertGreaterThan(imgIdle.size.width, 0)
        XCTAssertEqual(imgIdle.size.height, MenubarMetricGlyph.glyphHeight)
        XCTAssertEqual(imgIdle.size.width, imgBusy.size.width)
    }
}

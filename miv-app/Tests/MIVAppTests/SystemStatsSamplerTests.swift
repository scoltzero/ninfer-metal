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
}

import Foundation
import XCTest
@testable import MIVApp

@MainActor
final class MIVUpdaterTests: XCTestCase {
    private var suiteName: String!
    private var defaults: UserDefaults!
    private var tempDir: URL!

    override func setUpWithError() throws {
        suiteName = "io.ninfer.miv.tests.updater.\(UUID().uuidString)"
        defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
        tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("miv-updater-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let suiteName {
            defaults?.removePersistentDomain(forName: suiteName)
        }
        if let tempDir {
            try? FileManager.default.removeItem(at: tempDir)
        }
    }

    private func makeUpdate(version: String = "0.9.9") -> MIVAvailableUpdate {
        MIVAvailableUpdate(
            version: version,
            tagName: "v\(version)",
            title: "MIV \(version)",
            releaseNotes: "Release notes for \(version)",
            htmlURL: URL(string: "https://github.com/scoltzero/ninfer-metal/releases/tag/v\(version)")!,
            dmgURL: URL(string: "https://github.com/scoltzero/ninfer-metal/releases/download/v\(version)/MIV.dmg")!,
            dmgSize: 120 * 1024 * 1024,
            publishedAt: "2026-12-19T12:00:00Z"
        )
    }

    private func makeStagedBundle() throws -> URL {
        let staged = tempDir.appendingPathComponent(".MIV-update.app", isDirectory: true)
        try FileManager.default.createDirectory(at: staged, withIntermediateDirectories: true)
        return staged
    }

    func testDefaultAutoDownloadIsFalseAndLegacyDecodeDefaultsFalse() throws {
        let fresh = MIVManagementSettings()
        XCTAssertFalse(fresh.autoDownloadUpdates)

        let decoded = try JSONDecoder().decode(MIVManagementSettings.self, from: Data("{}".utf8))
        XCTAssertFalse(decoded.autoDownloadUpdates)
    }

    func testOneTimeMigrationTurnsOffLegacyAutoDownloadAndPreservesLaterOptIn() {
        var stored = MIVManagementSettings()
        stored.autoDownloadUpdates = true

        let controller = MIVUpdateController(
            defaults: defaults,
            settingsProvider: { stored },
            settingsWriter: { stored = $0 },
            fetchLatest: { _ in nil },
            downloadAndStage: { _, _, _ in throw CancellationError() },
            scheduleSwapAndRelaunch: { _ in },
            requestAppTermination: {}
        )

        XCTAssertFalse(stored.autoDownloadUpdates)
        XCTAssertTrue(defaults.bool(forKey: MIVUpdateController.autoDownloadMigrationKey))

        // User explicitly opts back in later.
        stored.autoDownloadUpdates = true
        controller.migrateAutoDownloadDefaultIfNeeded()
        XCTAssertTrue(stored.autoDownloadUpdates)

        let secondController = MIVUpdateController(
            defaults: defaults,
            settingsProvider: { stored },
            settingsWriter: { stored = $0 },
            fetchLatest: { _ in nil },
            downloadAndStage: { _, _, _ in throw CancellationError() },
            scheduleSwapAndRelaunch: { _ in },
            requestAppTermination: {}
        )
        _ = secondController
        XCTAssertTrue(stored.autoDownloadUpdates)
    }

    func testCheckForUpdatesPromptsBeforeDownloadingByDefault() async {
        let update = makeUpdate()
        var stored = MIVManagementSettings()
        var downloadCallCount = 0

        let controller = MIVUpdateController(
            defaults: defaults,
            settingsProvider: { stored },
            settingsWriter: { stored = $0 },
            fetchLatest: { _ in update },
            downloadAndStage: { _, _, _ in
                downloadCallCount += 1
                throw CoreFailure("should not download")
            },
            scheduleSwapAndRelaunch: { _ in },
            requestAppTermination: {}
        )

        await controller.checkForUpdates(userInitiated: false)
        XCTAssertEqual(controller.state, .available(update))
        XCTAssertEqual(controller.confirmationUpdate, update)
        XCTAssertNil(controller.stagedForConfirmation)
        XCTAssertEqual(downloadCallCount, 0)

        controller.confirmationUpdate = nil
        await controller.checkForUpdates(userInitiated: true)
        XCTAssertEqual(controller.state, .available(update))
        XCTAssertEqual(controller.confirmationUpdate, update)
        XCTAssertNil(controller.stagedForConfirmation)
        XCTAssertEqual(downloadCallCount, 0)
    }

    func testManualCheckPromptsFirstEvenWhenAutoDownloadEnabled() async {
        let update = makeUpdate()
        defaults.set(true, forKey: MIVUpdateController.autoDownloadMigrationKey)
        var stored = MIVManagementSettings()
        stored.autoDownloadUpdates = true
        var downloadCallCount = 0

        let controller = MIVUpdateController(
            defaults: defaults,
            settingsProvider: { stored },
            settingsWriter: { stored = $0 },
            fetchLatest: { _ in update },
            downloadAndStage: { _, _, _ in
                downloadCallCount += 1
                throw CoreFailure("should not auto-download on manual check")
            },
            scheduleSwapAndRelaunch: { _ in },
            requestAppTermination: {}
        )

        await controller.checkForUpdates(userInitiated: true)
        XCTAssertEqual(controller.state, .available(update))
        XCTAssertEqual(controller.confirmationUpdate, update)
        XCTAssertNil(controller.stagedForConfirmation)
        XCTAssertEqual(downloadCallCount, 0)
    }

    func testDownloadLifecycleTransitionsToVerifyingAndPromptsRestartEvenIfBackgrounded() async throws {
        let update = makeUpdate()
        let staged = try makeStagedBundle()
        let stored = MIVManagementSettings()

        let gate = AsyncContinuationGate()
        let started = expectation(description: "download started")

        let controller = MIVUpdateController(
            defaults: defaults,
            settingsProvider: { stored },
            settingsWriter: { _ in },
            fetchLatest: { _ in update },
            downloadAndStage: { _, onProgress, onVerifying in
                started.fulfill()
                onProgress(42)
                await gate.wait(step: "progress")
                onVerifying()
                await gate.wait(step: "verify")
                return staged
            },
            scheduleSwapAndRelaunch: { _ in },
            requestAppTermination: {}
        )

        controller.startDownload(update)
        await fulfillment(of: [started], timeout: 2.0)

        // Wait briefly for progress Task to land on MainActor.
        try await waitUntil {
            if case .downloading(let u, let pct) = controller.state {
                return u == update && pct == 42
            }
            return false
        }

        // User sends download to background.
        controller.dismissForBackgroundDownload()
        XCTAssertNil(controller.confirmationUpdate)

        await gate.resume(step: "progress")
        try await waitUntil {
            controller.state == .verifying(update)
        }

        await gate.resume(step: "verify")
        try await waitUntil {
            controller.state == .ready(update, stagedBundle: staged)
        }

        XCTAssertEqual(controller.stagedForConfirmation, staged)
        XCTAssertEqual(controller.confirmationUpdate, update)
        XCTAssertNil(controller.installError)
    }

    func testCancelDownloadResetsToAvailableWithoutError() async throws {
        let update = makeUpdate()
        let stored = MIVManagementSettings()
        let started = expectation(description: "download started")
        let cancelled = expectation(description: "download cancelled")

        let controller = MIVUpdateController(
            defaults: defaults,
            settingsProvider: { stored },
            settingsWriter: { _ in },
            fetchLatest: { _ in update },
            downloadAndStage: { _, _, _ in
                started.fulfill()
                do {
                    try await Task.sleep(for: .seconds(30))
                    throw CoreFailure("unexpected completion")
                } catch is CancellationError {
                    cancelled.fulfill()
                    throw CancellationError()
                }
            },
            scheduleSwapAndRelaunch: { _ in },
            requestAppTermination: {}
        )

        controller.startDownload(update)
        await fulfillment(of: [started], timeout: 2.0)
        controller.cancelDownload()
        await fulfillment(of: [cancelled], timeout: 2.0)

        try await waitUntil {
            controller.state == .available(update)
        }
        XCTAssertNil(controller.stagedForConfirmation)
        XCTAssertNil(controller.installError)
    }

    func testInstallStagedAndRestartDismissesSheetBeforeTerminating() async throws {
        let update = makeUpdate()
        let staged = try makeStagedBundle()
        let stored = MIVManagementSettings()
        var scheduleCalls = 0
        var terminateCalls = 0
        var sheetVisibleAtTerminate: MIVAvailableUpdate?

        var controllerRef: MIVUpdateController?
        let controller = MIVUpdateController(
            defaults: defaults,
            settingsProvider: { stored },
            settingsWriter: { _ in },
            fetchLatest: { _ in update },
            downloadAndStage: { _, _, _ in staged },
            scheduleSwapAndRelaunch: { url in
                XCTAssertEqual(url, staged)
                scheduleCalls += 1
            },
            requestAppTermination: {
                terminateCalls += 1
                sheetVisibleAtTerminate = controllerRef?.confirmationUpdate
            }
        )
        controllerRef = controller

        await controller.downloadUpdate(update, showPromptWhenDone: true)
        XCTAssertEqual(controller.confirmationUpdate, update)
        XCTAssertEqual(controller.stagedForConfirmation, staged)

        controller.installStagedAndRestart()
        XCTAssertEqual(scheduleCalls, 1)
        XCTAssertEqual(terminateCalls, 1)
        XCTAssertNil(sheetVisibleAtTerminate)
        XCTAssertNil(controller.confirmationUpdate)
        XCTAssertTrue(controller.isInstalling)

        // Second click must be ignored while installing.
        controller.installStagedAndRestart()
        XCTAssertEqual(scheduleCalls, 1)
        XCTAssertEqual(terminateCalls, 1)
    }

    func testInstallStagedAndRestartScheduleFailureKeepsSheetAndShowsError() async throws {
        let update = makeUpdate()
        let staged = try makeStagedBundle()
        let stored = MIVManagementSettings()
        var terminateCalls = 0

        let controller = MIVUpdateController(
            defaults: defaults,
            settingsProvider: { stored },
            settingsWriter: { _ in },
            fetchLatest: { _ in update },
            downloadAndStage: { _, _, _ in staged },
            scheduleSwapAndRelaunch: { _ in
                throw CoreFailure("launchctl failed")
            },
            requestAppTermination: {
                terminateCalls += 1
            }
        )

        await controller.downloadUpdate(update, showPromptWhenDone: true)
        controller.installStagedAndRestart()

        XCTAssertFalse(controller.isInstalling)
        XCTAssertEqual(controller.installError, "launchctl failed")
        XCTAssertEqual(controller.confirmationUpdate, update)
        XCTAssertEqual(terminateCalls, 0)
    }

    private func waitUntil(timeout: TimeInterval = 2.0, condition: @escaping () -> Bool) async throws {
        let deadline = Date().addingTimeInterval(timeout)
        while !condition() && Date() < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertTrue(condition(), "Timed out waiting for condition")
    }
}

private actor AsyncContinuationGate {
    private var continuations: [String: CheckedContinuation<Void, Never>] = [:]
    private var preResumed: Set<String> = []

    func wait(step: String) async {
        if preResumed.remove(step) != nil { return }
        await withCheckedContinuation { cont in
            continuations[step] = cont
        }
    }

    func resume(step: String) {
        if let cont = continuations.removeValue(forKey: step) {
            cont.resume()
        } else {
            preResumed.insert(step)
        }
    }
}

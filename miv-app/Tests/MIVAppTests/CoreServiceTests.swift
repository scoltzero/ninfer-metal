import Foundation
import XCTest
@testable import MIVApp

private final class CoreResponseFixture: URLProtocol {
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let url = request.url!
        let key = request.value(forHTTPHeaderField: "Authorization")
        let modern = url.host == "current.test"
        var headers = ["Content-Type": "application/json"]
        var status = 200
        var body = ""
        switch url.path {
        case "", "/":
            if modern, request.httpMethod == "HEAD" {
                headers = ["Content-Type": "text/html; charset=utf-8", "X-MIV-Dashboard": "1"]
            } else { status = 404 }
        case "/metrics":
            body = """
            # TYPE ninfer_metal_generated_tokens_total counter
            ninfer_metal_generated_tokens_total 42
            ninfer_metal_model_generated_tokens_total{model="hello"} 42
            """
        case "/health":
            status = modern ? 200 : 503
            body = modern
                ? #"{"status":"ok","version":"test","backend":"metal","models":[{"id":"test","max_context":2048,"max_concurrency":4,"kv_dtype":"affine4_g128","spec_backend":"mtp","resident_memory_bytes":64,"prefill_ane_mode":"auto","prefill_ane_mode_effective":"off","prefill_ane_active":false,"prefill_ane_inactive_reason":"calibration_bypassed"}]}"#
                : #"{"status":"shutting_down","version":"old","model":"test"}"#
        case "/v1/models":
            if key == "Bearer sample" {
                body = modern
                    ? #"{"data":[{"id":"test","max_model_len":2048,"provider_id":"io.ninfer.metal","backend_mode":"inproc","spec_backend":"mtp","prefill_ane_mode":"auto","prefill_ane_mode_effective":"compact_int8","prefill_ane_active":true}]}"#
                    : #"{"data":[{"id":"test","max_model_len":2048,"backend_mode":"inproc","prefill_ane_offload":true}]}"#
            } else { status = 401 }
        default: status = 404
        }
        if url.path != "/v1/models" && key != nil { status = 400 }
        let response = HTTPURLResponse(url: url, statusCode: status, httpVersion: "HTTP/1.1", headerFields: headers)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data(body.utf8))
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

final class CoreServiceTests: XCTestCase {
    private func client(host: String, key: String) -> CoreConnection {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [CoreResponseFixture.self]
        return CoreConnection(base: URL(string: "http://\(host)")!, key: key,
                              session: URLSession(configuration: configuration))
    }

    func testThreeReadRoutesAndDashboardWithKeyOnlyOnProtectedModels() async throws {
        let connection = client(host: "current.test", key: "sample")
        let health = try await connection.health()
        let model = try await connection.models().first
        let stats = try await connection.metrics()
        let hasDashboard = await connection.dashboardAvailable()
        XCTAssertEqual(health.models?.first?.maxContext, 2048)
        XCTAssertEqual(health.models?.first?.maxConcurrency, 4)
        XCTAssertEqual(health.models?.first?.kvDtype, "affine4_g128")
        XCTAssertEqual(model?.maxModelLen, 2048)
        XCTAssertEqual(model?.specBackend, "mtp")
        XCTAssertEqual(model?.providerId, "io.ninfer.metal")
        XCTAssertEqual(model?.prefillAneMode, "auto")
        XCTAssertEqual(model?.prefillAneModeEffective, "compact_int8")
        XCTAssertEqual(model?.prefillAneActive, true)
        XCTAssertNil(model?.prefillAneInactiveReason)
        XCTAssertEqual(health.models?.first?.prefillAneModeEffective, "off")
        XCTAssertEqual(health.models?.first?.prefillAneActive, false)
        XCTAssertEqual(health.models?.first?.prefillAneInactiveReason, "calibration_bypassed")
        XCTAssertEqual(stats, ["ninfer_metal_generated_tokens_total": 42])
        XCTAssertTrue(hasDashboard)
    }

    func testLegacyOffloadFlagDoesNotImplyANERuntimeTelemetry() async throws {
        let models = try await client(host: "older.test", key: "sample").models()
        let model = try XCTUnwrap(models.first)
        XCTAssertNil(model.prefillAneMode)
        XCTAssertNil(model.prefillAneModeEffective)
        XCTAssertNil(model.prefillAneActive)
        XCTAssertNil(model.prefillAneInactiveReason)
        XCTAssertNil(model.kvArchAdapter)
        XCTAssertNil(model.kvAccelMode)
        XCTAssertNil(model.kvAccelModeEffective)
        XCTAssertNil(model.kvAccelActive)
        XCTAssertNil(model.kvAccelInactiveReason)
        XCTAssertNil(model.kvActivePages)
        XCTAssertNil(model.kvEvictedPagesTotal)
        XCTAssertNil(model.kvmemOffloadedBytes)
        XCTAssertNil(model.kvmemRecalledPagesTotal)
        XCTAssertNil(model.kvmemSessionRestoresTotal)
        XCTAssertNil(model.ropeScalingMode)
        XCTAssertNil(model.ropeYarnFactorEffective)
        XCTAssertNil(model.ropeYarnActive)
        XCTAssertNil(model.kvPhysicalPoolPages)
        XCTAssertNil(model.kvLogicalMaxPages)
    }

    func testCoreModelDecodesKvAccelTelemetryAndDefaultsGracefully() throws {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase

        let fullPayload = #"""
        {
            "id": "qwen3.5-4b",
            "max_model_len": 1048576,
            "max_concurrency": 4,
            "kv_dtype": "affine4_g128",
            "spec_backend": "mtp",
            "kv_arch_adapter": "hybrid_gdn_full_attn",
            "kv_accel_mode": "kvmem_actkv",
            "kv_accel_mode_effective": "kvmem_actkv",
            "kv_accel_active": true,
            "kv_accel_inactive_reason": "",
            "kv_active_pages": 512,
            "kv_evicted_pages_total": 1280,
            "kvmem_offloaded_bytes": 5368709120,
            "kvmem_recalled_pages_total": 96,
            "kvmem_session_restores_total": 7,
            "rope_scaling_mode": "dynamic_yarn",
            "rope_yarn_factor_effective": 4.0,
            "rope_yarn_active": true,
            "kv_physical_pool_pages": 320,
            "kv_logical_max_pages": 16384,
            "ple_residency_effective": "mmap",
            "ple_format": "q6",
            "ple_artifact_file": "engram.miv",
            "ple_table_bytes": 44800000000,
            "ple_resident_bytes": 0,
            "ple_rows_read": 24,
            "ple_read_bytes": 768
        }
        """#
        let model = try decoder.decode(CoreModel.self, from: Data(fullPayload.utf8))
        XCTAssertEqual(model.id, "qwen3.5-4b")
        XCTAssertEqual(model.kvArchAdapter, "hybrid_gdn_full_attn")
        XCTAssertEqual(model.kvAccelMode, "kvmem_actkv")
        XCTAssertEqual(model.kvAccelModeEffective, "kvmem_actkv")
        XCTAssertEqual(model.kvAccelActive, true)
        XCTAssertEqual(model.kvAccelInactiveReason, "")
        XCTAssertEqual(model.kvActivePages, 512)
        XCTAssertEqual(model.kvEvictedPagesTotal, 1280)
        XCTAssertEqual(model.kvmemOffloadedBytes, 5_368_709_120)
        XCTAssertEqual(model.kvmemRecalledPagesTotal, 96)
        XCTAssertEqual(model.kvmemSessionRestoresTotal, 7)
        XCTAssertEqual(model.ropeScalingMode, "dynamic_yarn")
        XCTAssertEqual(model.ropeYarnFactorEffective, 4.0)
        XCTAssertEqual(model.ropeYarnActive, true)
        XCTAssertEqual(model.kvPhysicalPoolPages, 320)
        XCTAssertEqual(model.kvLogicalMaxPages, 16_384)
        XCTAssertEqual(model.pleResidencyEffective, "mmap")
        XCTAssertEqual(model.pleFormat, "q6")
        XCTAssertEqual(model.pleArtifactFile, "engram.miv")
        XCTAssertEqual(model.pleTableBytes, 44_800_000_000)
        XCTAssertEqual(model.pleResidentBytes, 0)
        XCTAssertEqual(model.pleRowsRead, 24)
        XCTAssertEqual(model.pleReadBytes, 768)

        let fallbackPayload = #"""
        {
            "status": "ok",
            "version": "test",
            "models": [{
                "id": "deepseek-mla",
                "kv_arch_adapter": "mla_latent",
                "kv_accel_mode": "actkv_lite",
                "kv_accel_mode_effective": "off",
                "kv_accel_active": false,
                "kv_accel_inactive_reason": "mla_subpath_unsupported"
            }]
        }
        """#
        let health = try decoder.decode(CoreHealth.self, from: Data(fallbackPayload.utf8))
        XCTAssertNil(health.models?.first?.pleResidencyEffective)
        XCTAssertNil(health.models?.first?.pleTableBytes)
        XCTAssertNil(health.models?.first?.pleResidentBytes)
        let mla = try XCTUnwrap(health.models?.first)
        XCTAssertEqual(mla.kvArchAdapter, "mla_latent")
        XCTAssertEqual(mla.kvAccelMode, "actkv_lite")
        XCTAssertEqual(mla.kvAccelModeEffective, "off")
        XCTAssertEqual(mla.kvAccelActive, false)
        XCTAssertEqual(mla.kvAccelInactiveReason, "mla_subpath_unsupported")
        XCTAssertNil(mla.kvActivePages)
        XCTAssertNil(mla.kvEvictedPagesTotal)
        XCTAssertNil(mla.kvmemOffloadedBytes)
        XCTAssertNil(mla.kvmemRecalledPagesTotal)
        XCTAssertNil(mla.kvmemSessionRestoresTotal)
        XCTAssertNil(mla.ropeScalingMode)
        XCTAssertNil(mla.ropeYarnFactorEffective)
        XCTAssertNil(mla.ropeYarnActive)
        XCTAssertNil(mla.kvPhysicalPoolPages)
        XCTAssertNil(mla.kvLogicalMaxPages)
    }

    func testCoreModelDecodesReasoningEffortCapabilitiesAndLegacyFallback() throws {
        struct ModelList: Decodable { let data: [CoreModel] }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase

        let payload = #"""
        {
            "data": [
                {
                    "id": "qwen3.8-flash-next",
                    "max_model_len": 262144,
                    "reasoning_efforts": ["low", "medium", "xhigh"],
                    "capabilities": {
                        "thinking": {
                            "supported": true,
                            "default_enabled": true,
                            "supports_thinking_budget": true,
                            "reasoning_effort": {
                                "supported": true,
                                "levels": ["low", "medium", "xhigh"],
                                "default": "xhigh"
                            }
                        }
                    }
                },
                {
                    "id": "qwen3.6-35b-a3b",
                    "max_model_len": 262144,
                    "reasoning_efforts": [],
                    "capabilities": {
                        "thinking": {
                            "supported": true,
                            "default_enabled": true,
                            "supports_thinking_budget": true,
                            "reasoning_effort": {
                                "supported": false,
                                "levels": [],
                                "default": null
                            }
                        }
                    }
                },
                {
                    "id": "legacy-model",
                    "max_model_len": 32768
                }
            ]
        }
        """#

        let models = try decoder.decode(ModelList.self, from: Data(payload.utf8)).data
        XCTAssertEqual(models.count, 3)

        let qwen38 = models[0]
        XCTAssertEqual(qwen38.id, "qwen3.8-flash-next")
        XCTAssertEqual(qwen38.reasoningEfforts, ["low", "medium", "xhigh"])
        XCTAssertEqual(
            qwen38.capabilities,
            CoreModelCapabilities(
                thinking: CoreThinkingCapabilities(
                    supported: true,
                    defaultEnabled: true,
                    supportsThinkingBudget: true,
                    reasoningEffort: CoreReasoningEffortCapabilities(
                        supported: true,
                        levels: ["low", "medium", "xhigh"],
                        defaultLevel: "xhigh"
                    )
                )
            )
        )

        let qwen36 = models[1]
        XCTAssertEqual(qwen36.id, "qwen3.6-35b-a3b")
        XCTAssertEqual(qwen36.reasoningEfforts, [])
        XCTAssertEqual(
            qwen36.capabilities,
            CoreModelCapabilities(
                thinking: CoreThinkingCapabilities(
                    supported: true,
                    defaultEnabled: true,
                    supportsThinkingBudget: true,
                    reasoningEffort: CoreReasoningEffortCapabilities(
                        supported: false,
                        levels: [],
                        defaultLevel: nil
                    )
                )
            )
        )

        let legacy = models[2]
        XCTAssertEqual(legacy.id, "legacy-model")
        XCTAssertNil(legacy.reasoningEfforts)
        XCTAssertNil(legacy.capabilities)
    }

    func testOlderCoreAndRejectedKeyRemainDistinctFromHealth() async throws {
        let connection = client(host: "older.test", key: "wrong")
        let health = try await connection.health()
        let hasDashboard = await connection.dashboardAvailable()
        XCTAssertEqual(health.status, "shutting_down")
        XCTAssertFalse(hasDashboard)
        do {
            _ = try await connection.models()
            XCTFail("Expected HTTP 401")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("401"))
            XCTAssertFalse(error.localizedDescription.contains("wrong"))
        }
    }

    func testLaunchFlagsAndInheritance() throws {
        var settings = CoreSettings()
        XCTAssertEqual(try settings.launchArguments(), ["--host", "127.0.0.1", "--port", "8080"])
        settings.port = 11234
        settings.configPath = "/tmp/miv settings.toml"
        settings.modelDirectory = "/tmp/model path"
        settings.maxContext = 2048
        settings.maxConcurrency = 2
        settings.kvDtype = "affine4_g128"
        settings.speculativeBackend = "mtp"
        XCTAssertEqual(try settings.launchArguments(), [
            "--host", "127.0.0.1", "--port", "11234", "--config", "/tmp/miv settings.toml",
            "--model-dir", "/tmp/model path", "--max-context", "2048", "--max-concurrency", "2",
            "--kv-dtype", "affine4_g128", "--spec-backend", "mtp"
        ])
        settings.maxConcurrency = 9
        XCTAssertThrowsError(try settings.launchArguments())
    }

    func testLANIsOptInIncludingPreferencesFromBeforeTheFlag() throws {
        let old = #"{"mode":"managed","endpoint":"http://localhost","port":4545,"modelDirectory":"","configPath":""}"#
        var settings = try JSONDecoder().decode(CoreSettings.self, from: Data(old.utf8))
        XCTAssertFalse(settings.allowLAN)
        XCTAssertEqual(try settings.launchArguments().prefix(2), ["--host", "127.0.0.1"])
        settings.allowLAN = true
        XCTAssertEqual(try settings.launchArguments().prefix(2), ["--host", "0.0.0.0"])
        XCTAssertEqual(try settings.baseURL().absoluteString, "http://127.0.0.1:4545")
        let saved = try JSONEncoder().encode(settings)
        XCTAssertTrue(try JSONDecoder().decode(CoreSettings.self, from: saved).allowLAN)
    }

    @MainActor
    func testConnectionSettingsAllowOriginOrV1AndKeepSecretsInMemory() throws {
        let suite = UUID().uuidString
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        let service = CoreService(defaults: defaults)
        var settings = CoreSettings()
        settings.mode = .external
        settings.endpoint = "http://[::1]:8080/v1/"
        try service.apply(settings, apiKey: "sample")
        XCTAssertEqual(service.browserURL?.absoluteString, "http://[::1]:8080")
        XCTAssertThrowsError(try service.start())
        let relaunched = CoreService(defaults: defaults)
        XCTAssertEqual(relaunched.settings, settings)
        XCTAssertTrue(relaunched.apiKey.isEmpty)
        for invalid in ["file:///tmp/server", "https://host:70000", "https://user:pw@here", "https://host/?token=value"] {
            settings.endpoint = invalid
            XCTAssertThrowsError(try service.apply(settings, apiKey: ""))
        }
        XCTAssertEqual(service.apiKey, "sample")
    }
}

extension CoreServiceTests {
    @MainActor
    func testManagedStopExitAndFailedLaunchRetainOnlyOwnedLogs() async throws {
        let suite = UUID().uuidString
        let defaults = UserDefaults(suiteName: suite)!
        let script = FileManager.default.temporaryDirectory.appendingPathComponent("miv-test-\(suite)")
        defer {
            defaults.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: script)
        }
        func install(_ body: String) throws {
            try ("#!/bin/sh\n" + body + "\n").write(to: script, atomically: true, encoding: .utf8)
            try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: script.path)
        }
        func waitForExit(_ service: CoreService) async throws {
            let deadline = Date().addingTimeInterval(3)
            while service.isRunning && Date() < deadline {
                try await Task.sleep(nanoseconds: 20_000_000)
            }
            XCTAssertFalse(service.isRunning)
        }

        try install("echo loading-fixture; exec /bin/sleep 30")
        var settings = CoreSettings()
        settings.port = Int.random(in: 49152...65535)
        let service = CoreService(defaults: defaults, executable: script)
        defer { service.shutdown() }
        try service.apply(settings, apiKey: "")
        try service.start()
        XCTAssertTrue(service.isRunning)
        var changed = settings
        changed.mode = .external
        XCTAssertThrowsError(try service.apply(changed, apiKey: ""))
        XCTAssertThrowsError(try service.start())
        for _ in 0..<50 where !service.logText.contains("loading-fixture") {
            try await Task.sleep(nanoseconds: 15_000_000)
            await service.refresh()
        }
        XCTAssertNil(service.health)
        XCTAssertNil(service.healthError)
        XCTAssertTrue(service.logText.contains("loading-fixture"))
        service.stop()
        try await waitForExit(service)
        XCTAssertNil(service.serviceMessage)

        try install("echo model-not-found-fixture >&2; exit 7")
        try service.start()
        try await waitForExit(service)
        XCTAssertTrue(service.serviceMessage?.contains("7") == true)
        XCTAssertTrue(service.logText.contains("model-not-found-fixture"))
        XCTAssertFalse(service.logText.contains("loading-fixture"))

        try install("exec /bin/sleep 30")
        try service.start()
        service.shutdown()
        XCTAssertFalse(service.isRunning)
        XCTAssertNil(service.serviceMessage)
    }
}

extension CoreServiceTests {
    @MainActor func testManagedOutputFloodPreservesReadySignalAndFinalBytes() async throws {
        let fm = FileManager.default, suite = UUID().uuidString
        let dir = fm.temporaryDirectory.appendingPathComponent("MIV-output-" + suite)
        try fm.createDirectory(at: dir, withIntermediateDirectories: false)
        let script = dir.appendingPathComponent("fixture.py")
        let ready = dir.appendingPathComponent("fixture.py.ready")
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite); try? fm.removeItem(at: dir) }
        let fixture = #"""
        #!/usr/bin/python3
        import argparse, http.server, json, os, pathlib, signal, stat, time
        args = argparse.ArgumentParser(add_help=False)
        args.add_argument('--port', type=int)
        port = args.parse_known_args()[0].port
        assert all(stat.S_ISFIFO(os.fstat(fd).st_mode) for fd in [1, 2])

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def do_HEAD(self):
                self.send_response(200); self.send_header('Content-Type', 'text/html')
                self.send_header('X-MIV-Dashboard','1'); self.end_headers()
            def do_GET(self):
                if self.path == '/health': body = '{"status":"ok","version":"log-fixture"}'
                elif self.path == '/metrics': body = 'ninfer_metal_requests_total 0\n'
                else: body = '{"data":[{"id":"log-fixture"}]}'
                self.send_response(200); self.end_headers(); self.wfile.write(body.encode())

        httpd = http.server.HTTPServer(('127.0.0.1',port), Handler)
        def stop(signum, frame):
            # Write more than one OS pipe capacity immediately before exit.
            for i in range(48): os.write(2, b'E' * 8192)
            os.write(1,b'FINAL-STDOUT\n'); os.write(2,b'FINAL-STDERR\n')
            os._exit(0)
        signal.signal(signal.SIGTERM, stop)
        os.write(2,b'[ninfer-metal-serve] Listening ')
        time.sleep(.05)
        os.write(2,f'on http://127.0.0.1:{port} (fixture)\n'.encode())
        # Flood both streams before letting the UI make its very first refresh.
        for i in range(1024): os.write(1 if i % 2 == 0 else 2, b'X' * 8192)
        os.write(2,b'AFTER-8-MIB\n')
        pathlib.Path(__file__ + '.ready').touch()
        httpd.serve_forever()
        """#
        try fixture.write(to: script, atomically: true, encoding: .utf8)
        try fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: script.path)
        var settings = CoreSettings()
        settings.port = Int.random(in: 49152...65535)
        let service = CoreService(defaults: defaults, executable: script)
        defer { service.shutdown() }
        try service.apply(settings, apiKey: "")
        try service.start()
        let deadline = Date().addingTimeInterval(20)
        while !fm.fileExists(atPath: ready.path) && service.isRunning && Date() < deadline {
            try await Task.sleep(nanoseconds: 20_000_000)
        }
        XCTAssertTrue(fm.fileExists(atPath: ready.path), service.serviceMessage ?? "log flood did not drain")
        await service.refresh()
        XCTAssertEqual(service.health?.version, "log-fixture")
        XCTAssertEqual(service.logText.utf8.count, 48 * 1024)
        XCTAssertTrue(service.logText.hasSuffix("AFTER-8-MIB\n"))
        XCTAssertFalse(service.logText.contains("Listening on"))
        service.stop()
        let stopDeadline = Date().addingTimeInterval(4)
        while service.isRunning && Date() < stopDeadline { try await Task.sleep(nanoseconds: 20_000_000) }
        XCTAssertFalse(service.isRunning)
        XCTAssertNil(service.serviceMessage)
        XCTAssertEqual(service.logText.utf8.count, 48 * 1024)
        XCTAssertTrue(service.logText.hasSuffix("FINAL-STDOUT\nFINAL-STDERR\n"))
        XCTAssertFalse(service.logText.contains("AFTER-8-MIB"))
    }

    func testLoadProgressStreamFilterStripsProgressLinesAndHandlesChunkSplits() {
        var filter = LoadProgressStreamFilter()
        var emitted = Data()
        let feed: (String) -> Void = { str in
            let bytes = Array(str.utf8)
            filter.process(bytes[...]) { emitted.append(contentsOf: $0) }
        }

        feed("[ninfer-metal-serve] Loading model 'big-qwen'...\n")
        // Split a LOAD_PROGRESS line right inside the prefix and JSON body.
        feed("[ninfer-metal-serve] LOAD_")
        feed("PROGRESS {\"id\":\"big-qwen\",\"state\":\"loading\",\"phase\":\"uploading\",")
        feed("\"bytes_done\":53687091200,\"bytes_total\":107374182400,\"progress\":0.70,\"bytes_per_second\":16320875724}\n")
        feed("[ninfer-metal-serve] Listening on http://127.0.0.1:8080 (1 model(s))\n")
        // Unrelated flood chunk without newlines passes straight through.
        feed(String(repeating: "X", count: 2048))
        filter.flush { emitted.append(contentsOf: $0) }

        let log = String(decoding: emitted, as: UTF8.self)
        XCTAssertTrue(log.contains("Loading model 'big-qwen'"))
        XCTAssertTrue(log.contains("Listening on http://127.0.0.1:8080"))
        XCTAssertFalse(log.contains("LOAD_PROGRESS"))
        XCTAssertTrue(log.hasSuffix(String(repeating: "X", count: 2048)))

        let t = filter.transitions["big-qwen"]
        XCTAssertEqual(t?.state, "loading")
        XCTAssertEqual(t?.phase, "uploading")
        XCTAssertEqual(t?.bytesDone, 53_687_091_200)
        XCTAssertEqual(t?.bytesTotal, 107_374_182_400)
        XCTAssertEqual(t?.progress ?? 0, 0.70, accuracy: 0.001)
        XCTAssertEqual(t?.bytesPerSecond ?? 0, 16_320_875_724, accuracy: 1.0)

        // An unloaded event removes the transition entry.
        feed("\n[ninfer-metal-serve] LOAD_PROGRESS {\"id\":\"big-qwen\",\"state\":\"unloaded\",\"phase\":\"unloaded\",\"progress\":1.0}\n")
        XCTAssertNil(filter.transitions["big-qwen"])
    }

    func testTransitionFormattingSpeedBytesAndPhases() {
        let gib = 1024.0 * 1024.0 * 1024.0
        let mib = 1024.0 * 1024.0
        XCTAssertEqual(MIVModelTransitionFormat.formatSpeed(15.2 * gib), "15.2 GB/s")
        XCTAssertEqual(MIVModelTransitionFormat.formatSpeed(820.0 * mib), "820 MB/s")
        XCTAssertNil(MIVModelTransitionFormat.formatSpeed(nil))
        XCTAssertNil(MIVModelTransitionFormat.formatSpeed(0))
        XCTAssertNil(MIVModelTransitionFormat.formatSpeed(.nan))

        let total = UInt64(128) * 1024 * 1024 * 1024
        let done = UInt64(64) * 1024 * 1024 * 1024
        XCTAssertEqual(MIVModelTransitionFormat.formatByteProgress(done: done, total: total), "64.0 / 128.0 GB")
        XCTAssertEqual(MIVModelTransitionFormat.formatByteProgress(done: 0, total: total), "128.0 GB")

        let uploading = CoreModelTransition(
            id: "qwen", alias: nil, state: "loading", phase: "uploading",
            bytesDone: done, bytesTotal: total, progress: 0.684,
            bytesPerSecond: 15.2 * gib, error: nil
        )
        XCTAssertEqual(MIVModelTransitionFormat.percentText(for: uploading), "68%")
        XCTAssertFalse(MIVModelTransitionFormat.phaseLabel(for: uploading).isEmpty)

        let unloading = CoreModelTransition(
            id: "qwen", alias: nil, state: "unloading", phase: "unloading",
            bytesDone: nil, bytesTotal: total, progress: 0.0,
            bytesPerSecond: nil, error: nil
        )
        XCTAssertTrue(unloading.isUnloading)
        XCTAssertFalse(MIVModelTransitionFormat.phaseLabel(for: unloading).isEmpty)
    }

    @MainActor func testHotLoadAndUnloadKeepExistingModelsAliveAndStreamProgress() async throws {
        let fm = FileManager.default, suite = UUID().uuidString
        let dir = fm.temporaryDirectory.appendingPathComponent("MIV-hotload-" + suite)
        let modelADir = dir.appendingPathComponent("model-a")
        let modelBDir = dir.appendingPathComponent("model-b")
        try fm.createDirectory(at: modelADir, withIntermediateDirectories: true)
        try fm.createDirectory(at: modelBDir, withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: modelADir.appendingPathComponent("config.json"))
        try Data("miv".utf8).write(to: modelADir.appendingPathComponent("model.miv"))
        try Data("{}".utf8).write(to: modelBDir.appendingPathComponent("config.json"))
        try Data("miv".utf8).write(to: modelBDir.appendingPathComponent("model.miv"))
        let script = dir.appendingPathComponent("hot-serve.py")
        let pidFile = dir.appendingPathComponent("server.pid")
        let defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite); try? fm.removeItem(at: dir) }

        let fixture = #"""
        #!/usr/bin/python3
        import argparse, http.server, json, os, pathlib, signal, threading, time
        args = argparse.ArgumentParser(add_help=False)
        args.add_argument('--port', type=int)
        port = args.parse_known_args()[0].port
        admin_token = os.environ.get('MIV_ADMIN_TOKEN', '')
        pid_file = pathlib.Path(__file__).with_name('server.pid')
        pid_file.write_text(str(os.getpid()))

        lock = threading.Lock()
        loaded = ['model-a']
        transitions = {}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def do_HEAD(self):
                self.send_response(200); self.send_header('Content-Type', 'text/html')
                self.send_header('X-MIV-Dashboard', '1'); self.end_headers()
            def do_GET(self):
                with lock:
                    mods = [{'id': m, 'resident_memory_bytes': 1024**3} for m in loaded]
                    trans = list(transitions.values())
                if self.path == '/health':
                    body = json.dumps({'status': 'ok', 'version': 'hot-fixture', 'models': mods, 'loading_models': trans})
                elif self.path == '/metrics':
                    body = 'ninfer_metal_requests_total 0\n'
                else:
                    body = json.dumps({'data': mods})
                self.send_response(200); self.end_headers(); self.wfile.write(body.encode())
            def do_POST(self):
                if admin_token and self.headers.get('X-MIV-Admin-Token') != admin_token:
                    self.send_response(401); self.end_headers()
                    self.wfile.write(b'{"error":{"message":"unauthorized"}}')
                    return
                length = int(self.headers.get('Content-Length', '0'))
                payload = json.loads(self.rfile.read(length).decode())
                if self.path == '/v1/models/load':
                    mid = pathlib.Path(payload['model']['directory']).name
                    st = {
                        'id': mid, 'state': 'loading', 'phase': 'uploading',
                        'bytes_done': 64 * 1024**3, 'bytes_total': 128 * 1024**3,
                        'progress': 0.55, 'bytes_per_second': 15.2 * 1024**3,
                    }
                    with lock:
                        transitions[mid] = st
                    os.write(2, ('[ninfer-metal-serve] LOAD_PROGRESS ' + json.dumps(st) + '\n').encode())
                    def finish():
                        time.sleep(0.55)
                        with lock:
                            if mid not in loaded: loaded.append(mid)
                            transitions.pop(mid, None)
                    threading.Thread(target=finish, daemon=True).start()
                    self.send_response(202); self.end_headers(); self.wfile.write(json.dumps(st).encode())
                elif self.path == '/v1/models/unload':
                    mid = payload['model']
                    st = {'id': mid, 'state': 'unloading', 'phase': 'unloading', 'progress': 0.0}
                    with lock:
                        transitions[mid] = st
                    def finish():
                        time.sleep(0.45)
                        with lock:
                            if mid in loaded: loaded.remove(mid)
                            transitions.pop(mid, None)
                    threading.Thread(target=finish, daemon=True).start()
                    self.send_response(202); self.end_headers(); self.wfile.write(json.dumps(st).encode())
                else:
                    self.send_response(404); self.end_headers()

        httpd = http.server.ThreadingHTTPServer(('127.0.0.1', port), Handler)
        signal.signal(signal.SIGTERM, lambda s, f: os._exit(0))
        os.write(2, f'[ninfer-metal-serve] Listening on http://127.0.0.1:{port} (1 model(s))\n'.encode())
        httpd.serve_forever()
        """#
        try fixture.write(to: script, atomically: true, encoding: .utf8)
        try fm.setAttributes([.posixPermissions: 0o700], ofItemAtPath: script.path)

        var settings = CoreSettings()
        settings.port = Int.random(in: 49152...65535)
        let service = CoreService(defaults: defaults, executable: script)
        defer { service.shutdown() }
        try service.apply(settings, apiKey: "")
        var mA = MIVLibraryModel(directory: CoreService.normalPath(modelADir.path))
        mA.enabled = true
        let mB = MIVLibraryModel(directory: CoreService.normalPath(modelBDir.path))
        try service.saveModel(mA)
        try service.saveModel(mB)
        service.modelMetadata[mA.directory] = MIVModelMetadata(sizeBytes: 1024 * 1024 * 1024, hasNativeMIV: true, capability: .ready)
        service.modelMetadata[mB.directory] = MIVModelMetadata(sizeBytes: 128 * 1024 * 1024 * 1024, hasNativeMIV: true, capability: .ready)

        try service.start()
        let bootDeadline = Date().addingTimeInterval(5)
        while service.models.map(\.id) != ["model-a"] && Date() < bootDeadline {
            try await Task.sleep(for: .milliseconds(50))
            await service.refresh()
        }
        XCTAssertEqual(service.models.map(\.id), ["model-a"])
        let initialPid = try String(contentsOf: pidFile, encoding: .utf8)

        // Hot-load model-b: model-a must STAY loaded (never vanish), PID must NOT change,
        // and model-b must report live progress + ~15.2 GB/s speed.
        try await service.setModelLoaded(mB, loaded: true)
        XCTAssertEqual(service.models.map(\.id), ["model-a"])
        let loadingB = try XCTUnwrap(service.transition(for: "model-b"))
        XCTAssertTrue(loadingB.isLoading)
        XCTAssertEqual(MIVModelTransitionFormat.formatSpeed(loadingB.bytesPerSecond), "15.2 GB/s")
        XCTAssertEqual(loadingB.progress ?? 0, 0.55, accuracy: 0.01)

        let loadDoneDeadline = Date().addingTimeInterval(5)
        while (Set(service.models.map(\.id)) != Set(["model-a", "model-b"]) || service.transition(for: "model-b") != nil) && Date() < loadDoneDeadline {
            try await Task.sleep(for: .milliseconds(80))
        }
        XCTAssertEqual(Set(service.models.map(\.id)), Set(["model-a", "model-b"]))
        XCTAssertNil(service.transition(for: "model-b"))
        XCTAssertEqual(try String(contentsOf: pidFile, encoding: .utf8), initialPid, "hot-load must not restart core process")
        XCTAssertFalse(service.logText.contains("LOAD_PROGRESS"))

        // Hot-unload model-a: model-a shows unloading state while model-b remains loaded and PID stays identical.
        try await service.setModelLoaded(mA, loaded: false)
        XCTAssertTrue(service.transition(for: "model-a")?.isUnloading == true)
        XCTAssertTrue(service.models.contains(where: { $0.id == "model-b" }))

        let unloadDoneDeadline = Date().addingTimeInterval(5)
        while (service.models.map(\.id) != ["model-b"] || service.transition(for: "model-a") != nil) && Date() < unloadDoneDeadline {
            try await Task.sleep(for: .milliseconds(80))
        }
        XCTAssertEqual(service.models.map(\.id), ["model-b"])
        XCTAssertNil(service.transition(for: "model-a"))
        XCTAssertEqual(try String(contentsOf: pidFile, encoding: .utf8), initialPid, "hot-unload must not restart core process")
    }

    func testPrefillWorkspaceModeDefaultLegacyDecodeAndLaunchArguments() throws {
        // 1) Default must be "performance" (Performance First).
        let defaults = MIVManagementSettings()
        XCTAssertEqual(defaults.prefillWorkspaceMode, "performance")

        // 2) Legacy JSON without prefillWorkspaceMode must decode to "performance".
        let legacyJSON = #"{"chunkedPrefill":true,"concurrentPriority":"balanced","prefillPriority":"context"}"#
        let decodedLegacy = try JSONDecoder().decode(MIVManagementSettings.self, from: Data(legacyJSON.utf8))
        XCTAssertEqual(decodedLegacy.prefillWorkspaceMode, "performance")

        // 3) Round-trip encode/decode preserves explicit mode.
        var explicit = MIVManagementSettings()
        explicit.prefillWorkspaceMode = "balanced"
        let encoded = try JSONEncoder().encode(explicit)
        let roundTripped = try JSONDecoder().decode(MIVManagementSettings.self, from: encoded)
        XCTAssertEqual(roundTripped.prefillWorkspaceMode, "balanced")

        // 4) MIVManagement.launchArguments() emits sanitized --prefill-workspace-mode.
        func workspaceFlagValue(in args: [String]) -> String? {
            guard let idx = args.firstIndex(of: "--prefill-workspace-mode"),
                  idx + 1 < args.count else { return nil }
            return args[idx + 1]
        }

        for mode in ["performance", "balanced", "memory"] {
            var s = MIVManagementSettings()
            s.prefillWorkspaceMode = mode
            XCTAssertEqual(workspaceFlagValue(in: MIVManagement.launchArguments(for: s)), mode)
        }

        // Invalid persisted value sanitizes back to "performance".
        var invalid = MIVManagementSettings()
        invalid.prefillWorkspaceMode = "invalid_mode"
        XCTAssertEqual(workspaceFlagValue(in: MIVManagement.launchArguments(for: invalid)), "performance")

        // Verify zero-argument MIVManagement.launchArguments() reads MIVManagement.settings cleanly.
        let savedData = UserDefaults.standard.data(forKey: "management")
        defer {
            if let savedData {
                UserDefaults.standard.set(savedData, forKey: "management")
            } else {
                UserDefaults.standard.removeObject(forKey: "management")
            }
        }
        var live = MIVManagementSettings()
        live.prefillWorkspaceMode = "memory"
        MIVManagement.settings = live
        XCTAssertEqual(workspaceFlagValue(in: MIVManagement.launchArguments()), "memory")
    }

    func testMemoryGuardLaunchArgumentsAndWI97aThreeCeilingEstimates() throws {
        // 1) Default Balanced omits --memory-budget-gb (preserving WI9.7a dynamic 3-ceiling)
        //    and emits --memory-guard on + tier + cooldown.
        let def = MIVManagementSettings()
        XCTAssertNil(MIVManagement.resolvedMemoryBudgetGB(for: def))
        let defArgs = MIVManagement.launchArguments(for: def)
        XCTAssertFalse(defArgs.contains("--memory-budget-gb"))
        XCTAssertFalse(defArgs.contains("--memory-guard-custom-ceiling-gb"))
        XCTAssertEqual(defArgs.firstIndex(of: "--memory-guard").map { defArgs[$0 + 1] }, "on")
        XCTAssertEqual(defArgs.firstIndex(of: "--memory-guard-tier").map { defArgs[$0 + 1] }, "balanced")
        XCTAssertEqual(defArgs.firstIndex(of: "--auto-restore-cooldown-seconds").map { defArgs[$0 + 1] }, "90")

        // 2) Safe & Aggressive tiers also omit --memory-budget-gb when explicit memoryBudget is nil.
        for tier in ["safe", "aggressive"] {
            var s = MIVManagementSettings()
            s.memoryGuardTier = tier
            let args = MIVManagement.launchArguments(for: s)
            XCTAssertFalse(args.contains("--memory-budget-gb"))
            XCTAssertEqual(args.firstIndex(of: "--memory-guard-tier").map { args[$0 + 1] }, tier)
        }

        // 3) Custom tier emits --memory-guard-custom-ceiling-gb without clobbering --memory-budget-gb.
        var custom = MIVManagementSettings()
        custom.memoryGuardTier = "custom"
        custom.memoryGuardCustomCeilingGb = 180.5
        custom.autoRestoreCooldownSeconds = 0
        let customArgs = MIVManagement.launchArguments(for: custom)
        XCTAssertFalse(customArgs.contains("--memory-budget-gb"))
        XCTAssertEqual(customArgs.firstIndex(of: "--memory-guard-custom-ceiling-gb").map { customArgs[$0 + 1] }, "180.50")
        XCTAssertEqual(customArgs.firstIndex(of: "--auto-restore-cooldown-seconds").map { customArgs[$0 + 1] }, "0")

        // 4) Disabled guard emits --memory-guard off and skips tier/custom/cooldown flags.
        var off = MIVManagementSettings()
        off.prefillMemoryGuard = false
        let offArgs = MIVManagement.launchArguments(for: off)
        XCTAssertEqual(offArgs.firstIndex(of: "--memory-guard").map { offArgs[$0 + 1] }, "off")
        XCTAssertFalse(offArgs.contains("--memory-guard-tier"))
        XCTAssertFalse(offArgs.contains("--auto-restore-cooldown-seconds"))

        // 5) 3-ceiling estimation matches calibrated 224/243/250 GB tiers on a 256 GB M5 Ultra (wired limit 243.2 GB).
        var estReq = MIVManagementSettings()
        estReq.memoryGuardTier = "safe"
        let safeEst = MIVManagement.estimatedMemoryCeiling(for: estReq, totalGB: 256.0, metalCapGB: 243.2)
        XCTAssertEqual(safeEst.staticCeilingGB, 224.0, accuracy: 0.01) // reserve clamp(51.2, 6, 32) = 32
        XCTAssertEqual(safeEst.effectiveCapGB, 224.0, accuracy: 0.01)
        XCTAssertEqual(safeEst.softRatio, 0.85, accuracy: 1e-6)
        XCTAssertEqual(safeEst.hardRatio, 0.95, accuracy: 1e-6)

        estReq.memoryGuardTier = "balanced"
        let balEst = MIVManagement.estimatedMemoryCeiling(for: estReq, totalGB: 256.0, metalCapGB: 243.2)
        XCTAssertEqual(balEst.staticCeilingGB, 243.0, accuracy: 0.01) // reserve 13 (within 243.2 metalCap)
        XCTAssertEqual(balEst.effectiveCapGB, 243.0, accuracy: 0.01)
        XCTAssertEqual(balEst.softRatio, 0.90, accuracy: 1e-6)
        XCTAssertEqual(balEst.hardRatio, 0.96, accuracy: 1e-6)

        estReq.memoryGuardTier = "aggressive"
        let aggEst = MIVManagement.estimatedMemoryCeiling(for: estReq, totalGB: 256.0, metalCapGB: 243.2)
        XCTAssertEqual(aggEst.staticCeilingGB, 250.0, accuracy: 0.01) // reserve 6
        XCTAssertEqual(aggEst.effectiveCapGB, 243.2, accuracy: 0.01)
        XCTAssertEqual(aggEst.softRatio, 0.93, accuracy: 1e-6)
        XCTAssertEqual(aggEst.hardRatio, 0.97, accuracy: 1e-6)

        estReq.memoryGuardTier = "custom"
        estReq.memoryGuardCustomCeilingGb = 200.0
        let custEst = MIVManagement.estimatedMemoryCeiling(for: estReq, totalGB: 256.0, metalCapGB: 243.2)
        XCTAssertEqual(custEst.staticCeilingGB, 200.0, accuracy: 0.01)
        XCTAssertEqual(custEst.effectiveCapGB, 200.0, accuracy: 0.01)
        XCTAssertEqual(custEst.softRatio, 0.92, accuracy: 1e-6)
        XCTAssertEqual(custEst.hardRatio, 0.97, accuracy: 1e-6)

        estReq.memoryGuardCustomCeilingGb = 255.0
        let custClampedEst = MIVManagement.estimatedMemoryCeiling(for: estReq, totalGB: 256.0, metalCapGB: 243.2)
        XCTAssertEqual(custClampedEst.staticCeilingGB, 250.0, accuracy: 0.01)
        XCTAssertEqual(custClampedEst.effectiveCapGB, 243.2, accuracy: 0.01)

        // 512 GB host parity checks: Safe=480, Balanced=486.4 (95%), Aggressive=500.
        var est512 = MIVManagementSettings()
        est512.memoryGuardTier = "safe"
        XCTAssertEqual(MIVManagement.estimatedMemoryCeiling(for: est512, totalGB: 512.0, metalCapGB: 486.0).staticCeilingGB, 480.0, accuracy: 0.01)
        est512.memoryGuardTier = "balanced"
        XCTAssertEqual(MIVManagement.estimatedMemoryCeiling(for: est512, totalGB: 512.0, metalCapGB: 486.0).staticCeilingGB, 486.4, accuracy: 0.01)
        est512.memoryGuardTier = "aggressive"
        XCTAssertEqual(MIVManagement.estimatedMemoryCeiling(for: est512, totalGB: 512.0, metalCapGB: 486.0).staticCeilingGB, 500.0, accuracy: 0.01)
    }

    func testYieldedHealthDecodingSetModelPinnedAndYieldedProgressFilter() async throws {
        // 1) Decode /health memory_pressure & yielded_models plus /v1/models status=yielded
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase

        let healthJSON = #"""
        {
            "status": "ok",
            "version": "test",
            "admission_paused": true,
            "memory_budget_bytes": 261133015040,
            "memory_pressure": {
                "enabled": true,
                "tier": "balanced",
                "level": "hard",
                "os_pressure_level": 1,
                "static_ceiling_bytes": 266287972352,
                "dynamic_ceiling_bytes": 240000000000,
                "metal_cap_effective_bytes": 261133015040,
                "effective_budget_bytes": 240000000000,
                "free_headroom_bytes": 8000000000
            },
            "yielded_models": [
                {
                    "id": "qwen3-worker",
                    "pinned": false,
                    "kvmem_persisted": true,
                    "auto_restore_eligible": false,
                    "reason": "hard_memory_pressure",
                    "yielded_at_ms": 1700000000000,
                    "estimated_resident_bytes": 21474836480
                }
            ]
        }
        """#
        let health = try decoder.decode(CoreHealth.self, from: Data(healthJSON.utf8))
        XCTAssertEqual(health.admissionPaused, true)
        XCTAssertEqual(health.memoryPressure?.tier, "balanced")
        XCTAssertEqual(health.memoryPressure?.level, "hard")
        XCTAssertEqual(health.memoryPressure?.effectiveBudgetBytes, 240_000_000_000)
        XCTAssertEqual(health.yieldedModels?.first?.id, "qwen3-worker")
        XCTAssertEqual(health.yieldedModels?.first?.kvmemPersisted, true)
        XCTAssertEqual(health.yieldedModels?.first?.reason, "hard_memory_pressure")

        let yieldedModelJSON = #"""
        {"id":"qwen3-worker","status":"yielded","pinned":false,"kvmem_persisted":true,"yielded_reason":"hard_memory_pressure","resident_memory_bytes":21474836480}
        """#
        let ym = try decoder.decode(CoreModel.self, from: Data(yieldedModelJSON.utf8))
        XCTAssertEqual(ym.status, "yielded")
        XCTAssertEqual(ym.pinned, false)
        XCTAssertEqual(ym.kvmemPersisted, true)
        XCTAssertEqual(ym.yieldedReason, "hard_memory_pressure")

        // 2) LoadProgressStreamFilter treats state == "yielded" as terminal & clears transition
        var filter = LoadProgressStreamFilter()
        let startLine = #"[ninfer-metal-serve] LOAD_PROGRESS {"id":"qwen3-worker","state":"unloading","phase":"unloading","progress":0.2}"# + "\n"
        var leaked = Data()
        filter.process(Array(startLine.utf8)[...]) { leaked.append(contentsOf: $0) }
        XCTAssertEqual(filter.transitions["qwen3-worker"]?.state, "unloading")
        let endLine = #"[ninfer-metal-serve] LOAD_PROGRESS {"id":"qwen3-worker","state":"yielded","phase":"yielded","progress":1.0,"kvmem_persisted":true}"# + "\n"
        filter.process(Array(endLine.utf8)[...]) { leaked.append(contentsOf: $0) }
        XCTAssertNil(filter.transitions["qwen3-worker"])
        XCTAssertTrue(leaked.isEmpty)

        // 3) setModelPinned sends POST /v1/models/pin with X-MIV-Admin-Token and body
        final class PinRecordingProtocol: URLProtocol {
            static var capturedMethod: String?
            static var capturedPath: String?
            static var capturedAdminToken: String?
            static var capturedBody: [String: Any]?
            override class func canInit(with request: URLRequest) -> Bool { true }
            override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
            override func startLoading() {
                Self.capturedMethod = request.httpMethod
                Self.capturedPath = request.url?.path
                Self.capturedAdminToken = request.value(forHTTPHeaderField: "X-MIV-Admin-Token")
                var bodyData = request.httpBody
                if bodyData == nil, let stream = request.httpBodyStream {
                    stream.open()
                    var data = Data()
                    var buf = [UInt8](repeating: 0, count: 1024)
                    while stream.hasBytesAvailable {
                        let read = stream.read(&buf, maxLength: buf.count)
                        if read > 0 { data.append(contentsOf: buf[0..<read]) } else { break }
                    }
                    stream.close()
                    bodyData = data
                }
                if let bodyData {
                    Self.capturedBody = try? JSONSerialization.jsonObject(with: bodyData) as? [String: Any]
                }
                let resp = HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: "HTTP/1.1",
                                           headerFields: ["Content-Type": "application/json"])!
                client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
                client?.urlProtocol(self, didLoad: Data(#"{"id":"core-model","pinned":true}"#.utf8))
                client?.urlProtocolDidFinishLoading(self)
            }
            override func stopLoading() {}
        }

        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [PinRecordingProtocol.self]
        let conn = CoreConnection(
            base: URL(string: "http://pin.test")!,
            key: "sample",
            adminToken: "secret-admin",
            session: URLSession(configuration: cfg)
        )
        try await conn.setModelPinned(id: "core-model", pinned: true)
        XCTAssertEqual(PinRecordingProtocol.capturedMethod, "POST")
        XCTAssertEqual(PinRecordingProtocol.capturedPath, "/v1/models/pin")
        XCTAssertEqual(PinRecordingProtocol.capturedAdminToken, "secret-admin")
        XCTAssertEqual(PinRecordingProtocol.capturedBody?["model"] as? String, "core-model")
        XCTAssertEqual(PinRecordingProtocol.capturedBody?["pinned"] as? Bool, true)
    }

    func testSsdCachePoolSettingsLaunchArgsAndControlAPIs() async throws {
        // 1) Defaults and legacy decode backward compatibility.
        let defaults = MIVManagementSettings()
        XCTAssertEqual(defaults.ssdCacheMode, "auto")
        XCTAssertEqual(defaults.kvHotIdleDemoteSeconds, 900)
        XCTAssertEqual(defaults.kvColdTtlSeconds, 3600)
        XCTAssertFalse(defaults.kvColdTtlIncludePinned)
        XCTAssertTrue(defaults.ssdCacheVolumes.isEmpty)

        let legacy = try JSONDecoder().decode(MIVManagementSettings.self, from: Data("{}".utf8))
        XCTAssertEqual(legacy.ssdCacheMode, "auto")
        XCTAssertEqual(legacy.kvHotIdleDemoteSeconds, 900)
        XCTAssertEqual(legacy.kvColdTtlSeconds, 3600)
        XCTAssertFalse(legacy.kvColdTtlIncludePinned)

        // 2) Multi-volume Codable round-trip, effective pool math, and launch arguments.
        var custom = MIVManagementSettings()
        custom.ssdCacheMode = "manual"
        custom.kvHotIdleDemoteSeconds = 600
        custom.kvColdTtlSeconds = 7200
        custom.kvColdTtlIncludePinned = true
        custom.ssdCacheVolumes = [
            MIVSsdCacheVolume(path: "/tmp/ssd-primary", priority: 0, enabled: true, maxGB: 60, label: "Primary"),
            MIVSsdCacheVolume(path: "/tmp/ssd-secondary", priority: 1, enabled: true, maxGB: 40, label: "Secondary"),
            MIVSsdCacheVolume(path: "/tmp/ssd-disabled", priority: 2, enabled: false, maxGB: 200, label: "Disabled"),
        ]
        let encoded = try JSONEncoder().encode(custom)
        let roundTripped = try JSONDecoder().decode(MIVManagementSettings.self, from: encoded)
        XCTAssertEqual(roundTripped, custom)
        XCTAssertEqual(MIVManagement.effectiveSsdPoolTotalGB(for: roundTripped), 100.0)

        let args = MIVManagement.launchArguments(for: roundTripped)
        func flagVal(_ flag: String) -> String? {
            guard let i = args.firstIndex(of: flag), i + 1 < args.count else { return nil }
            return args[i + 1]
        }
        XCTAssertEqual(flagVal("--ssd-cache-mode"), "manual")
        XCTAssertEqual(flagVal("--kv-hot-idle-demote-seconds"), "600")
        XCTAssertEqual(flagVal("--kv-cold-ttl-seconds"), "7200")
        XCTAssertTrue(args.contains("--kv-cold-ttl-include-pinned"))
        let volsJSON = try XCTUnwrap(flagVal("--ssd-cache-volumes-json"))
        let parsedVols = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: Data(volsJSON.utf8)) as? [[String: Any]]
        )
        XCTAssertEqual(parsedVols.count, 3)
        XCTAssertEqual(parsedVols[0]["path"] as? String, "/tmp/ssd-primary")
        XCTAssertEqual(parsedVols[0]["priority"] as? Int, 0)
        XCTAssertEqual(parsedVols[1]["priority"] as? Int, 1)
        XCTAssertEqual(parsedVols[2]["enabled"] as? Bool, false)

        // 3) Decode CoreHealth.ssdCachePool and exercise CoreConnection storage/reap/clear APIs.
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let healthWithPoolJSON = #"""
        {
            "status": "ok",
            "version": "0.1.0",
            "ssd_cache_pool": {
                "mode": "auto",
                "hot_idle_demote_seconds": 900,
                "cold_ttl_seconds": 3600,
                "cold_ttl_include_pinned": false,
                "total_quota_bytes": 107374182400,
                "total_used_bytes": 2147483648,
                "total_dormant_used_bytes": 0,
                "total_sessions": 3,
                "last_sweep_unix_ms": 1700000100000,
                "cumulative_hot_demoted_entries": 4,
                "cumulative_hot_dedup_dropped_entries": 1,
                "cumulative_cold_ttl_deleted_sessions": 2,
                "cumulative_cold_quota_evicted_sessions": 0,
                "volumes": [
                    {
                        "cache_root": "/tmp/ssd-primary",
                        "mount_point": "/",
                        "priority": 0,
                        "enabled": true,
                        "is_internal": true,
                        "mounted": true,
                        "failure_reason": "",
                        "is_manual_cap": false,
                        "quota_bytes": 107374182400,
                        "total_bytes": 500000000000,
                        "available_bytes": 300000000000,
                        "used_bytes": 2147483648,
                        "page_used_bytes": 1073741824,
                        "session_used_bytes": 1073741824,
                        "active_sessions": 3,
                        "dormant_used_bytes": 0,
                        "dormant_sessions": 0,
                        "oldest_session_unix_ms": 1700000000000
                    }
                ]
            }
        }
        """#
        let decodedHealth = try decoder.decode(CoreHealth.self, from: Data(healthWithPoolJSON.utf8))
        XCTAssertEqual(decodedHealth.ssdCachePool?.mode, "auto")
        XCTAssertEqual(decodedHealth.ssdCachePool?.totalSessions, 3)
        XCTAssertEqual(decodedHealth.ssdCachePool?.volumes.first?.cacheRoot, "/tmp/ssd-primary")

        final class SsdControlProtocol: URLProtocol {
            static var requests: [(method: String, path: String, token: String?, body: [String: Any]?)] = []
            override class func canInit(with request: URLRequest) -> Bool { true }
            override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
            override func startLoading() {
                var bodyData = request.httpBody
                if bodyData == nil, let stream = request.httpBodyStream {
                    stream.open()
                    var data = Data()
                    var buf = [UInt8](repeating: 0, count: 1024)
                    while stream.hasBytesAvailable {
                        let read = stream.read(&buf, maxLength: buf.count)
                        if read > 0 { data.append(contentsOf: buf[0..<read]) } else { break }
                    }
                    stream.close()
                    bodyData = data
                }
                let bodyObj = bodyData.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
                let path = request.url?.path ?? ""
                Self.requests.append((request.httpMethod ?? "GET", path, request.value(forHTTPHeaderField: "X-MIV-Admin-Token"), bodyObj))

                let jsonPayload: String
                switch path {
                case "/v1/storage/volumes":
                    jsonPayload = #"""
                    {
                        "volumes": [
                            {
                                "id": "/",
                                "name": "Macintosh HD",
                                "mount_point": "/",
                                "default_cache_path": "/Users/test/Library/Caches/miv/kvmem",
                                "is_internal": true,
                                "mounted": true,
                                "writable": true,
                                "total_bytes": 1000000000000,
                                "available_bytes": 500000000000,
                                "recommended_auto_gb": 69.0
                            }
                        ],
                        "pool": null
                    }
                    """#
                case "/v1/cache/reap":
                    jsonPayload = #"""
                    {
                        "reap": {
                            "hot_demoted_entries": 2,
                            "hot_demoted_uma_bytes": 67108864,
                            "hot_dedup_dropped_entries": 0,
                            "cold_ttl_deleted_sessions": 1,
                            "cold_ttl_freed_bytes": 1048576,
                            "cold_quota_evicted_sessions": 0,
                            "cold_quota_freed_bytes": 0,
                            "cold_used_bytes_after": 2097152,
                            "oldest_cold_session_unix_ms": 1700000000000,
                            "volumes": []
                        },
                        "pool": null
                    }
                    """#
                default:
                    jsonPayload = #"""
                    {
                        "freed_bytes": 4194304,
                        "hibernate": false,
                        "scope": "cold",
                        "hot_freed_bytes": 0,
                        "cold_freed_bytes": 4194304,
                        "cold_deleted_sessions": 2
                    }
                    """#
                }
                let resp = HTTPURLResponse(url: request.url!, statusCode: 200, httpVersion: "HTTP/1.1",
                                           headerFields: ["Content-Type": "application/json"])!
                client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
                client?.urlProtocol(self, didLoad: Data(jsonPayload.utf8))
                client?.urlProtocolDidFinishLoading(self)
            }
            override func stopLoading() {}
        }

        let cfg = URLSessionConfiguration.ephemeral
        cfg.protocolClasses = [SsdControlProtocol.self]
        let conn = CoreConnection(
            base: URL(string: "http://ssdpool.test")!,
            key: "sample",
            adminToken: "admin-tok",
            session: URLSession(configuration: cfg)
        )
        let volsResp = try await conn.storageVolumes()
        XCTAssertEqual(volsResp.volumes.first?.name, "Macintosh HD")
        XCTAssertEqual(volsResp.volumes.first?.recommendedAutoGb, 69.0)

        let reapResp = try await conn.reapCache()
        XCTAssertEqual(reapResp.reap.hotDemotedEntries, 2)
        XCTAssertEqual(reapResp.reap.coldTtlDeletedSessions, 1)

        let clearResp = try await conn.clearCache(scope: "cold", includePinned: false)
        XCTAssertEqual(clearResp.scope, "cold")
        XCTAssertEqual(clearResp.coldDeletedSessions, 2)
        XCTAssertEqual(clearResp.freedBytes, 4_194_304)

        XCTAssertEqual(SsdControlProtocol.requests.count, 3)
        XCTAssertEqual(SsdControlProtocol.requests[0].path, "/v1/storage/volumes")
        XCTAssertEqual(SsdControlProtocol.requests[0].method, "GET")
        XCTAssertEqual(SsdControlProtocol.requests[0].token, "admin-tok")
        XCTAssertEqual(SsdControlProtocol.requests[1].path, "/v1/cache/reap")
        XCTAssertEqual(SsdControlProtocol.requests[1].method, "POST")
        XCTAssertEqual(SsdControlProtocol.requests[2].path, "/v1/cache/clear")
        XCTAssertEqual(SsdControlProtocol.requests[2].body?["scope"] as? String, "cold")
        XCTAssertEqual(SsdControlProtocol.requests[2].body?["include_pinned"] as? Bool, false)
    }

    func testP2WiredLimitRecommendationHasNoExtra5PercentDeduction() {
        var s = MIVManagementSettings()
        s.prefillMemoryGuard = true
        for tier in ["safe", "balanced", "aggressive", "custom"] {
            s.memoryGuardTier = tier
            if tier == "custom" {
                s.memoryGuardCustomCeilingGb = 230.0
            }
            let totalGB = 256.0
            let est = MIVManagement.estimatedMemoryCeiling(for: s, totalGB: totalGB, metalCapGB: 192.0)
            let rec = MIVManagement.wiredLimitRecommendationMB(for: s, totalGB: totalGB, metalCapGB: 192.0)
            let expectedMB = Int(ceil(est.staticCeilingGB * 1024.0))
            XCTAssertNotNil(rec, "tier \(tier) above 192 GB metalCap should recommend higher wired_limit")
            XCTAssertEqual(rec?.targetMB, expectedMB, "P2-3: must match staticCeilingGB * 1024 without extra 5% deduction")

            XCTAssertNil(
                MIVManagement.wiredLimitRecommendationMB(for: s, totalGB: totalGB, metalCapGB: est.staticCeilingGB),
                "tier \(tier) at parity with metalCap must not emit recommendation"
            )
        }
        s.prefillMemoryGuard = false
        XCTAssertNil(MIVManagement.wiredLimitRecommendationMB(for: s, totalGB: 256.0, metalCapGB: 128.0))

        // On 256 GB with 243.2 GB (or 243.0 GB) metalCap, Safe (224) and Balanced (243) must NOT emit a sysctl prompt;
        // Aggressive (250) and Custom (>250, clamped to 250) recommend 256000 MB.
        s.prefillMemoryGuard = true
        s.memoryGuardTier = "safe"
        XCTAssertNil(MIVManagement.wiredLimitRecommendationMB(for: s, totalGB: 256.0, metalCapGB: 243.2))
        s.memoryGuardTier = "balanced"
        XCTAssertNil(MIVManagement.wiredLimitRecommendationMB(for: s, totalGB: 256.0, metalCapGB: 243.2))
        XCTAssertNil(MIVManagement.wiredLimitRecommendationMB(for: s, totalGB: 256.0, metalCapGB: 243.0))
        s.memoryGuardTier = "aggressive"
        let aggRec = MIVManagement.wiredLimitRecommendationMB(for: s, totalGB: 256.0, metalCapGB: 243.2)
        XCTAssertEqual(aggRec?.targetMB, 256_000)
        s.memoryGuardTier = "custom"
        s.memoryGuardCustomCeilingGb = 255.0
        let custRec = MIVManagement.wiredLimitRecommendationMB(for: s, totalGB: 256.0, metalCapGB: 243.2)
        XCTAssertEqual(custRec?.targetMB, 256_000)

        // Admin AppleScript builder validation (without invoking osascript interactively).
        XCTAssertEqual(
            MIVManagement.buildWiredLimitAdminAppleScript(targetMB: 256_000),
            "do shell script \"/usr/sbin/sysctl -w iogpu.wired_limit_mb=256000\" with administrator privileges"
        )
        XCTAssertEqual(
            MIVManagement.buildWiredLimitAdminAppleScript(targetMB: -5),
            "do shell script \"/usr/sbin/sysctl -w iogpu.wired_limit_mb=0\" with administrator privileges"
        )
    }

    func testP2CoreModelClientDecodingAndLongPrefillThreshold() throws {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let json = #"""
        {
            "status": "ok",
            "version": "test",
            "models": [{
                "id": "qwen3.5",
                "clients": [
                    {
                        "name": "legacy-key",
                        "active_requests": 1
                    },
                    {
                        "name": "codex-key",
                        "active_requests": 2,
                        "prefill_active": 1,
                        "generating_active": 1,
                        "requests": [
                            {
                                "id": "42",
                                "harness": "Codex CLI",
                                "phase": "prefill",
                                "processed_tokens": 32768,
                                "total_tokens": 131072,
                                "cached_tokens": 8192,
                                "speed_tps": 1850.5,
                                "eta_seconds": 53.1,
                                "elapsed_seconds": 13.3,
                                "output_tokens": 0
                            },
                            {
                                "id": "43",
                                "harness": "Claude Code",
                                "phase": "prefill",
                                "processed_tokens": 512,
                                "total_tokens": 1024,
                                "cached_tokens": 0,
                                "speed_tps": 1500.0,
                                "eta_seconds": 0.3,
                                "elapsed_seconds": 0.4,
                                "output_tokens": 0
                            }
                        ]
                    }
                ]
            }]
        }
        """#
        let health = try decoder.decode(CoreHealth.self, from: Data(json.utf8))
        let clients = try XCTUnwrap(health.models?.first?.clients)
        XCTAssertEqual(clients.count, 2)
        XCTAssertNil(clients[0].requests)
        XCTAssertEqual(clients[1].prefillActive, 1)
        XCTAssertEqual(clients[1].generatingActive, 1)
        let reqs = try XCTUnwrap(clients[1].requests)
        XCTAssertEqual(reqs.count, 2)
        XCTAssertTrue(reqs[0].isLongPrefill)
        XCTAssertFalse(reqs[1].isLongPrefill)
        XCTAssertEqual(reqs[0].id, "42")
        XCTAssertEqual(reqs[0].harness, "Codex CLI")
    }

    func testP2ManagedOutputTailOnlineLogRotation() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("miv-log-rot-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let logURL = dir.appendingPathComponent("server.log")
        let tail = try ManagedOutputTail(host: "127.0.0.1", port: 8000, logFile: logURL, maxLogBytes: 1024)
        for i in 0..<40 {
            tail.writeLineForTesting("[serve] log rotation check line \(i) " + String(repeating: "x", count: 80))
        }
        tail.flushForTesting()

        let rotated1 = dir.appendingPathComponent("server.log.1")
        XCTAssertTrue(FileManager.default.fileExists(atPath: logURL.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: rotated1.path))
        let activeAttrs = try FileManager.default.attributesOfItem(atPath: logURL.path)
        let activeSize = (activeAttrs[.size] as? UInt64) ?? 0
        XCTAssertLessThan(activeSize, 1024)
    }

    func testHotCacheElasticConfigAndTelemetryDecoding() throws {
        var s = MIVManagementSettings()
        XCTAssertEqual(s.hotCacheElasticMaxSize, "auto")
        XCTAssertTrue(MIVManagementSettings.parseElasticMaxGB("auto").valid)
        XCTAssertNil(MIVManagementSettings.parseElasticMaxGB("auto").valueGB)
        XCTAssertTrue(MIVManagementSettings.parseElasticMaxGB("").valid)
        XCTAssertNil(MIVManagementSettings.parseElasticMaxGB("").valueGB)
        XCTAssertEqual(MIVManagementSettings.parseElasticMaxGB("0").valueGB, 0.0)
        XCTAssertEqual(MIVManagementSettings.parseElasticMaxGB("32GB").valueGB, 32.0)
        XCTAssertTrue(MIVManagementSettings.parseElasticMaxGB("-1").valid)
        XCTAssertNil(MIVManagementSettings.parseElasticMaxGB("-1").valueGB)
        XCTAssertFalse(MIVManagementSettings.parseElasticMaxGB("-2").valid)
        XCTAssertFalse(MIVManagementSettings.parseElasticMaxGB("300").valid)

        let autoArgs = MIVManagement.launchArguments(for: s)
        guard let idxAuto = autoArgs.firstIndex(of: "--prefix-cache-elastic-max-gb") else {
            return XCTFail("Expected --prefix-cache-elastic-max-gb in launchArguments")
        }
        XCTAssertEqual(autoArgs[idxAuto + 1], "auto")

        s.hotCacheElasticMaxSize = "0"
        let offArgs = MIVManagement.launchArguments(for: s)
        let idxOff = try XCTUnwrap(offArgs.firstIndex(of: "--prefix-cache-elastic-max-gb"))
        XCTAssertEqual(offArgs[idxOff + 1], "0")

        s.hotCacheElasticMaxSize = "32"
        let manArgs = MIVManagement.launchArguments(for: s)
        let idxMan = try XCTUnwrap(manArgs.firstIndex(of: "--prefix-cache-elastic-max-gb"))
        XCTAssertEqual(manArgs[idxMan + 1], "32.00")

        // Setting L1 floor to 0 or legacy prefixEnabled=false must explicitly disable rolling cache and L1 budgets.
        s.hotCacheMaxSize = "0"
        s.prefixBudget = 0.0
        let disabledArgs = MIVManagement.launchArguments(for: s)
        let idxRoll = try XCTUnwrap(disabledArgs.firstIndex(of: "--rolling-prefix-cache"))
        XCTAssertEqual(disabledArgs[idxRoll + 1], "off")
        let idxGb = try XCTUnwrap(disabledArgs.firstIndex(of: "--prefix-cache-gb"))
        XCTAssertEqual(disabledArgs[idxGb + 1], "0")
        let idxEl = try XCTUnwrap(disabledArgs.firstIndex(of: "--prefix-cache-elastic-max-gb"))
        XCTAssertEqual(disabledArgs[idxEl + 1], "0")

        var legacyOff = MIVManagementSettings()
        legacyOff.prefixEnabled = false
        legacyOff.hotCacheMaxSize = "4GB"
        let legacyArgs = MIVManagement.launchArguments(for: legacyOff)
        let idxLegGb = try XCTUnwrap(legacyArgs.firstIndex(of: "--prefix-cache-gb"))
        XCTAssertEqual(legacyArgs[idxLegGb + 1], "0")

        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let healthJson = #"""
        {
            "status": "ok",
            "version": "test",
            "hot_cache": {
                "enabled": true,
                "elastic_enabled": true,
                "elastic_mode": "auto",
                "configured_budget_bytes": 4294967296,
                "configured_elastic_max_bytes": 0,
                "used_bytes": 12884901888,
                "pinned_bytes": 2147483648,
                "warm_bytes": 10737418240,
                "budget_bytes": 4294967296,
                "elastic_ceiling_bytes": 25769803776,
                "entries": 5,
                "pinned_entries": 2
            },
            "vision_cache": {
                "has_vision_model": true,
                "used_bytes": 50331648,
                "budget_bytes": 201326592,
                "entries": 6,
                "preprocess_used_bytes": 16777216,
                "preprocess_budget_bytes": 67108864,
                "preprocess_entries": 2,
                "feature_used_bytes": 33554432,
                "feature_budget_bytes": 134217728,
                "feature_entries": 4
            },
            "ssd_cache_pool": {
                "mode": "auto",
                "hot_idle_demote_seconds": 900,
                "cold_ttl_seconds": 3600,
                "cold_ttl_include_pinned": false,
                "total_quota_bytes": 137438953472,
                "total_used_bytes": 21474836480,
                "total_dormant_used_bytes": 0,
                "total_sessions": 4,
                "last_sweep_unix_ms": 1700000000000,
                "cumulative_hot_demoted_entries": 12,
                "cumulative_hot_dedup_dropped_entries": 2,
                "cumulative_cold_ttl_deleted_sessions": 3,
                "cumulative_cold_quota_evicted_sessions": 1,
                "volumes": []
            }
        }
        """#
        let health = try decoder.decode(CoreHealth.self, from: Data(healthJson.utf8))
        let hot = try XCTUnwrap(health.hotCache)
        XCTAssertTrue(hot.enabled)
        XCTAssertTrue(hot.elasticEnabled)
        XCTAssertEqual(hot.elasticMode, "auto")
        XCTAssertEqual(hot.usedBytes, 12_884_901_888)
        XCTAssertEqual(hot.pinnedBytes, 2_147_483_648)
        XCTAssertEqual(hot.entries, 5)
        XCTAssertEqual(hot.pinnedEntries, 2)
        let vision = try XCTUnwrap(health.visionCache)
        XCTAssertTrue(vision.hasVisionModel)
        XCTAssertEqual(vision.usedBytes, 50_331_648)
        XCTAssertEqual(vision.preprocessEntries, 2)
        XCTAssertEqual(vision.featureEntries, 4)
        XCTAssertEqual(health.ssdCachePool?.totalSessions, 4)
        XCTAssertFalse(SettingsSearch.results(for: "视觉缓存").isEmpty)

        let clearJson = #"""
        {
            "freed_bytes": 50331648,
            "scope": "vision",
            "include_pinned": true,
            "vision_freed_bytes": 50331648,
            "vision_evicted_entries": 6
        }
        """#
        let clearRes = try decoder.decode(CoreCacheClearResult.self, from: Data(clearJson.utf8))
        XCTAssertEqual(clearRes.scope, "vision")
        XCTAssertEqual(clearRes.includePinned, true)
        XCTAssertEqual(clearRes.visionFreedBytes, 50_331_648)
        XCTAssertEqual(clearRes.visionEvictedEntries, 6)
    }

    @MainActor
    func testOneTimeKvMemDiskGbMigrationToAutoPreservesLaterEdits() throws {
        let suiteName = "io.ninfer.miv.tests.kvmem-migration.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        var m1 = MIVLibraryModel(directory: "/models/qwen4")
        m1.engine["kvmem_disk_gb"] = "192"
        m1.modelProfiles = [
            MIVCustomConfigPreset(name: "legacy", engine: ["kvmem_disk_gb": "64"])
        ]
        var m2 = MIVLibraryModel(directory: "/models/glm5")
        m2.engine["kvmem_disk_gb"] = "32"

        let globalPresets = [
            MIVCustomConfigPreset(name: "global-legacy", engine: ["kvmem_disk_gb": "128"])
        ]
        defaults.set(try JSONEncoder().encode([m1, m2]), forKey: "modelLibrary")
        defaults.set(try JSONEncoder().encode(globalPresets), forKey: MIVModelPresetStore.defaultsKey)

        let svc = CoreService(defaults: defaults, executable: URL(fileURLWithPath: "/nonexistent"))
        XCTAssertTrue(defaults.bool(forKey: CoreService.kvmemAutoMigrationKey))
        XCTAssertEqual(svc.modelLibrary.count, 2)
        XCTAssertEqual(svc.modelLibrary[0].engine["kvmem_disk_gb"], "-1")
        XCTAssertEqual(svc.modelLibrary[0].modelProfiles[0].engine["kvmem_disk_gb"], "-1")
        XCTAssertEqual(svc.modelLibrary[1].engine["kvmem_disk_gb"], "-1")

        let persistedPresetsData = try XCTUnwrap(defaults.data(forKey: MIVModelPresetStore.defaultsKey))
        let persistedPresets = try JSONDecoder().decode([MIVCustomConfigPreset].self, from: persistedPresetsData)
        XCTAssertEqual(persistedPresets.first?.engine["kvmem_disk_gb"], "-1")

        // Subsequent manual edits must be preserved when CoreService initializes again.
        var edited = svc.modelLibrary[0]
        edited.engine["kvmem_disk_gb"] = "48"
        defaults.set(try JSONEncoder().encode([edited, svc.modelLibrary[1]]), forKey: "modelLibrary")

        let svc2 = CoreService(defaults: defaults, executable: URL(fileURLWithPath: "/nonexistent"))
        XCTAssertEqual(svc2.modelLibrary[0].engine["kvmem_disk_gb"], "48")
        XCTAssertEqual(svc2.modelLibrary[1].engine["kvmem_disk_gb"], "-1")
    }

    @MainActor
    func testManagedExitSurfacesRawNinferServeErrorDetail() async throws {
        let suiteName = "io.ninfer.miv.tests.apple10-exit.\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let script = dir.appendingPathComponent("fake-serve.sh")
        let body = """
        #!/bin/sh
        echo "ninfer-metal-serve: Unsupported GPU: this inference engine requires Apple10 (Apple M5 series or newer); detected 'Apple M4' (Apple9)." >&2
        exit 1
        """
        try Data(body.utf8).write(to: script)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: script.path)

        let svc = CoreService(defaults: defaults, executable: script)
        defer { svc.shutdown() }
        var settings = CoreSettings()
        settings.mode = .managed
        settings.port = Int.random(in: 49152...65535)
        try svc.apply(settings, apiKey: "")

        try svc.start()
        let deadline = Date().addingTimeInterval(10)
        while svc.isRunning && Date() < deadline {
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        XCTAssertFalse(svc.isRunning)
        XCTAssertEqual(
            svc.serviceMessage,
            "核心已退出（1）：Unsupported GPU: this inference engine requires Apple10 (Apple M5 series or newer); detected 'Apple M4' (Apple9)."
        )
    }
}

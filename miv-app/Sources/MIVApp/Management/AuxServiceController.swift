import Foundation

struct MIVWebSearchTestResult: Decodable {
    struct ResultItem: Decodable, Identifiable {
        var id: String { url + title }
        let title: String
        let url: String
        let snippet: String
    }
    struct ErrorDetail: Decodable {
        let code: String?
        let message: String
    }
    let ok: Bool
    let provider: String?
    let results: [ResultItem]?
    let error: ErrorDetail?
}

struct MIVMCPServerStatus: Decodable, Identifiable {
    var id: String { name }
    let name: String
    let transport: String?
    let status: String
    let error: String?
    let toolCount: Int

    enum CodingKeys: String, CodingKey {
        case name, transport, status, error
        case toolCount = "tool_count"
    }
}

struct MIVMCPToolItem: Decodable, Identifiable {
    var id: String { name }
    let name: String
    let server: String
    let originalName: String
    let description: String

    enum CodingKeys: String, CodingKey {
        case name, server, description
        case originalName = "original_name"
    }
}

struct MIVMCPStatusSnapshot {
    let servers: [MIVMCPServerStatus]
    let tools: [MIVMCPToolItem]
    let configPath: String
}

/// Manages the bundled Python auxiliary loopback coprocessor (`aux_service.py`)
/// that backs Audio, Embeddings, MarkItDown, Web Search (incl. AnySearch), and MCP
/// behind ninfer-metal-serve's single HTTP port.
@MainActor
final class AuxServiceController: ObservableObject {
    @Published private(set) var baseURL: String?
    @Published private(set) var isRunning = false
    @Published private(set) var lastError: String?

    private(set) var token = ""
    private var process: Process?
    private var configFileURL: URL?

    var isAvailable: Bool { isRunning && baseURL != nil }

    private static func locateRuntime() -> (python: URL, script: URL, toolsRoot: URL, sitePackages: URL)? {
        let fm = FileManager.default
        let candidates: [URL] = [
            Bundle.main.resourceURL?.appendingPathComponent("ModelTools"),
            URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent("miv-app/ModelTools"),
        ].compactMap { $0 }

        for toolsRoot in candidates {
            let script = toolsRoot.appendingPathComponent("aux_service.py")
            let pyRoot = toolsRoot.appendingPathComponent("Python/cpython-3.11/bin/python3")
            let site = toolsRoot.appendingPathComponent("Python/framework-mlx-base/lib/python3.11/site-packages")
            if fm.isReadableFile(atPath: script.path), fm.isExecutableFile(atPath: pyRoot.path) {
                return (pyRoot, script, toolsRoot, site)
            }
        }
        return nil
    }

    func configPayload(settings: MIVManagementSettings, modelDirs: [String]) -> [String: Any] {
        [
            "model_dirs": modelDirs,
            "max_audio_upload_mb": MIVManagementSettings.parseSizeMB(settings.maxAudioUploadSize) ?? 100,
            "embedding_batch_size": max(1, settings.embeddingBatchSize),
            "markitdown_enabled": settings.markitdownEnabled,
            "markitdown_expose_model": settings.markitdownExposeModel,
            "markitdown_max_file_size_mb": max(1, settings.markitdownMaxFileSizeMb),
            "markitdown_max_files_per_request": max(1, settings.markitdownMaxFiles),
            "markitdown_pdf_processing_engine": settings.markitdownPdfEngine,
            "web_search_provider": settings.webSearchProvider,
            "web_search_anysearch_api_key": settings.webSearchAnySearchApiKey,
            "web_search_anysearch_base_url": settings.webSearchAnySearchBaseURL.isEmpty
                ? "https://api.anysearch.com"
                : settings.webSearchAnySearchBaseURL,
            "web_search_brave_api_key": settings.webSearchBraveApiKey,
            "web_search_searxng_url": settings.webSearchSearxngUrl,
            "web_search_ddgs_backends": settings.webSearchDdgsBackends,
            "web_search_max_results": max(1, min(10, settings.webSearchMaxResults)),
            "web_search_content_mode": settings.webSearchContentMode,
            "web_search_content_truncate": settings.webSearchContentTruncate,
            "web_search_content_max_chars": max(500, settings.webSearchContentMaxChars),
            "mcp_config_path": settings.mcpConfigPath,
            "mcp_expose_tools": settings.mcpExposeTools,
        ]
    }

    /// Starts the aux coprocessor synchronously (reading its bound loopback port) so
    /// `CoreService.start()` can hand `--aux-service-url` to `ninfer-metal-serve`.
    @discardableResult
    func ensureStarted(settings: MIVManagementSettings, modelDirs: [String]) -> (url: String, token: String)? {
        if let proc = process, proc.isRunning, let url = baseURL, !token.isEmpty {
            Task { await self.pushConfig(settings: settings, modelDirs: modelDirs) }
            return (url, token)
        }
        stop()

        guard let rt = Self.locateRuntime() else {
            lastError = "未找到内置 Python 协处理器运行时。"
            return nil
        }

        let newToken = "aux-" + UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased()
        let cfgDir = MIVManagement.root
        try? FileManager.default.createDirectory(at: cfgDir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        let cfgURL = cfgDir.appendingPathComponent("aux-config.json")
        let payload = configPayload(settings: settings, modelDirs: modelDirs)
        if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted]) {
            try? data.write(to: cfgURL, options: .atomic)
        }

        let proc = Process()
        proc.executableURL = rt.python
        proc.arguments = [rt.script.path, "--port", "0", "--token", newToken, "--config-file", cfgURL.path]

        var env = MIVManagement.workerEnvironment()
        env["PYTHONHOME"] = rt.toolsRoot.appendingPathComponent("Python/cpython-3.11").path
        env["PYTHONPATH"] = "\(rt.toolsRoot.path):\(rt.sitePackages.path)"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONNOUSERSITE"] = "1"
        proc.environment = env

        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        proc.terminationHandler = { [weak self] ended in
            Task { @MainActor in
                guard let self, self.process === ended else { return }
                self.process = nil
                self.isRunning = false
                self.baseURL = nil
            }
        }

        do {
            try proc.run()
        } catch {
            lastError = error.localizedDescription
            return nil
        }

        // Wait up to 4 seconds for the first stdout JSON line {"port": N}.
        let fd = outPipe.fileHandleForReading.fileDescriptor
        var lineBytes = Data()
        let deadline = Date().addingTimeInterval(4.0)
        var foundPort: Int?
        while Date() < deadline {
            var pfd = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
            let rv = poll(&pfd, 1, 100)
            if rv > 0, (pfd.revents & Int16(POLLIN)) != 0 {
                var buf = [UInt8](repeating: 0, count: 256)
                let n = Darwin.read(fd, &buf, buf.count)
                if n <= 0 { break }
                lineBytes.append(contentsOf: buf.prefix(n))
                if let nl = lineBytes.firstIndex(of: 0x0A) {
                    let line = lineBytes.prefix(upTo: nl)
                    if let obj = try? JSONSerialization.jsonObject(with: line) as? [String: Any],
                       let p = obj["port"] as? Int, p > 0 {
                        foundPort = p
                        break
                    }
                }
            } else if !proc.isRunning {
                break
            }
        }

        guard let port = foundPort else {
            let errText = String(data: errPipe.fileHandleForReading.availableData, encoding: .utf8) ?? ""
            lastError = errText.isEmpty ? "Python 协处理器启动超时。" : errText.trimmingCharacters(in: .whitespacesAndNewlines)
            if proc.isRunning { proc.terminate() }
            return nil
        }

        let url = "http://127.0.0.1:\(port)"
        self.process = proc
        self.configFileURL = cfgURL
        self.token = newToken
        self.baseURL = url
        self.isRunning = true
        self.lastError = nil
        return (url, newToken)
    }

    func stop() {
        guard let proc = process else { return }
        process = nil
        isRunning = false
        baseURL = nil
        if proc.isRunning {
            proc.terminate()
            let deadline = ProcessInfo.processInfo.systemUptime + 2.0
            while proc.isRunning && ProcessInfo.processInfo.systemUptime < deadline {
                Thread.sleep(forTimeInterval: 0.03)
            }
            if proc.isRunning { kill(proc.processIdentifier, SIGKILL) }
        }
    }

    private func request(method: String, path: String, body: [String: Any]? = nil, timeout: TimeInterval = 30) async throws -> Data {
        guard let base = baseURL, let url = URL(string: base + path) else {
            throw CoreFailure("协处理器未运行。")
        }
        var req = URLRequest(url: url, timeoutInterval: timeout)
        req.httpMethod = method
        if !token.isEmpty { req.setValue(token, forHTTPHeaderField: "X-MIV-Aux-Token") }
        if let body {
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        let (data, resp) = try await URLSession.shared.data(for: req)
        if let http = resp as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
            let msg = String(data: data, encoding: .utf8) ?? "HTTP \(http.statusCode)"
            throw CoreFailure(msg)
        }
        return data
    }

    func pushConfig(settings: MIVManagementSettings, modelDirs: [String]) async {
        let payload = configPayload(settings: settings, modelDirs: modelDirs)
        if let cfgURL = configFileURL,
           let data = try? JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted]) {
            try? data.write(to: cfgURL, options: .atomic)
        }
        guard isAvailable else { return }
        _ = try? await request(method: "POST", path: "/internal/config", body: payload, timeout: 10)
    }

    func testWebSearch(query: String, overrides: [String: Any], settings: MIVManagementSettings, modelDirs: [String]) async throws -> MIVWebSearchTestResult {
        _ = ensureStarted(settings: settings, modelDirs: modelDirs)
        var body = overrides
        body["query"] = query
        let data = try await request(method: "POST", path: "/internal/web-search/test", body: body, timeout: 30)
        return try JSONDecoder().decode(MIVWebSearchTestResult.self, from: data)
    }

    func reloadMCP(configPath: String, settings: MIVManagementSettings, modelDirs: [String]) async throws -> MIVMCPStatusSnapshot {
        _ = ensureStarted(settings: settings, modelDirs: modelDirs)
        let data = try await request(method: "POST", path: "/internal/mcp/reload", body: ["mcp_config_path": configPath], timeout: 30)
        struct ReloadResp: Decodable {
            let servers: [MIVMCPServerStatus]
            let tools: [MIVMCPToolItem]
        }
        let decoded = try JSONDecoder().decode(ReloadResp.self, from: data)
        return MIVMCPStatusSnapshot(servers: decoded.servers, tools: decoded.tools, configPath: configPath)
    }

    func fetchMCPStatus(settings: MIVManagementSettings, modelDirs: [String]) async throws -> MIVMCPStatusSnapshot {
        _ = ensureStarted(settings: settings, modelDirs: modelDirs)
        async let sData = request(method: "GET", path: "/v1/mcp/servers", timeout: 10)
        async let tData = request(method: "GET", path: "/v1/mcp/tools", timeout: 10)
        struct SResp: Decodable { let servers: [MIVMCPServerStatus]; let config_path: String? }
        struct TResp: Decodable { let tools: [MIVMCPToolItem] }
        let s = try JSONDecoder().decode(SResp.self, from: try await sData)
        let t = try JSONDecoder().decode(TResp.self, from: try await tData)
        return MIVMCPStatusSnapshot(servers: s.servers, tools: t.tools, configPath: s.config_path ?? "")
    }
}

import AppKit
import SwiftUI

enum LogViewMode: Sendable {
    case table, raw
}

@MainActor
@Observable
final class LogsScreenVM {
    // Defaults match the web UI log viewer.
    var lines: Int = 500
    var selectedFile: String = "server.log" {
        didSet { if selectedFile != oldValue { selectedRowID = nil } }
    }
    var viewMode: LogViewMode = .table
    var minLevel: LogLevel = .trace {
        didSet {
            selectedRowID = nil
            rebuildRows()
        }
    }
    var autoScroll = true
    var selectedRowID: Int?
    private(set) var logText: String = ""
    private(set) var rawText: String = ""
    private(set) var rows: [LogRow] = []
    var availableFiles: [String] = []
    var lastError: String?
    private(set) var isLoading: Bool = false
    private(set) var totalLines: Int = 0
    private(set) var refreshKey: Int = 0

    @ObservationIgnored
    private var records: [LogRecord] = []
    @ObservationIgnored
    private weak var service: CoreService?

    var selectedRow: LogRow? {
        rows.first { $0.id == selectedRowID }
    }

    var subtitle: String {
        guard !logText.isEmpty else { return "" }
        return String(localized: "logs.subtitle.line_count",
                      defaultValue: "Lines: \(totalLines)",
                      comment: "Section header subtitle on the Logs screen; placeholder is the total number of log lines")
    }

    var emptyMessage: String {
        totalLines > 0
            ? String(localized: "logs.empty.filtered",
                     defaultValue: "No lines at this level. Lower the level filter to see more.",
                     comment: "Empty-state text shown when the level filter hides every log line")
            : String(localized: "logs.empty",
                     defaultValue: "No log entries.",
                     comment: "Empty-state text shown inside the log pane when the server has no log entries")
    }

    var fileOptions: [(String, String)] {
        availableFiles.map { name in
            let label = name == "server.log"
                ? String(localized: "logs.file.current",
                         defaultValue: "server.log (current)",
                         comment: "Popup label for the active server log file in the Logs screen file selector")
                : name
            return (name, label)
        }
    }

    func load(service: CoreService) {
        self.service = service
        let managed = service.settings.mode == .managed
        if !managed {
            lastError = "外部核心的 HTTP API 不提供服务日志。请在服务主机查看日志。"
            availableFiles = []
            if !logText.isEmpty { apply(logs: "", totalLines: 0) }
            return
        }
        lastError = nil
        let logsDir = MIVManagement.logsDirectory
        let fm = FileManager.default
        let discovered: [String] = ((try? fm.contentsOfDirectory(atPath: logsDir.path)) ?? [])
            .filter { $0 == "server.log" || $0.hasPrefix("server.log.") }
            .sorted { lhs, rhs in
                if lhs == "server.log" { return true }
                if rhs == "server.log" { return false }
                return lhs < rhs
            }
        availableFiles = discovered
        if !discovered.isEmpty && !discovered.contains(selectedFile) {
            selectedFile = discovered[0]
        }

        if !discovered.isEmpty {
            let fileURL = logsDir.appendingPathComponent(selectedFile)
            if let data = try? Data(contentsOf: fileURL), !data.isEmpty {
                let text = String(decoding: data, as: UTF8.self)
                let entries = text.split(separator: "\n", omittingEmptySubsequences: false)
                let tail = entries.suffix(lines).joined(separator: "\n")
                if logText != tail || totalLines != entries.count {
                    apply(logs: tail, totalLines: entries.count)
                }
                return
            }
        }

        let entries = service.logText.split(separator: "\n", omittingEmptySubsequences: false)
        let tail = entries.suffix(lines).joined(separator: "\n")
        if logText != tail || totalLines != entries.count {
            apply(logs: tail, totalLines: entries.count)
        }
    }

    func reload() async {
        guard let service else { return }
        isLoading = true
        await service.refresh()
        load(service: service)
        isLoading = false
    }

    func bumpRefreshKey() {
        refreshKey &+= 1
    }

    func toggleSelection(_ row: LogRow) {
        selectedRowID = selectedRowID == row.id ? nil : row.id
    }

    func copyToPasteboard() {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(viewMode == .raw ? rawText : logText, forType: .string)
    }

    func apply(logs: String, totalLines: Int) {
        logText = logs
        self.totalLines = totalLines
        records = LogParser.parse(logs, totalLines: totalLines)
        rebuildRows()
    }

    private func rebuildRows() {
        rows = LogParser.rows(records, minLevel: minLevel)
        rawText = LogParser.filter(logText, minLevel: minLevel)
        if let id = selectedRowID, !rows.contains(where: { $0.id == id }) {
            selectedRowID = nil
        }
    }
}

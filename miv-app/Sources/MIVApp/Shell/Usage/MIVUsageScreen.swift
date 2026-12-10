import AppKit
import Charts
import SwiftUI

// MARK: - Options

enum UsageTimeRange: String, CaseIterable, Identifiable {
    case h24, d7, d30, d90, all
    var id: String { rawValue }
    var label: String {
        switch self {
        case .h24: return "24小时"
        case .d7: return "7天"
        case .d30: return "30天"
        case .d90: return "90天"
        case .all: return "全部"
        }
    }
    var start: Date? {
        switch self {
        case .h24: return Date().addingTimeInterval(-86400)
        case .d7: return Date().addingTimeInterval(-7 * 86400)
        case .d30: return Date().addingTimeInterval(-30 * 86400)
        case .d90: return Date().addingTimeInterval(-90 * 86400)
        case .all: return nil
        }
    }
}

enum UsageMetric: String, CaseIterable, Identifiable {
    case total, newInput, output, cached, requests
    var id: String { rawValue }
    var label: String {
        switch self {
        case .total: return "总 Tokens"
        case .newInput: return "新增输入"
        case .output: return "输出"
        case .cached: return "缓存命中"
        case .requests: return "请求数"
        }
    }
    func value(_ r: UsageRecord) -> Double {
        switch self {
        case .total: return Double(r.prompt + r.output)
        case .newInput: return Double(r.newInput)
        case .output: return Double(r.output)
        case .cached: return Double(r.cached)
        case .requests: return 1
        }
    }
}

enum UsageSeriesMode: String, CaseIterable, Identifiable {
    case total, combined, separate
    var id: String { rawValue }
    var label: String {
        switch self {
        case .total: return "总量"
        case .combined: return "所选叠加"
        case .separate: return "按 Key 分开"
        }
    }
}

enum UsageTableSort: String { case time, client, harness, newInput, output, cached, speed, ttft }

// MARK: - Screen

struct MIVUsageScreen: View {
    @EnvironmentObject private var ledger: UsageLedger
    @Environment(\.omlxTheme) private var theme
    @AppStorage(NumberScale.storageKey) private var numberScale = NumberScale.compact.rawValue

    // Chart
    @AppStorage("usage.chart.range") private var chartRangeRaw = UsageTimeRange.d7.rawValue
    @AppStorage("usage.chart.metric") private var metricRaw = UsageMetric.total.rawValue
    @AppStorage("usage.chart.mode") private var modeRaw = UsageSeriesMode.total.rawValue
    @AppStorage("usage.chart.bar") private var barChart = false
    @State private var chartKeys: Set<String> = []

    // Table
    @AppStorage("usage.table.range") private var tableRangeRaw = UsageTimeRange.d7.rawValue
    @AppStorage("usage.table.pageSize") private var pageSize = 0  // 0 = auto (fit window)
    @State private var tableKeys: Set<String> = []
    @State private var tableHarnesses: Set<String> = []
    @State private var tableModel = ""
    @State private var page = 0
    @State private var sort = UsageTableSort.time
    @State private var ascending = false
    @State private var windowHeight: CGFloat = NSApp.keyWindow?.contentLayoutRect.height ?? 760
    @State private var showingClear = false

    static let rowHeight: CGFloat = 30
    private static let palette: [Color] = [.blue, .green, .orange, .purple, .pink, .teal, .yellow, .red, .indigo, .mint, .cyan, .brown]

    private var chartRange: Binding<UsageTimeRange> {
        Binding(get: { UsageTimeRange(rawValue: chartRangeRaw) ?? .d7 }, set: { chartRangeRaw = $0.rawValue })
    }
    private var metric: Binding<UsageMetric> {
        Binding(get: { UsageMetric(rawValue: metricRaw) ?? .total }, set: { metricRaw = $0.rawValue })
    }
    private var mode: Binding<UsageSeriesMode> {
        Binding(get: { UsageSeriesMode(rawValue: modeRaw) ?? .total }, set: { modeRaw = $0.rawValue })
    }
    private var tableRange: Binding<UsageTimeRange> {
        Binding(get: { UsageTimeRange(rawValue: tableRangeRaw) ?? .d7 }, set: { tableRangeRaw = $0.rawValue; page = 0 })
    }

    /// Rows that fit in the visible content area under the sticky table
    /// chrome (toolbar 52 + filters 44 + header 30 + pager 44 + margins 40).
    private var effectivePageSize: Int {
        if pageSize > 0 { return pageSize }
        return max(8, Int((windowHeight - 210) / Self.rowHeight))
    }

    var body: some View {
        let records = ledger.records
        let keys = Self.ranked(records, by: \.client)
        let harnesses = Self.ranked(records, by: \.harness)
        let models = Self.ranked(records, by: \.model)
        VStack(alignment: .leading, spacing: 0) {
            SectionHeader("用量趋势", subtitle: ledger.lastError.map { "同步失败：\($0)" }) {
                HStack(spacing: 10) {
                    Segmented(selection: chartRange, options: UsageTimeRange.allCases.map { ($0, $0.label) })
                        .fixedSize()
                    Segmented(selection: $barChart, options: [(false, "折线"), (true, "柱状")])
                        .fixedSize()
                }
            }
            chartPanel(records, keys: keys)

            SectionHeader("请求明细", subtitle: "每条推理请求一行 · 本机保存 400 天") {
                Button { showingClear = true } label: {
                    Image(systemName: "trash").font(.system(size: 11, weight: .semibold))
                }
                .buttonStyle(.omlx(.plain, size: .small))
                .help("清除本机用量记录")
            }
            tablePanel(records, keys: keys, harnesses: harnesses, models: models)
        }
        .onGeometryChange(for: CGFloat.self) { _ in
            NSApp.keyWindow?.contentLayoutRect.height ?? 760
        } action: { windowHeight = $0 }
        .onReceive(NotificationCenter.default.publisher(for: NSWindow.didResizeNotification)) { note in
            if let w = note.object as? NSWindow, w.isKeyWindow { windowHeight = w.contentLayoutRect.height }
        }
        .confirmationDialog("清除本机保存的所有请求记录？此操作无法撤销。", isPresented: $showingClear, titleVisibility: .visible) {
            Button("清除", role: .destructive) { ledger.clear() }
            Button("取消", role: .cancel) {}
        }
    }

    // MARK: Chart panel

    private func chartPanel(_ all: [UsageRecord], keys: [String]) -> some View {
        let range = chartRange.wrappedValue
        let start = range.start ?? all.first?.ts ?? Date().addingTimeInterval(-86400)
        let inRange = all.filter { $0.ts >= start }
        let bin = Self.binSeconds(range: range, span: Date().timeIntervalSince(start), bar: barChart)
        let mode = mode.wrappedValue
        let selected = chartKeys.isEmpty ? Set(keys.prefix(mode == .separate ? 6 : keys.count)) : chartKeys
        let scoped = mode == .total ? inRange : inRange.filter { selected.contains($0.client) }
        let points = Self.series(scoped, metric: metric.wrappedValue, mode: mode, start: start, bin: bin)
        let seriesNames = Array(Set(points.map(\.series))).sorted()
        let totals = scoped.reduce(into: (input: 0, cached: 0, output: 0, newInput: 0)) {
            $0.input += $1.prompt; $0.cached += $1.cached; $0.output += $1.output; $0.newInput += $1.newInput
        }
        return VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 0) {
                summary("请求", count(Double(scoped.count)))
                divider
                summary("新增输入", count(Double(totals.newInput)))
                divider
                summary("缓存命中", count(Double(totals.cached)))
                divider
                summary("缓存效率", totals.input > 0 ? (Double(totals.cached) / Double(totals.input)).formatted(.percent.precision(.fractionLength(1))) : "—")
                divider
                summary("输出", count(Double(totals.output)))
            }
            HStack(spacing: 10) {
                Popup(selection: metric, width: 130, options: UsageMetric.allCases.map { ($0, $0.label) })
                    .fixedSize()
                Segmented(selection: self.mode, options: UsageSeriesMode.allCases.map { ($0, $0.label) })
                    .fixedSize()
                if mode != .total {
                    multiSelect(title: chartKeys.isEmpty ? (mode == .separate ? "前 6 个 Key" : "全部 Key") : "已选 \(chartKeys.count) 个 Key",
                                options: keys, selection: $chartKeys, label: Self.keyLabel)
                }
                Spacer()
            }
            if points.isEmpty {
                emptyState("所选范围内没有请求记录").frame(height: 220)
            } else {
                usageChart(points, seriesNames: seriesNames, bin: bin, start: start)
                    .frame(height: 240)
            }
        }
        .padding(14)
        .background(theme.groupBg)
        .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .padding(.horizontal, 14)
        .padding(.bottom, 6)
    }

    private func usageChart(_ points: [UsageChartPoint], seriesNames: [String], bin: TimeInterval, start: Date) -> some View {
        let colors = seriesNames.enumerated().map { idx, name in
            name == "全部" || name == "所选合计" ? theme.blueDot : Self.palette[idx % Self.palette.count]
        }
        let grouped = mode.wrappedValue == .separate && seriesNames.count > 1
        return Chart(points) { p in
            if barChart {
                if grouped {
                    BarMark(x: .value("时间", p.date, unit: Self.calendarUnit(bin)), y: .value("值", p.value))
                        .foregroundStyle(by: .value("Key", p.series))
                        .position(by: .value("Key", p.series))
                } else {
                    BarMark(x: .value("时间", p.date, unit: Self.calendarUnit(bin)), y: .value("值", p.value))
                        .foregroundStyle(by: .value("Key", p.series))
                }
            } else {
                LineMark(x: .value("时间", p.date), y: .value("值", p.value))
                    .foregroundStyle(by: .value("Key", p.series))
                    .interpolationMethod(.monotone)
                    .lineStyle(StrokeStyle(lineWidth: 1.8, lineCap: .round, lineJoin: .round))
                if seriesNames.count == 1 {
                    AreaMark(x: .value("时间", p.date), y: .value("值", p.value))
                        .foregroundStyle(LinearGradient(colors: [theme.blueDot.opacity(0.25), theme.blueDot.opacity(0.02)],
                                                        startPoint: .top, endPoint: .bottom))
                        .interpolationMethod(.monotone)
                }
            }
        }
        .chartForegroundStyleScale(domain: seriesNames, range: colors)
        .chartLegend(seriesNames.count > 1 ? .visible : .hidden)
        .chartLegend(position: .top, alignment: .leading, spacing: 8)
        .chartXScale(domain: (barChart ? Date(timeIntervalSince1970: points.map(\.date).min()?.timeIntervalSince1970 ?? start.timeIntervalSince1970) : start)...Date().addingTimeInterval(barChart ? bin : 0))
        .chartYAxis {
            AxisMarks(position: .trailing, values: .automatic(desiredCount: 4)) { value in
                AxisGridLine().foregroundStyle(theme.separator.opacity(0.5))
                AxisValueLabel {
                    if let v = value.as(Double.self) {
                        Text(CountFormat.compact(Int(v))).font(.omlxMono(DesignTokens.FontSize.caption))
                    }
                }
            }
        }
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 7)) { _ in
                AxisGridLine().foregroundStyle(theme.separator.opacity(0.3))
                AxisValueLabel(format: bin < 86400 ? .dateTime.month(.defaultDigits).day().hour() : .dateTime.month(.defaultDigits).day())
            }
        }
    }

    // MARK: Table panel

    private func tablePanel(_ all: [UsageRecord], keys: [String], harnesses: [String], models: [String]) -> some View {
        let start = tableRange.wrappedValue.start
        var rows = all.filter { r in
            (start == nil || r.ts >= start!)
                && (tableKeys.isEmpty || tableKeys.contains(r.client))
                && (tableHarnesses.isEmpty || tableHarnesses.contains(r.harness))
                && (tableModel.isEmpty || r.model == tableModel)
        }
        rows = sorted(rows)
        let size = effectivePageSize
        let pages = max(1, Int(ceil(Double(rows.count) / Double(size))))
        let current = min(page, pages - 1)
        let slice = rows.isEmpty ? [] : Array(rows[(current * size)..<min(rows.count, (current + 1) * size)])
        return VStack(spacing: 0) {
            HStack(spacing: 10) {
                Segmented(selection: tableRange, options: UsageTimeRange.allCases.map { ($0, $0.label) })
                    .fixedSize()
                multiSelect(title: tableKeys.isEmpty ? "全部来源" : "来源 \(tableKeys.count)",
                            options: keys, selection: Binding(get: { tableKeys }, set: { tableKeys = $0; page = 0 }),
                            label: Self.keyLabel)
                multiSelect(title: tableHarnesses.isEmpty ? "全部 Harness" : "Harness \(tableHarnesses.count)",
                            options: harnesses, selection: Binding(get: { tableHarnesses }, set: { tableHarnesses = $0; page = 0 }),
                            label: { $0 })
                Popup(selection: Binding(get: { tableModel }, set: { tableModel = $0; page = 0 }), width: 200,
                      options: [("", "全部模型")] + models.map { ($0, $0) })
                    .fixedSize()
                Spacer()
                if !tableKeys.isEmpty || !tableHarnesses.isEmpty || !tableModel.isEmpty {
                    Button("重置筛选") { tableKeys = []; tableHarnesses = []; tableModel = ""; page = 0 }
                        .buttonStyle(.omlx(.plain, size: .small))
                }
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 10)

            Divider().overlay(theme.separator)
            UsageTableHeader(sort: sort, ascending: ascending) { column in
                if sort == column { ascending.toggle() } else { sort = column; ascending = false }
                page = 0
            }
            Divider().overlay(theme.separator)
            if slice.isEmpty {
                emptyState(all.isEmpty ? "还没有请求记录。核心更新后，每次推理请求都会出现在这里。" : "没有符合筛选条件的请求")
                    .frame(height: 120)
            } else {
                ForEach(Array(slice.enumerated()), id: \.element.id) { idx, record in
                    UsageTableRow(record: record, striped: idx % 2 == 1, numberScale: numberScale)
                }
            }
            Divider().overlay(theme.separator)
            HStack(spacing: 10) {
                Text("共 \(rows.count.formatted()) 条")
                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textSecondary)
                Spacer()
                Text("每页")
                    .font(.omlxText(DesignTokens.FontSize.subheadline))
                    .foregroundStyle(theme.textSecondary)
                Popup(selection: Binding(get: { pageSize }, set: { pageSize = $0; page = 0 }), width: 150,
                      options: [(0, "自动（\(max(8, Int((windowHeight - 210) / Self.rowHeight)))）"), (10, "10"), (20, "20"), (50, "50"), (100, "100")])
                    .fixedSize()
                Button { page = max(0, current - 1) } label: { Image(systemName: "chevron.left") }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .disabled(current == 0)
                Text("\(current + 1) / \(pages)")
                    .font(.omlxMono(DesignTokens.FontSize.subheadline))
                    .monospacedDigit()
                    .frame(minWidth: 54)
                Button { page = min(pages - 1, current + 1) } label: { Image(systemName: "chevron.right") }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .disabled(current >= pages - 1)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
        }
        .background(theme.groupBg)
        .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .padding(.horizontal, 14)
        .padding(.bottom, 6)
    }

    private func sorted(_ rows: [UsageRecord]) -> [UsageRecord] {
        func key(_ r: UsageRecord) -> Double {
            switch sort {
            case .time: return r.ts.timeIntervalSince1970
            case .newInput: return Double(r.newInput)
            case .output: return Double(r.output)
            case .cached: return Double(r.cached)
            case .speed: return r.speedCounted ? r.decodeTps : -1
            case .ttft: return r.ttftMs
            case .client, .harness: return 0
            }
        }
        switch sort {
        case .client:
            return rows.sorted { ascending ? $0.clientName < $1.clientName : $0.clientName > $1.clientName }
        case .harness:
            return rows.sorted { ascending ? $0.harness < $1.harness : $0.harness > $1.harness }
        case .time where !ascending:
            return rows.reversed()
        default:
            return rows.sorted { ascending ? key($0) < key($1) : key($0) > key($1) }
        }
    }

    // MARK: Pieces

    private var divider: some View { Rectangle().fill(theme.separator).frame(width: 1, height: 26) }

    private func summary(_ label: String, _ value: String) -> some View {
        VStack(spacing: 3) {
            Text(label).font(.omlxText(DesignTokens.FontSize.caption, weight: .medium)).foregroundStyle(theme.textTertiary)
            Text(value).font(.omlxMono(DesignTokens.FontSize.title3, weight: .semibold)).foregroundStyle(theme.text)
                .monospacedDigit().lineLimit(1).minimumScaleFactor(0.7)
        }
        .frame(maxWidth: .infinity)
    }

    private func emptyState(_ text: String) -> some View {
        Text(text)
            .font(.omlxText(DesignTokens.FontSize.callout))
            .foregroundStyle(theme.textTertiary)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func count(_ value: Double) -> String {
        let n = Int(value.rounded())
        return numberScale == NumberScale.exact.rawValue ? n.formatted() : CountFormat.compact(n)
    }

    private func multiSelect(title: String, options: [String], selection: Binding<Set<String>>,
                             label: @escaping (String) -> String) -> some View {
        Menu {
            Button("全部") { selection.wrappedValue = [] }
            Divider()
            ForEach(options, id: \.self) { option in
                Toggle(label(option), isOn: Binding(
                    get: { selection.wrappedValue.contains(option) },
                    set: { on in
                        if on { selection.wrappedValue.insert(option) } else { selection.wrappedValue.remove(option) }
                    }))
            }
        } label: {
            Text(title)
        }
        .menuStyle(.button)
        .fixedSize()
        .disabled(options.isEmpty)
    }

    static func keyLabel(_ raw: String) -> String { CoreModelClient(name: raw, activeRequests: nil).displayName }

    /// Distinct values ordered by number of records (most used first).
    static func ranked(_ records: [UsageRecord], by kp: KeyPath<UsageRecord, String>) -> [String] {
        var counts: [String: Int] = [:]
        for r in records { counts[r[keyPath: kp], default: 0] += 1 }
        return counts.sorted { $0.value != $1.value ? $0.value > $1.value : $0.key < $1.key }.map(\.key)
    }

    /// Line charts use finer bins; bar charts use whole calendar units so each
    /// time column holds one bar per series.
    static func binSeconds(range: UsageTimeRange, span: TimeInterval, bar: Bool) -> TimeInterval {
        switch range {
        case .h24: return 3600
        case .d7: return bar ? 86400 : 3 * 3600
        case .d30: return 86400
        case .d90: return bar ? 7 * 86400 : 86400
        case .all: return span > 120 * 86400 ? 7 * 86400 : span > 3 * 86400 ? 86400 : 3600
        }
    }

    static func calendarUnit(_ bin: TimeInterval) -> Calendar.Component {
        bin < 86400 ? .hour : bin < 7 * 86400 ? .day : .weekOfYear
    }

    static func series(_ records: [UsageRecord], metric: UsageMetric, mode: UsageSeriesMode,
                       start: Date, bin: TimeInterval) -> [UsageChartPoint] {
        guard !records.isEmpty else { return [] }
        let origin = bin >= 86400
            ? Calendar.current.startOfDay(for: start).timeIntervalSince1970
            : (start.timeIntervalSince1970 / bin).rounded(.down) * bin
        let binCount = Int((Date().timeIntervalSince1970 - origin) / bin) + 1
        var sums: [String: [Double]] = [:]
        for r in records {
            let name: String
            switch mode {
            case .total: name = "全部"
            case .combined: name = "所选合计"
            case .separate: name = keyLabel(r.client)
            }
            let idx = Int((r.ts.timeIntervalSince1970 - origin) / bin)
            guard idx >= 0, idx < binCount else { continue }
            sums[name, default: Array(repeating: 0, count: binCount)][idx] += metric.value(r)
        }
        return sums.flatMap { name, values in
            values.enumerated().map { idx, v in
                UsageChartPoint(date: Date(timeIntervalSince1970: origin + Double(idx) * bin),
                                series: name, value: v)
            }
        }
    }
}

struct UsageChartPoint: Identifiable {
    let date: Date
    let series: String
    let value: Double
    var id: String { "\(series)-\(date.timeIntervalSince1970)" }
}

// MARK: - Table rows

private enum UsageColumns {
    static let time: CGFloat = 116
    static let number: CGFloat = 84
    static let speed: CGFloat = 92
    static let ttft: CGFloat = 80
}

private struct UsageTableHeader: View {
    let sort: UsageTableSort
    let ascending: Bool
    let onSort: (UsageTableSort) -> Void
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        HStack(spacing: 10) {
            cell("时间", .time, width: UsageColumns.time, align: .leading)
            cell("来源 Key", .client, width: nil, align: .leading)
            cell("Harness", .harness, width: nil, align: .leading)
            cell("新增输入", .newInput, width: UsageColumns.number, align: .trailing)
            cell("输出", .output, width: UsageColumns.number, align: .trailing)
            cell("缓存命中", .cached, width: UsageColumns.number, align: .trailing)
            cell("速度", .speed, width: UsageColumns.speed, align: .trailing, info: UsageColumnHelp.speed)
            cell("首字时间", .ttft, width: UsageColumns.ttft, align: .trailing, info: UsageColumnHelp.ttft)
        }
        .padding(.horizontal, 14)
        .frame(height: MIVUsageScreen.rowHeight)
    }

    @ViewBuilder
    private func cell(_ title: String, _ column: UsageTableSort, width: CGFloat?, align: Alignment,
                      info: (title: String, body: String)? = nil) -> some View {
        HStack(spacing: 3) {
            if align == .trailing { Spacer(minLength: 0) }
            sortButton(title, column, align: align)
            if let info { InfoTip(title: info.title, message: info.body) }
            if align == .leading { Spacer(minLength: 0) }
        }
        .frame(width: width)
        .frame(maxWidth: width == nil ? .infinity : nil)
    }

    private func sortButton(_ title: String, _ column: UsageTableSort, align: Alignment) -> some View {
        Button { onSort(column) } label: {
            HStack(spacing: 3) {
                if align == .trailing { Spacer(minLength: 0) }
                Text(title)
                if sort == column {
                    Image(systemName: ascending ? "chevron.up" : "chevron.down").font(.system(size: 8, weight: .bold))
                }
                if align == .leading { Spacer(minLength: 0) }
            }
            .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .semibold))
            .foregroundStyle(sort == column ? theme.text : theme.textSecondary)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .fixedSize()
    }
}

enum UsageColumnHelp {
    static let speed = (title: "速度怎么算", body: "每秒输出多少 token，从首字算到结束。只算经路由服务、输出不少于 100 token 的请求；思考过程不外露的模型是近似值。带 ≈ 的是没开路由时按会话日志的时间戳估算的：等首字的时间也算在内，所以偏低；只估输出不少于 200 token 的请求。")
    static let ttft = (title: "首字时间", body: "从路由服务收到请求，到上游开始输出的时间。带 ≈ 的是没开路由时按会话日志的时间戳推出来的：起点是上一条日志写盘的时刻，含客户端组装请求的时间，所以偏高；Claude Code 只有回复以思考开头时推得出，Codex 只有新版日志、而且回复不是一开头就调工具时推得出。")
}

/// Small "?" badge; hover or click shows the explanation.
struct InfoTip: View {
    let title: String
    let message: String
    @State private var shown = false
    @State private var hovering = false
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        Image(systemName: "questionmark.circle")
            .font(.system(size: 10, weight: .medium))
            .foregroundStyle(hovering || shown ? theme.accent : theme.textTertiary)
            .contentShape(Circle())
            .onHover { inside in
                hovering = inside
                if inside { shown = true }
            }
            .onTapGesture { shown.toggle() }
            .popover(isPresented: $shown, arrowEdge: .bottom) {
                VStack(alignment: .leading, spacing: 6) {
                    Text(title)
                        .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                    Text(message)
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .foregroundStyle(theme.textSecondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .lineSpacing(2)
                }
                .padding(12)
                .frame(width: 300, alignment: .leading)
            }
            .accessibilityLabel(title)
            .accessibilityHint(message)
    }
}

private struct UsageTableRow: View {
    let record: UsageRecord
    let striped: Bool
    let numberScale: String
    @Environment(\.omlxTheme) private var theme
    @State private var hovering = false

    private func n(_ v: Int) -> String {
        numberScale == NumberScale.exact.rawValue ? v.formatted() : CountFormat.compact(v)
    }

    var body: some View {
        HStack(spacing: 10) {
            Text(Self.timeFormatter.string(from: record.ts))
                .font(.omlxMono(DesignTokens.FontSize.callout))
                .foregroundStyle(theme.textSecondary)
                .frame(width: UsageColumns.time, alignment: .leading)
            HStack(spacing: 5) {
                Image(systemName: "key.fill").font(.system(size: 9)).foregroundStyle(theme.accent)
                Text(record.clientName).lineLimit(1).truncationMode(.tail)
            }
            .font(.omlxText(DesignTokens.FontSize.callout, weight: .medium))
            .foregroundStyle(theme.text)
            .frame(maxWidth: .infinity, alignment: .leading)
            Text(record.harness)
                .font(.omlxText(DesignTokens.FontSize.callout))
                .foregroundStyle(theme.textSecondary)
                .lineLimit(1)
                .frame(maxWidth: .infinity, alignment: .leading)
            num(n(record.newInput), UsageColumns.number)
            num(n(record.output), UsageColumns.number)
            num(n(record.cached), UsageColumns.number, color: record.cached > 0 ? theme.greenDot : theme.textTertiary)
            num(record.speedCounted ? String(format: "%.1f t/s", record.decodeTps) : "—", UsageColumns.speed,
                color: record.speedCounted ? nil : theme.textTertiary)
            num(record.ttftMs > 0 ? Self.formatMs(record.ttftMs) : "—", UsageColumns.ttft)
        }
        .padding(.horizontal, 14)
        .frame(height: MIVUsageScreen.rowHeight)
        .background(hovering ? theme.hoverBg : (striped ? theme.text.opacity(0.03) : .clear))
        .onHover { hovering = $0 }
        .help("\(record.model) · \(record.finish) · 总输入 \(record.prompt) · 耗时 \(Self.formatMs(record.durationMs))")
    }

    private func num(_ text: String, _ width: CGFloat, color: Color? = nil) -> some View {
        Text(text)
            .font(.omlxMono(DesignTokens.FontSize.callout))
            .monospacedDigit()
            .foregroundStyle(color ?? theme.text)
            .lineLimit(1)
            .frame(width: width, alignment: .trailing)
    }

    static let timeFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "MM-dd HH:mm:ss"
        return f
    }()

    static func formatMs(_ ms: Double) -> String {
        ms >= 1000 ? String(format: "%.2f s", ms / 1000) : String(format: "%.0f ms", ms)
    }
}

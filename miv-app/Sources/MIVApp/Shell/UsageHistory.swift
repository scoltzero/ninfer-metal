import Charts
import SwiftUI

// Store deltas in hourly buckets. The public core reports input/cache totals
// globally, and requests/output per model, so never apportion input by guess.
struct UsageHour: Codable, Equatable {
    var all = DashboardActivity.Usage()
    var models: [String: DashboardActivity.Usage] = [:]
}

enum UsageRange: String, CaseIterable, Identifiable {
    case d1, d7, d30, d90, y1
    var id: String { rawValue }
    static let storageKey = "status.usageRange"

    var label: String {
        switch self {
        case .d1: return "24小时"
        case .d7: return "7天"
        case .d30: return "30天"
        case .d90: return "90天"
        case .y1: return "1年"
        }
    }

    /// Bucket size used by the bar / line charts.
    var binHours: Int {
        switch self {
        case .d1, .d7: return 1
        case .d30, .d90: return 24
        case .y1: return 24 * 7
        }
    }

    /// Inclusive first hour bucket (hours since 1970) of the range.
    func startHour(now: Date = Date(), calendar cal: Calendar = .current) -> Int {
        let currentHour = Int(now.timeIntervalSince1970 / 3600)
        switch self {
        case .d1: return currentHour - 23
        default:
            let days: Int = self == .d7 ? 7 : self == .d30 ? 30 : self == .d90 ? 90 : 365
            let start = cal.date(byAdding: .day, value: 1 - days, to: cal.startOfDay(for: now))!
            return Int(start.timeIntervalSince1970 / 3600)
        }
    }
}

enum UsageChartStyle: String, CaseIterable, Identifiable {
    case bar, line, heat
    var id: String { rawValue }
    static let storageKey = "status.usageChartStyle"
    var icon: String {
        switch self {
        case .bar: return "chart.bar.fill"
        case .line: return "chart.xyaxis.line"
        case .heat: return "square.grid.3x3.fill"
        }
    }
    var shortLabel: String {
        switch self {
        case .bar: return "柱状"
        case .line: return "折线"
        case .heat: return "热力"
        }
    }
    var label: String {
        switch self {
        case .bar: return "柱状图"
        case .line: return "折线图"
        case .heat: return "热力图"
        }
    }
}

private struct UsagePoint: Identifiable {
    let date: Date
    let series: String
    let value: Double
    var id: String { "\(date.timeIntervalSince1970)-\(series)" }
}

/// Token usage over a selectable range: compact totals plus bar, line or
/// heat-map chart. Replaces the old Serving Stats tiles + Usage History list.
struct UsageStatsPanel: View {
    let buckets: [Int: UsageHour]
    let recording: Bool
    let range: UsageRange
    let style: UsageChartStyle
    @EnvironmentObject private var navigation: NavigationState
    @Environment(\.omlxTheme) private var theme
    @AppStorage(NumberScale.storageKey) private var numberScale = NumberScale.compact.rawValue
    @State private var heatWidth: CGFloat = 600

    private static let seriesInput = "新输入"
    private static let seriesCached = "缓存命中"
    private static let seriesOutput = "输出"

    var body: some View {
        let start = range.startHour()
        let selected = buckets.filter { $0.key >= start }
        let totals = selected.values.reduce(into: DashboardActivity.Usage()) { $0.add($1.all) }
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 0) {
                metric("输入 Tokens", count(totals.prompt))
                divider
                metric("缓存 Tokens", count(totals.cached))
                divider
                metric("缓存效率", totals.prompt > 0
                       ? (totals.cached / totals.prompt).formatted(.percent.precision(.fractionLength(1))) : "—")
                divider
                metric("输出 Tokens", count(totals.output))
                divider
                metric("请求", count(totals.requests))
            }
            if !recording {
                HStack(spacing: 8) {
                    Image(systemName: "pause.circle").foregroundStyle(theme.amberDot)
                    Text("用量记录已暂停").font(.omlxText(DesignTokens.FontSize.subheadline)).foregroundStyle(theme.textSecondary)
                    Button("打开服务器设置") { navigation.section = .server }
                        .buttonStyle(.omlx(.plain, size: .small))
                }
            }
            switch style {
            case .bar, .line: seriesChart(selected, start: start)
            case .heat: heatmap(selected, start: start)
            }
        }
        .padding(14)
        .onGeometryChange(for: CGFloat.self) { $0.size.width - 28 } action: { heatWidth = $0 }
        .background(theme.groupBg)
        .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
        .padding(.horizontal, 14)
        .padding(.bottom, 6)
    }

    private var divider: some View {
        Rectangle().fill(theme.separator).frame(width: 1, height: 26)
    }

    private func metric(_ label: String, _ value: String) -> some View {
        VStack(spacing: 3) {
            Text(label)
                .font(.omlxText(DesignTokens.FontSize.caption, weight: .medium))
                .foregroundStyle(theme.textTertiary)
            Text(value)
                .font(.omlxMono(DesignTokens.FontSize.title3, weight: .semibold))
                .foregroundStyle(theme.text)
                .monospacedDigit()
                .lineLimit(1)
                .minimumScaleFactor(0.7)
        }
        .frame(maxWidth: .infinity)
    }

    private func count(_ value: Double) -> String {
        guard value.isFinite, let n = Int(exactly: value.rounded()) else { return "—" }
        return numberScale == NumberScale.exact.rawValue ? n.formatted() : CountFormat.compact(n)
    }

    // MARK: Bar / line

    private func seriesChart(_ selected: [Int: UsageHour], start: Int) -> some View {
        let bin = range.binHours
        let end = Int(Date().timeIntervalSince1970 / 3600)
        var bins: [Int: DashboardActivity.Usage] = [:]
        for (hour, value) in selected {
            bins[start + (hour - start) / bin * bin, default: .init()].add(value.all)
        }
        var points: [UsagePoint] = []
        var b = start
        while b <= end {
            let u = bins[b] ?? .init()
            let date = Date(timeIntervalSince1970: Double(b) * 3600)
            points.append(UsagePoint(date: date, series: Self.seriesInput, value: u.uncachedPrompt))
            points.append(UsagePoint(date: date, series: Self.seriesCached, value: u.cached))
            points.append(UsagePoint(date: date, series: Self.seriesOutput, value: u.output))
            b += bin
        }
        let unit: Calendar.Component = bin == 1 ? .hour : bin == 24 ? .day : .weekOfYear
        let colors: KeyValuePairs<String, Color> = [
            Self.seriesInput: theme.blueDot,
            Self.seriesCached: theme.blueDot.opacity(0.4),
            Self.seriesOutput: theme.greenDot,
        ]
        return Chart(points) { p in
            if style == .bar {
                BarMark(x: .value("时间", p.date, unit: unit), y: .value("Tokens", p.value))
                    .foregroundStyle(by: .value("类型", p.series))
            } else {
                LineMark(x: .value("时间", p.date, unit: unit), y: .value("Tokens", p.value))
                    .foregroundStyle(by: .value("类型", p.series))
                    .interpolationMethod(.monotone)
                    .lineStyle(StrokeStyle(lineWidth: 1.6))
            }
        }
        .chartForegroundStyleScale(colors)
        .chartLegend(position: .top, alignment: .leading, spacing: 6)
        .chartYAxis {
            AxisMarks(position: .trailing, values: .automatic(desiredCount: 3)) { value in
                AxisGridLine().foregroundStyle(theme.separator.opacity(0.5))
                AxisValueLabel {
                    if let v = value.as(Double.self) {
                        Text(CountFormat.compact(Int(v))).font(.omlxMono(DesignTokens.FontSize.caption))
                    }
                }
            }
        }
        .chartXAxis {
            AxisMarks(values: .automatic(desiredCount: 6)) { _ in
                AxisValueLabel(format: bin == 1 && range == .d1 ? .dateTime.hour() : .dateTime.month(.defaultDigits).day())
            }
        }
        .frame(height: 150)
    }

    // MARK: Heat map

    private static func dailyTotals(_ selected: [Int: UsageHour], calendar cal: Calendar,
                                    tokens: (UsageHour) -> Double) -> [Date: Double] {
        var daily: [Date: Double] = [:]
        for (hour, value) in selected {
            daily[cal.startOfDay(for: Date(timeIntervalSince1970: Double(hour) * 3600)), default: 0] += tokens(value)
        }
        return daily
    }

    private func level(_ v: Double, peak: Double) -> Color {
        guard v > 0, peak > 0 else { return theme.textTertiary.opacity(0.12) }
        let r = sqrt(v / peak)
        let o: Double = r < 0.25 ? 0.3 : r < 0.5 ? 0.5 : r < 0.75 ? 0.72 : 1.0
        return theme.greenDot.opacity(o)
    }

    private func heatLegend(peak: Double) -> some View {
        HStack(spacing: 3) {
            Spacer()
            Text("少").font(.omlxText(DesignTokens.FontSize.caption)).foregroundStyle(theme.textTertiary)
            ForEach([0.0, 0.05, 0.2, 0.45, 1.0], id: \.self) { f in
                RoundedRectangle(cornerRadius: 2).fill(level(f * peak, peak: peak)).frame(width: 10, height: 10)
            }
            Text("多").font(.omlxText(DesignTokens.FontSize.caption)).foregroundStyle(theme.textTertiary)
        }
    }

    @ViewBuilder
    private func heatmap(_ selected: [Int: UsageHour], start: Int) -> some View {
        let cal = Calendar.current
        let tokens: (UsageHour) -> Double = { $0.all.prompt + $0.all.output }
        switch range {
        case .d1, .d7:
            // Rows = days (or the rolling 24 h), columns = hours of day.
            let rows: [(label: String, hours: [Int])] = {
                if range == .d1 {
                    return [("24h", (0..<24).map { start + $0 })]
                }
                return (0..<7).map { d in
                    let dayStart = start + d * 24
                    let date = Date(timeIntervalSince1970: Double(dayStart) * 3600)
                    return (date.formatted(.dateTime.month(.twoDigits).day(.twoDigits)), (0..<24).map { dayStart + $0 })
                }
            }()
            let peak = rows.flatMap(\.hours).map { selected[$0].map(tokens) ?? 0 }.max() ?? 0
            VStack(alignment: .leading, spacing: 3) {
                ForEach(rows, id: \.label) { row in
                    HStack(spacing: 3) {
                        Text(row.label)
                            .font(.omlxMono(DesignTokens.FontSize.caption))
                            .foregroundStyle(theme.textTertiary)
                            .frame(width: 38, alignment: .leading)
                        ForEach(row.hours, id: \.self) { h in
                            let v = selected[h].map(tokens) ?? 0
                            let date = Date(timeIntervalSince1970: Double(h) * 3600)
                            RoundedRectangle(cornerRadius: 3)
                                .fill(level(v, peak: peak))
                                .frame(height: range == .d1 ? 26 : 16)
                                .frame(maxWidth: .infinity)
                                .help("\(date.formatted(.dateTime.month().day().hour())) · \(CountFormat.compact(Int(v))) tokens")
                        }
                    }
                }
                HStack(spacing: 3) {
                    Color.clear.frame(width: 38, height: 1)
                    ForEach(0..<24, id: \.self) { i in
                        let hour = cal.component(.hour, from: Date(timeIntervalSince1970: Double(rows[0].hours[i]) * 3600))
                        Text(hour % 3 == 0 ? "\(hour)" : "")
                            .font(.omlxMono(9))
                            .foregroundStyle(theme.textTertiary)
                            .frame(maxWidth: .infinity)
                    }
                }
                heatLegend(peak: peak)
            }
        case .d30, .d90, .y1:
            // GitHub-style: columns = weeks, rows = weekdays, cell = one day.
            let days: Int = range == .d30 ? 30 : range == .d90 ? 90 : 365
            let firstDay = Date(timeIntervalSince1970: Double(start) * 3600)
            let daily = Self.dailyTotals(selected, calendar: cal, tokens: tokens)
            let peak = daily.values.max() ?? 0
            let lead = (cal.component(.weekday, from: firstDay) - cal.firstWeekday + 7) % 7
            let columns = Int(ceil(Double(lead + days) / 7))
            let gridStart = cal.date(byAdding: .day, value: -lead, to: firstDay)!
            let today = cal.startOfDay(for: Date())
            let cap: CGFloat = range == .d30 ? 26 : range == .d90 ? 20 : 16
            let side = min(cap, max(6, (heatWidth - CGFloat(columns - 1) * 3) / CGFloat(columns)))
            VStack(alignment: .leading, spacing: 6) {
                HStack(alignment: .top, spacing: 3) {
                    ForEach(0..<columns, id: \.self) { c in
                        VStack(spacing: 3) {
                            ForEach(0..<7, id: \.self) { r in
                                let date = cal.date(byAdding: .day, value: c * 7 + r, to: gridStart)!
                                let inRange = date >= firstDay && date <= today
                                let v = daily[date] ?? 0
                                RoundedRectangle(cornerRadius: 2)
                                    .fill(inRange ? level(v, peak: peak) : .clear)
                                    .frame(width: side, height: side)
                                    .help(inRange ? "\(date.formatted(date: .abbreviated, time: .omitted)) · \(CountFormat.compact(Int(v))) tokens" : "")
                            }
                        }
                    }
                }
                .frame(maxWidth: .infinity)
                heatLegend(peak: peak)
            }
        }
    }
}

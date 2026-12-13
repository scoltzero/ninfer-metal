import Charts
import SwiftUI

// MARK: - Live metrics (prefill / decode / GPU / temperature)

enum LiveMetric: String, Identifiable, CaseIterable {
    case prefill, decode, gpu, temp
    var id: String { rawValue }

    var title: String {
        switch self {
        case .prefill: return "Prefill 速度"
        case .decode: return "Decode 速度"
        case .gpu: return "GPU 占用率"
        case .temp: return "SoC 温度"
        }
    }

    func value(_ s: LiveSample) -> Double? {
        switch self {
        case .prefill: return s.prefill
        case .decode: return s.decode
        case .gpu: return s.gpu.map { $0 * 100 }
        case .temp: return s.temp
        }
    }

    func format(_ v: Double?) -> String {
        guard let v, v.isFinite else { return "—" }
        switch self {
        case .prefill, .decode:
            return v >= 1000 ? String(format: "%.1fk", v / 1000) : String(format: "%.1f", v)
        case .gpu: return String(format: "%.0f%%", v)
        case .temp: return String(format: "%.1f°C", v)
        }
    }

    var unit: String {
        switch self {
        case .prefill, .decode: return "tok/s"
        case .gpu, .temp: return ""
        }
    }

    func color(_ theme: OMLXTheme) -> Color {
        switch self {
        case .prefill: return theme.blueDot
        case .decode: return theme.greenDot
        case .gpu: return Color.purple
        case .temp: return theme.amberDot
        }
    }

    /// Minimum Y extent so a flat idle line does not fill the chart.
    var yFloor: Double {
        switch self {
        case .prefill: return 100
        case .decode: return 10
        case .gpu: return 100
        case .temp: return 60
        }
    }
}

struct LivePoint: Identifiable {
    let t: Date
    let v: Double
    var id: Date { t }
}

extension LiveHistory {
    func points(_ metric: LiveMetric, window: LiveWindow, maxPoints: Int = 240) -> [LivePoint] {
        series(window, maxPoints: maxPoints).compactMap { s in metric.value(s).map { LivePoint(t: s.t, v: $0) } }
    }
}

struct LiveChart: View {
    let metric: LiveMetric
    let points: [LivePoint]
    let window: LiveWindow
    var detailed = false
    @Binding var selection: Date?
    @Environment(\.omlxTheme) private var theme

    init(metric: LiveMetric, points: [LivePoint], window: LiveWindow, detailed: Bool = false,
         selection: Binding<Date?> = .constant(nil)) {
        self.metric = metric
        self.points = points
        self.window = window
        self.detailed = detailed
        self._selection = selection
    }

    private var selectedPoint: LivePoint? {
        guard let selection, !points.isEmpty else { return nil }
        return points.min { abs($0.t.timeIntervalSince(selection)) < abs($1.t.timeIntervalSince(selection)) }
    }

    var body: some View {
        let color = metric.color(theme)
        let now = Date()
        let peak = points.map(\.v).max() ?? 0
        let top = metric == .gpu ? 100 : max(metric.yFloor, peak * 1.15)
        let bottom = metric == .temp ? max(0, ((points.map(\.v).min() ?? 40) - 10).rounded(.down)) : 0
        Chart {
            ForEach(points) { p in
                AreaMark(x: .value("时间", p.t), yStart: .value("基线", bottom), yEnd: .value(metric.title, p.v))
                    .foregroundStyle(LinearGradient(colors: [color.opacity(0.32), color.opacity(0.02)],
                                                    startPoint: .top, endPoint: .bottom))
                    .interpolationMethod(.monotone)
                LineMark(x: .value("时间", p.t), y: .value(metric.title, p.v))
                    .foregroundStyle(color)
                    .lineStyle(StrokeStyle(lineWidth: detailed ? 2 : 1.5, lineCap: .round, lineJoin: .round))
                    .interpolationMethod(.monotone)
            }
            if detailed, let sp = selectedPoint {
                RuleMark(x: .value("时间", sp.t))
                    .foregroundStyle(theme.textTertiary.opacity(0.6))
                    .lineStyle(StrokeStyle(lineWidth: 1, dash: [3, 3]))
                    .annotation(position: .top, alignment: .center, spacing: 4,
                                overflowResolution: .init(x: .fit(to: .chart), y: .disabled)) {
                        VStack(spacing: 2) {
                            Text(metric.format(sp.v) + (metric.unit.isEmpty ? "" : " " + metric.unit))
                                .font(.omlxMono(DesignTokens.FontSize.callout, weight: .semibold))
                            Text(sp.t.formatted(date: .omitted, time: .standard))
                                .font(.omlxText(DesignTokens.FontSize.caption))
                                .foregroundStyle(theme.textSecondary)
                        }
                        .padding(.horizontal, 8).padding(.vertical, 4)
                        .background(theme.groupBg, in: RoundedRectangle(cornerRadius: 6))
                        .overlay(RoundedRectangle(cornerRadius: 6).stroke(theme.separator))
                    }
                PointMark(x: .value("时间", sp.t), y: .value(metric.title, sp.v))
                    .foregroundStyle(color)
                    .symbolSize(36)
            }
        }
        .chartXScale(domain: now.addingTimeInterval(-window.seconds)...now)
        .chartYScale(domain: bottom...max(top, bottom + 10))
        .chartPlotStyle { $0.clipped() }
        .chartXAxis {
            if detailed {
                AxisMarks(values: .automatic(desiredCount: 6)) { _ in
                    AxisGridLine().foregroundStyle(theme.separator.opacity(0.5))
                    AxisValueLabel(format: window == .h12 ? .dateTime.hour().minute() : .dateTime.hour().minute().second())
                }
            }
        }
        .chartYAxis {
            AxisMarks(position: .trailing, values: .automatic(desiredCount: detailed ? 5 : 3)) { value in
                AxisGridLine().foregroundStyle(theme.separator.opacity(0.5))
                AxisValueLabel {
                    if let v = value.as(Double.self) {
                        Text(metric.format(v)).font(.omlxMono(DesignTokens.FontSize.caption))
                    }
                }
            }
        }
        .modifier(SelectionModifier(enabled: detailed, selection: $selection))
        .animation(nil, value: points.count)
    }
}

private struct SelectionModifier: ViewModifier {
    let enabled: Bool
    @Binding var selection: Date?
    func body(content: Content) -> some View {
        if enabled { content.chartXSelection(value: $selection) } else { content }
    }
}

/// Compact chart card; click to open the enlarged view.
struct LiveChartCard: View {
    let metric: LiveMetric
    let history: LiveHistory
    let window: LiveWindow
    let onExpand: (LiveMetric) -> Void
    @Environment(\.omlxTheme) private var theme
    @State private var hovering = false

    var body: some View {
        let points = history.points(metric, window: window, maxPoints: 160)
        let current = history.latest.flatMap(metric.value)
        let values = points.map(\.v)
        let peak = values.max()
        let avg = values.isEmpty ? nil : values.reduce(0, +) / Double(values.count)
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Circle().fill(metric.color(theme)).frame(width: 7, height: 7)
                Text(metric.title)
                    .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .medium))
                    .foregroundStyle(theme.textSecondary)
                Spacer(minLength: 4)
                Image(systemName: "arrow.up.left.and.arrow.down.right")
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(theme.textTertiary)
                    .opacity(hovering ? 1 : 0.5)
            }
            HStack(alignment: .firstTextBaseline, spacing: 4) {
                Text(metric.format(current))
                    .font(.omlxMono(DesignTokens.FontSize.title2, weight: .semibold))
                    .foregroundStyle(theme.text)
                    .monospacedDigit()
                if !metric.unit.isEmpty {
                    Text(metric.unit)
                        .font(.omlxText(DesignTokens.FontSize.caption))
                        .foregroundStyle(theme.textTertiary)
                }
                Spacer(minLength: 4)
                Text("峰值 \(metric.format(peak)) · 均值 \(metric.format(avg))")
                    .font(.omlxText(DesignTokens.FontSize.caption))
                    .foregroundStyle(theme.textTertiary)
                    .lineLimit(1)
            }
            LiveChart(metric: metric, points: points, window: window)
                .frame(height: 74)
        }
        .padding(12)
        .frame(maxWidth: .infinity)
        .background(theme.groupBg)
        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: 10, style: .continuous)
            .stroke(hovering ? metric.color(theme).opacity(0.5) : .clear, lineWidth: 1))
        .contentShape(Rectangle())
        .onHover { hovering = $0 }
        .onTapGesture { onExpand(metric) }
        .help("点击放大")
    }
}

/// Enlarged chart with its own window picker and hover read-out.
struct LiveChartDetailSheet: View {
    let metric: LiveMetric
    @ObservedObject var activity: DashboardActivity
    @State var window: LiveWindow
    @State private var selection: Date?
    @Environment(\.dismiss) private var dismiss
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        let points = activity.history.points(metric, window: window, maxPoints: 600)
        let values = points.map(\.v)
        let peak = values.max()
        let avg = values.isEmpty ? nil : values.reduce(0, +) / Double(values.count)
        let low = values.min()
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Circle().fill(metric.color(theme)).frame(width: 9, height: 9)
                Text(metric.title).font(.omlxText(DesignTokens.FontSize.title3, weight: .semibold))
                Spacer()
                Segmented(selection: $window, options: LiveWindow.allCases.map { ($0, $0.label) })
                    .frame(width: 360)
                Button("完成") { dismiss() }
                    .buttonStyle(.omlx(.normal, size: .small))
                    .keyboardShortcut(.cancelAction)
            }
            HStack(spacing: 22) {
                stat("当前", activity.history.latest.flatMap(metric.value))
                stat("峰值", peak)
                stat("均值", avg)
                stat("最低", low)
                Spacer()
            }
            LiveChart(metric: metric, points: points, window: window, detailed: true, selection: $selection)
                .frame(minHeight: 320)
        }
        .padding(20)
        .frame(minWidth: 760, minHeight: 470)
        .background(theme.contentBg)
    }

    private func stat(_ label: String, _ v: Double?) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label).font(.omlxText(DesignTokens.FontSize.caption)).foregroundStyle(theme.textTertiary)
            Text(metric.format(v) + (metric.unit.isEmpty || v == nil ? "" : " " + metric.unit))
                .font(.omlxMono(DesignTokens.FontSize.body, weight: .semibold))
                .monospacedDigit()
        }
    }
}

// MARK: - Memory bar

struct MemorySegment: Identifiable {
    let id: String
    let label: String
    let bytes: UInt64
    let color: Color
}

struct MemoryBar: View {
    let segments: [MemorySegment]
    let totalBytes: UInt64
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        let total = Double(max(1, totalBytes))
        let active = segments.filter { $0.bytes > 0 }
        let gaps = CGFloat(max(0, active.count - 1)) * 2
        VStack(alignment: .leading, spacing: 10) {
            GeometryReader { geo in
                HStack(spacing: 2) {
                    ForEach(active) { seg in
                        Rectangle()
                            .fill(seg.color)
                            .frame(width: max(2, (geo.size.width - gaps) * CGFloat(Double(seg.bytes) / total)))
                            .help("\(seg.label) · \(SystemStatsSampler.formatBytes(seg.bytes))")
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(height: 16)
            .clipShape(RoundedRectangle(cornerRadius: 5, style: .continuous))
            FlowLayout(spacing: 16, lineSpacing: 6) {
                ForEach(segments) { seg in
                    HStack(spacing: 6) {
                        RoundedRectangle(cornerRadius: 2).fill(seg.color).frame(width: 9, height: 9)
                        Text(seg.label)
                            .font(.omlxText(DesignTokens.FontSize.subheadline))
                            .foregroundStyle(theme.textSecondary)
                        Text(SystemStatsSampler.formatBytes(seg.bytes))
                            .font(.omlxMono(DesignTokens.FontSize.subheadline, weight: .medium))
                            .foregroundStyle(theme.text)
                            .monospacedDigit()
                    }
                }
            }
        }
    }
}

// MARK: - Flow layout

struct FlowLayout: Layout {
    var spacing: CGFloat = 8
    var lineSpacing: CGFloat = 6

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let width = proposal.width ?? .infinity
        var x: CGFloat = 0, y: CGFloat = 0, lineH: CGFloat = 0, maxX: CGFloat = 0
        for sv in subviews {
            let s = sv.sizeThatFits(.unspecified)
            if x > 0, x + s.width > width { x = 0; y += lineH + lineSpacing; lineH = 0 }
            x += s.width + spacing
            maxX = max(maxX, x - spacing)
            lineH = max(lineH, s.height)
        }
        return CGSize(width: proposal.width ?? maxX, height: y + lineH)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX, y = bounds.minY, lineH: CGFloat = 0
        for sv in subviews {
            let s = sv.sizeThatFits(.unspecified)
            if x > bounds.minX, x + s.width > bounds.maxX { x = bounds.minX; y += lineH + lineSpacing; lineH = 0 }
            sv.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(s))
            x += s.width + spacing
            lineH = max(lineH, s.height)
        }
    }
}

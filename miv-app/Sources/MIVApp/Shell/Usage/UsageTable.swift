import AppKit
import SwiftUI

// MARK: - Column definitions & layout

enum UsageColumn: String, CaseIterable, Codable, Identifiable {
    case time, client, model, harness, newInput, output, cached, totalInput, speed, ttft, duration, finish
    var id: String { rawValue }

    var title: String {
        switch self {
        case .time: return "时间"
        case .client: return "来源 Key"
        case .model: return "模型"
        case .harness: return "Harness"
        case .newInput: return "新增输入"
        case .output: return "输出"
        case .cached: return "缓存命中"
        case .totalInput: return "总输入"
        case .speed: return "速度"
        case .ttft: return "首字时间"
        case .duration: return "耗时"
        case .finish: return "状态"
        }
    }

    var defaultWidth: CGFloat {
        switch self {
        case .time: return 118
        case .client: return 128
        case .model: return 168
        case .harness: return 96
        case .newInput: return 74
        case .output: return 66
        case .cached: return 74
        case .totalInput: return 74
        case .speed: return 84
        case .ttft: return 78
        case .duration: return 74
        case .finish: return 66
        }
    }

    var minWidth: CGFloat {
        switch self {
        case .time: return 90
        case .client: return 80
        case .model: return 90
        case .harness: return 70
        case .newInput, .output, .cached, .totalInput, .duration, .finish: return 56
        case .speed: return 70
        case .ttft: return 64
        }
    }

    var isTrailing: Bool {
        switch self {
        case .newInput, .output, .cached, .totalInput, .speed, .ttft, .duration: return true
        case .time, .client, .model, .harness, .finish: return false
        }
    }

    var defaultVisible: Bool {
        switch self {
        case .totalInput, .duration, .finish: return false
        default: return true
        }
    }

    var info: (title: String, body: String)? {
        switch self {
        case .speed: return UsageColumnHelp.speed
        case .ttft: return UsageColumnHelp.ttft
        default: return nil
        }
    }
}

struct UsageTableLayout: Codable, Equatable {
    var order: [UsageColumn]
    var hidden: Set<UsageColumn>
    var widths: [String: Double]

    static let `default` = UsageTableLayout(
        order: UsageColumn.allCases,
        hidden: Set(UsageColumn.allCases.filter { !$0.defaultVisible }),
        widths: [:]
    )

    func width(_ c: UsageColumn) -> CGFloat {
        let raw = widths[c.rawValue].map { CGFloat($0) } ?? c.defaultWidth
        return max(c.minWidth, raw)
    }

    var visible: [UsageColumn] {
        order.filter { !hidden.contains($0) }
    }

    static func decode(_ raw: String) -> UsageTableLayout {
        guard !raw.isEmpty,
              let data = raw.data(using: .utf8),
              var decoded = try? JSONDecoder().decode(UsageTableLayout.self, from: data)
        else { return .default }

        // Deduplicate & append any UsageColumn missing from stored order.
        var seen = Set<UsageColumn>()
        var normalized: [UsageColumn] = []
        for col in decoded.order where seen.insert(col).inserted {
            normalized.append(col)
        }
        for col in UsageColumn.allCases where seen.insert(col).inserted {
            normalized.append(col)
            if !col.defaultVisible { decoded.hidden.insert(col) }
        }
        decoded.order = normalized
        if decoded.visible.isEmpty {
            decoded.hidden.remove(.time)
        }
        return decoded
    }

    func encoded() -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(self),
              let text = String(data: data, encoding: .utf8)
        else { return "" }
        return text
    }
}

// MARK: - Help tips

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

// MARK: - Header

struct UsageTableHeader: View {
    let layout: UsageTableLayout
    let sort: UsageColumn
    let ascending: Bool
    let onSort: (UsageColumn) -> Void
    let onResize: (UsageColumn, CGFloat, Bool) -> Void
    let onResetWidth: (UsageColumn) -> Void
    let onToggle: (UsageColumn) -> Void
    let onResetLayout: () -> Void

    @Environment(\.omlxTheme) private var theme
    @State private var dragBase: [UsageColumn: CGFloat] = [:]

    var body: some View {
        let visible = layout.visible
        HStack(spacing: 0) {
            ForEach(visible) { column in
                let width = layout.width(column)
                headerCell(column, width: width)
            }
        }
        .padding(.horizontal, 8)
        .frame(height: MIVUsageScreen.rowHeight)
        .contextMenu {
            ForEach(layout.order) { column in
                let isVisible = !layout.hidden.contains(column)
                let isLastVisible = isVisible && visible.count <= 1
                Toggle(column.title, isOn: Binding(
                    get: { isVisible },
                    set: { _ in onToggle(column) }
                ))
                .disabled(isLastVisible)
            }
            Divider()
            Button("恢复默认列") { onResetLayout() }
        }
    }

    @ViewBuilder
    private func headerCell(_ column: UsageColumn, width: CGFloat) -> some View {
        HStack(spacing: 3) {
            if column.isTrailing { Spacer(minLength: 0) }
            sortButton(column)
            if let info = column.info { InfoTip(title: info.title, message: info.body) }
            if !column.isTrailing { Spacer(minLength: 0) }
        }
        .padding(.horizontal, 6)
        .frame(width: width)
        .frame(height: MIVUsageScreen.rowHeight)
        .overlay(alignment: .trailing) {
            ResizeHandle(
                onChanged: { dx in
                    let base = dragBase[column] ?? width
                    if dragBase[column] == nil { dragBase[column] = base }
                    onResize(column, max(column.minWidth, base + dx), false)
                },
                onEnded: { dx in
                    let base = dragBase.removeValue(forKey: column) ?? width
                    onResize(column, max(column.minWidth, base + dx), true)
                },
                onReset: { onResetWidth(column) }
            )
            .offset(x: 4)
        }
    }

    private func sortButton(_ column: UsageColumn) -> some View {
        Button { onSort(column) } label: {
            HStack(spacing: 3) {
                if column.isTrailing { Spacer(minLength: 0) }
                Text(column.title)
                    .lineLimit(1)
                if sort == column {
                    Image(systemName: ascending ? "chevron.up" : "chevron.down")
                        .font(.system(size: 8, weight: .bold))
                }
                if !column.isTrailing { Spacer(minLength: 0) }
            }
            .font(.omlxText(DesignTokens.FontSize.subheadline, weight: .semibold))
            .foregroundStyle(sort == column ? theme.text : theme.textSecondary)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .fixedSize()
    }
}

private struct ResizeHandle: View {
    let onChanged: (CGFloat) -> Void
    let onEnded: (CGFloat) -> Void
    let onReset: () -> Void

    @Environment(\.omlxTheme) private var theme
    @State private var hovering = false
    @State private var cursorPushed = false

    var body: some View {
        ZStack {
            Rectangle()
                .fill(hovering ? theme.accent : theme.separator)
                .frame(width: hovering ? 2 : 1, height: 14)
        }
        .frame(width: 9, height: MIVUsageScreen.rowHeight)
        .contentShape(Rectangle())
        .onHover { inside in
            hovering = inside
            if inside {
                if !cursorPushed {
                    NSCursor.resizeLeftRight.push()
                    cursorPushed = true
                }
            } else if cursorPushed {
                NSCursor.pop()
                cursorPushed = false
            }
        }
        .onDisappear {
            if cursorPushed {
                NSCursor.pop()
                cursorPushed = false
            }
        }
        .highPriorityGesture(
            DragGesture(minimumDistance: 1, coordinateSpace: .global)
                .onChanged { value in onChanged(value.translation.width) }
                .onEnded { value in onEnded(value.translation.width) }
        )
        .onTapGesture(count: 2) { onReset() }
        .help("拖动调整列宽 · 双击恢复默认")
    }
}

// MARK: - Row

struct UsageTableRow: View {
    let record: UsageRecord
    let layout: UsageTableLayout
    let striped: Bool
    let numberScale: String

    @Environment(\.omlxTheme) private var theme
    @State private var hovering = false

    private static let exactLocale = Locale(identifier: "en_US")

    private func n(_ v: Int) -> String {
        numberScale == NumberScale.exact.rawValue
            ? v.formatted(.number.locale(Self.exactLocale))
            : CountFormat.si(v)
    }

    var body: some View {
        HStack(spacing: 0) {
            ForEach(layout.visible) { column in
                cell(for: column)
                    .padding(.horizontal, 6)
                    .frame(width: layout.width(column), alignment: column.isTrailing ? .trailing : .leading)
            }
        }
        .padding(.horizontal, 8)
        .frame(height: MIVUsageScreen.rowHeight)
        .background(hovering ? theme.hoverBg : (striped ? theme.text.opacity(0.03) : .clear))
        .onHover { hovering = $0 }
        .help("\(record.model) · \(record.finish) · 总输入 \(n(record.prompt)) · 耗时 \(Self.formatMs(record.durationMs))")
    }

    @ViewBuilder
    private func cell(for column: UsageColumn) -> some View {
        switch column {
        case .time:
            Text(Self.timeFormatter.string(from: record.ts))
                .font(.omlxMono(DesignTokens.FontSize.callout))
                .foregroundStyle(theme.textSecondary)
                .lineLimit(1)
        case .client:
            HStack(spacing: 5) {
                Image(systemName: "key.fill").font(.system(size: 9)).foregroundStyle(theme.accent)
                Text(record.clientName).lineLimit(1).truncationMode(.tail)
            }
            .font(.omlxText(DesignTokens.FontSize.callout, weight: .medium))
            .foregroundStyle(theme.text)
        case .model:
            Text(record.model)
                .font(.omlxText(DesignTokens.FontSize.callout))
                .foregroundStyle(theme.textSecondary)
                .lineLimit(1)
                .truncationMode(.middle)
        case .harness:
            Text(record.harness)
                .font(.omlxText(DesignTokens.FontSize.callout))
                .foregroundStyle(theme.textSecondary)
                .lineLimit(1)
        case .newInput:
            mono(n(record.newInput))
        case .output:
            mono(n(record.output))
        case .cached:
            mono(n(record.cached), color: record.cached > 0 ? theme.greenDot : theme.textTertiary)
        case .totalInput:
            mono(n(record.prompt))
        case .speed:
            mono(record.speedCounted ? String(format: "%.1f t/s", record.decodeTps) : "—",
                 color: record.speedCounted ? theme.text : theme.textTertiary)
        case .ttft:
            mono(record.ttftMs > 0 ? Self.formatMs(record.ttftMs) : "—",
                 color: record.ttftMs > 0 ? theme.text : theme.textTertiary)
        case .duration:
            mono(record.durationMs > 0 ? Self.formatMs(record.durationMs) : "—",
                 color: record.durationMs > 0 ? theme.text : theme.textTertiary)
        case .finish:
            let (label, color) = finishDisplay(record.finish)
            Text(label)
                .font(.omlxText(DesignTokens.FontSize.callout))
                .foregroundStyle(color)
                .lineLimit(1)
        }
    }

    private func mono(_ text: String, color: Color? = nil) -> some View {
        Text(text)
            .font(.omlxMono(DesignTokens.FontSize.callout))
            .monospacedDigit()
            .foregroundStyle(color ?? theme.text)
            .lineLimit(1)
    }

    private func finishDisplay(_ raw: String) -> (String, Color) {
        switch raw {
        case "finished": return ("完成", theme.textSecondary)
        case "aborted": return ("中止", theme.amberDot)
        case "failed": return ("失败", theme.redDot)
        case "cancelled": return ("取消", theme.textTertiary)
        default: return (raw, theme.textSecondary)
        }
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

// MARK: - Column settings popover

struct UsageColumnSettings: View {
    @Binding var layout: UsageTableLayout
    @Environment(\.omlxTheme) private var theme

    var body: some View {
        let visibleCount = layout.visible.count
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("显示的列")
                    .font(.omlxText(DesignTokens.FontSize.body, weight: .semibold))
                    .foregroundStyle(theme.text)
                Spacer()
                Button("恢复默认") { layout = .default }
                    .buttonStyle(.omlx(.plain, size: .small))
                    .disabled(layout == .default)
            }
            .padding(.horizontal, 12)
            .padding(.top, 12)

            List {
                ForEach(layout.order) { column in
                    let isVisible = !layout.hidden.contains(column)
                    let isLastVisible = isVisible && visibleCount <= 1
                    HStack(spacing: 8) {
                        Image(systemName: "line.3.horizontal")
                            .font(.system(size: 11))
                            .foregroundStyle(theme.textTertiary)
                        Toggle(column.title, isOn: Binding(
                            get: { isVisible },
                            set: { on in
                                if on {
                                    layout.hidden.remove(column)
                                } else if visibleCount > 1 {
                                    layout.hidden.insert(column)
                                }
                            }
                        ))
                        .toggleStyle(.checkbox)
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .disabled(isLastVisible)
                        Spacer(minLength: 4)
                        Text("\(Int(layout.width(column)))")
                            .font(.omlxMono(DesignTokens.FontSize.caption))
                            .foregroundStyle(theme.textTertiary)
                            .monospacedDigit()
                    }
                    .frame(height: 22)
                    .listRowInsets(EdgeInsets(top: 2, leading: 10, bottom: 2, trailing: 10))
                    .listRowSeparator(.hidden)
                    .listRowBackground(Color.clear)
                }
                .onMove { from, to in
                    layout.order.move(fromOffsets: from, toOffset: to)
                }
            }
            .listStyle(.plain)
            .scrollContentBackground(.hidden)
            .frame(height: CGFloat(layout.order.count) * 28 + 8)

            Text("拖动表头右边缘调整列宽，双击边缘恢复默认宽度；右键表头可快速显示/隐藏列。")
                .font(.omlxText(DesignTokens.FontSize.caption))
                .foregroundStyle(theme.textTertiary)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.horizontal, 12)
                .padding(.bottom, 12)
        }
        .frame(width: 270)
    }
}

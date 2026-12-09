import Foundation

/// Time windows offered by the live charts on the Status page.
enum LiveWindow: String, CaseIterable, Identifiable {
    case m1, m10, m30, m60, h12

    var id: String { rawValue }
    static let storageKey = "status.liveWindow"

    var seconds: TimeInterval {
        switch self {
        case .m1: return 60
        case .m10: return 600
        case .m30: return 1800
        case .m60: return 3600
        case .h12: return 12 * 3600
        }
    }

    var label: String {
        switch self {
        case .m1: return "1分钟"
        case .m10: return "10分钟"
        case .m30: return "30分钟"
        case .m60: return "60分钟"
        case .h12: return "12小时"
        }
    }
}

/// One polling tick. Speeds are nil while the server is not running.
struct LiveSample: Equatable {
    var t: Date
    var prefill: Double?
    var decode: Double?
    var gpu: Double?      // 0...1
    var temp: Double?     // °C

    static func aggregate(_ samples: [LiveSample], at t: Date) -> LiveSample {
        func peak(_ kp: KeyPath<LiveSample, Double?>) -> Double? {
            samples.compactMap { $0[keyPath: kp] }.max()
        }
        func mean(_ kp: KeyPath<LiveSample, Double?>) -> Double? {
            let v = samples.compactMap { $0[keyPath: kp] }
            return v.isEmpty ? nil : v.reduce(0, +) / Double(v.count)
        }
        // Speeds keep the bucket peak so short bursts stay visible when zoomed out.
        return LiveSample(t: t, prefill: peak(\.prefill), decode: peak(\.decode),
                          gpu: mean(\.gpu), temp: mean(\.temp))
    }
}

/// In-memory history for the live charts: raw ticks for the last hour and
/// 10-second aggregates for the last 12 hours. Nothing is persisted.
final class LiveHistory {
    private(set) var raw: [LiveSample] = []
    private(set) var coarse: [LiveSample] = []
    private var pending: [LiveSample] = []
    private let coarseStep: TimeInterval = 10

    func append(_ sample: LiveSample) {
        raw.append(sample)
        let rawCutoff = sample.t.addingTimeInterval(-LiveWindow.m60.seconds - 5)
        if let first = raw.first, first.t < rawCutoff {
            let drop = raw.firstIndex { $0.t >= rawCutoff } ?? raw.count
            if drop > 120 || drop == raw.count { raw.removeFirst(drop) }
        }
        pending.append(sample)
        if let first = pending.first, sample.t.timeIntervalSince(first.t) >= coarseStep {
            coarse.append(LiveSample.aggregate(pending, at: first.t))
            pending.removeAll(keepingCapacity: true)
            let coarseCutoff = sample.t.addingTimeInterval(-LiveWindow.h12.seconds - 60)
            if let head = coarse.first, head.t < coarseCutoff {
                let drop = coarse.firstIndex { $0.t >= coarseCutoff } ?? coarse.count
                coarse.removeFirst(drop)
            }
        }
    }

    func reset() {
        raw.removeAll()
        coarse.removeAll()
        pending.removeAll()
    }

    var latest: LiveSample? { raw.last }

    /// Samples inside `window`, bucketed down to at most `maxPoints`.
    func series(_ window: LiveWindow, now: Date = Date(), maxPoints: Int = 240) -> [LiveSample] {
        let start = now.addingTimeInterval(-window.seconds)
        let source = window.seconds > LiveWindow.m60.seconds ? coarse + pending : raw
        let slice = source.filter { $0.t >= start }
        guard slice.count > maxPoints else { return slice }
        let step = window.seconds / Double(maxPoints)
        var out: [LiveSample] = []
        out.reserveCapacity(maxPoints + 1)
        var bucket: [LiveSample] = []
        var bucketIndex = -1
        for s in slice {
            let idx = Int(s.t.timeIntervalSince(start) / step)
            if idx != bucketIndex, !bucket.isEmpty {
                out.append(LiveSample.aggregate(bucket, at: bucket[0].t))
                bucket.removeAll(keepingCapacity: true)
            }
            bucketIndex = idx
            bucket.append(s)
        }
        if !bucket.isEmpty { out.append(LiveSample.aggregate(bucket, at: bucket[0].t)) }
        return out
    }
}

// Host-level stats behind the menubar's System Stats submenu. Everything
// here is public API only: Mach per-CPU tick counters (E/P cluster split
// via hw.perflevel sysctls), the IOKit accelerator performance dictionary
// for GPU utilization and in-use memory, vm_statistics64 for the memory
// breakdown, getloadavg, and kern.boottime. Power draw, core frequencies,
// and die temperature would need private frameworks and are intentionally
// out of scope; ProcessInfo's thermal state stands in for temperature.
//
// The sampler is polled by MenubarController only while the System Stats
// submenu is open — there is no background sampling cost. CPU usage comes
// from deltas of cumulative tick counters, so the first tick after a long
// gap still yields a valid average over that window.

import AppKit
import Darwin
import Darwin.Mach
import IOKit

/// The host metrics the menubar can surface, in display order.
enum SystemStatKind: String, CaseIterable, Hashable, Sendable {
    case cpu
    case gpu
    case memory

    var tag: String {
        switch self {
        case .cpu: return "CPU"
        case .gpu: return "GPU"
        case .memory: return "MEM"
        }
    }
}

struct SystemStatsSnapshot: Sendable {
    struct Memory: Sendable {
        var totalBytes: UInt64 = 0
        var wiredBytes: UInt64 = 0
        var activeBytes: UInt64 = 0
        var compressedBytes: UInt64 = 0
        /// Derived as total − (wired + active + compressed) so the four
        /// legend rows always sum to the machine total.
        var freeBytes: UInt64 = 0
        /// OS disk swap from `vm.swapusage` — kept strictly separate from physical UMA (`totalBytes`).
        var swapUsedBytes: UInt64 = 0
        var swapTotalBytes: UInt64 = 0
        var usedBytes: UInt64 { wiredBytes + activeBytes + compressedBytes }
        var usedFraction: Double {
            totalBytes > 0 ? Double(usedBytes) / Double(totalBytes) : 0
        }
    }

    struct Network: Sendable {
        /// Bytes per second; nil on the very first sample before a delta exists.
        var upBytesPerSec: Double?
        var downBytesPerSec: Double?
        /// Cumulative bytes since boot across counted interfaces.
        var totalSentBytes: UInt64 = 0
        var totalReceivedBytes: UInt64 = 0
    }

    /// Fractions 0...1; nil while a reading is unavailable.
    var eCoreUsage: Double?
    var pCoreUsage: Double?
    /// All-core average, for the single-bar CPU menubar item.
    var cpuTotalUsage: Double?
    var gpuUsage: Double?
    var gpuMemoryInUseBytes: UInt64?
    var memory = Memory()
    var network = Network()
    var loadAverages: [Double] = []
    var uptimeSeconds: TimeInterval = 0
    var thermalState: ProcessInfo.ThermalState = .nominal

    var eHistory: [Double] = []
    var pHistory: [Double] = []
    var gpuHistory: [Double] = []
    var netUpHistory: [Double] = []
    var netDownHistory: [Double] = []
}

@MainActor
final class SystemStatsSampler {

    struct CPUTicks: Equatable, Sendable {
        var busy: UInt64
        var total: UInt64
    }

    struct NetworkBytes: Equatable, Sendable {
        var rxBytes: UInt64
        var txBytes: UInt64
    }

    private var previousTicks: [CPUTicks]?
    private var previousNetworkCounters: [String: NetworkBytes]?
    private var previousNetworkTimestamp: TimeInterval?
    private var eHistory: [Double] = []
    private var pHistory: [Double] = []
    private var gpuHistory: [Double] = []
    private var netUpHistory: [Double] = []
    private var netDownHistory: [Double] = []
    private let eCoreCount = SystemStatsSampler.readECoreCount()

    func sample() -> SystemStatsSnapshot {
        var snapshot = SystemStatsSnapshot()

        if let ticks = Self.readCPUTicks() {
            if let previous = previousTicks,
               let usage = Self.clusterUsage(
                   previous: previous, current: ticks, eCoreCount: eCoreCount
               ) {
                snapshot.eCoreUsage = usage.e
                snapshot.pCoreUsage = usage.p
                snapshot.cpuTotalUsage = usage.total
                MenubarMetricsStore.append(&eHistory, usage.e)
                MenubarMetricsStore.append(&pHistory, usage.p)
            }
            previousTicks = ticks
        }

        if let gpu = Self.readGPUStatistics() {
            snapshot.gpuUsage = gpu.usage
            snapshot.gpuMemoryInUseBytes = gpu.memoryInUseBytes
            if let usage = gpu.usage {
                MenubarMetricsStore.append(&gpuHistory, usage)
            }
        }

        snapshot.memory = Self.readMemory()

        let now = ProcessInfo.processInfo.systemUptime
        let netCounters = Self.readNetworkCounters()
        snapshot.network.totalReceivedBytes = netCounters.values.reduce(0) { $0 &+ $1.rxBytes }
        snapshot.network.totalSentBytes = netCounters.values.reduce(0) { $0 &+ $1.txBytes }
        if let prevNet = previousNetworkCounters, let prevTime = previousNetworkTimestamp,
           let rates = Self.networkThroughput(previous: prevNet, current: netCounters, elapsed: now - prevTime) {
            snapshot.network.downBytesPerSec = rates.downBytesPerSec
            snapshot.network.upBytesPerSec = rates.upBytesPerSec
            MenubarMetricsStore.append(&netUpHistory, rates.upBytesPerSec)
            MenubarMetricsStore.append(&netDownHistory, rates.downBytesPerSec)
        }
        previousNetworkCounters = netCounters
        previousNetworkTimestamp = now

        var loads = [Double](repeating: 0, count: 3)
        if getloadavg(&loads, 3) == 3 {
            snapshot.loadAverages = loads
        }
        snapshot.uptimeSeconds = Self.readUptime()
        snapshot.thermalState = ProcessInfo.processInfo.thermalState

        snapshot.eHistory = eHistory
        snapshot.pHistory = pHistory
        snapshot.gpuHistory = gpuHistory
        snapshot.netUpHistory = netUpHistory
        snapshot.netDownHistory = netDownHistory
        return snapshot
    }

    // MARK: - CPU

    /// Logical-CPU count of the efficiency cluster. Apple Silicon enumerates
    /// the E cluster first in Mach's per-CPU arrays; `hw.perflevel1` is the
    /// efficiency level whenever two performance levels exist. 0 (Intel or
    /// unknown) makes every core count as P.
    nonisolated private static func readECoreCount() -> Int {
        var levels: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname("hw.nperflevels", &levels, &size, nil, 0) == 0,
              levels >= 2
        else {
            return 0
        }
        var count: Int32 = 0
        size = MemoryLayout<Int32>.size
        guard sysctlbyname("hw.perflevel1.logicalcpu", &count, &size, nil, 0) == 0 else {
            return 0
        }
        return Int(count)
    }

    /// Cumulative busy/total ticks per logical CPU, in kernel enumeration
    /// order (E cluster first on Apple Silicon).
    nonisolated private static func readCPUTicks() -> [CPUTicks]? {
        var cpuCount: natural_t = 0
        var info: processor_info_array_t?
        var infoCount: mach_msg_type_number_t = 0
        let result = host_processor_info(
            mach_host_self(),
            PROCESSOR_CPU_LOAD_INFO,
            &cpuCount,
            &info,
            &infoCount
        )
        guard result == KERN_SUCCESS, let info else { return nil }
        defer {
            vm_deallocate(
                mach_task_self_,
                vm_address_t(bitPattern: info),
                vm_size_t(infoCount) * vm_size_t(MemoryLayout<integer_t>.stride)
            )
        }

        let stride = Int(CPU_STATE_MAX)
        var ticks: [CPUTicks] = []
        ticks.reserveCapacity(Int(cpuCount))
        for cpu in 0..<Int(cpuCount) {
            let base = cpu * stride
            let user = UInt64(UInt32(bitPattern: info[base + Int(CPU_STATE_USER)]))
            let system = UInt64(UInt32(bitPattern: info[base + Int(CPU_STATE_SYSTEM)]))
            let nice = UInt64(UInt32(bitPattern: info[base + Int(CPU_STATE_NICE)]))
            let idle = UInt64(UInt32(bitPattern: info[base + Int(CPU_STATE_IDLE)]))
            let busy = user &+ system &+ nice
            ticks.append(CPUTicks(busy: busy, total: busy &+ idle))
        }
        return ticks
    }

    /// Average busy fraction per cluster between two tick readings. The
    /// counters are 32-bit in the kernel and wrap; a wrapped or shrunk
    /// counter invalidates that CPU's delta, and a reading with no usable
    /// delta at all yields nil. Exposed for unit tests.
    nonisolated static func clusterUsage(
        previous: [CPUTicks],
        current: [CPUTicks],
        eCoreCount: Int
    ) -> (e: Double, p: Double, total: Double)? {
        guard previous.count == current.count, !current.isEmpty else {
            return nil
        }
        var eBusy = 0.0, eTotal = 0.0
        var pBusy = 0.0, pTotal = 0.0
        for index in current.indices {
            let prev = previous[index]
            let cur = current[index]
            guard cur.total > prev.total, cur.busy >= prev.busy else { continue }
            let busy = Double(cur.busy - prev.busy)
            let total = Double(cur.total - prev.total)
            if index < eCoreCount {
                eBusy += busy
                eTotal += total
            } else {
                pBusy += busy
                pTotal += total
            }
        }
        let allBusy = eBusy + pBusy
        let allTotal = eTotal + pTotal
        guard allTotal > 0 else { return nil }
        return (
            e: eTotal > 0 ? min(1, eBusy / eTotal) : 0,
            p: pTotal > 0 ? min(1, pBusy / pTotal) : 0,
            total: min(1, allBusy / allTotal)
        )
    }

    // MARK: - GPU

    /// Reads the accelerator's PerformanceStatistics dictionary (public
    /// IOKit registry, no entitlements). Apple Silicon exposes one AGX
    /// service conforming to IOAccelerator with "Device Utilization %" and
    /// "In use system memory".
    nonisolated private static func readGPUStatistics()
        -> (usage: Double?, memoryInUseBytes: UInt64?)?
    {
        var iterator: io_iterator_t = 0
        guard IOServiceGetMatchingServices(
            kIOMainPortDefault,
            IOServiceMatching("IOAccelerator"),
            &iterator
        ) == KERN_SUCCESS else {
            return nil
        }
        defer { IOObjectRelease(iterator) }

        while true {
            let service = IOIteratorNext(iterator)
            guard service != 0 else { break }
            defer { IOObjectRelease(service) }

            var propertiesRef: Unmanaged<CFMutableDictionary>?
            guard IORegistryEntryCreateCFProperties(
                service, &propertiesRef, kCFAllocatorDefault, 0
            ) == KERN_SUCCESS,
                let properties = propertiesRef?.takeRetainedValue() as? [String: Any],
                let statistics = properties["PerformanceStatistics"] as? [String: Any]
            else {
                continue
            }

            let usage = (statistics["Device Utilization %"] as? NSNumber)
                .map { min(1, max(0, $0.doubleValue / 100)) }
            let memory = (statistics["In use system memory"] as? NSNumber)
                .map { UInt64(truncating: $0) }
            if usage != nil || memory != nil {
                return (usage: usage, memoryInUseBytes: memory)
            }
        }
        return nil
    }

    // MARK: - Memory

    nonisolated private static func readSwapUsage() -> (used: UInt64, total: UInt64) {
        var swap = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        guard sysctlbyname("vm.swapusage", &swap, &size, nil, 0) == 0 else {
            return (0, 0)
        }
        return (used: swap.xsu_used, total: swap.xsu_total)
    }

    nonisolated private static func readMemory() -> SystemStatsSnapshot.Memory {
        var memory = SystemStatsSnapshot.Memory()
        memory.totalBytes = ProcessInfo.processInfo.physicalMemory
        let swap = readSwapUsage()
        memory.swapUsedBytes = swap.used
        memory.swapTotalBytes = swap.total

        var size = mach_msg_type_number_t(
            MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride
        )
        var stats = vm_statistics64_data_t()
        let result = withUnsafeMutablePointer(to: &stats) { ptr -> kern_return_t in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(size)) { rebound in
                host_statistics64(mach_host_self(), HOST_VM_INFO64, rebound, &size)
            }
        }
        var pageSize: vm_size_t = 0
        guard result == KERN_SUCCESS,
              host_page_size(mach_host_self(), &pageSize) == KERN_SUCCESS
        else {
            return memory
        }

        let page = UInt64(pageSize)
        memory.wiredBytes = UInt64(stats.wire_count) * page
        memory.activeBytes = UInt64(stats.active_count) * page
        memory.compressedBytes = UInt64(stats.compressor_page_count) * page
        memory.freeBytes = memory.totalBytes > memory.usedBytes
            ? memory.totalBytes - memory.usedBytes
            : 0
        return memory
    }

    // MARK: - Network

    /// Accepts active physical Ethernet/Wi-Fi/USB (`en*`), Thunderbolt Bridge
    /// (`bridge*`), and cellular (`pdp_ip*`) interfaces while excluding loopback,
    /// VPN tunnels (`utun*`, `ipsec*`, `ppp*`), and Apple internal links.
    nonisolated static func isCountedNetworkInterface(name: String, flags: Int32) -> Bool {
        guard (flags & IFF_UP) != 0, (flags & IFF_LOOPBACK) == 0 else {
            return false
        }
        return name.hasPrefix("en") || name.hasPrefix("bridge") || name.hasPrefix("pdp_ip")
    }

    /// Reads 64-bit interface byte counters via `NET_RT_IFLIST2` (public BSD sysctl).
    nonisolated private static func readNetworkCounters() -> [String: NetworkBytes] {
        var mib: [Int32] = [CTL_NET, PF_ROUTE, 0, 0, NET_RT_IFLIST2, 0]
        var length = 0
        guard sysctl(&mib, UInt32(mib.count), nil, &length, nil, 0) == 0, length > 0 else {
            return [:]
        }
        var buffer = [UInt8](repeating: 0, count: length)
        guard sysctl(&mib, UInt32(mib.count), &buffer, &length, nil, 0) == 0, length > 0 else {
            return [:]
        }

        var counters: [String: NetworkBytes] = [:]
        var nameBuf = [CChar](repeating: 0, count: Int(IFNAMSIZ))
        buffer.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var offset = 0
            let headerSize = MemoryLayout<if_msghdr>.size
            let header2Size = MemoryLayout<if_msghdr2>.size
            while offset + headerSize <= length {
                let ifm = base.advanced(by: offset).loadUnaligned(as: if_msghdr.self)
                let msgLen = Int(ifm.ifm_msglen)
                guard msgLen > 0, offset + msgLen <= length else { break }
                if Int32(ifm.ifm_type) == RTM_IFINFO2, offset + header2Size <= length {
                    let ifm2 = base.advanced(by: offset).loadUnaligned(as: if_msghdr2.self)
                    nameBuf.withUnsafeMutableBufferPointer { buf in
                        guard let ptr = buf.baseAddress else { return }
                        ptr.initialize(repeating: 0, count: buf.count)
                        if if_indextoname(UInt32(ifm2.ifm_index), ptr) != nil {
                            let name = String(cString: ptr)
                            if isCountedNetworkInterface(name: name, flags: ifm2.ifm_flags) {
                                let rx = ifm2.ifm_data.ifi_ibytes
                                let tx = ifm2.ifm_data.ifi_obytes
                                if var existing = counters[name] {
                                    existing.rxBytes &+= rx
                                    existing.txBytes &+= tx
                                    counters[name] = existing
                                } else {
                                    counters[name] = NetworkBytes(rxBytes: rx, txBytes: tx)
                                }
                            }
                        }
                    }
                }
                offset += msgLen
            }
        }
        return counters
    }

    /// Computes aggregate download/upload bytes-per-second across interfaces
    /// present in both snapshots. Interfaces whose counters reset or dropped
    /// contribute 0 rather than underflowing.
    nonisolated static func networkThroughput(
        previous: [String: NetworkBytes],
        current: [String: NetworkBytes],
        elapsed: TimeInterval
    ) -> (downBytesPerSec: Double, upBytesPerSec: Double)? {
        guard elapsed > 0.05, !previous.isEmpty, !current.isEmpty else {
            return nil
        }
        var deltaRx: UInt64 = 0
        var deltaTx: UInt64 = 0
        for (iface, cur) in current {
            guard let prev = previous[iface] else { continue }
            if cur.rxBytes >= prev.rxBytes { deltaRx &+= cur.rxBytes - prev.rxBytes }
            if cur.txBytes >= prev.txBytes { deltaTx &+= cur.txBytes - prev.txBytes }
        }
        return (
            downBytesPerSec: Double(deltaRx) / elapsed,
            upBytesPerSec: Double(deltaTx) / elapsed
        )
    }

    // MARK: - Misc readings

    /// Wall-clock uptime from kern.boottime (ProcessInfo.systemUptime stops
    /// while the machine sleeps, which reads oddly next to `uptime`).
    nonisolated private static func readUptime() -> TimeInterval {
        var boottime = timeval()
        var size = MemoryLayout<timeval>.size
        guard sysctlbyname("kern.boottime", &boottime, &size, nil, 0) == 0,
              boottime.tv_sec > 0
        else {
            return ProcessInfo.processInfo.systemUptime
        }
        let booted = TimeInterval(boottime.tv_sec)
        return max(0, Date().timeIntervalSince1970 - booted)
    }

    // MARK: - Formatting (pure, unit-tested)

    /// "8d 18h" / "5h 12m" / "42m"
    nonisolated static func formatUptime(_ seconds: TimeInterval) -> String {
        let minutes = Int(seconds) / 60
        let hours = minutes / 60
        let days = hours / 24
        if days >= 1 {
            return "\(days)d \(hours % 24)h"
        }
        if hours >= 1 {
            return "\(hours)h \(minutes % 60)m"
        }
        return "\(max(0, minutes))m"
    }

    /// "3.50 · 2.67 · 2.33"
    nonisolated static func formatLoadAverages(_ loads: [Double]) -> String {
        guard !loads.isEmpty else { return "–" }
        return loads.map { String(format: "%.2f", $0) }.joined(separator: " · ")
    }

    /// "237.29 GB" / "730 MB" — binary 1024-based memory formatting matching
    /// macOS Activity Monitor and About This Mac (1 GB = 1,073,741,824 bytes).
    nonisolated static func formatBytes(_ bytes: UInt64) -> String {
        let gib = Double(bytes) / 1_073_741_824.0
        if gib >= 1 {
            return String(format: "%.2f GB", gib)
        }
        let mib = Double(bytes) / 1_048_576.0
        if bytes == 0 || mib >= 1 {
            return String(format: "%.0f MB", mib)
        }
        return String(format: "%.0f KB", Double(bytes) / 1024.0)
    }

    /// Physical RAM total label: exact whole GiB prints without decimals ("256 GB").
    nonisolated static func formatTotalBytes(_ bytes: UInt64) -> String {
        guard bytes > 0 else { return "—" }
        let oneGiB: UInt64 = 1_073_741_824
        if bytes % oneGiB == 0 {
            return "\(bytes / oneGiB) GB"
        }
        return formatBytes(bytes)
    }
}

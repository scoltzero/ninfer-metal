import Foundation
import IOKit

/// SoC die temperature via the IOHID temperature sensors (the same source
/// Activity-Monitor-style tools use). The IOHIDEventSystemClient entry points
/// live in IOKit but are not in the public headers, so they are resolved at
/// runtime; if any is missing the reader simply returns nil.
final class TemperatureSensor {
    private typealias CreateFn = @convention(c) (CFAllocator?) -> Unmanaged<AnyObject>?
    private typealias SetMatchingFn = @convention(c) (AnyObject, CFDictionary) -> Int32
    private typealias CopyServicesFn = @convention(c) (AnyObject) -> Unmanaged<CFArray>?
    private typealias CopyEventFn = @convention(c) (AnyObject, Int64, Int32, Int64) -> Unmanaged<AnyObject>?
    private typealias CopyPropertyFn = @convention(c) (AnyObject, CFString) -> Unmanaged<AnyObject>?
    private typealias FloatValueFn = @convention(c) (AnyObject, Int32) -> Double

    private static let temperatureEvent: Int64 = 15                 // kIOHIDEventTypeTemperature
    private static let temperatureField: Int32 = 15 << 16           // IOHIDEventFieldBase(type)

    private var client: AnyObject?
    private var sensors: [AnyObject] = []
    private var copyEvent: CopyEventFn?
    private var floatValue: FloatValueFn?

    init() {
        guard let handle = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_LAZY),
              let create = dlsym(handle, "IOHIDEventSystemClientCreate"),
              let setMatching = dlsym(handle, "IOHIDEventSystemClientSetMatching"),
              let copyServices = dlsym(handle, "IOHIDEventSystemClientCopyServices"),
              let copyEventSym = dlsym(handle, "IOHIDServiceClientCopyEvent"),
              let copyProperty = dlsym(handle, "IOHIDServiceClientCopyProperty"),
              let floatSym = dlsym(handle, "IOHIDEventGetFloatValue")
        else { return }
        copyEvent = unsafeBitCast(copyEventSym, to: CopyEventFn.self)
        floatValue = unsafeBitCast(floatSym, to: FloatValueFn.self)
        guard let c = unsafeBitCast(create, to: CreateFn.self)(kCFAllocatorDefault)?.takeRetainedValue() else { return }
        client = c
        // Apple vendor page 0xff00, usage 5 = temperature sensors.
        let matching = ["PrimaryUsagePage": 0xff00, "PrimaryUsage": 5] as CFDictionary
        _ = unsafeBitCast(setMatching, to: SetMatchingFn.self)(c, matching)
        guard let services = unsafeBitCast(copyServices, to: CopyServicesFn.self)(c)?.takeRetainedValue() as? [AnyObject] else { return }
        let product = unsafeBitCast(copyProperty, to: CopyPropertyFn.self)
        let all = services.map { svc -> (AnyObject, String) in
            let name = product(svc, "Product" as CFString)?.takeRetainedValue() as? String ?? ""
            return (svc, name)
        }
        // Prefer die sensors ("PMU tdie*"); fall back to every SoC/PMU sensor.
        let die = all.filter { $0.1.lowercased().contains("tdie") }
        let soc = all.filter { $0.1.hasPrefix("PMU") || $0.1.lowercased().contains("soc") }
        sensors = (die.isEmpty ? soc : die).map(\.0)
    }

    var isAvailable: Bool { !sensors.isEmpty }

    /// Hottest die sensor in °C, or nil when unavailable.
    func read() -> Double? {
        guard let copyEvent, let floatValue, !sensors.isEmpty else { return nil }
        var hottest: Double?
        for svc in sensors {
            guard let event = copyEvent(svc, Self.temperatureEvent, 0, 0)?.takeRetainedValue() else { continue }
            let value = floatValue(event, Self.temperatureField)
            guard value.isFinite, value > 0, value < 150 else { continue }
            hottest = max(hottest ?? value, value)
        }
        return hottest
    }
}

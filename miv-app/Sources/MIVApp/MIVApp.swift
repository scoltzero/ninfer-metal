import AppKit
import SwiftUI

@main
enum MIVEntryPoint {
    static func main() {
        _ = MIVUpdateInstaller.runWorkerIfRequested(arguments: CommandLine.arguments)
        MIVSwiftUIApp.main()
    }
}

struct MIVSwiftUIApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate

    var body: some Scene {
        // Empty title string keeps the unified toolbar zone free of a duplicate
        // "MIV" label (1:1 oMLX 0.8.4) while letting macOS 26/27 separate the
        // floating Liquid Glass sidebar column and align detail toolbar items cleanly.
        Window("", id: "main") {
            MIVMainWindowRoot(appDelegate: appDelegate)
        }
        .defaultSize(width: 960, height: 640)
        .windowResizability(.contentMinSize)
        .commands {
            CommandGroup(replacing: .appInfo) {
                Button("关于 MIV") { appDelegate.showAbout() }
            }
        }
    }
}

private struct MIVMainWindowRoot: View {
    let appDelegate: AppDelegate
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        AppView(service: appDelegate.service, navigation: appDelegate.navigation)
            .environmentObject(appDelegate.activity)
            .environmentObject(appDelegate.ledger)
            .frame(minWidth: 720, minHeight: 500)
            .onAppear {
                appDelegate.openMainWindow = { openWindow(id: "main") }
                appDelegate.configureMainWindowIfPresent()
            }
            .task {
                appDelegate.openMainWindow = { openWindow(id: "main") }
                appDelegate.configureMainWindowIfPresent()
            }
    }
}

// The oMLX shell keeps one window and runs its service from the menu bar
// after the window closes. Both entry points share the same CoreService.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate, NSMenuDelegate {
    let service = CoreService()
    let navigation = NavigationState()
    var openMainWindow: (() -> Void)?
    private var fallbackWindow: NSWindow?
    var window: NSWindow? { mainAppWindow() ?? fallbackWindow }
    private(set) var statusItem: NSStatusItem?
    private var polling: Task<Void, Never>?
    private var didCleanUpOnTermination = false
    let activity = DashboardActivity()
    let ledger = UsageLedger()
    private let systemItems = SystemMenubarItemsController()
    private lazy var metricItems = MenubarMetricItemsController(store: activity.graph,
        openAppearanceSettings: { [weak self] in self?.navigate(.appearance) },
        openDashboard: { [weak self] in self?.openWeb() })
    static let restoreIconRequestNotification = Notification.Name("MIVRestoreMenuIcon")

    private var isRunningUnitTests: Bool {
        NSClassFromString("XCTestCase") != nil
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        installWindowObservers()
        if isRunningUnitTests {
            NSApp.mainMenu = makeMainMenu()
        }
        installStatusItem()
        NotificationCenter.default.addObserver(self, selector: #selector(restoreStatusItem), name: Self.restoreIconRequestNotification, object: nil)
        NotificationCenter.default.addObserver(self, selector: #selector(preferencesChanged), name: UserDefaults.didChangeNotification, object: nil)
        metricItems.willShowPopover = { [weak self] in self?.systemItems.closeAllPopovers() }
        systemItems.willShowPopover = { [weak self] in self?.metricItems.closeAllPopovers() }
        if isRunningUnitTests {
            showWindow()
        } else {
            NSApp.setActivationPolicy(.regular)
            configureMainWindowIfPresent()
        }
        MIVUpdateController.shared.bootstrap()
        if MIVManagement.settings.autoStart && service.settings.mode == .managed {
            do { try service.start() } catch { navigation.notice = error.localizedDescription }
        }
        Task { await service.refreshModelLibrary() }
        polling = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                await service.refresh()
                activity.sample(service: service)
                await ledger.poll(service: service)
                metricItems.sync()
                systemItems.apply(activity.system)
                let hasActivePrefill = (service.health?.models ?? []).contains { model in
                    (model.clients ?? []).contains { ($0.prefillActive ?? 0) > 0 }
                }
                let interval = hasActivePrefill
                    ? min(0.5, MenubarMetricPrefs.refreshInterval)
                    : MenubarMetricPrefs.refreshInterval
                try? await Task.sleep(for: .seconds(interval))
            }
        }
    }

    private func installWindowObservers() {
        let center = NotificationCenter.default
        center.addObserver(self, selector: #selector(windowDidBecomeMainNotification(_:)),
                           name: NSWindow.didBecomeMainNotification, object: nil)
        center.addObserver(self, selector: #selector(windowWillCloseNotification(_:)),
                           name: NSWindow.willCloseNotification, object: nil)
    }

    @objc private func windowDidBecomeMainNotification(_ notif: Notification) {
        guard let win = notif.object as? NSWindow, isAppOwnedWindow(win) else { return }
        if win.identifier?.rawValue.contains("main") == true || win === fallbackWindow {
            win.titleVisibility = .hidden
            win.collectionBehavior.insert(.fullScreenPrimary)
        }
        if NSApp.activationPolicy() != .regular {
            NSApp.setActivationPolicy(.regular)
        }
    }

    @objc private func windowWillCloseNotification(_ notif: Notification) {
        guard let win = notif.object as? NSWindow, isAppOwnedWindow(win) else { return }
        DispatchQueue.main.async {
            let stillVisible = NSApp.windows.contains { other in
                other !== win && other.isVisible && self.isAppOwnedWindow(other)
            }
            if !stillVisible, !MenubarMetricPrefs.showDockIcon {
                NSApp.setActivationPolicy(.accessory)
            }
        }
    }

    private func isAppOwnedWindow(_ win: NSWindow) -> Bool {
        guard win.styleMask.contains(.titled) else { return false }
        guard !win.isExcludedFromWindowsMenu else { return false }
        return true
    }

    private func mainAppWindow() -> NSWindow? {
        NSApp.windows.first { $0.identifier?.rawValue.contains("main") == true }
            ?? NSApp.windows.first { isAppOwnedWindow($0) }
    }

    func configureMainWindowIfPresent() {
        guard let main = mainAppWindow() else { return }
        main.titleVisibility = .hidden
        main.collectionBehavior.insert(.fullScreenPrimary)
    }

    @objc private func preferencesChanged() {
        metricItems.sync()
        systemItems.sync()
        let hasVisibleWindow = NSApp.windows.contains { $0.isVisible && isAppOwnedWindow($0) }
        if !hasVisibleWindow {
            NSApp.setActivationPolicy(MenubarMetricPrefs.showDockIcon ? .regular : .accessory)
        }
    }

    @objc private func restoreStatusItem() {
        if let item = statusItem { NSStatusBar.system.removeStatusItem(item) }
        installStatusItem()
        metricItems.rebuild()
        systemItems.rebuild()
    }

    private func installStatusItem() {
        let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        let image = Bundle.main.url(forResource: "MenuIconTemplate", withExtension: "png")
            .flatMap { NSImage(contentsOf: $0) }
            ?? NSImage(systemSymbolName: "cpu", accessibilityDescription: "MIV")
        image?.size = NSSize(width: 18, height: 18)
        image?.isTemplate = true
        item.autosaveName = "miv.main"
        item.isVisible = true
        item.button?.image = image
        item.button?.setAccessibilityLabel("MIV")
        item.button?.toolTip = "MIV"
        let menu = NSMenu()
        menu.delegate = self
        menuNeedsUpdate(menu)
        item.menu = menu
        statusItem = item

    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
        showWindow()
        return true
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }

    func applicationWillTerminate(_ notification: Notification) {
        performTerminationCleanupIfNeeded()
    }

    @MainActor func performTerminationCleanupIfNeeded() {
        guard !didCleanUpOnTermination else { return }
        didCleanUpOnTermination = true
        ledger.saveIfNeeded(force: true)
        polling?.cancel()
        NotificationCenter.default.removeObserver(self)
        activity.save()
        BenchmarkQueue.shared.shutdown()
        service.shutdown()
    }

    @objc func showWindow() {
        if isRunningUnitTests {
            if fallbackWindow == nil {
                let frame = NSRect(x: 0, y: 0, width: 960, height: 640)
                let main = NSWindow(
                    contentRect: frame,
                    styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                    backing: .buffered,
                    defer: false
                )
                main.identifier = .init("MIVMain")
                main.title = ""
                main.titleVisibility = .hidden
                main.toolbarStyle = .unified
                main.isReleasedWhenClosed = false
                main.collectionBehavior.insert(.fullScreenPrimary)
                main.contentMinSize = .init(width: 720, height: 500)
                let content = NSHostingView(rootView: AppView(service: service, navigation: navigation).environmentObject(activity).environmentObject(ledger))
                content.sizingOptions = []
                main.contentView = content
                main.center()
                main.setFrameAutosaveName("MIVMainWindow")
                main.delegate = self
                fallbackWindow = main
            }
            NSApp.setActivationPolicy(.regular)
            if fallbackWindow?.isMiniaturized == true { fallbackWindow?.deminiaturize(nil) }
            fallbackWindow?.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            return
        }

        if NSApp.activationPolicy() != .regular {
            NSApp.setActivationPolicy(.regular)
        }
        NSApp.activate(ignoringOtherApps: true)
        if let main = mainAppWindow() {
            main.titleVisibility = .hidden
            if main.isMiniaturized { main.deminiaturize(nil) }
            if main.isVisible {
                main.makeKeyAndOrderFront(nil)
                return
            }
            if let openMainWindow {
                openMainWindow()
                DispatchQueue.main.async { [weak self] in
                    self?.configureMainWindowIfPresent()
                }
                return
            }
            main.makeKeyAndOrderFront(nil)
            return
        }
        openMainWindow?()
        DispatchQueue.main.async { [weak self] in
            self?.configureMainWindowIfPresent()
        }
    }

    func windowWillClose(_ notification: Notification) {
        if !MenubarMetricPrefs.showDockIcon {
            NSApp.setActivationPolicy(.accessory)
        }
    }

    @objc private func openSection(_ sender: NSMenuItem) {
        guard let name = sender.representedObject as? String, let page = AppSection(rawValue: name) else { return }
        navigate(page)
    }

    private func navigate(_ page: AppSection) {
        navigation.section = page
        showWindow()
    }

    @objc private func openWeb() {
        guard let url = service.browserURL else { return }
        NSWorkspace.shared.open(url)
    }

    @objc private func toggleService() {
        if service.isRunning {
            service.stop()
        } else {
            do { try service.start() }
            catch {
                navigation.section = .server
                navigation.notice = error.localizedDescription
                showWindow()
            }
        }
    }

    @objc private func restart() {
        Task {
            do { try await service.restartManaged() }
            catch { navigation.notice = error.localizedDescription; navigate(.server) }
        }
    }

    @objc private func openChat() { if let url = service.chatURL { NSWorkspace.shared.open(url) } }
    @objc private func openReleases() { NSWorkspace.shared.open(MIVAboutScreen.repository.appendingPathComponent("releases")) }
    @objc func showAbout() { navigate(.about) }
    @objc private func showModel(_ sender: NSMenuItem) {
        navigate(.models)
        guard let id = sender.representedObject as? String else { return }
        Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(100))
            NotificationCenter.default.post(name: .init("MIVShowModel"), object: id)
        }
    }
    @objc private func toggleModel(_ sender: NSMenuItem) {
        guard let id = sender.representedObject as? String, let model = service.libraryRows.first(where: { $0.id == id }) else { return }
        let loaded = Set((service.health?.models ?? []).map(\.id))
        let isLoaded = loaded.contains(model.apiID)
        Task {
            do { try await service.setModelLoaded(model, loaded: !isLoaded) }
            catch { navigation.notice = error.localizedDescription; navigate(.models) }
        }
    }

    func menuNeedsUpdate(_ menu: NSMenu) {
        menu.removeAllItems()
        menu.autoenablesItems = false
        func line(_ title: String, in menu: NSMenu) { menu.addItem(withTitle: title, action: nil, keyEquivalent: "").isEnabled = false }
        func item(_ title: String, _ symbol: String, _ action: Selector?, enabled: Bool = true, in target: NSMenu? = nil) -> NSMenuItem {
            let row = (target ?? menu).addItem(withTitle: title, action: action, keyEquivalent: "")
            row.target = self
            row.image = NSImage(systemSymbolName: symbol, accessibilityDescription: nil)
            row.isEnabled = enabled
            return row
        }
        func submenu(_ title: String, _ symbol: String) -> NSMenu {
            let child = NSMenu()
            child.autoenablesItems = false
            item(title, symbol, nil).submenu = child
            return child
        }

        line("服务器：" + service.statusText, in: menu)
        menu.addItem(.separator())
        if service.settings.mode == .managed {
            if service.isRunning {
                _ = item("重启服务器", "arrow.clockwise.circle", #selector(restart), enabled: !service.isStopping)
                _ = item("停止服务器", "stop.circle", #selector(toggleService), enabled: !service.isStopping)
            } else {
                _ = item("启动服务器", "play.circle", #selector(toggleService))
            }
        }
        let models = submenu("模型", "shippingbox")
        let loaded = Set((service.health?.models ?? []).map(\.id))
        let library = service.settings.mode == .managed ? service.partitionedLibraryRows().mainModels : []
        let visible = library.filter { model in
            MenubarMetricPrefs.modelLibraryScope == .all || model.favorite || loaded.contains(model.apiID)
        }
        var represented = Set<String>()
        for model in visible {
            let apiID = model.apiID
            represented.insert(apiID)
            let row = item(model.title, model.favorite ? "star.fill" : "cube", nil, in: models)
            row.state = loaded.contains(apiID) ? .on : .off
            let detail = NSMenu()
            detail.autoenablesItems = false
            row.submenu = detail
            let transition = service.transition(for: apiID)
            let toggleTitle: String = {
                if let transition, transition.isLoading { return "加载中…" }
                if let transition, transition.isUnloading { return "卸载中…" }
                return loaded.contains(apiID) ? "卸载" : "加载"
            }()
            item(toggleTitle, "power", #selector(toggleModel(_:)),
                 enabled: transition == nil && !service.isChangingModels && !service.isStopping,
                 in: detail).representedObject = model.id
            item("模型设置…", "slider.horizontal.3", #selector(showModel(_:)), in: detail).representedObject = model.id
        }
        for id in loaded.subtracting(represented).sorted() { line(id, in: models) }
        if models.items.isEmpty { line("暂无可用模型", in: models) }
        models.addItem(.separator())
        let all = add("管理模型…", to: models, action: #selector(openSection(_:)))
        all.representedObject = AppSection.models.rawValue

        menu.addItem(.separator())
        let system = submenu("系统统计", "cpu")
        let host = NSHostingView(rootView: SystemStatsPanelStack(kinds: [.cpu, .gpu, .memory], snapshot: activity.system,
                                        refreshInterval: MenubarMetricPrefs.refreshInterval).omlxThemed())
        host.setFrameSize(host.fittingSize)
        let panel = NSMenuItem()
        panel.view = host
        system.addItem(panel)
        let stats = submenu("服务统计", "chart.bar")
        line("本次核心运行", in: stats)
        line("预填充 Tokens   " + CountFormat.compact(Int(exactly: activity.served.prompt)), in: stats)
        line("生成 Tokens   " + CountFormat.compact(Int(exactly: activity.served.output)), in: stats)
        line("缓存 Tokens   " + CountFormat.compact(Int(exactly: activity.served.cached)), in: stats)
        if let rate = activity.sessionLast?.generationTps { line("最近输出   " + displayRate(rate), in: stats) }
        if let allRate = activity.lifetime.rates?.generationTps { line("累计速度   " + displayRate(allRate), in: stats) }
        stats.addItem(.separator())
        line("本机累计观测", in: stats)
        line("请求   " + CountFormat.compact(Int(exactly: activity.lifetime.usage.requests)), in: stats)
        let performance = add("性能设置…", to: stats, action: #selector(openSection(_:)))
        performance.representedObject = AppSection.performance.rawValue
        menu.addItem(.separator())
        _ = item("网页控制台", "safari", #selector(openWeb), enabled: service.dashboardAvailable)
        _ = item("聊天", "bubble.left.and.bubble.right", #selector(openChat), enabled: service.dashboardAvailable)
        menu.addItem(.separator())
        _ = item("查看发布版本…", "arrow.down.circle", #selector(openReleases))
        _ = item("管理面板", "slider.horizontal.3", #selector(showWindow))
        _ = item("关于 MIV", "info.circle", #selector(showAbout))
        menu.addItem(.separator())
        menu.addItem(withTitle: "退出 MIV", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
    }

    @discardableResult
    private func add(_ title: String, to menu: NSMenu, action: Selector) -> NSMenuItem {
        let item = menu.addItem(withTitle: title, action: action, keyEquivalent: "")
        item.target = self
        return item
    }

    private func makeMainMenu() -> NSMenu {
        let main = NSMenu()
        func submenu(_ name: String) -> NSMenu {
            let item = NSMenuItem()
            let menu = NSMenu(title: name)
            main.addItem(item)
            item.submenu = menu
            return menu
        }
        let app = submenu("MIV")
        add("关于 MIV", to: app, action: #selector(showAbout))
        app.addItem(.separator())
        app.addItem(withTitle: "隐藏 MIV", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        app.addItem(withTitle: "退出 MIV", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let edit = submenu("编辑")
        edit.addItem(withTitle: "撤销", action: Selector(("undo:")), keyEquivalent: "z")
        edit.addItem(withTitle: "重做", action: Selector(("redo:")), keyEquivalent: "Z")
        edit.addItem(.separator())
        edit.addItem(withTitle: "剪切", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        edit.addItem(withTitle: "拷贝", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        edit.addItem(withTitle: "粘贴", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        edit.addItem(withTitle: "全选", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        let windows = submenu("窗口")
        windows.addItem(withTitle: "关闭窗口", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        windows.addItem(withTitle: "最小化", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        windows.addItem(withTitle: "缩放", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        let full = windows.addItem(withTitle: "切换全屏", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
        full.keyEquivalentModifierMask = [.command, .control]
        windows.addItem(.separator())
        add("打开控制台", to: windows, action: #selector(showWindow))
        NSApp.windowsMenu = windows
        return main
    }
}

import AppKit
import SwiftUI

struct MIVAboutScreen: View {
    @ObservedObject var service: CoreService
    @Environment(\.omlxTheme) private var theme
    static let repository = URL(string: "https://github.com/scoltzero/ninfer-metal")!

    private var version: String { Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "0.1.0" }
    private var build: String { Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "—" }

    private struct Credit: Identifiable {
        let id = UUID()
        let name: String
        let role: String
        let url: URL
    }

    private let credits: [Credit] = [
        Credit(name: "oMLX",
               role: "原生 SwiftUI 桌面界面外壳、主题系统与工作流设计",
               url: URL(string: "https://github.com/jundot/omlx")!),
        Credit(name: "MLX",
               role: String(localized: "about.credits.mlx.role", defaultValue: "Apple's array framework — used for offline quantization and evaluation tools"),
               url: URL(string: "https://github.com/ml-explore/mlx")!),
        Credit(name: "mlx-lm",
               role: String(localized: "about.credits.mlx_lm.role", defaultValue: "Language-model quantization + safetensors interop"),
               url: URL(string: "https://github.com/ml-explore/mlx-lm")!),
        Credit(name: "cpp-httplib",
               role: "轻量级高性能 C++ HTTP / SSE 服务器引擎",
               url: URL(string: "https://github.com/yhirose/cpp-httplib")!),
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // MARK: Hero (1:1 oMLX)
            HStack(spacing: 16) {
                Image(nsImage: NSApp.applicationIconImage)
                    .resizable()
                    .interpolation(.high)
                    .frame(width: 69, height: 69)
                VStack(alignment: .leading, spacing: 4) {
                    Text(String(localized: "common.app_name", defaultValue: "MIV"))
                        .font(.omlxText(DesignTokens.FontSize.title1, weight: .semibold))
                        .foregroundStyle(theme.text)
                    Text(String(localized: "about.hero.tagline", defaultValue: "Native Apple Silicon Metal 4 / NAX inference engine."))
                        .font(.omlxText(DesignTokens.FontSize.callout))
                        .foregroundStyle(theme.textSecondary)
                    Text(String(localized: "about.hero.version", defaultValue: "Version \(version) · build \(build)"))
                        .font(.omlxMono(DesignTokens.FontSize.subheadline))
                        .foregroundStyle(theme.textTertiary)
                }
                Spacer(minLength: 8)
            }
            .padding(18)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(theme.groupBg)
            .clipShape(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous))
            .overlay(RoundedRectangle(cornerRadius: theme.cornerRadius, style: .continuous).strokeBorder(theme.groupBorder, lineWidth: 0.5))
            .padding(.horizontal, 14)
            .padding(.bottom, 14)

            // MARK: Project (1:1 oMLX)
            SectionHeader(String(localized: "about.section.project", defaultValue: "Project"))
            ListGroup {
                LinkRow(
                    label: String(localized: "about.project.github.label", defaultValue: "GitHub Repository"),
                    sublabel: String(localized: "about.project.github.sub", defaultValue: "Source, issues, and roadmap"),
                    icon: "chevron.left.forwardslash.chevron.right",
                    url: Self.repository
                )
                LinkRow(
                    label: String(localized: "about.project.releases.label", defaultValue: "Releases"),
                    sublabel: String(localized: "about.project.releases.sub", defaultValue: "Download the latest CLI and macOS app"),
                    icon: "shippingbox",
                    url: Self.repository.appendingPathComponent("releases")
                )
                LinkRow(
                    label: String(localized: "about.project.docs.label", defaultValue: "Documentation"),
                    sublabel: String(localized: "about.project.docs.sub", defaultValue: "Setup, model management, integrations"),
                    icon: "book.closed",
                    url: Self.repository.appendingPathComponent("tree/main/docs")
                )
                LinkRow(
                    label: String(localized: "about.project.issue.label", defaultValue: "Report an Issue"),
                    sublabel: String(localized: "about.project.issue.sub", defaultValue: "Bugs and feature requests on GitHub"),
                    icon: "exclamationmark.bubble",
                    url: Self.repository.appendingPathComponent("issues/new"),
                    isLast: true
                )
            }

            // MARK: License (1:1 oMLX FreeRow + scale.3d)
            SectionHeader(String(localized: "about.section.license", defaultValue: "License"))
            ListGroup {
                FreeRow(isLast: true) {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack(spacing: 6) {
                            Image(systemName: "scale.3d")
                                .font(.system(size: 13))
                                .foregroundStyle(theme.textSecondary)
                            Text("GNU General Public License v3.0 · Apache License 2.0")
                                .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                                .foregroundStyle(theme.text)
                            Spacer()
                            licenseButton("MIV-GPL-3.0", label: "GPL-3.0")
                            licenseButton("oMLX-Apache-2.0", label: "Apache-2.0")
                        }
                        Text("ninfer-metal 核心基于 GNU GPL v3.0 许可发布；桌面外壳与主题组件衍生自 oMLX（Apache License 2.0）。完整许可证文本位于应用包 Resources/Licenses 目录。")
                            .font(.omlxText(11.5))
                            .foregroundStyle(theme.textSecondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
            }

            // MARK: Built On (1:1 oMLX Credits with Squircle)
            SectionHeader(String(localized: "about.section.built_on", defaultValue: "Built On"))
            ListGroup {
                ForEach(Array(credits.enumerated()), id: \.element.id) { idx, credit in
                    LinkRow(
                        label: credit.name,
                        sublabel: credit.role,
                        url: credit.url,
                        isLast: idx == credits.count - 1
                    ) {
                        Squircle(systemSymbol: "cpu", size: 26, gradient: SquircleGradient.models)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func licenseButton(_ name: String, label: String) -> some View {
        if let url = Bundle.main.resourceURL?.appendingPathComponent("Licenses").appendingPathComponent(name),
           FileManager.default.isReadableFile(atPath: url.path) {
            Button(label) { NSWorkspace.shared.activateFileViewerSelecting([url]) }
                .buttonStyle(.omlx(.normal, size: .small))
        }
    }
}

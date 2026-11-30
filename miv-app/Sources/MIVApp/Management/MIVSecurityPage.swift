import AppKit
import SwiftUI

struct MIVSecurityPage: View {
    @ObservedObject var service: CoreService
    @Environment(\.omlxTheme) private var theme

    @State private var policy = MIVAccess()
    @State private var draftMaster = ""
    @State private var showKey = false
    @State private var copiedMaster = false
    @State private var savingMaster = false

    @State private var confirmKeylessInference = false
    @State private var showCreateSubKey = false
    @State private var newSubName = ""
    @State private var newSubKey = ""
    @State private var revoking: MIVSubKey?
    @State private var lastError: String?
    @State private var loadFailed = false

    private var trimmedDraft: String { draftMaster.trimmingCharacters(in: .whitespaces) }
    private var isMasterDirty: Bool { !trimmedDraft.isEmpty }
    private var canSaveMaster: Bool {
        isMasterDirty && trimmedDraft.count >= 4 && !draftMaster.contains(where: \.isWhitespace) && !savingMaster
    }

    private var disableAllAuth: Bool { policy.mode == "open" }
    private var allowKeylessInference: Bool { policy.mode == "inference" }

    private var masterFieldBinding: Binding<String> {
        Binding(
            get: { draftMaster.isEmpty && showKey ? policy.master : draftMaster },
            set: { draftMaster = $0 }
        )
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if service.settings.mode == .external {
                SectionHeader(
                    String(localized: "security.section.api_key", defaultValue: "API Key"),
                    subtitle: "外部服务的主密钥与子密钥由运行 ninfer-metal-serve 的主机管理。可在「服务器」页面设置本次连接密钥。"
                )
            } else {
                // MARK: API Key (1:1 oMLX)
                SectionHeader(
                    String(localized: "security.section.api_key", defaultValue: "API Key"),
                    subtitle: String(localized: "security.section.api_key.sub",
                                     defaultValue: "Required to authenticate /v1 requests and admin sessions")
                )
                ListGroup {
                    Row(
                        label: String(localized: "security.api_key.row_label", defaultValue: "API Key"),
                        sublabel: policy.master.isEmpty
                            ? String(localized: "security.api_key.sublabel.unset",
                                     defaultValue: "Set one before exposing the server. ≥ 4 printable chars, no whitespace.")
                            : String(localized: "security.api_key.sublabel.set",
                                     defaultValue: "Used to authenticate /v1 and admin requests. ≥ 4 printable chars, no whitespace."),
                        isLast: true
                    ) {
                        HStack(spacing: 6) {
                            TextInput(
                                text: masterFieldBinding,
                                placeholder: policy.master.isEmpty ? "sk-miv-…" : "••••••••••••",
                                isSecure: !showKey,
                                mono: true,
                                width: .controlMedium
                            )
                            .onSubmit { saveMaster() }

                            iconButton(
                                systemName: showKey ? "eye.slash" : "eye",
                                help: showKey
                                    ? String(localized: "security.api_key.hide", defaultValue: "Hide key")
                                    : String(localized: "security.api_key.show", defaultValue: "Show key")
                            ) {
                                showKey.toggle()
                            }

                            iconButton(
                                systemName: "arrow.triangle.2.circlepath",
                                help: String(localized: "security.api_key.generate", defaultValue: "Generate a random key")
                            ) {
                                draftMaster = MIVManagement.generateKey()
                                showKey = true
                            }

                            iconButton(
                                systemName: copiedMaster ? "checkmark" : "document.on.document",
                                help: String(localized: "security.api_key.copy", defaultValue: "Copy to clipboard"),
                                tint: copiedMaster ? theme.successText : theme.textSecondary,
                                disabled: draftMaster.isEmpty && policy.master.isEmpty
                            ) {
                                copyText(draftMaster.isEmpty ? policy.master : draftMaster)
                                copiedMaster = true
                                DispatchQueue.main.asyncAfter(deadline: .now() + 1.4) { copiedMaster = false }
                            }

                            if isMasterDirty {
                                Button(savingMaster
                                       ? String(localized: "security.api_key.saving", defaultValue: "Saving…")
                                       : String(localized: "security.api_key.save", defaultValue: "Save")) {
                                    saveMaster()
                                }
                                .buttonStyle(.omlx(.primary, size: .small))
                                .disabled(!canSaveMaster || loadFailed)
                            }
                        }
                    }
                }

                // MARK: Authentication (1:1 oMLX — two red toggles)
                SectionHeader(String(localized: "security.section.authentication", defaultValue: "Authentication"))
                ListGroup {
                    Row(
                        label: String(localized: "security.auth.disable_verify", defaultValue: "Disable All Authentication"),
                        sublabel: String(localized: "security.auth.disable_verify.sub",
                                         defaultValue: "Allow unauthenticated /v1 and admin requests. Use for development only.")
                    ) {
                        RowSwitch(isOn: Binding(
                            get: { disableAllAuth },
                            set: { enabled in
                                policy.mode = enabled ? "open" : (policy.master.isEmpty && policy.keys.isEmpty ? "inherit" : "required")
                                persist()
                            }
                        ))
                        .tint(theme.redDot)
                    }
                    Row(
                        label: String(localized: "security.auth.keyless_inference", defaultValue: "Allow Inference Without API Key"),
                        sublabel: String(localized: "security.auth.keyless_inference.sub",
                                         defaultValue: "Keyless access to inference, MCP tools, and web search. Admin still requires authentication."),
                        isLast: true
                    ) {
                        RowSwitch(isOn: Binding(
                            get: { allowKeylessInference },
                            set: { enabled in
                                if enabled {
                                    confirmKeylessInference = true
                                } else {
                                    policy.mode = (policy.master.isEmpty && policy.keys.isEmpty) ? "inherit" : "required"
                                    persist()
                                }
                            }
                        ))
                        .tint(theme.redDot)
                    }
                }

                // MARK: Sub Keys (1:1 oMLX — inline expandable create form + CodeChip)
                SectionHeader(
                    String(localized: "security.section.sub_keys", defaultValue: "Sub Keys"),
                    subtitle: String(localized: "security.section.sub_keys.sub",
                                     defaultValue: "Issue scoped keys for individual apps or users. Sub keys cannot grant admin access.")
                ) {
                    Button {
                        newSubName = ""
                        newSubKey = MIVManagement.generateKey()
                        showCreateSubKey = true
                    } label: {
                        Label(String(localized: "security.sub_keys.new", defaultValue: "New"), systemImage: "plus")
                            .labelStyle(.titleAndIcon)
                    }
                    .buttonStyle(.omlx(.normal, size: .small))
                }

                ListGroup {
                    if showCreateSubKey {
                        Row(
                            label: String(localized: "security.sub_keys.name_label", defaultValue: "Name"),
                            sublabel: String(localized: "security.sub_keys.name_sub", defaultValue: "Optional human-readable label")
                        ) {
                            TextInput(text: $newSubName,
                                      placeholder: String(localized: "security.sub_keys.name_placeholder", defaultValue: "Claude Code on laptop"),
                                      width: .controlMedium)
                        }
                        Row(label: String(localized: "security.sub_keys.key_label", defaultValue: "Key")) {
                            HStack(spacing: 6) {
                                TextInput(text: $newSubKey,
                                          placeholder: String(localized: "security.sub_keys.key_placeholder", defaultValue: "sk-miv-sub-…"),
                                          mono: true, width: .controlMedium)
                                Button {
                                    newSubKey = MIVManagement.generateKey()
                                } label: {
                                    Image(systemName: "arrow.triangle.2.circlepath")
                                        .font(.system(size: 12, weight: .medium))
                                }
                                .buttonStyle(.omlx(.plain, size: .small))
                                .help(String(localized: "security.api_key.generate", defaultValue: "Generate a random key"))

                                CopyIconButton(
                                    value: newSubKey,
                                    helpText: String(localized: "security.api_key.copy", defaultValue: "Copy to clipboard")
                                )
                                .disabled(newSubKey.isEmpty)
                            }
                        }
                        FreeRow(isLast: policy.keys.isEmpty) {
                            HStack(spacing: 6) {
                                Spacer()
                                Button(String(localized: "common.cancel", defaultValue: "Cancel")) {
                                    showCreateSubKey = false
                                    newSubName = ""
                                    newSubKey = ""
                                }
                                .buttonStyle(.omlx(.plain, size: .small))

                                Button(String(localized: "common.create", defaultValue: "Create")) {
                                    let item = MIVSubKey(name: newSubName.trimmingCharacters(in: .whitespaces),
                                                         key: newSubKey.trimmingCharacters(in: .whitespaces))
                                    policy.keys.append(item)
                                    if persist() {
                                        showCreateSubKey = false
                                        newSubName = ""
                                        newSubKey = ""
                                    } else {
                                        policy.keys.removeAll { $0.id == item.id }
                                    }
                                }
                                .buttonStyle(.omlx(.primary, size: .small))
                                .disabled(newSubKey.trimmingCharacters(in: .whitespaces).count < 4)
                            }
                        }
                    }

                    if policy.keys.isEmpty && !showCreateSubKey {
                        FreeRow(isLast: true) {
                            Text(String(localized: "security.sub_keys.empty", defaultValue: "No sub keys yet."))
                                .font(.omlxText(DesignTokens.FontSize.callout))
                                .foregroundStyle(theme.textTertiary)
                                .frame(maxWidth: .infinity, alignment: .center)
                                .padding(.vertical, 14)
                        }
                    } else {
                        ForEach(Array(policy.keys.enumerated()), id: \.element.id) { idx, sub in
                            FreeRow(isLast: idx == policy.keys.count - 1) {
                                HStack(spacing: 10) {
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(sub.name.isEmpty
                                             ? String(localized: "security.sub_keys.unnamed", defaultValue: "(unnamed)")
                                             : sub.name)
                                            .font(.omlxText(DesignTokens.FontSize.body, weight: .medium))
                                            .foregroundStyle(theme.text)
                                        Text(String(localized: "security.sub_keys.created_at",
                                                    defaultValue: "Created · \(sub.created.formatted(date: .abbreviated, time: .shortened))"))
                                            .font(.omlxText(DesignTokens.FontSize.subheadline))
                                            .foregroundStyle(theme.textTertiary)
                                    }
                                    Spacer(minLength: 8)
                                    CodeChip(value: sub.key, maxWidth: 220)
                                    Button {
                                        revoking = sub
                                    } label: {
                                        Image(systemName: "trash")
                                            .font(.system(size: 12))
                                            .foregroundStyle(theme.redDot)
                                    }
                                    .buttonStyle(.omlx(.plain, size: .small))
                                    .help(String(localized: "security.sub_keys.revoke", defaultValue: "Revoke"))
                                }
                            }
                        }
                    }
                }

                FooterBar(error: lastError)
            }
        }
        .onAppear {
            do { policy = try MIVManagement.access(); loadFailed = false; lastError = nil }
            catch { lastError = "无法读取密钥文件：" + error.localizedDescription; loadFailed = true }
        }
        .alert(
            String(localized: "security.auth.keyless_inference.confirm_title", defaultValue: "Allow inference without an API key?"),
            isPresented: $confirmKeylessInference
        ) {
            Button(String(localized: "common.cancel", defaultValue: "Cancel"), role: .cancel) {}
            Button(String(localized: "security.auth.keyless_inference.confirm_button", defaultValue: "I Understand"), role: .destructive) {
                policy.mode = "inference"
                persist()
            }
        } message: {
            Text(String(localized: "security.auth.keyless_inference.confirm_message",
                        defaultValue: "Anyone who can reach this server will be able to use inference APIs without an API key."))
        }
        .alert("撤销这枚子密钥？", isPresented: Binding(get: { revoking != nil }, set: { if !$0 { revoking = nil } })) {
            Button(String(localized: "common.cancel", defaultValue: "Cancel"), role: .cancel) {}
            Button(String(localized: "security.sub_keys.revoke", defaultValue: "Revoke"), role: .destructive) {
                if let item = revoking {
                    policy.keys.removeAll { $0.id == item.id }
                    persist()
                }
                revoking = nil
            }
        }
    }

    @ViewBuilder
    private func iconButton(systemName: String, help: String, tint: Color? = nil, disabled: Bool = false, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: systemName)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(tint ?? theme.textSecondary)
                .frame(width: 26, height: 26)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(disabled)
        .help(help)
    }

    private func saveMaster() {
        guard canSaveMaster else { return }
        savingMaster = true
        defer { savingMaster = false }
        let prev = policy.master
        policy.master = trimmedDraft
        if policy.mode == "inherit" { policy.mode = "required" }
        if persist() {
            draftMaster = ""
            showKey = false
        } else {
            policy.master = prev
        }
    }

    @discardableResult
    private func persist() -> Bool {
        do {
            try MIVManagement.write(policy)
            lastError = nil
            Task { await service.refresh() }
            return true
        } catch {
            lastError = error.localizedDescription
            return false
        }
    }

    private func copyText(_ value: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(value, forType: .string)
    }
}

import Foundation

struct SettingsSearchEntry: Identifiable {
    let section: AppSection
    let label: String
    let aliases: String
    let modelPage: String?

    init(section: AppSection, label: String, aliases: String, modelPage: String? = nil) {
        self.section = section
        self.label = label
        self.aliases = aliases
        self.modelPage = modelPage
    }

    var id: String { section.rawValue + ":" + label }
    func title() -> String { label }
    func breadcrumb() -> String {
        if let modelPage, !modelPage.isEmpty {
            return section.title + " → " + modelPage
        }
        return section.title
    }
}

enum SettingsSearch {
    static func results(for query: String) -> [SettingsSearchEntry] {
        let terms = query.split(whereSeparator: \.isWhitespace)
        guard !terms.isEmpty else { return [] }
        let pages = AppSection.allCases.map { SettingsSearchEntry(section: $0, label: $0.title, aliases: $0.rawValue) }
        return (pages + fields).filter { entry in
            let text = [entry.section.title, entry.section.rawValue, entry.label, entry.aliases].joined(separator: " ")
            return terms.allSatisfy { text.localizedCaseInsensitiveContains(String($0)) }
        }
    }

    private static let fields: [SettingsSearchEntry] = [
        .init(section: .status, label: "服务统计与运行时缓存", aliases: "tokens requests activity usage cache 命中率 吞吐 活动模型 温度 thermal uptime L1 L2 清空冷缓存 清空内存缓存 弹性上限 视觉缓存 VLM 清空视觉缓存"),
        .init(section: .usage, label: "用量统计与请求明细", aliases: "usage tokens key harness 请求 明细 来源 首字 ttft 速度 用量"),
        .init(section: .status, label: "系统", aliases: "GPU CPU RAM 内存 占用 更新 updates"),
        .init(section: .server, label: "运行方式与监听地址", aliases: "本机托管 连接现有服务 managed external host port 端口 局域网 LAN 连接密钥"),
        .init(section: .server, label: "API 端点", aliases: "OpenAI Anthropic Claude Code health metrics endpoints"),
        .init(section: .server, label: "存储与模型目录", aliases: "基础路径 base path 模型目录 模型库 HuggingFace 本地缓存 storage directory"),
        .init(section: .server, label: "服务器高级设置", aliases: "最大音频上传大小 audio SSE 保活模式 keepalive 服务器别名 aliases toml config"),
        .init(section: .network, label: "代理与 TLS", aliases: "HTTP HTTPS proxy 不使用代理 no proxy CA bundle 证书"),
        .init(section: .performance, label: "调度器", aliases: "最大并发请求数 嵌入批处理 分块预填充 并发优先级 长提示词处理 预填工作区 预填工作区模式 性能优先 均衡 省内存 prefill_workspace_mode workspace MTP DFlash2 推测解码"),
        .init(section: .performance, label: "内存与生命周期", aliases: "预填充内存防护 内存防护层级 自定义上限 空闲超时 模型回退 fallback memory guard"),
        .init(section: .performance, label: "缓存", aliases: "仅热缓存 热缓存大小 SSD 缓存目录 初始缓存块 KV prefix cache 弹性上限 弹性缓存 L1 保底 auto"),
        .init(section: .performance, label: "SSD 冷缓存池与自动清理", aliases: "ssd cache pool cold hot idle demote ttl 自动清理 热缓存 冷缓存 磁盘 优先级 外置硬盘 nvme kvmem"),
        .init(section: .appearance, label: "刷新间隔", aliases: "refresh interval 频率 菜单栏"),
        .init(section: .appearance, label: "显示 Dock 图标", aliases: "dock icon 程序坞"),
        .init(section: .appearance, label: "恢复菜单栏图标", aliases: "menu bar restore"),
        .init(section: .appearance, label: "数字显示", aliases: "number scale compact exact 万"),
        .init(section: .appearance, label: "增强可读性", aliases: "contrast readability 对比度"),
        .init(section: .appearance, label: "菜单栏项目", aliases: "CPU GPU MEM LIV AVG ALL NET 速度 内存 网络活动 网速 上行 下行 network upload download 菜单栏 模型收藏"),
        .init(section: .logs, label: "服务器日志", aliases: "level log server.log file 筛选 级别 表格 原始 复制"),
        .init(section: .models, label: "模型库", aliases: "活动模型 模型设置 加载 卸载 收藏 model settings profile"),
        .init(section: .models,
              label: "配置档（预设 / 模型配置 / 全局配置）",
              aliases: "配置档 Profiles 预设配置文件 模型配置文件 全局配置文件 服务器默认配置文件 全速 DFlash2 全速 MTP 256K 重置为默认 presets",
              modelPage: ModelPage.profiles.rawValue),
        .init(section: .models,
              label: "配置预设、并发数与模型内存预算",
              aliases: "配置预设 自定义预设 全速 DFlash2 全速 MTP 256K memory_budget_gb 模型内存预算 统一内存预算 max_concurrency 并发数 并发槽位 presets",
              modelPage: ModelPage.overview.rawValue),
        .init(section: .models,
              label: "推理加速（推测解码）",
              aliases: "推测解码 spec_backend MTP DFlash2 draft_tokens draft_dir draft_artifact mtp_artifact 草稿模型 预测头",
              modelPage: ModelPage.acceleration.rawValue),
        .init(section: .models,
              label: "KV 与预填加速（核心设置）",
              aliases: "KV 加速 KV Acceleration max_context 上下文长度 kv_accel_mode kv_dtype KV 量化方式 两者相加 affine4 bf16",
              modelPage: ModelPage.kvAccel.rawValue),
        .init(section: .models,
              label: "ActKV-Lite 页级动态淘汰",
              aliases: "KV 加速 KV Acceleration kv_accel_mode actkv_lite actkv_budget_tokens actkv_reserve_tokens actkv_sink_pages actkv_adaptive_budget actkv_lrfu_decay 页级淘汰 活跃预算 保留尾窗 Sink LRFU 衰减 置信度自适应 长轨迹省带宽 严格无损",
              modelPage: ModelPage.kvAccel.rawValue),
        .init(section: .models,
              label: "KVMem NVMe 冷归档与前缀复用",
              aliases: "KV 加速 KV Acceleration kvmem kvmem_actkv kvmem_disk_path kvmem_disk_gb kvmem_recall_top_pages rolling_prefix_cache prefix_cache_gb prefill_cache_blend CacheBlend 滚动前缀缓存 前缀缓存预算 分段复用 NVMe SSD 冷归档 配额 语义召回 整会话恢复 超长上下文 小内存",
              modelPage: ModelPage.kvAccel.rawValue),
        .init(section: .models,
              label: "RoPE 上下文扩展（Dynamic YaRN）",
              aliases: "KV 加速 KV Acceleration RoPE YaRN dynamic_yarn static_yarn rope_scaling_mode rope_yarn_factor rope_yarn_original_max_position_embeddings rope_yarn_beta_fast rope_yarn_beta_slow rope_yarn_mscale 256K 512K 1M 上下文扩展 动态扩展 物理池 逻辑上限",
              modelPage: ModelPage.kvAccel.rawValue),
        .init(section: .models,
              label: "Prefill 预填充加速（路线 A / 路线 B / ANE 协同 / 全速）",
              aliases: "KV 加速 KV Acceleration 预填加速 预填充加速 全速 全速 + ANE 协同 路线 A 路线 B Route A Route B prefill_linear_mode prefill_attention_mode prefill_sparse_minference prefill_ane_mode prefill_cache_blend CacheBlend W4A8 NAX Sage2 MInference Dual-ANE ANE 协同 BF16",
              modelPage: ModelPage.kvAccel.rawValue),
        .init(section: .models,
              label: "SSD Offload（Engram 卸载到 SSD）",
              aliases: "SSD Offload ssd_offload ple_residency engram_artifact Engram 精度 Q6 Q4 卸载到 SSD 按需读取 mmap 常驻统一内存",
              modelPage: ModelPage.overview.rawValue),
        .init(section: .models,
              label: "Dynamic Temperature Routing & Engram",
              aliases: "MIV 核心 Dynamic Temperature Routing Thinking Temperature Answer Temperature Tool Call Temperature temp_phase_thinking temp_phase_answer temp_phase_tool_call min_p Min P Top P Top K 模型温度路由 温度路由 温度 temperature temp_route_thinking_tools temp_route_thinking_chat temp_route_direct_tools temp_route_direct_chat 思考 工具 写代码 日常对话 ple_residency SSD Offload ssd_offload engram_artifact Engram Q6 Q4 精度 Engram 存储位置 卸载到 SSD",
              modelPage: ModelPage.miv.rawValue),
        .init(section: .models,
              label: "视觉输入分辨率（vision_max_pixels）",
              aliases: "VLM Vision 多模态 看图 读图 视觉 分辨率 最大像素 max_pixels vision_max_pixels 512K 1M 2M 4M",
              modelPage: ModelPage.overview.rawValue),
        .init(section: .downloads, label: "下载模型", aliases: "Hugging Face ModelScope 下载 镜像 mirror"),
        .init(section: .integrations, label: "外部引擎与微内核", aliases: "Splash KV Cache Precision Activation Precision Memory Limit SSD Cache Microkernels"),
        .init(section: .integrations, label: "MarkItDown 与网络搜索", aliases: "PDF OCR web search DDGS Brave SearXNG MCP"),
        .init(section: .integrations, label: "应用程序集成", aliases: "Claude Code Codex DeepSeek Harness OpenCode OpenClaw Hermes Pi Vibe Copilot"),
        .init(section: .quantization, label: "模型量化与打包", aliases: "MIVFP4 MIVFP4e SpinQuant oQ oQe oQh 打包 pack miv 转码 transcode safetensors"),
        .init(section: .throughputBench, label: "吞吐量基准测试", aliases: "benchmark TTFT TPS prefill decode batch"),
        .init(section: .accuracyBench, label: "准确率基准测试", aliases: "accuracy quality MMLU GSM8K HumanEval CMMLU"),
        .init(section: .contextBench, label: "上下文基准测试", aliases: "context length 长文本 预填充"),
        .init(section: .security, label: "API 密钥与子密钥", aliases: "token authentication key 禁用认证 免密推理 sub keys"),
        .init(section: .about, label: "版本与许可证", aliases: "license release 版权 GitHub 构建基础 credits"),
    ]
}

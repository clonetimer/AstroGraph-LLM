# 卫星故障诊断工作台

从 `/platform` 打开事件中心。前四张图使用随仓库提供的反作用轮合成案例和规则引擎。图中任务编号和报告摘要由隔离测试服务生成。

![首次研判入口](../screenshots/mission/welcome.png)

## 从材料到报告

1. 在“工作模式 → 材料分析”填写设备名称和问题。选择“时序对照”“核查矛盾”等模板时，已编辑的文字会保留，模板追加在下一行。
2. 分别放入诊断结果、运行日志和参考资料。三类材料齐全后自动上传并预检。添加或移除附件、改变问题、设备名称或处理引擎，会使旧预检失效。
3. 预检通过后点击“开始分析”。如果中途离开，可用任务档案查询进度。离开页面不会取消已提交的后台计算。
4. 在“日志与文献”组合使用关键词和来源筛选。点击原文定位，核对文件、位置、摘录与摘要。键盘可用左右方向键、Home、End 切换报告页签。

![问题模板、材料和预检](../screenshots/mission/analysis.png)

## 聊天模式

在报告中点击“追问证据”，或在聊天模式中选择已完成的任务。回答来自当前报告的结构化字段和关键词检索。询问“为什么证据不足”会优先展示报告列出的证据缺口。模型引用只在大模型报告中提供，未通过校验的模型内容不会成为回答。

点击回答下方的证据编号查看原文。支持编辑问题、复制带来源的回答和清空问答。Enter 发送，Shift + Enter 换行。切换同一报告的页面保留草稿，切换任务、窗口、账户或刷新页面会清空对话。聊天输入不创建任务，不调用工具，不直接向模型发送新请求。

![聊天与引用定位](../screenshots/mission/chat.png)

## 工作模式下的工具调用

| 工具 | 输入 | 返回内容 |
| --- | --- | --- |
| 任务运行状态 | 当前任务或选择任务 | 执行状态、阶段、任务模式、执行方式及模型调用状态 |
| 专家复核进度 | 已生成报告的材料任务 | 已复核与待复核数量、版本、报告摘要 |
| 公开图谱检索 | 关键词和显示上限 | 参考图谱中关联的主题和出处，尚需型号审核 |

调用前核对任务编号。调用明细显示工具标识、参数、接口、时间和耗时。工具目录可筛选其他登记项，目录本身不授予执行能力。新增只读工具时，在 `mission_tools.js` 登记固定端点、参数类型、响应版本和可显示字段。来自报告或远程目录的文本不作为代码执行。

![复核查询与调用明细入口](../screenshots/mission/tools.png)

## 任务查找和复核

按 Ctrl + K 或 ⌘ + K 搜索当前账号最近 100 项任务。上下方向键移动，Enter 打开，Esc 关闭。任务档案可按状态过滤。未完成任务打开事件研判，已完成任务打开报告。只有具备复核权限的账号才能提交复核意见。

## 可选的同源部署

普通部署使用仓库的 FastAPI 服务，无需额外构建。已提供兼容诊断接口的站点，可以把前端单独部署在该站点的静态目录下，例如 `/platform/llm/`。保留原站点的 `/platform/mission` 入口供仿真操作使用。静态目录必须为空或尚未创建。

```powershell
python scripts/build_mission_frontend.py dist/mission --extensions
```

将输出目录作为静态资源随兼容服务提供，通过 HTTPS 或本机 HTTP 访问 `/platform/llm/index.html`。所有业务请求使用该站点同源的 `/v1/platform/` 与当前账号，目录不包含服务端、模型、遥测、密钥或用于跨站转发的代理。应在可信部署中使用，保留现有登录、任务访问控制和服务端授权。省略 `--extensions` 可生成仅含基础功能的静态前端。

| 扩展 | 服务要求与交互 |
| --- | --- |
| 插件算法 | 从 `GET /v1/platform/diagnosis-plugins` 读取四个环节的登记项。提交轨迹、窗口和算法 ID 到 `POST /v1/platform/mission/work-drafts`。复核草案后，点击“确认执行”才提交到对应草案的 `/confirm`。未收到确认回执时先在任务档案查验。 |
| 实时仿真 | 在仿真工作台启动会话。前端从 `/v1/platform/simulation/compact/live-sessions/current` 读取当前会话，按会话号获取状态和最近 60 个采样点。仅查看遥测和诊断窗口，缺测与无效读数留空，零值保留。该页不启动仿真、不发送遥控。 |
| 窗口报告 | 从 `/v1/platform/jobs/{id}/r21/snapshots` 选择窗口，核对任务、窗口和快照摘要后显示程序判决。窗口聊天仅查阅该窗字段，不使用材料报告的候选或引文。 |

以下两张图使用合成的插件目录、服务回执和遥测序列。实际部署仍需用目标服务的账号、插件目录和仿真会话联调。

![四环节算法选择与草案确认（合成目录）](../screenshots/mission/plugins.png)

仿真列表、报告和聊天按服务端的窗口序号显示，从 0 开始。下图曲线断开的位置是缺测点。点击“窗口 0”可查看该窗的报告。若缺少快照摘要或查询返回了其他窗口的结果，界面会阻止打开。

![遥测趋势与逐窗报告（合成序列）](../screenshots/mission/live.png)

## 验收方法

按 [README](../../README.md) 安装依赖和 Chromium。在 Windows 上运行 `./run_p0_acceptance_windows.ps1 -RealBrowserHTTP` 可检查主要交互。也可在已安装依赖的环境中直接运行以下命令，同时保留六张界面截图。

```powershell
$env:ASTROGRAPH_MODE_SCREENSHOTS = "runs/mission-screenshots"
python -m pytest -q tests/ui/test_mission_modes.py
```

测试在本地启动隔离的 HTTP 服务，扩展接口使用合成回执。测试会核对聊天期间没有写请求、切换任务会清空问答、确认前只生成草案、错配窗口无法打开，以及旧请求的响应不会覆盖当前任务。

## 设计参考

| 参考 | 在本项目中的应用 |
| --- | --- |
| [ClawsGO Science](https://clawsgo.cn/) 与 [ScienceOra](https://www.scienceora.ai/portal/) | 用最近任务恢复上下文，沿报告引用回查材料 |
| [Element Plus X](https://element-plus-x.com/en/components/editorSender/) 与 [Ant Design X Vue](https://ant-design-x-vue.netlify.app/) | 可编辑问题模板、按角色添加附件、快捷追问 |
| [CopilotKit](https://www.copilotkit.ai/) 与 [ObjectUI](https://github.com/objectstack-ai/objectui) | 绑定当前任务，按工具定义展示参数、结果及确认步骤 |
| [Lobe UI](https://github.com/lobehub/lobe-ui) 与 [TDesign Chat](https://tdesign.tencent.com/react-chat/getting-started) | 分离消息正文和操作，统一界面控件及深浅主题 |

保留原生 JavaScript、CSS 和 FastAPI 交付方式。浏览器运行时无需连接上述网站。

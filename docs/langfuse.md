# Langfuse 可视化追踪与评测

安装到实际运行应用的 Python 环境：

```powershell
python -m pip install -r requirements/observability.txt
```

在 `api_key.env` 中配置，然后重启应用：

```dotenv
APP_ENABLE_LANGFUSE=true
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=http://localhost:3000
APP_LANGFUSE_MAX_TEXT=12000
```

`LANGFUSE_BASE_URL` 指向已有的 Langfuse 服务，也可使用自己项目对应的云端地址。
服务部署、项目创建和密钥生成在 Langfuse 中完成。不要提交真实密钥。
本集成使用 SDK 的 observation API，无需开启 LangSmith 或额外添加 LangChain 回调。

## 查看一次任务

提交任务后，在结果执行详情中点击“在 Langfuse 查看调用链与评测”。
也可以在 Langfuse Tracing 中搜索 metadata.task_id，或通过 Sessions 查看会话。
每次执行（包括恢复后的新版本）创建一个 trace，metadata.version 区分版本。
层级为工作流 agent → 节点 agent → generation/tool；并行任务沿现有 copy_context
及 LangGraph 的上下文传播保持父子关系。统一 invoke_model/invoke_tool 入口覆盖模型与工具；
节点内部的普通 Python 计算包含在节点耗时中，不单独建立 tool observation。

Generation 记录模型名、输入、输出、耗时、重试次数及可获得的 token 用量；
结构化输出通过现有 UsageCallback 获取底层模型用量。提供方未返回用量时不填零。
Langfuse 可对已识别模型按其价格表估费；本地 execution_metrics 保留项目已有的币种估算。
自定义模型应在 Langfuse 中配置价格，不要把人民币估算直接当作美元上传。

## 评分含义

| Score | 含义 |
| --- | --- |
| execution_status | completed / awaiting_review / failed / cancelled |
| task_completed | 完成为 1，其余为 0；待复核不会标记完成 |
| error_count | 执行结果中的错误数量 |
| open_issue_count | 尚未解决的复核问题数量 |
| routing_structure_valid | 路由输出通过规定类别校验；不是意图分类准确率 |
| semantic_review_status | 已有语义复核器的判断，仅在执行过时记录 |
| self_reported_*_confidence | 模型自报置信度，仅记录有限的 0–1 值；不是正确率 |

在 Langfuse 中按任务、版本、模型筛选 trace，对比 Scores、延迟和 token 用量。
这些是运行质量和规则检查指标。若需“抽取准确率/召回率”或“路由准确率”，
需要带标准答案的数据集；可通过 Langfuse 的 Annotation Queues 人工标注，或配置
LLM-as-a-judge 在线评测器，将本集成记录的 input/output 作为评测输入。
本次没有自动启动额外付费裁判模型，也没有把模型自报置信度当作真值评测。

## 数据与故障行为

开启后会向配置的服务发送用户指令、报告文本、模型消息及结构化结果。
密钥字段与内联图片数据被移除，文本按 APP_LANGFUSE_MAX_TEXT 截断；该处理不等于
对报告中的个人或业务敏感信息进行完整匿名化。完整结果仍以本地任务文件为准。
默认关闭；缺少 SDK、密钥、服务不可用时保留本地监控，埋点异常不会重试业务调用。
任务结束时 flush 已缓存的记录；trace 链接生成失败不会影响业务结果。

SDK API 依据：[Langfuse Python SDK](https://python.reference.langfuse.com/langfuse)。

# 多智能体多模态虚拟钻孔生成系统

基于 LangGraph 和 Streamlit 的三维地质建模科研原型。系统可从地质报告和图件提取地层信息，生成可复核的地层配置 CSV，并结合 SHP 地质边界和 DEM 生成虚拟钻孔点云。

- **地质资料分析**：从报告提取地层、年代、岩性、厚度与剖面信息；从图件识别图例和地层区域；支持构建地质知识图谱。
- **图文融合与虚拟钻孔**：支持自动融合或直接使用地层 CSV，提供人工复核、修正、断点恢复和结果下载。
- **运行追踪**：本地记录阶段状态和执行指标，可选接入 Langfuse 查看调用链和评分。

## 快速开始

以下命令以 Windows PowerShell、Python 3.12 为例。启动前准备 MySQL 服务和 DashScope API 密钥。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item config/api_key.env.example api_key.env
```

在 `api_key.env` 填写 `DASHSCOPE_API_KEY` 和 `DB_*`。首次部署时创建一个空数据库并导入表结构，以下使用默认库名 `agent_chat_db`。**SQL 脚本会重建会话表，仅在新库中执行。**

```powershell
mysql -u root -p -e "CREATE DATABASE IF NOT EXISTS agent_chat_db CHARACTER SET utf8mb4;"
cmd /c "mysql -u root -p agent_chat_db < database/mysql_schema.sql"
python -m streamlit run app.py
```

打开终端显示的本地地址，在主工作区上传资料并输入任务。普通文本和 Markdown 可直接解析；生成虚拟钻孔需要 SHP 边界及地层配置，DEM 可选。SHP 属性表须包含 `Id`，当前空间计算按 WGS84 经纬度处理。会话记录保存在 MySQL，任务状态和运行产物保存在 `runtime/`。

## 按需安装

| 功能 | 依赖与配置 |
| --- | --- |
| Word / PDF 解析 | `python -m pip install -r requirements/documents.txt`，按[文档解析说明](docs/document-ingestion.md)准备 MinerU 模型或解析服务。 |
| PEACE 图件检测 | `python -m pip install -r requirements/vision.txt`，将图例和图幅检测权重分别放入 `PEACE/models/det_legend/weights/best.pt`、`PEACE/models/det_component/weights/best.pt`。 |
| Langfuse 追踪 | `python -m pip install -r requirements/observability.txt`，按 [Langfuse 接入说明](docs/langfuse.md)配置。 |
| Neo4j 持久化 | 启动 Neo4j 后填写 `NEO4J_*`，Python 客户端已包含在基础依赖中。 |

Windows 或 Linux 如需纯 CPU 版 PyTorch，可先安装匹配的官方 wheel，再安装视觉依赖。GPU 版本的下载源见 [PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)。

```powershell
python -m pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/vision.txt
```

## 代码与文档

`app.py` 是入口，`agent_modeling/` 包含界面、Agent、文档解析、融合和空间计算，`PEACE/` 提供图件检测。实验资料与论文配图保存在本地，`research_figures/` 已加入 Git 忽略规则。

详见[项目架构](docs/architecture.md)、[文本 Agent](docs/text-agent.md)和[启动性能](docs/startup-performance.md)。运行离线测试：

```powershell
python -m unittest discover -s tests -q
```

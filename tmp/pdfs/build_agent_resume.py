from pathlib import Path
import html
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, KeepTogether, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'output' / 'pdf'
OUT.mkdir(parents=True, exist_ok=True)
pdfmetrics.registerFont(TTFont('CN', r'C:\Windows\Fonts\msyh.ttc', subfontIndex=0))
pdfmetrics.registerFont(TTFont('CNB', r'C:\Windows\Fonts\msyhbd.ttc', subfontIndex=0))
pdfmetrics.registerFontFamily('CN', normal='CN', bold='CNB')

sections = [
    ('教育背景', [
        ('line', '中国地质大学（武汉）｜电子信息硕士', '2025.09 - 至今'),
        ('line', '武汉工程大学｜计算机科学与技术本科', '2021.09 - 2025.07'),
    ]),
    ('专业技能与 AI 编程实践', [
        ('bullet', '编程与后端', '掌握 Python、Java；熟悉 FastAPI、Spring Boot、MyBatis、MySQL、Redis 和消息队列。'),
        ('bullet', 'Agent 开发', '熟悉 LangChain / LangGraph、ReAct 与工具调用；实践 StateGraph 条件路由、并行汇合、Reducer、SQLite Checkpoint 与 interrupt / resume。'),
        ('bullet', 'Codex 实践', '使用 Codex 迭代 Agent 项目，明确任务目标、代码边界与验收条件，按相关文件组织上下文，通过日志定位、回归测试与结果检查验证修改；形成 README 和设计说明。'),
    ]),
    ('实习经历', [
        ('line', 'TCL 工业研究院｜研发实习生', '2026.07 - 2026.09'),
        ('text', '玻璃结构仿真与知识决策 Agent｜Python / FastAPI / LangGraph / MinIO / MySQL / Milvus'),
        ('bullet', '工作流编排', '面向显示模组研发评审，构建“任务理解—参数补充—知识检索—模型预测—结果校验—报告生成”流程，统一维护目标、参数、证据和工具状态，对单位异常、训练域外与高风险方案进行拦截。'),
        ('bullet', '知识接入与检索', '解析报告、规范及应力数据，使用 SHA-256 与唯一索引去重；MinIO 保存文件，MySQL 跟踪版本与解析状态。通过父子分块、BM25 + 向量召回、元数据过滤及 Qwen3-Reranker 返回带来源的上下文。'),
        ('bullet', '预测与评测', '将 260×400 应力场压缩为 9 个旋转椭圆高斯分量；22 组 Abaqus 方案严格留一验证中，中位 R² 为 0.973、RMSE 为 0.295 MPa、峰值误差为 7.1%。'),
    ]),
    ('项目经历', [
        ('line', '多智能体驱动的虚拟钻孔生成系统｜Agent 开发', '2026.01 - 2026.04'),
        ('text', 'Python / LangGraph / LangChain / Pydantic / MinerU / SQLite / MySQL / Streamlit'),
        ('bullet', '图节点编排', '基于主控意图路由与条件边选择文本、图件、知识图谱或融合流程；融合任务并行执行图文提取，按任务依赖汇合后串行完成融合、校验与空间计算。'),
        ('bullet', '上下文与工具', '通过输入映射隔离专业 Agent 对话，以共享 State 和 Pydantic 传递结构化结果；文本 Agent 各分块维护独立消息，按需调用报告检索、章节读取和地层词典工具。'),
        ('bullet', '验证与故障修复', '将融合字段关联原文块或图例证据，组合代码硬约束与 LLM 语义复核，失败后反馈错误并有限重试；修复模型返回 Schema 被误判为空结果的问题，增加 JSON 回退和空结果二次核对。'),
        ('bullet', '交互与恢复', '在融合阶段对默认厚度和不确定图例映射使用原生 interrupt / Command(resume)；独立文本抽取直接展示结果。结合 SQLite Checkpoint、输入快照和任务版本支持修正后定向恢复。'),
        ('bullet', '执行治理与验证', '记录节点、模型、工具事件及父子关系，统计耗时、Token 和费用估算；实现进程内并发约束与协作式取消。使用脚本模型及真实 LangGraph / SQLite 执行验证路由、汇合、失败重试和中断恢复。'),
        ('line', 'AI Agent 与 RAG 医疗知识服务系统｜后端开发', '2026.04 - 2026.07'),
        ('text', 'Java / Spring Boot / Spring AI / Redis / MySQL / Milvus'),
        ('bullet', '任务与上下文管理', '结合规则与 LLM 分流问题，简单任务采用 ReAct，复杂任务按规划、执行、复核与修正组织；通过消息裁剪、摘要与问题改写管理会话上下文，并对工具参数、并发、超时和日志统一治理。'),
        ('bullet', '检索与评测', '基于 Dense + BM25 混合检索与 MMR 去重组织证据，对证据缺失或冲突提示或拒答；使用 RAGAS 生成候选集，经校验与审核形成评测集，MRR@5 为 0.870、Hit@1 为 80%。'),
    ]),
    ('荣誉奖项', [
        ('text', '2025 第三届中国虚拟地理环境创新大赛 国家一等奖｜2025 全国研究生数学建模竞赛（华为杯）国家二等奖'),
    ]),
]

styles = {
    'name': ParagraphStyle('name', fontName='CNB', fontSize=19, leading=23, textColor=colors.HexColor('#132938')),
    'contact': ParagraphStyle('contact', fontName='CN', fontSize=9, leading=13, textColor=colors.HexColor('#364755')),
    'section': ParagraphStyle('section', fontName='CNB', fontSize=11, leading=15, spaceBefore=7, spaceAfter=4, textColor=colors.HexColor('#163e55'), borderWidth=0, borderPadding=0),
    'body': ParagraphStyle('body', fontName='CN', fontSize=9.3, leading=13.7, wordWrap='CJK', spaceAfter=3, textColor=colors.HexColor('#202a31')),
    'line': ParagraphStyle('line', fontName='CNB', fontSize=9.3, leading=13.3, spaceAfter=2, wordWrap='CJK'),
    'stack': ParagraphStyle('stack', fontName='CN', fontSize=8.2, leading=11.5, spaceAfter=3, wordWrap='CJK', textColor=colors.HexColor('#53636e')),
}

def esc(value):
    return html.escape(value)

story = [Paragraph('张啸天', styles['name']),
         Paragraph('求职方向：AI Agent 开发实习生　｜　一周内到岗 · 每周五天 · 可实习 6 个月及以上', styles['contact']),
         Paragraph('手机：18727938568　｜　邮箱：z2907826848@163.com', styles['contact']), Spacer(1, 3)]
md = ['# 张啸天', '', '求职方向：AI Agent 开发实习生', '',
      '手机：18727938568｜邮箱：z2907826848@163.com', '',
      '一周内到岗｜每周五天｜可实习 6 个月及以上', '']
for title, rows in sections:
    heading = Paragraph(esc(title), styles['section'])
    parts = []
    md.extend(['## ' + title, ''])
    for row in rows:
        if row[0] == 'bullet':
            parts.append(Paragraph('• <b>' + esc(row[1]) + '：</b>' + esc(row[2]), styles['body']))
            md.append('- **' + row[1] + '：**' + row[2])
        elif row[0] == 'line':
            date_style = ParagraphStyle('date', parent=styles['line'], alignment=2, textColor=colors.HexColor('#53636e'))
            line = Table([[Paragraph(esc(row[1]), styles['line']), Paragraph(esc(row[2]), date_style)]], colWidths=[408,127])
            line.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'), ('LEFTPADDING',(0,0),(-1,-1),0),
                                     ('RIGHTPADDING',(0,0),(-1,-1),0), ('TOPPADDING',(0,0),(-1,-1),0),
                                     ('BOTTOMPADDING',(0,0),(-1,-1),2)]))
            parts.append(line)
            md.extend(['', '**' + row[1] + '**　' + row[2], ''])
        else:
            parts.append(Paragraph(esc(row[1]), styles['stack']))
            md.extend([row[1], ''])
    story.append(KeepTogether([heading, parts[0]]))
    story.extend(parts[1:])
    md.append('')

path = OUT / '张啸天_Agent实习_定向简历.pdf'
doc = SimpleDocTemplate(str(path), pagesize=A4, rightMargin=30, leftMargin=30,
                        topMargin=24, bottomMargin=24, title='张啸天｜AI Agent 开发实习', author='张啸天')
doc.build(story)
(OUT / '张啸天_Agent实习_定向简历.md').write_text('\n'.join(md), encoding='utf-8')
print(path)

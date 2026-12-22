import os
import time
import hashlib
import logging
from importlib.util import find_spec
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components
import html
import inspect
import json
import uuid
from PIL import Image
from agent_modeling.config import load_settings
from agent_modeling.storage.workspace import create_run_dir, clear_session_workspace, save_uploaded_file
from agent_modeling.storage.state import serialize_result_state
from agent_modeling.config import configure_tracing
from agent_modeling.documents.parser import DOCUMENT_SUFFIXES
from agent_modeling.documents.parser import parse_document
from agent_modeling.errors import AgentExecutionError, ConfigurationError, public_error_message, error_code
from agent_modeling.execution import launch_job, get_job, forget_job, summarize_events
from agent_modeling.startup import LazyEngine

logger = logging.getLogger(__name__)

# === 🚀 核心修复：解除 PIL 库对超大分辨率地质图的"像素炸弹"防爆限制 ===
Image.MAX_IMAGE_PIXELS = None

os.environ["FOR_DISABLE_CONSOLE_CTRL_HANDLER"] = "1"

# === Lazy imports for heavy modules (loaded only when needed) ===
_SessionStore = None
_cv2 = None
_pandas = None

def _get_session_store():
    global _SessionStore
    if _SessionStore is None:
        try:
            from agent_modeling.storage.mysql import MySQLSessionStore as DB
            _SessionStore = DB
        except ImportError:
            logger.exception("MySQL persistence dependency is unavailable")
            raise
    return _SessionStore

def _get_cv2():
    global _cv2
    if _cv2 is None:
        import cv2
        _cv2 = cv2
    return _cv2

def _get_pandas():
    global _pandas
    if _pandas is None:
        import pandas as pd
        _pandas = pd
    return _pandas


def result_record(value):
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    return {}


def render_text_extraction_result(info, key):
    info = result_record(info)
    strata = [result_record(row) for row in info.get("strata") or []]
    profiles = [result_record(row) for row in info.get("profiles") or []]
    st.caption(f"本次抽取：{len(strata)} 个地层实体，{len(profiles)} 条剖面信息。空白表示原文未提供或尚未确认。")
    for title, rows, fields in (
        ("🪨 地层实体", strata, {"formation": "地层名称", "formation_code": "原始地层代号",
            "formation_age_1": "主年代", "formation_age_code_1": "主年代代号",
            "formation_age_2": "次级年代", "formation_age_code_2": "次级年代代号",
            "province": "省份", "distribution": "分布", "rock_features": "岩石特征", "confidence": "模型自评置信度"}),
        ("⛰️ 剖面信息", profiles, {"name": "剖面名称", "formation": "对应地层", "thickness": "原文厚度",
            "location": "位置", "underlying_stratum": "下伏层", "overlying_stratum": "上覆层",
            "rock_combination": "岩石组合", "confidence": "模型自评置信度"}),
    ):
        st.markdown(f"##### {title}（{len(rows)}）")
        if rows:
            st.dataframe([{label: row.get(field) for field, label in fields.items()} for row in rows],
                         hide_index=True, width="stretch")
        else:
            st.info("本次未抽取到" + ("地层实体。" if rows is strata else "剖面信息。"))
    st.download_button("下载地层与剖面完整结果（JSON）",
                       data=json.dumps({"strata": strata, "profiles": profiles}, ensure_ascii=False, indent=2, default=str),
                       file_name="text_extraction.json", mime="application/json", key=f"text_export_{key}")
    return strata, profiles


def render_execution_details(result, key):
    if result.get("langfuse_trace_url"):
        st.link_button("在 Langfuse 查看调用链与评测", result["langfuse_trace_url"])
    pipeline = result.get("pipeline") or {}
    checks = (result.get("final_boreholes") or {}).get("fusion_validation") or []
    review = pipeline.get("semantic_review") or (checks[-1].get("semantic_review") if checks else None)
    if review:
        with st.expander("语义复核结果"):
            st.write(f"状态：{review['status']}")
            if review.get("summary"):
                st.write(review["summary"])
            if review.get("issues"):
                st.json(review["issues"])
    metrics = result.get("execution_metrics") or {}
    if metrics:
        cols = st.columns(4)
        cols[0].metric("累计执行用时", f"{metrics.get('wall_duration_ms', 0) / 1000:.1f} 秒")
        cols[1].metric("模型调用", metrics.get("model_calls", 0))
        if metrics.get("model_retries"):
            cols[1].caption(f"其中 {metrics['model_retries']} 次为接口重试")
        cols[2].metric("已记录 Token", metrics.get("input_tokens", 0) + metrics.get("output_tokens", 0))
        cost = metrics.get("total_cost")
        cols[3].metric("模型估算费用", f"{cost:.6f} {metrics.get('currency') or ''}" if cost is not None else "未完整计价")
        if metrics.get("usage_unknown_calls") or metrics.get("cost_unknown_calls"):
            st.caption(f"{metrics.get('usage_unknown_calls', 0)} 次调用未返回用量；"
                       f"{metrics.get('cost_unknown_calls', 0)} 次调用缺少完整计价信息。")
    events = result.get("call_events") or []
    if events:
        with st.expander("逐次调用记录"):
            st.dataframe(events, width="stretch")
    evidence = result.get("evidence") or []
    if evidence:
        with st.expander("字段证据与来源"):
            st.dataframe([{k: e.get(k) for k in ("evidence_id", "source_kind", "document_id", "block_id", "field", "value", "quote")}
                          | {"location": json.dumps(e.get("source", {}), ensure_ascii=False), "verified": e.get("verified")}
                          for e in evidence], width="stretch")
    provenance = ((result.get("final_boreholes") or {}).get("field_provenance") or
                  (result.get("pipeline") or {}).get("rows") or [])
    if provenance:
        with st.expander("融合字段与证据对应"):
            st.json(provenance)


@st.fragment(run_every="1s")
def poll_active_task():
    active = st.session_state.get("active_task")
    if not active:
        return
    job = get_job(active["task_id"])
    if job is None:
        st.info("后台进程已变化；可在任务记录中查看已保存的状态。")
        st.session_state.is_processing = False
        st.session_state.active_task = None
        return
    if not job.done():
        st.info("任务正在后台执行，可停止后续调用和计算。")
        engine = st.session_state.master_agent
        events = engine.task_store.events(active["task_id"])
        if events:
            latest = events[-1]
            labels = {"workflow": "执行分析", "pin_inputs": "准备资料", "parse_documents": "解析报告",
                      "decider": "识别任务", "text_agent": "抽取报告信息", "image_agent": "识别图件",
                      "borehole_text": "抽取报告信息", "borehole_image": "识别图件",
                      "kg_agent": "构建知识图谱", "prepare_boreholes": "准备钻孔数据",
                      "fusion": "融合图文资料", "validation": "校验结果", "spatial": "生成钻孔"}
            statuses = {"started": "进行中", "success": "已完成", "failed": "失败",
                        "interrupted": "等待确认", "cancelled": "已取消", "skipped": "已跳过"}
            name, status = latest["name"], latest["status"]
            st.caption(f"{labels.get(name, name)} · {statuses.get(status, status)}")
        return
    try:
        result = job.result()
        safe_result = serialize_result_state(result)
        db.add_message(active["session_id"], "assistant", result.get("final_response", ""),
                       result.get("next_step"), safe_result, file_path=active.get("file_path"),
                       file_type=active.get("file_type"))
    except BaseException as exc:
        logger.exception("Background task failed")
        st.session_state.task_error = str(exc) if isinstance(exc, ValueError) else "后台任务未完成，请查看任务记录。"
    finally:
        forget_job(active["task_id"])
        st.session_state.active_task = None
        st.session_state.is_processing = False
        st.session_state.pending_prompt = None
        st.session_state.uploader_key += 1
    st.rerun()


def resume_task_in_background(engine, task, session_id, corrections):
    task_id = task["task_id"]
    launch_job(task_id, engine.resume, task_id=task_id, corrections=corrections,
               session_id=session_id, expected_version=task["version"])
    st.session_state.active_task = {"task_id": task_id, "session_id": session_id}
    st.session_state.is_processing = True
    st.session_state.pending_prompt = None
    st.rerun()


def render_native_confirmation(task, engine, session_id):
    pending = task.get("interrupts") or []
    if not pending:
        return
    request = pending[0]["value"]
    st.info("工作流已在 LangGraph 确认节点暂停。提交后从该节点继续，等待期间不占用后台工作线程。")
    with st.form(f"native_confirm_{task['task_id']}_{task['version']}"):
        answers = []
        for question in request["questions"]:
            key = question["question_id"]
            st.write(question["message"])
            if question["kind"] == "default_thickness":
                st.write(f"分区：{question['part_code']}；地层：{question['formation']}；默认厚度：{question['thickness']} 米")
                action = st.selectbox("厚度处理方式", ["接受默认建模假设", "填写人工厚度", "暂不确定，稍后处理"], index=0, key=f"action_{key}")
                # Always show the numeric input: form widgets do not rerun the script on selection.
                thickness = st.number_input("人工厚度（米，仅选择填写人工厚度时生效）", min_value=0.001,
                                            value=float(question.get("thickness") or 30), key=f"thickness_{key}")
                answers.append({"question_id": key,
                    "action": "accept_default" if action == "接受默认建模假设" else
                              "set_thickness" if action == "填写人工厚度" else "defer",
                    **({"thickness": thickness} if action == "填写人工厚度" else {})})
            else:
                st.write(f"图例 {question['legend_id']}：{question['legend_text']}")
                image_path, bbox = question.get("image_path"), question.get("bbox", [])
                if image_path and os.path.isfile(image_path):
                    try:
                        with Image.open(image_path) as picture:
                            st.image(picture.copy(), caption="原始地质图，可对照图斑与图例", width=650)
                            if len(bbox) == 4 and bbox[2] > bbox[0] >= 0 and bbox[3] > bbox[1] >= 0:
                                st.image(picture.crop(tuple(bbox)), caption="对应图例裁剪")
                    except (OSError, ValueError):
                        st.caption("图件预览不可用，可依据下方候选证据复核。")
                candidates = question["candidates"]
                labels = {c["entity_id"]: f"{c['formation']} · {c.get('formation_code') or '无代号'}" for c in candidates}
                selected = st.selectbox("选择对应地层（不选择表示尚未确定）", list(labels), index=None,
                                        format_func=lambda value: labels[value], key=f"mapping_{key}")
                st.json(candidates)
                if not candidates:
                    st.warning("暂无地层候选，请使用下方表单补充文本或更换图件后重新提取。")
                answers.append({"question_id": key, "action": "select_formation" if selected else "defer",
                                "entity_id": selected or ""})
        reason = st.text_area("补充说明（可留空）", key=f"native_reason_{task['task_id']}_{task['version']}")
        st.caption("厚度默认接受现有建模假设；地层可以暂不选择。未确定项目会保留为待办，不进入依赖它的空间计算。")
        submitted = st.form_submit_button("提交确认并继续工作流", disabled=st.session_state.is_processing)
    if submitted:
        if all(answer["action"] == "defer" for answer in answers) and not reason.strip():
            st.info("已保留当前待确认项，可稍后选择或在下方补充资料。")
            return
        resume_task_in_background(engine, task, session_id,
                                  {"confirmation_answers": answers, "reason": reason})


def render_task_controls(session_id):
    engine = st.session_state.master_agent
    if engine is None or session_id is None:
        return
    if st.session_state.get("task_error"):
        st.error(st.session_state.pop("task_error"))
    tasks = engine.list_tasks(session_id)
    if not tasks:
        return
    task_status = {"completed": "已完成", "awaiting_review": "待复核", "failed": "失败",
                   "cancelled": "已取消", "running": "执行中"}
    with st.expander("任务记录与复核", expanded=any(t["status"] in {"awaiting_review", "failed"} for t in tasks)):
        task = st.selectbox("选择任务", tasks, format_func=lambda t:
                            f"{t['task_id'][:8]} · 第 {t['version']} 版 · {task_status.get(t['status'], t['status'])}",
                            key=f"review_task_{session_id}")
        task = engine.get_task(task["task_id"], session_id=session_id)
        snapshot = task.get("snapshot") or {}
        st.caption(f"任务标识：{task['task_id']}")
        pending = [issue for issue in task.get("issues", []) if issue["status"] == "open"]
        for issue in pending:
            st.warning(f"{issue['message']}" + (f"（字段：{issue['field']}）" if issue.get("field") else ""))
        if task["status"] == "failed" and task.get("resume_stage") == "parse_documents":
            st.info(f"这里显示的是第 {task['version']} 版保存的失败记录。点击下面按钮，将使用已保存报告创建新版本并重试，无需重新上传。")
            for error in snapshot.get("errors", []):
                if error.get("diagnostic"):
                    with st.expander("解析失败诊断"):
                        st.json(error["diagnostic"])
            if st.button("使用已保存报告重新解析", type="primary", width="stretch",
                         key=f"retry_parse_{task['task_id']}_{task['version']}", disabled=st.session_state.is_processing):
                resume_task_in_background(engine, task, session_id,
                                          {"stage": "parse_documents", "reason": "使用已保存报告重新解析"})
        render_execution_details(snapshot, f"task_{task['task_id']}")
        if any(snapshot.get(field) is not None for field in
               ("final_text_info", "final_image_analysis", "final_kg", "final_boreholes")):
            render_analysis_result(snapshot.get("next_step"), snapshot, msg_id=f"task_{task['task_id']}")
        if task["status"] not in {"awaiting_review", "cancelled", "failed"}:
            return
        render_native_confirmation(task, engine, session_id)
        if task.get("interrupts"):
            st.caption("无法确认时，可在下方补充资料或修正配置，重新进入相应阶段。")
        choices = ["重试当前阶段"]
        if snapshot.get("pipeline"):
            choices = ["修正地层配置", "补充文本并重新提取", "重新识别图件", "重试当前阶段"]
            if not snapshot["pipeline"]["supplied_csv"]:
                choices.insert(3, "重新融合")
            if task.get("interrupts"):
                choices.remove("重试当前阶段")
        elif snapshot.get("task_type") == "text":
            choices = ["补充文本并重新提取", "重试当前阶段"]
        elif snapshot.get("task_type") == "image":
            choices = ["重新识别图件", "重试当前阶段"]
        elif task.get("resume_stage") == "parse_documents":
            choices = ["重试当前阶段", "替换报告并重新解析"]
        mode = st.selectbox("处理方式", choices, key=f"review_mode_{task['task_id']}")
        with st.form(f"review_{task['task_id']}_{task['version']}"):
            corrections = {}
            if mode == "修正地层配置":
                from agent_modeling.fusion import CSV_COLUMNS
                existing = snapshot.get("pipeline", {}).get("rows") or [{k: "" for k in CSV_COLUMNS}]
                rows = [{k: row.get(k, "") for k in CSV_COLUMNS} for row in existing]
                edited = st.data_editor(rows, num_rows="dynamic", width="stretch")
                corrections["rows"] = edited.to_dict("records") if hasattr(edited, "to_dict") else edited
                corrections["confirm_all"] = st.checkbox("全部填写值已由我核实，作为人工确认值保存", value=False)
            elif mode == "补充文本并重新提取":
                corrections.update(stage="text", text=st.text_area("修正后的完整报告文本", snapshot.get("input_text", ""), height=200))
            elif mode == "重新识别图件":
                corrections.update(stage="image")
                replacement = st.file_uploader("可选：上传替换图件", type=["png", "jpg", "jpeg"])
            elif mode == "替换报告并重新解析":
                corrections.update(stage="parse_documents")
                reports = st.file_uploader("可选：上传替换报告（留空则重用已保存报告）", type=[suffix.lstrip('.') for suffix in DOCUMENT_SUFFIXES],
                                           accept_multiple_files=True)
            elif mode == "重新融合":
                corrections["stage"] = "fusion"
            corrections["reason"] = st.text_area("修正说明或重试原因（可留空）")
            continued = st.form_submit_button("保存修正并继续", disabled=st.session_state.is_processing)
        if continued:
            if mode == "重新识别图件" and replacement is not None:
                corrections["image_path"] = save_uploaded_file(replacement, session_id, uuid.uuid4().hex)
            if mode == "替换报告并重新解析":
                if reports:
                    corrections["document_paths"] = [save_uploaded_file(report, session_id, uuid.uuid4().hex) for report in reports]
            resume_task_in_background(engine, task, session_id, corrections)

# === 启动流程 ===
HAS_INTERACTIVE = find_spec("streamlit_image_coordinates") is not None

load_settings()

ENV_API_KEY = os.getenv("DASHSCOPE_API_KEY")
configure_tracing()

st.set_page_config(page_title="基于多智能体的三维地质建模钻孔数据生成", page_icon="🌍", layout="wide", initial_sidebar_state="expanded")

try:
    if "session_store" not in st.session_state:
        st.session_state.session_store = _get_session_store()()
    db = st.session_state.session_store
    if time.monotonic() - st.session_state.get("database_checked_at", float("-inf")) > 30:
        if not db.check_connection():
            st.error("⚠️ 数据库连接失败。")
            st.stop()
        st.session_state.database_checked_at = time.monotonic()
except Exception:
    logger.exception("Database initialization failed")
    st.error("数据库初始化错误")
    st.stop()

# MySQLSessionStore reloads api_key.env; reapply explicit telemetry policy afterward.
configure_tracing()

# === 全局状态初始化 ===
if "master_agent" not in st.session_state: st.session_state.master_agent = None
if "current_session_id" not in st.session_state: st.session_state.current_session_id = None
if "uploader_key" not in st.session_state: st.session_state.uploader_key = 0

# === 核心状态：控制输入框与终止按钮的自动变换 ===
if "is_processing" not in st.session_state: st.session_state.is_processing = False
if "pending_prompt" not in st.session_state: st.session_state.pending_prompt = None

if "app_initialized" not in st.session_state:
    st.session_state.app_initialized = True

st.markdown(f"<style>{Path(__file__).with_name('workspace.css').read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True)


def safe_get(obj, key):
    if isinstance(obj, dict): return obj.get(key)
    return getattr(obj, key, None)


def build_langchain_history(history, max_messages=20):
    """Convert persisted MySQL messages into bounded LangChain chat context."""
    from langchain_core.messages import AIMessage, HumanMessage

    converted = []
    for item in (history or [])[-max_messages:]:
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        if item.get("role") == "user":
            converted.append(HumanMessage(content=content))
        elif item.get("role") == "assistant":
            converted.append(AIMessage(content=content))
    return converted


def highlight_contour_on_image(image_path, contour, color=(0, 0, 255), thickness=5):
    import numpy as np
    if not os.path.exists(image_path): return None
    cv2 = _get_cv2()
    img_bgr = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img_bgr is None: return None
    pts = np.array(contour, dtype=np.int32)
    overlay = img_bgr.copy()
    cv2.fillPoly(overlay, [pts], (0, 200, 0))
    img_bgr = cv2.addWeighted(overlay, 0.4, img_bgr, 0.6, 0)
    cv2.polylines(img_bgr, [pts], True, color, thickness)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(img_rgb)


@st.dialog("🌍 地质图交互查看器", width="large")
def show_geo_viewer_modal(image_path, legends, unique_key):
    st.info("💡 提示：点击图片任意区域，AI 将实时分割该区域并识别对应的地质含义。")
    col1, col2 = st.columns([2, 1])

    region_state_key = f"last_region_{unique_key}"
    session_legends_key = f"legends_cache_{unique_key}"

    if region_state_key not in st.session_state: st.session_state[region_state_key] = None

    with col1:
        DISPLAY_WIDTH = 700
        try:
            original_img = Image.open(image_path)
            orig_w, orig_h = original_img.size
            scale_factor = orig_w / DISPLAY_WIDTH
        except Exception:
            logger.exception("Failed to load image in interactive viewer: %s", image_path)
            st.error("无法加载图片")
            return

        from streamlit_image_coordinates import streamlit_image_coordinates
        coords = streamlit_image_coordinates(image_path, width=DISPLAY_WIDTH, key=f"modal_coords_{unique_key}")

        if coords:
            last_coords_key = f"last_coords_{unique_key}"
            current_coords_str = f"{coords['x']},{coords['y']}"
            if st.session_state.get(last_coords_key) != current_coords_str:
                st.session_state[last_coords_key] = current_coords_str
                click_x = coords['x'] * scale_factor
                click_y = coords['y'] * scale_factor

                if st.session_state.master_agent:
                    with st.spinner("🧠 正在进行机器视觉拓扑分割与多模态识别..."):
                        region = st.session_state.master_agent.image_bot.identify_clicked_region(
                            image_path, (click_x, click_y), st.session_state[session_legends_key]
                        )
                        st.session_state[region_state_key] = region

                        if region and hasattr(region, 'matched_legend_id'):
                            for leg in st.session_state[session_legends_key]:
                                leg_id = leg.get('id') if isinstance(leg, dict) else getattr(leg, 'id', None)
                                if leg_id == region.matched_legend_id:
                                    geo_data = region.geo if hasattr(region, 'geo') else region.get('geo', {})
                                    unit_name = getattr(geo_data, 'unit_name', '') if not isinstance(geo_data,
                                                                                                     dict) else geo_data.get(
                                        'unit_name', '')
                                    sym_data = getattr(geo_data, 'symbol', {}) if not isinstance(geo_data,
                                                                                                 dict) else geo_data.get(
                                        'symbol', {})

                                    if isinstance(leg, dict):
                                        leg['is_recognized'] = True
                                        leg['legend_text'] = unit_name
                                        if isinstance(sym_data, dict):
                                            leg['symbol'] = sym_data
                                        else:
                                            leg['symbol'] = sym_data.model_dump() if hasattr(sym_data,
                                                                                             'model_dump') else sym_data.dict()
                                    else:
                                        leg.is_recognized = True
                                        leg.legend_text = unit_name
                                        leg.symbol = sym_data
                                    break

        selected_region = st.session_state.get(region_state_key)
        if selected_region:
            cnt = selected_region.contour if hasattr(selected_region, 'contour') else selected_region.get('contour')
            hl_img = highlight_contour_on_image(image_path, cnt)
            if hl_img: st.image(hl_img, caption="✅ 拓扑分割结果 (高亮区域)", width=DISPLAY_WIDTH)

    with col2:
        selected_region = st.session_state.get(region_state_key)
        if selected_region:
            if hasattr(selected_region, 'geo'):
                geo = selected_region.geo.model_dump() if hasattr(selected_region.geo,
                                                                  'model_dump') else selected_region.geo.dict()
            elif isinstance(selected_region, dict):
                geo = selected_region.get('geo', {})
            else:
                geo = {}

            sym_obj = geo.get('symbol', {})
            if isinstance(sym_obj, dict):
                sym_str = sym_obj.get('symbol_terminal') or sym_obj.get('terminal') or sym_obj.get(
                    'symbol_final') or sym_obj.get('final') or sym_obj.get('base') or 'N/A'
            else:
                sym_str = getattr(sym_obj, 'terminal', None) or getattr(sym_obj, 'final', None) or getattr(sym_obj,
                                                                                                           'base',
                                                                                                           None) or 'N/A'

            st.markdown(f"""
            <div class="geo-card">
                <h3 style="margin-top:0">📍 区域详情</h3>
                <p><b>地质单元:</b><br>{geo.get('unit_name', '解析失败/待解析')}</p>
                <p><b>地质符号:</b> <span style="color:red; font-size:1.2em; font-weight:bold">{sym_str}</span></p>
                <hr>
                <p style="font-size:0.9em; color:#666;">
                   <b>匹配图例ID:</b> {geo.get('legend_id')}<br>
                   <b>置信度:</b> {geo.get('match_score', 'N/A')}%<br>
                   <b>主色调:</b> {geo.get('legend_color_rgb')}
                </p>
            </div>
            """, unsafe_allow_html=True)

            with st.expander("📄 查看底层提取 JSON 结构", expanded=False):
                try:
                    if isinstance(selected_region, dict):
                        display_json = {k: v for k, v in selected_region.items() if k != 'contour'}
                    else:
                        display_json = selected_region.model_dump() if hasattr(selected_region, 'model_dump') else (
                            selected_region.dict() if hasattr(selected_region, 'dict') else vars(selected_region))
                        if 'contour' in display_json:
                            del display_json['contour']

                    st.json(display_json)
                except Exception:
                    logger.exception("Unable to render selected region as JSON")
                    st.warning("JSON 数据暂时无法显示，请查看服务日志。（错误码：SERIALIZATION_ERROR）")

        else:
            st.info("👈 请在左侧点击想要解析的地质区块...")

        current_legends = st.session_state.get(session_legends_key, [])
        with st.expander(f"🧩 已识别特征库 ({len(current_legends)})", expanded=True):
            if current_legends:
                html_str = ""
                sorted_legends = sorted(current_legends, key=lambda x: (
                    not (x.get('is_recognized') if isinstance(x, dict) else getattr(x, 'is_recognized', False)),
                    (x.get('id') if isinstance(x, dict) else getattr(x, 'id', 0))))
                for leg in sorted_legends[:20]:
                    if isinstance(leg, dict):
                        is_rec = leg.get('is_recognized', False)
                        b64 = leg.get('color_patch_base64')
                        txt = leg.get('legend_text', '待解析')

                        sym_dict = leg.get('symbol', {})
                        if isinstance(sym_dict, dict):
                            sym = sym_dict.get('symbol_final', '') or sym_dict.get('final', '')
                        else:
                            sym = getattr(sym_dict, 'final', '') or getattr(sym_dict, 'symbol_final', '')
                    else:
                        is_rec = getattr(leg, 'is_recognized', False)
                        b64 = getattr(leg, 'color_patch_base64', None)
                        txt = getattr(leg, 'legend_text', '待解析')
                        sym_obj = getattr(leg, 'symbol', None)
                        sym = getattr(sym_obj, 'final', '') if sym_obj else ''

                    status_icon = "✅" if is_rec else "⏳"
                    img_src = f"data:image/jpeg;base64,{b64}" if b64 else ""
                    txt_str = str(txt) if txt else "待解析"
                    html_str += f"""
                    <div class="legend-row">
                        <img src="{img_src}" class="legend-img"/>
                        <div style="flex:1">
                            <div style="font-size:0.8em; font-weight:bold">{status_icon} {txt_str[:12]}...</div>
                            <div style="font-size:0.7em; color:red">{sym}</div>
                        </div>
                    </div>
                    """
                st.markdown(html_str, unsafe_allow_html=True)


def generate_kg_html(text, nodes, edges):
    safe_text = html.escape(text)
    vis_nodes = []
    node_ids = set()
    for n in nodes:
        n_dict = n if isinstance(n, dict) else (n.model_dump() if hasattr(n, 'model_dump') else n.dict())
        node_id = n_dict.get('id', '')
        if not node_id: continue
        node_ids.add(node_id)
        label = f"{node_id}\\n({n_dict.get('type', 'Unknown')})"
        vis_nodes.append({"id": node_id, "label": label, "title": n_dict.get('properties', '')})

    vis_edges = []
    for e in edges:
        e_dict = e if isinstance(e, dict) else (e.model_dump() if hasattr(e, 'model_dump') else e.dict())
        vis_edges.append({
            "from": e_dict.get('source'),
            "to": e_dict.get('target'),
            "label": e_dict.get('relation'),
            "title": e_dict.get('description', '')
        })

    sorted_nodes = sorted(list(node_ids), key=len, reverse=True)
    for node_id in sorted_nodes:
        safe_node_id = html.escape(node_id)
        if safe_node_id in safe_text:
            span_html = f'<span id="entity-{node_id}" data-id="{node_id}" class="entity-span">{safe_node_id}</span>'
            safe_text = safe_text.replace(safe_node_id, span_html)

    safe_text = safe_text.replace("\\n", "<br>").replace("\\r", "").replace("\n", "<br>")

    template = """
    <!DOCTYPE html>
    <html>
    <head>
      <meta charset="utf-8">
      <script type="text/javascript" src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
      <style>
        body, html { margin: 0; padding: 0; height: 100%; font-family: 'Microsoft YaHei', sans-serif; overflow: hidden; background: #fff;}
        #container { display: flex; width: 100%; height: 100%; position: relative; }
        #text-pane { width: 45%; height: 100%; overflow-y: auto; padding: 25px; box-sizing: border-box; border-right: 2px solid #e0e0e0; font-size: 14px; line-height: 1.9; color: #444; background: #fafafa; }
        #graph-pane { width: 55%; height: 100%; box-sizing: border-box; background: #ffffff; }
        .entity-span { background-color: #dcedc8; border-radius: 4px; padding: 2px 4px; cursor: pointer; border: 1px solid #c5e1a5; font-weight: 600; color: #33691e; transition: all 0.3s; }
        .entity-span:hover { background-color: #aed581; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        .entity-active { background-color: #ffcc80 !important; border-color: #ff9800 !important; color: #e65100 !important; box-shadow: 0 2px 8px rgba(255,152,0,0.4); }
        #svg-overlay { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; z-index: 100; }
        path.connection-line { fill: none; stroke: #ff9800; stroke-width: 3; stroke-dasharray: 6,6; animation: dash 1s linear infinite; filter: drop-shadow(0 2px 2px rgba(255,152,0,0.3)); }
        @keyframes dash { to { stroke-dashoffset: -12; } }
        #text-pane::-webkit-scrollbar { width: 6px; }
        #text-pane::-webkit-scrollbar-track { background: transparent; }
        #text-pane::-webkit-scrollbar-thumb { background: #ccc; border-radius: 3px; }
      </style>
    </head>
    <body>
      <div id="container">
        <div id="text-pane">{{TEXT_CONTENT}}</div>
        <div id="graph-pane"></div>
        <svg id="svg-overlay">
          <path id="active-line" class="connection-line" d=""></path>
        </svg>
      </div>
      <script>
        const nodesData = {{NODES_JSON}};
        const edgesData = {{EDGES_JSON}};
        const container = document.getElementById('graph-pane');
        const data = { nodes: new vis.DataSet(nodesData), edges: new vis.DataSet(edgesData) };
        const options = {
            physics: { enabled: true, solver: 'forceAtlas2Based', stabilization: { iterations: 150 } },
            nodes: { shape: 'box', margin: 12, color: { background: '#e3f2fd', border: '#2196f3', highlight: { background: '#ffe0b2', border: '#ff9800' } }, font: { size: 14, multi: true } },
            edges: { arrows: 'to', color: '#bbdefb', smooth: { type: 'cubicBezier' } },
            interaction: { hover: true, zoomView: true }
        };
        const network = new vis.Network(container, data, options);
        const activeLine = document.getElementById('active-line');
        const textPane = document.getElementById('text-pane');
        let selectedNodeId = null;

        function updateLine() {
            if (!selectedNodeId) { activeLine.setAttribute('d', ''); return; }
            const span = document.getElementById('entity-' + selectedNodeId);
            if (!span) { activeLine.setAttribute('d', ''); return; }

            const spanRect = span.getBoundingClientRect();
            const textPaneRect = textPane.getBoundingClientRect();
            const startX = spanRect.right;
            const startY = spanRect.top + spanRect.height / 2;

            if(startY < textPaneRect.top || startY > textPaneRect.bottom) {
                 activeLine.setAttribute('d', ''); return;
            }

            const nodePos = network.getPosition(selectedNodeId);
            const domPos = network.canvasToDOM(nodePos);
            const graphRect = container.getBoundingClientRect();
            const endX = graphRect.left + domPos.x;
            const endY = graphRect.top + domPos.y;

            const cp1X = startX + (endX - startX) * 0.4;
            const cp1Y = startY;
            const cp2X = endX - (endX - startX) * 0.4;
            const cp2Y = endY;

            const d = `M ${startX} ${startY} C ${cp1X} ${cp1Y}, ${cp2X} ${cp2Y}, ${endX} ${endY}`;
            activeLine.setAttribute('d', d);
        }

        document.querySelectorAll('.entity-span').forEach(span => {
            span.addEventListener('click', function() {
                const nodeId = this.getAttribute('data-id');
                selectedNodeId = nodeId;
                network.selectNodes([nodeId]);
                network.focus(nodeId, { scale: 1.2, animation: true });
                document.querySelectorAll('.entity-span').forEach(s => s.classList.remove('entity-active'));
                this.classList.add('entity-active');
                updateLine();
            });
        });

        network.on('click', function(properties) {
            if (properties.nodes.length > 0) {
                const nodeId = properties.nodes[0];
                selectedNodeId = nodeId;
                const span = document.getElementById('entity-' + nodeId);
                document.querySelectorAll('.entity-span').forEach(s => s.classList.remove('entity-active'));
                if (span) {
                    span.scrollIntoView({ behavior: 'smooth', block: 'center' });
                    span.classList.add('entity-active');
                }
                updateLine();
            } else {
                selectedNodeId = null;
                updateLine();
                document.querySelectorAll('.entity-span').forEach(s => s.classList.remove('entity-active'));
            }
        });

        network.on('dragging', updateLine);
        network.on('zoom', updateLine);
        network.on('animationIteration', updateLine);
        network.on('afterDrawing', updateLine);
        textPane.addEventListener('scroll', updateLine);
        window.addEventListener('resize', updateLine);
      </script>
    </body>
    </html>
    """
    import json
    return template.replace("{{TEXT_CONTENT}}", safe_text).replace("{{NODES_JSON}}", json.dumps(vis_nodes)).replace(
        "{{EDGES_JSON}}", json.dumps(vis_edges))


def render_analysis_result(decision, result_state, image_path=None, msg_id=None):
    image_path = safe_get(result_state, "image_path") or image_path
    thought_log = (safe_get(result_state, 'turn_thought_log') or
                   safe_get(result_state, 'thought_log'))
    if thought_log:
        with st.expander("🛠️ 智能体思考与调用路径", expanded=False):
            st.markdown('<div class="thought-process">', unsafe_allow_html=True)
            for log in thought_log:
                st.markdown(f'<div class="thought-item">{log}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

    st.caption("🔍 智能体调度路径")
    c1, c2, c3 = st.columns(3)

    def style(t):
        return "agent-active" if decision == t else "agent-inactive"

    with c1:
        st.markdown(f'<span class="agent-box {style("extract_text_info")}">📄 文本信息</span>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<span class="agent-box {style("analyze_image")}">🖼️ 图件</span>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<span class="agent-box {style("generate_boreholes")}">🕳️ 虚拟钻孔</span>', unsafe_allow_html=True)

    final_text_info = safe_get(result_state, 'final_text_info')
    if final_text_info is not None:
        strata, profiles = render_text_extraction_result(final_text_info, msg_id or "current")
        source_text = final_text_info.get('source_text', '') if isinstance(final_text_info, dict) else getattr(
            final_text_info, 'source_text', '')

        if source_text and decision == "extract_text_info":
            nodes_dict = {}
            edges_list = []

            for s in strata:
                s_dict = s if isinstance(s, dict) else (s.model_dump() if hasattr(s, 'model_dump') else s.dict())
                f_name = s_dict.get('formation')
                age_name = s_dict.get('formation_age_1')
                if f_name:
                    nodes_dict[f_name] = {"id": f_name, "type": "地层", "properties": s_dict.get('rock_features') or ''}
                if age_name:
                    nodes_dict[age_name] = {"id": age_name, "type": "年代",
                                            "properties": s_dict.get('formation_age_code_1') or ''}
                if f_name and age_name:
                    edges_list.append(
                        {"source": f_name, "target": age_name, "relation": "属于地质年代", "description": ""})

            for p in profiles:
                p_dict = p if isinstance(p, dict) else (p.model_dump() if hasattr(p, 'model_dump') else p.dict())
                p_name = p_dict.get('name')
                p_form = p_dict.get('formation')
                if p_name:
                    nodes_dict[p_name] = {"id": p_name, "type": "地层剖面",
                                          "properties": p_dict.get('rock_combination') or ''}
                if p_name and p_form:
                    if p_form not in nodes_dict:
                        nodes_dict[p_form] = {"id": p_form, "type": "地层", "properties": ""}
                    edges_list.append({"source": p_name, "target": p_form, "relation": "包含地层", "description": ""})

            nodes_list = list(nodes_dict.values())

            if nodes_list:
                st.markdown("##### 🕸️ 文本实体抽取与原文溯源交互面板")
                st.caption("💡 提示：点击左侧文本的高亮地质实体，或右侧的图谱节点，可动态追踪知识抽取的来源对应关系！")
                html_content = generate_kg_html(source_text, nodes_list, edges_list)
                components.html(html_content, height=600, scrolling=False)

    final_image_analysis = safe_get(result_state, 'final_image_analysis')
    if final_image_analysis is not None:
        summary = final_image_analysis.get('summary', '') if isinstance(final_image_analysis, dict) else getattr(
            final_image_analysis, 'summary', '')
        st.info(summary)

        annotated_map_base64 = final_image_analysis.get('annotated_map_base64') if isinstance(final_image_analysis,
                                                                                              dict) else getattr(
            final_image_analysis, 'annotated_map_base64', None)
        cropped_legend_base64 = final_image_analysis.get('cropped_legend_base64') if isinstance(final_image_analysis,
                                                                                                dict) else getattr(
            final_image_analysis, 'cropped_legend_base64', None)
        artifacts_dir = final_image_analysis.get('artifacts_dir') if isinstance(final_image_analysis, dict) else getattr(
            final_image_analysis, 'artifacts_dir', None)
        annotated_map_path = os.path.join(artifacts_dir, "legend_items_detected.jpg") if artifacts_dir else ""
        cropped_legend_path = os.path.join(artifacts_dir, "cropped_legend.jpg") if artifacts_dir else ""

        if (annotated_map_base64 or cropped_legend_base64 or
                os.path.exists(annotated_map_path) or os.path.exists(cropped_legend_path)):
            st.markdown("##### 🎯 智能图例区域定位")
            cols = st.columns(2)
            if annotated_map_base64 or os.path.exists(annotated_map_path):
                with cols[0]:
                    annotated_source = (f"data:image/jpeg;base64,{annotated_map_base64}"
                                        if annotated_map_base64 else annotated_map_path)
                    st.image(annotated_source, caption="🗺️ 自动圈定的图例分布区",
                             width="stretch")
            if cropped_legend_base64 or os.path.exists(cropped_legend_path):
                with cols[1]:
                    cropped_source = (f"data:image/jpeg;base64,{cropped_legend_base64}"
                                      if cropped_legend_base64 else cropped_legend_path)
                    st.image(cropped_source, caption="✂️ 精确截取的图例内容",
                             width="stretch")

        legends = final_image_analysis.get('legends', []) if isinstance(final_image_analysis, dict) else getattr(
            final_image_analysis, 'legends', [])
        if legends:
            with st.expander(f"🧩 提取到的图例基准特征库 ({len(legends)} 个)", expanded=True):
                display_legends = []
                for leg in legends:
                    leg_dict = leg if isinstance(leg, dict) else (
                        leg.model_dump() if hasattr(leg, 'model_dump') else leg.dict())
                    display_legends.append({
                        "ID": leg_dict.get("id"),
                        "主色调(RGB)": str(leg_dict.get("avg_color")),
                        "地层属性": leg_dict.get("legend_text", "待交互时智能解析...")
                    })
                st.dataframe(display_legends, hide_index=True)

            if image_path and os.path.exists(image_path) and HAS_INTERACTIVE:
                btn_key = f"btn_view_{msg_id}" if msg_id else f"btn_view_temp_{hashlib.md5(image_path.encode()).hexdigest()}"
                if st.button("🔍 打开交互式图解窗口", key=btn_key, width="stretch", type="primary"):
                    session_legends_key = f"legends_cache_{btn_key}"
                    if session_legends_key not in st.session_state:
                        st.session_state[session_legends_key] = legends
                    show_geo_viewer_modal(image_path, st.session_state[session_legends_key], unique_key=btn_key)
            elif not HAS_INTERACTIVE:
                st.warning("缺少交互组件。请在终端执行 `pip install streamlit-image-coordinates` 后重启。")

    final_kg = safe_get(result_state, 'final_kg')
    if final_kg is not None:
        kg = result_record(final_kg)
        nodes, edges = kg.get("nodes") or [], kg.get("edges") or []
        st.caption(f"知识图谱成果：{len(nodes)} 个节点，{len(edges)} 条关系。")
        if nodes:
            st.dataframe([{key: json.dumps(value, ensure_ascii=False, default=str) if isinstance(value, (dict, list)) else value
                           for key, value in result_record(node).items()} for node in nodes], width="stretch", hide_index=True)
        if edges:
            st.dataframe([{key: json.dumps(value, ensure_ascii=False, default=str) if isinstance(value, (dict, list)) else value
                           for key, value in result_record(edge).items()} for edge in edges], width="stretch", hide_index=True)
        if not nodes and not edges:
            st.info("本次未生成知识图谱节点或关系。")
        st.download_button("下载知识图谱（JSON）", data=json.dumps(kg, ensure_ascii=False, indent=2, default=str),
                           file_name="knowledge_graph.json", mime="application/json", key=f"kg_export_{msg_id}")

    final_boreholes = safe_get(result_state, 'final_boreholes')
    if decision == "generate_boreholes" and final_boreholes:
        status = final_boreholes.get("status", "")
        bh_data = final_boreholes.get("virtual_boreholes_data", [])
        csv_path = final_boreholes.get("csv_file_path", "")
        total_rows = final_boreholes.get("total_rows", len(bh_data))

        if status == "Success" and bh_data:
            pd = _get_pandas()
            df_show = pd.DataFrame(bh_data)
            st.success(
                f"✅ 钻孔采样完毕，总计生成 {total_rows} 行标准格式数据！*(下方表格仅展示前 {len(df_show)} 行预览)*")

            try:
                import plotly.express as px
                st.markdown("##### 🌍 三维虚拟钻孔空间分布阵列")
                df_plot = df_show.copy()
                for col in ['x', 'y', 'z']:
                    df_plot[col] = pd.to_numeric(df_plot[col], errors='coerce')
                df_plot = df_plot.dropna(subset=['x', 'y', 'z'])

                if len(df_plot) > 5000:
                    st.warning(
                        f"⚠️ 钻孔数据量过大 ({len(df_plot)} 行)，为保证三维渲染流畅，已自动降采样至 5000 个预览点进行可视化。完整数据不受影响，请下载 CSV 查看。")
                    df_plot = df_plot.sample(n=5000, random_state=42)

                if 'formation_code' in df_plot.columns:
                    df_plot['formation_code_str'] = df_plot['formation_code'].astype(str)
                    color_col = 'formation_code_str'
                else:
                    color_col = None

                fig = px.scatter_3d(
                    df_plot, x='x', y='y', z='z',
                    color=color_col,
                    hover_name='borehole_id' if 'borehole_id' in df_plot.columns else None,
                    hover_data={'x': False, 'y': False, 'z': True, 'formation_code': True, 'formation_code_str': False},
                    labels={'formation_code_str': '地层编号'}
                )
                fig.update_traces(marker=dict(size=4, opacity=0.85, line=dict(width=0)))
                fig.update_layout(
                    margin=dict(l=0, r=0, b=0, t=10),
                    scene=dict(
                        xaxis_title='经度/X (m)',
                        yaxis_title='纬度/Y (m)',
                        zaxis_title='深度/Z (m)',
                        aspectmode='auto'
                    ),
                    legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
                )
                st.plotly_chart(fig, width="stretch", key=f"plotly_3d_{msg_id}")
            except ImportError:
                st.info("💡 提示：在终端执行 `pip install plotly` 后重启，即可在此处解锁酷炫的 3D 交互式钻孔可视化预览！")

            st.dataframe(df_show, hide_index=True)
            dl_key = f"dl_btn_{msg_id}" if msg_id else f"dl_btn_temp_{hashlib.md5(str(bh_data)[:100].encode()).hexdigest()}"

            dl_c1, dl_c2 = st.columns([1, 2])
            with dl_c1:
                if csv_path and os.path.exists(csv_path):
                    with open(csv_path, "rb") as f:
                        st.download_button("📥 一键下载完整标准格式 CSV 钻孔表", data=f,
                                           file_name="virtual_boreholes_points.csv", mime="text/csv", type="primary",
                                           key=f"{dl_key}_full", width="stretch")
                else:
                    csv_str = df_show.to_csv(index=False, encoding='utf-8-sig')
                    st.download_button("📥 一键下载预览版 CSV 钻孔表", data=csv_str,
                                       file_name="virtual_boreholes_preview.csv", mime="text/csv", type="primary",
                                       key=f"{dl_key}_prev", width="stretch")
        elif status == "PartialSuccess":
            st.success("地层配置已生成，未提供空间边界，本次未生成虚拟钻孔。")
            if csv_path and os.path.isfile(csv_path):
                import csv
                with open(csv_path, encoding="utf-8-sig") as stream:
                    st.dataframe(list(csv.DictReader(stream)), width="stretch", hide_index=True)
                with open(csv_path, "rb") as stream:
                    st.download_button("下载地层配置 CSV", data=stream.read(), file_name="formation.csv",
                                       mime="text/csv", key=f"formation_export_{msg_id}")
        elif status == "NeedsReview":
            st.warning(final_boreholes.get("message") or "已有阶段成果，仍有待复核项目。")
        else:
            st.error(f"❌ 数据生成失败，原因:\n\n{status}")


# ==========================================
# 扁平化、现代化的侧边栏配置与上传区
# ==========================================
try:
    if "sessions_cleaned_at" not in st.session_state:
        st.session_state.sessions_cleaned_at = time.monotonic()
    if time.monotonic() - st.session_state.get("sessions_cleaned_at", float("-inf")) > 60:
        db.delete_empty_sessions(exclude_session_id=st.session_state.current_session_id)
        st.session_state.sessions_cleaned_at = time.monotonic()
except Exception:
    logger.exception("Failed to clean empty sessions")

_all_sessions = db.get_all_sessions()
_valid_ids = [s['id'] for s in _all_sessions]
if st.session_state.current_session_id is None and _valid_ids:
    st.session_state.current_session_id = _valid_ids[0]
if st.session_state.current_session_id is not None and st.session_state.current_session_id not in _valid_ids:
    st.session_state.current_session_id = _valid_ids[0] if _valid_ids else None

if st.session_state.current_session_id is None:
    new_session_id = db.create_session(title="新对话")
    if new_session_id is None or new_session_id < 0:
        st.error("无法创建会话工作区，请检查数据库连接。")
        st.stop()
    st.session_state.current_session_id = new_session_id
    _all_sessions = db.get_all_sessions()

cur_sid = st.session_state.current_session_id
msgs = db.get_history(cur_sid) if cur_sid is not None else []
display_sessions = _all_sessions

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <div class="brand-mark">◫</div>
      <div><div class="brand-name">GeoAgent Studio</div>
      <div class="brand-subtitle">多智能体地质建模工作台</div></div>
    </div>
    """, unsafe_allow_html=True)

    if st.button("＋ 新建分析会话", type="primary", width="stretch", disabled=st.session_state.is_processing):
        new_session_id = db.create_session(title="新对话")
        if new_session_id is not None and new_session_id >= 0:
            st.session_state.current_session_id = new_session_id
            st.session_state.uploader_key += 1
            st.rerun()
        st.error("新建会话失败，请检查数据库连接。")

    with st.popover("管理当前会话", width="stretch", disabled=st.session_state.is_processing):
        st.caption("清空会永久删除当前会话中的消息、任务和上传文件。")
        if st.button("确认清空", key="confirm_clear_session", disabled=st.session_state.is_processing):
            if cur_sid is not None:
                checkpoint_cleared = True
                if st.session_state.master_agent:
                    try:
                        st.session_state.master_agent.reset_thread(cur_sid)
                    except Exception:
                        checkpoint_cleared = False
                        logger.exception("Failed to reset checkpoint for session %s", cur_sid)
                cleared = (
                    db.clear_session_history(cur_sid, reset_title=True)
                    if checkpoint_cleared else False
                )
                if cleared and checkpoint_cleared:
                    try:
                        clear_session_workspace(cur_sid)
                    except Exception:
                        logger.exception("Failed to clear workspace for session %s", cur_sid)
                    for state_key in list(st.session_state.keys()):
                        if state_key.startswith(("last_region_", "legends_cache_", "last_coords_")):
                            del st.session_state[state_key]
                    st.session_state.uploader_key += 1
                    st.session_state.pop(f"task_prompt_{cur_sid}", None)
                    st.session_state.is_processing = False
                    st.session_state.pending_prompt = None
                    st.toast("当前会话已清空，可以重新开始。", icon="✅")
                    st.rerun()
                else:
                    st.error("会话未能完全重置，请检查数据库连接或运行日志。")

    st.divider()
    model_options = ["qwen-max", "qwen-plus", "deepseek-r1"]
    selected_model = st.selectbox(
        "任务执行模型",
        model_options,
        index=0,
        disabled=st.session_state.is_processing,
        help="路由、文本抽取和融合使用选定模型，图件识别使用视觉模型。"
    )

    if "current_model" not in st.session_state:
        st.session_state.current_model = selected_model

    if ENV_API_KEY:
        if st.session_state.master_agent is None or st.session_state.current_model != selected_model:
            st.session_state.current_model = selected_model
            try:
                st.session_state.master_agent = LazyEngine(api_key=ENV_API_KEY, model_name=selected_model)
            except Exception as exc:
                wrapped = ConfigurationError("Agent engine initialization failed", details=str(exc))
                logger.exception("Agent engine initialization failed: model=%s", selected_model)
                st.error(public_error_message(wrapped))
    st.divider()

    st.markdown('**会话历史**')
    if not display_sessions:
        st.caption("暂无历史会话")
    search = st.text_input("搜索会话", placeholder="输入会话标题", key="session_search") if len(display_sessions) > 5 else ""
    matching_sessions = [s for s in display_sessions if search.strip().casefold() in str(s["title"]).casefold()]
    if search.strip() and not matching_sessions:
        st.caption("没有匹配的会话")
    for s in matching_sessions:
        col1, col2 = st.columns([8.5, 1.5])
        with col1:
            is_active = (cur_sid == s['id'])
            if st.button(str(s["title"]), key=f"s_{s['id']}", width="stretch",
                         type="primary" if is_active else "tertiary",
                         disabled=st.session_state.is_processing or is_active):
                st.session_state.current_session_id = s["id"]
                st.session_state.uploader_key += 1
                st.rerun()
        with col2:
            with st.popover("···", help="管理此会话", disabled=st.session_state.is_processing):
                st.caption("删除此会话及其保存的数据。")
                if st.button("确认删除", key=f"del_{s['id']}", disabled=st.session_state.is_processing):
                    if st.session_state.master_agent:
                        st.session_state.master_agent.reset_thread(s['id'])
                    db.delete_session(s['id'])
                    try:
                        clear_session_workspace(s['id'])
                    except Exception:
                        logger.exception("Failed to delete workspace for session %s", s['id'])
                    if cur_sid == s["id"]:
                        st.session_state.current_session_id = None
                        st.session_state.uploader_key += 1
                    st.rerun()
current_title = "新建地质分析"
if cur_sid is None:
    current_title = "新建地质分析"
else:
    for s in display_sessions:
        if s['id'] == cur_sid:
            current_title = s['title']
            break

safe_title = html.escape(str(current_title))
safe_model = html.escape(str(selected_model))
st.markdown(f"""
<section class="workspace-hero">
  <div>
    <p class="workspace-eyebrow">地质分析工作台</p>
    <h1 class="workspace-title">{safe_title}</h1>
  </div>
  <span class="meta-pill">模型 · {safe_model}</span>
</section>
""", unsafe_allow_html=True)

with st.expander("任务资料", expanded=not msgs):
    uploaded_files = st.file_uploader(
        "拖入地质报告、图件或空间数据", type=["txt", "md", "markdown", "json", "html", "htm", "doc", "docx", "pdf", "jpg", "png", "csv", "tif", "tiff", "shp", "shx", "dbf", "prj", "cpg"],
        accept_multiple_files=True, label_visibility="collapsed", key=f"file_uploader_{st.session_state.uploader_key}",
        disabled=st.session_state.is_processing
    )
    st.caption("TXT/Markdown · Word/PDF · JSON/HTML · JPG/PNG · CSV · SHP · GeoTIFF")
    file_paths = []
    image_paths = []
    file_context = ""
    document_paths = []

    if uploaded_files:
        for uploaded in uploaded_files:
            fname = uploaded.name
            ext = os.path.splitext(fname)[1].lower()
            save_path = save_uploaded_file(
                uploaded,
                session_id=cur_sid,
                batch_id=st.session_state.uploader_key
            )

            if fname.lower().endswith(('.jpg', '.png')):
                image_paths.append(save_path)
            elif fname.lower().endswith(('.shp', '.tif', '.tiff')):
                file_paths.append(save_path)
                st.caption(f"空间数据 · {fname}")
            elif fname.lower().endswith(('.shx', '.dbf', '.prj', '.cpg')):
                st.caption(f"SHP 配套文件 · {fname}")
            else:
                file_paths.append(save_path)
                st.caption(f"资料 · {fname}")
                if ext in DOCUMENT_SUFFIXES:
                    document_paths.append(save_path)
        if image_paths and st.checkbox("预览已上传图件", key=f"preview_{st.session_state.uploader_key}"):
            for path in image_paths:
                st.image(path, caption=os.path.basename(path), width=300)

    image_path = image_paths[0] if image_paths else ""

render_task_controls(cur_sid)
composer_key = f"task_prompt_{cur_sid}"

def fill_task_draft(prompt):
    st.session_state[composer_key] = prompt

if not msgs and not st.session_state.is_processing and ENV_API_KEY:
    st.markdown("**选择一个任务起步**")
    st.caption("点击填入草稿，检查资料和指令后再发送。")
    starter_prompts = (
        ("解析地质报告", "请从上传的地质报告中抽取地层名称、年代、岩性、厚度和上下覆关系，并标明来源。"),
        ("识别地质图件", "请识别上传图件的图例和地图区域，整理地层名称与对应符号。"),
        ("生成虚拟钻孔", "请结合上传的报告、图件和空间数据生成虚拟钻孔，列出需要我确认的问题。"),
    )
    with st.container(key="task_starters"):
        for col, (label, draft) in zip(st.columns(3), starter_prompts):
            col.button(label, key=f"starter_{label}", width="stretch", on_click=fill_task_draft, args=(draft,))

latest_result = next((item for item in reversed(msgs) if item.get("result_state") and item.get("decision")), None)
for msg in msgs:
    avatar_icon = "👤" if msg["role"] == "user" else "✨"

    with st.chat_message(msg["role"], avatar=avatar_icon):
        f_path = msg.get("file_path")
        if f_path:
            for p in f_path.split("|"):
                if os.path.exists(p):
                    if p.lower().endswith(('.jpg', '.png')):
                        if msg["role"] == "user":
                            with st.container(horizontal=True, horizontal_alignment="right"):
                                st.image(p, width=300)
                        else:
                            st.image(p, width=300)
                    else:
                        st.caption(f"📄 {os.path.basename(p)}")
        st.markdown(msg["content"])
        if msg.get("result_state") and msg.get("decision"):
            with st.expander("分析成果",
                             expanded=msg is latest_result and msg["decision"] in {"generate_boreholes", "analyze_image", "extract_text_info", "build_kg"}):
                img_p = None
                if f_path and msg["decision"] == "analyze_image":
                    for p in f_path.split("|"):
                        if p.lower().endswith(('.jpg', '.png')) and os.path.exists(p):
                            img_p = p;
                            break
                render_analysis_result(msg["decision"], msg["result_state"], image_path=img_p, msg_id=msg.get("id"))
            rs = msg["result_state"]
            with st.expander("执行详情"):
                render_execution_details(rs, str(msg.get("id", "history")))
                # Node timing
                node_statuses = rs.get("node_statuses", {})
                if node_statuses:
                    st.caption("**节点耗时**")
                    for name, ns in node_statuses.items():
                        dur = ns.get("duration_ms", 0)
                        status = ns.get("status", "?")
                        icon = "✅" if status == "success" else "❌" if status == "failed" else "⏳"
                        model = ns.get("model") or "rule/runtime"
                        retries = ns.get("retry_count", 0)
                        error_suffix = f" · {ns.get('error_code')}" if ns.get("error_code") else ""
                        st.text(
                            f"{icon} {name}: {dur:.0f}ms · {model} · retries={retries}{error_suffix}"
                        )

                # Confidence scores
                conf_cols = st.columns(4)
                conf_fields = [
                    ("文本置信度", "text_extraction_confidence"),
                    ("图例置信度", "image_extraction_confidence"),
                    ("融合置信度", "fusion_confidence"),
                    ("综合置信度", "overall_confidence"),
                ]
                for i, (label, key) in enumerate(conf_fields):
                    val = rs.get(key, None)
                    if val is not None:
                        conf_cols[i].metric(label, f"{val:.2f}")

                # Task routing log
                routings = rs.get("task_routing_log", [])
                if routings:
                    st.caption(f"**🧭 模型调度决策 ({len(routings)} 项)**")
                    for r in routings:
                        st.text(f"  {r.get('task', '?')} → {r.get('selected_model', '?')} ({r.get('reason', '?')})")

                # Conflicts
                conflicts = rs.get("conflicts_detected", [])
                if conflicts:
                    st.caption(f"**⚠️ 冲突检测 ({len(conflicts)} 项)**")
                    for c in conflicts:
                        sev = c.get("severity", "?")
                        sev_icon = "🔴" if sev == "high" else "🟡" if sev == "medium" else "🟢"
                        st.text(f"{sev_icon} [{c.get('conflict_type', '?')}] {c.get('description', '?')}")

                # Backtrack history
                bh = rs.get("backtrack_history", [])
                if bh:
                    st.caption(f"**🔄 回溯历史 ({len(bh)} 次)**")
                    for h in bh:
                        st.text(h)

                execution_errors = rs.get("errors", [])
                if execution_errors:
                    st.caption(f"**❌ 结构化错误 ({len(execution_errors)} 项)**")
                    for item in execution_errors:
                        st.text(
                            f"{item.get('node', '?')} · {item.get('code', 'UNKNOWN')} · "
                            f"{item.get('message', '')}"
                        )


poll_active_task()

if "bottom" in inspect.signature(st.container).parameters:
    bottom_ctrl = st.container(bottom=True)
else:
    bottom_ctrl = st.container()

with bottom_ctrl:
    if st.session_state.is_processing:
        status_col, action_col = st.columns([4, 1], vertical_alignment="center")
        status_col.caption("正在执行任务")
        with action_col:
            if st.button("停止任务", type="secondary", width="stretch"):
                active = st.session_state.get("active_task")
                if active:
                    st.session_state.master_agent.cancel(active["task_id"], session_id=active["session_id"])
                    st.toast("已请求停止，正在等待当前调用返回或到达取消检查点。")
                else:
                    st.session_state.is_processing = False
                    st.session_state.pending_prompt = None
                st.rerun()

        st.chat_input("任务结束后可继续输入", key=composer_key, disabled=True)

    else:
        if not ENV_API_KEY:
            st.caption("配置模型 API 密钥后即可提交任务。")
        if prompt := st.chat_input("输入分析指令或地质问题", key=composer_key, disabled=not ENV_API_KEY):
            st.session_state.pending_prompt = prompt
            st.session_state.is_processing = True
            st.rerun()

# ==========================================
# 核心任务调度与大模型逻辑执行区
# ==========================================
if st.session_state.is_processing and st.session_state.pending_prompt:
    prompt = st.session_state.pending_prompt

    if not st.session_state.master_agent:
        st.error("引擎未连接，请检查环境配置中的 API_KEY。")
        st.session_state.is_processing = False
        st.session_state.pending_prompt = None
        st.stop()

    is_first_message = False
    if cur_sid is None:
        cur_sid = db.create_session(title="新对话")
        st.session_state.current_session_id = cur_sid
        is_first_message = True
    else:
        is_first_message = (len(msgs) == 0)

    all_curr_files = image_paths + file_paths
    curr_file_db = "|".join(all_curr_files) if all_curr_files else None

    if image_paths and file_paths:
        curr_type_db = "mixed"
    elif image_paths:
        curr_type_db = "image"
    elif any(f.endswith(('.csv', '.shp', '.tif')) for f in file_paths):
        curr_type_db = "data"
    elif file_paths:
        curr_type_db = "text"
    else:
        curr_type_db = None

    db.add_message(cur_sid, "user", prompt, file_path=curr_file_db, file_type=curr_type_db)

    if is_first_message:
        db.update_session_title(cur_sid, prompt[:12])

    # 在执行期间也带上高雅的头像
    with st.chat_message("user", avatar="👤"):
        if all_curr_files:
            for p in all_curr_files:
                if p.lower().endswith(('.jpg', '.png')):
                    with st.container(horizontal=True, horizontal_alignment="right"):
                        st.image(p, width=300)
                else:
                    st.caption(f"📄 {os.path.basename(p)}")
        st.markdown(prompt)

    try:
        task_id = uuid.uuid4().hex
        run_workspace = create_run_dir(cur_sid)
        launch_job(task_id, st.session_state.master_agent.run,
                   text=file_context, instruction=prompt, file_path=curr_file_db, image_path=image_path,
                   chat_history=build_langchain_history(msgs), session_id=cur_sid,
                   workspace_dir=run_workspace, document_paths=document_paths, task_id=task_id)
        st.session_state.active_task = {"task_id": task_id, "session_id": cur_sid,
                                        "file_path": curr_file_db, "file_type": curr_type_db}
        st.session_state.pending_prompt = None
    except Exception as exc:
        logger.exception("Unable to launch task")
        st.session_state.task_error = str(exc) if isinstance(exc, ValueError) else public_error_message(exc)
        st.session_state.is_processing = False
        st.session_state.pending_prompt = None
    st.rerun()

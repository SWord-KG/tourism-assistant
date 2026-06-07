"""
旅游助手智能体 - Flask Web API 服务器
提供 REST API 供前端网页调用
"""

import os
import sys
import uuid
import logging
from flask import Flask, request, jsonify, send_from_directory

# 确保能导入同目录的 tourism_assistant
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tourism_assistant import TourismAssistant

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder="static", static_url_path="")

# 全局初始化助手实例
assistant = None

# 会话存储: session_id -> {"history": [...], "recent_context": {...}}
sessions: dict[str, dict] = {}


def get_or_create_session(session_id: str | None) -> tuple[str, dict]:
    """获取或创建会话，返回 (session_id, session_data)"""
    if session_id and session_id in sessions:
        return session_id, sessions[session_id]

    new_id = session_id or str(uuid.uuid4())
    if new_id not in sessions:
        sessions[new_id] = {"history": [], "recent_context": None}
        logger.info(f"创建新会话: {new_id}")
    return new_id, sessions[new_id]


def get_assistant():
    """懒加载旅游助手实例"""
    global assistant
    if assistant is None:
        try:
            assistant = TourismAssistant()
            logger.info("旅游助手初始化成功")
        except ValueError as e:
            logger.error(f"旅游助手初始化失败: {e}")
            raise
    return assistant


# ----------------------------------------------------------------
# API 路由
# ----------------------------------------------------------------


@app.route("/api/chat", methods=["POST"])
def chat():
    """
    聊天接口（支持多轮对话记忆）
    请求体: {"query": "用户输入", "session_id": "可选，不传则自动创建新会话"}
    响应体: {"reply": "助手回复", "session_id": "会话ID", "error": null}
    """
    data = request.get_json(silent=True)
    if not data or "query" not in data:
        return jsonify({"reply": None, "session_id": None, "error": "请求缺少 query 字段"}), 400

    query = data["query"].strip()
    if not query:
        return jsonify({"reply": None, "session_id": None, "error": "查询内容不能为空"}), 400

    try:
        # 获取或创建会话
        session_id, session_data = get_or_create_session(data.get("session_id"))
        history = session_data["history"]
        recent_context = session_data["recent_context"]

        # 调用智能体（传入历史 + 上下文）
        ast = get_assistant()
        reply, new_context = ast.process_query(query, history=history, recent_context=recent_context)

        # 更新会话记忆
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": reply})
        # 限制历史长度，防止无限增长
        if len(history) > 20:
            session_data["history"] = history[-20:]

        # 更新最近工具调用上下文
        if new_context is not None:
            session_data["recent_context"] = new_context

        return jsonify({"reply": reply, "session_id": session_id, "error": None})
    except ValueError as e:
        return jsonify({"reply": None, "session_id": None, "error": f"服务未配置: {e}"}), 503
    except Exception as e:
        logger.error(f"处理查询时出错: {e}")
        return jsonify({"reply": None, "session_id": None, "error": "服务器内部错误，请稍后再试"}), 500


@app.route("/api/health", methods=["GET"])
def health():
    """健康检查接口"""
    try:
        get_assistant()
        return jsonify({"status": "ok", "message": "服务运行正常"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 503


# ----------------------------------------------------------------
# 前端页面路由
# ----------------------------------------------------------------


@app.route("/")
def index():
    """提供前端聊天页面"""
    return send_from_directory("static", "index.html")


@app.route("/<path:path>")
def static_files(path):
    """提供静态文件"""
    return send_from_directory("static", path)


# ----------------------------------------------------------------
# 启动入口
# ----------------------------------------------------------------


def main():
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"

    print("=" * 50)
    print("  旅游助手智能体 Web 服务")
    print(f"  访问地址: http://{host}:{port}")
    print("=" * 50)

    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    main()
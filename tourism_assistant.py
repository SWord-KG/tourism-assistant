"""
旅游助手智能体 - 基于高德 API + DeepSeek API，COT 架构
"""

import os
import json
import logging
from typing import Optional

import requests
from openai import OpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ============================================================
# COT Prompt 模板
# ============================================================

COT_SYSTEM_PROMPT = """你是一个旅游助手的推理模块。请使用思维链逐步分析用户的旅游相关请求，并输出一个 JSON 格式的行动计划。

步骤：
1. 理解用户核心意图。如果提供了对话历史，请结合上下文理解用户的省略指代（如"那边""那附近""坐公交去"等）。
2. 判断是否需要调用高德地图工具。如果需要，选择合适的计划类型并提取必要参数。
3. 如果当前消息缺少某些参数，尝试从对话历史或"最近的工具调用上下文"中推断补全。
4. 输出 JSON，并用 ```json 包裹。

支持的意图类型（intent）：
- "search_poi": 搜索景点/地点的 POI 信息
  参数: keywords (必填), city (可选), limit (可选，默认5)
- "get_directions": 两点间路线规划
  参数: origin (必填), destination (必填), mode (必填，driving 或 walking)
- "get_weather": 查询城市实时天气
  参数: city (必填)
- "general_chat": 非功能请求或闲聊
  参数: response (直接回复文本)

输出示例：
```json
{
  "intent": "search_poi",
  "parameters": {"keywords": "故宫", "city": "北京", "limit": 3},
  "reasoning": "用户想了解北京故宫的相关信息，需要搜索 POI。"
}
```

必须只输出 JSON，不要输出其他内容。"""


REPLY_SYSTEM_PROMPT = """你是一个亲切、专业的旅游助手。根据用户的问题以及从高德地图获取的实时数据，生成自然、有帮助的回答。

要求：
- 如果数据获取成功，清晰呈现关键信息，使用友好的格式。
- 如果数据获取失败，友好告知用户并给出替代建议。
- 语气亲切自然，像一位贴心的旅行顾问。"""


# ============================================================
# 主类
# ============================================================

class TourismAssistant:
    """旅游助手智能体"""

    def __init__(self):
        self.deepseek_api_key = "sk-eea5d7ef044844c8b55efe4835dce5ba"
        self.amap_api_key = "6c5b8118537eab117804f4b147e3851f"

        if not self.deepseek_api_key:
            raise ValueError("环境变量 DEEPSEEK_API_KEY 未设置")
        if not self.amap_api_key:
            raise ValueError("环境变量 AMAP_API_KEY 未设置")

        # 初始化 DeepSeek 客户端（兼容 OpenAI SDK）
        self.client = OpenAI(
            api_key=self.deepseek_api_key,
            base_url="https://api.deepseek.com",
        )
        logger.info("TourismAssistant 初始化完成")

    # ----------------------------------------------------------
    # 1. 通用 DeepSeek 调用封装
    # ----------------------------------------------------------

    def _call_deepseek(self, messages: list[dict], temperature: float = 0.2) -> str:
        """封装 DeepSeek API 调用，返回回复文本。"""
        try:
            response = self.client.chat.completions.create(
                model="deepseek-chat",
                messages=messages,
                temperature=temperature,
            )
            content = response.choices[0].message.content
            logger.info(f"DeepSeek 调用成功，返回长度: {len(content) if content else 0}")
            return content or ""
        except Exception as e:
            logger.error(f"DeepSeek API 调用失败: {e}")
            raise

    # ----------------------------------------------------------
    # 2. COT 推理模块
    # ----------------------------------------------------------

    def plan_with_cot(self, user_query: str, history: Optional[list[dict]] = None,
                       recent_context: Optional[dict] = None) -> dict:
        """
        使用思维链分析用户请求，输出结构化行动计划。

        Args:
            user_query: 用户原始字符串
            history: 多轮对话历史，格式 [{"role": "user/assistant", "content": "..."}]
            recent_context: 最近一次工具调用的上下文摘要，用于补全省略参数

        Returns:
            包含 intent, parameters, reasoning 的字典。
            若解析失败则降级为 general_chat。
        """
        # 构建提示消息
        messages = [{"role": "system", "content": COT_SYSTEM_PROMPT}]

        # 注入对话历史摘要
        if history:
            history_text = "\n".join(
                f"{'用户' if m['role'] == 'user' else '助手'}: {m['content']}"
                for m in history[-6:]  # 只保留最近6轮
            )
            messages.append({
                "role": "system",
                "content": f"对话历史：\n{history_text}"
            })

        # 注入最近工具调用上下文
        if recent_context:
            ctx_text = json.dumps(recent_context, ensure_ascii=False)
            messages.append({
                "role": "system",
                "content": f"最近的工具调用上下文：{ctx_text}\n如果当前问题缺少参数，请尝试从这里补全。"
            })

        messages.append({"role": "user", "content": user_query})

        try:
            raw = self._call_deepseek(messages, temperature=0.1)
            # 提取 ```json ... ``` 中的 JSON
            plan = self._extract_json(raw)
            # 校验必要字段
            if "intent" not in plan:
                raise ValueError("COT 结果缺少 intent 字段")
            logger.info(f"COT 推理结果: intent={plan.get('intent')}")
            return plan
        except Exception as e:
            logger.warning(f"COT 推理失败，降级为 general_chat: {e}")
            return {
                "intent": "general_chat",
                "parameters": {"response": "抱歉，我暂时无法理解您的请求，请换个方式描述试试。"},
                "reasoning": "COT 解析失败，降级处理。",
            }

    @staticmethod
    def _extract_json(text: str) -> dict:
        """从文本中提取 JSON（支持 ```json 包裹）。"""
        # 尝试直接解析
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # 尝试提取 ```json ... ``` 中的内容
        if "```json" in text:
            start = text.find("```json") + len("```json")
            end = text.find("```", start)
            if end != -1:
                snippet = text[start:end].strip()
                return json.loads(snippet)

        # 尝试提取 { ... }
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            snippet = text[start:end + 1]
            return json.loads(snippet)

        raise ValueError(f"无法从文本中解析 JSON: {text[:200]}")

    # ----------------------------------------------------------
    # 3. 工具执行模块 —— 高德 API
    # ----------------------------------------------------------

    def execute_amap_action(self, intent: str, params: dict) -> dict:
        """
        根据 intent 分发到对应的高德 API。

        Returns:
            {"success": True/False, "data": ..., "error": ...}
        """
        dispatcher = {
            "search_poi": self._search_poi,
            "get_directions": self._get_directions,
            "get_weather": self._get_weather,
        }
        handler = dispatcher.get(intent)
        if handler is None:
            return {"success": False, "error": f"未知的意图类型: {intent}"}

        try:
            data = handler(
                **{k: v for k, v in params.items() if k in self._param_names(handler)}
            )
            return {"success": True, "data": data}
        except Exception as e:
            logger.error(f"高德 API 执行失败 [{intent}]: {e}")
            return {"success": False, "error": str(e)}

    @staticmethod
    def _param_names(func) -> set:
        """获取函数签名中的参数名集合（忽略 self）。"""
        import inspect
        sig = inspect.signature(func)
        return {name for name in sig.parameters if name != "self"}

    # --- 高德 API 具体实现 ---

    def _geocode(self, address: str) -> Optional[str]:
        """地址 → 坐标字符串 '经度,纬度'，失败返回 None。"""
        url = "https://restapi.amap.com/v3/geocode/geo"
        resp = requests.get(url, params={
            "key": self.amap_api_key,
            "address": address,
        }, timeout=10)
        data = resp.json()
        if data.get("status") == "1" and data.get("geocodes"):
            location = data["geocodes"][0]["location"]
            logger.info(f"地理编码成功: {address} → {location}")
            return location
        logger.warning(f"地理编码失败: {address}, 响应: {data}")
        return None

    def _search_poi(self, keywords: str, city: Optional[str] = None, limit: int = 5) -> dict:
        """POI 搜索（景点）。"""
        url = "https://restapi.amap.com/v3/place/text"
        params = {
            "key": self.amap_api_key,
            "keywords": keywords,
            "types": "风景名胜|旅游景点",
            "offset": limit,
            "extensions": "all",
        }
        if city:
            params["city"] = city

        resp = requests.get(url, params=params, timeout=10)
        data = resp.json()
        if data.get("status") == "1":
            pois = data.get("pois", [])
            logger.info(f"POI 搜索成功: {keywords} → {len(pois)} 条结果")
            return {"count": data.get("count", "0"), "pois": pois}
        raise RuntimeError(f"POI 搜索失败: {data.get('info', '未知错误')}")

    def _get_directions(self, origin: str, destination: str, mode: str = "driving") -> dict:
        """路线规划（驾车/步行）。先做地理编码，再查路线。"""
        # 地理编码
        origin_coord = self._geocode(origin)
        if not origin_coord:
            raise RuntimeError(f"无法找到起点坐标: {origin}")
        dest_coord = self._geocode(destination)
        if not dest_coord:
            raise RuntimeError(f"无法找到终点坐标: {destination}")

        # 路线查询
        if mode == "driving":
            url = "https://restapi.amap.com/v3/direction/driving"
        elif mode == "walking":
            url = "https://restapi.amap.com/v3/direction/walking"
        else:
            raise ValueError(f"不支持的出行方式: {mode}，仅支持 driving / walking")

        resp = requests.get(url, params={
            "key": self.amap_api_key,
            "origin": origin_coord,
            "destination": dest_coord,
            "extensions": "all",
        }, timeout=10)
        data = resp.json()
        if data.get("status") == "1":
            route = data.get("route", {})
            logger.info(f"路线规划成功: {origin} → {destination} (mode={mode})")
            return {
                "origin": origin,
                "destination": destination,
                "mode": mode,
                "route": route,
            }
        raise RuntimeError(f"路线规划失败: {data.get('info', '未知错误')}")

    def _get_weather(self, city: str) -> dict:
        """查询城市实时天气。"""
        # 先获取城市编码
        geocode_url = "https://restapi.amap.com/v3/geocode/geo"
        geo_resp = requests.get(geocode_url, params={
            "key": self.amap_api_key,
            "address": city,
        }, timeout=10)
        geo_data = geo_resp.json()
        if geo_data.get("status") != "1" or not geo_data.get("geocodes"):
            raise RuntimeError(f"无法找到城市: {city}")
        adcode = geo_data["geocodes"][0]["adcode"]

        # 查询天气
        weather_url = "https://restapi.amap.com/v3/weather/weatherInfo"
        resp = requests.get(weather_url, params={
            "key": self.amap_api_key,
            "city": adcode,
            "extensions": "base",
        }, timeout=10)
        data = resp.json()
        if data.get("status") == "1":
            lives = data.get("lives", [])
            logger.info(f"天气查询成功: {city} → {len(lives)} 条")
            return {"city": city, "lives": lives}
        raise RuntimeError(f"天气查询失败: {data.get('info', '未知错误')}")

    # ----------------------------------------------------------
    # 4. 回复生成模块
    # ----------------------------------------------------------

    def generate_final_answer(
        self, user_query: str, plan: dict, tool_result: Optional[dict],
        history: Optional[list[dict]] = None
    ) -> str:
        """
        结合原始问题、推理计划和工具结果，生成最终自然语言回复。

        Args:
            user_query: 用户原始查询
            plan: COT 计划字典
            tool_result: 工具执行结果（general_chat 时为 None）
            history: 多轮对话历史

        Returns:
            最终回复文本
        """
        # 构建用户消息
        reasoning = plan.get("reasoning", "")
        tool_str = json.dumps(tool_result, ensure_ascii=False, indent=2) if tool_result else "无工具调用"

        user_message = (
            f"原始问题：{user_query}\n"
            f"推理计划：{reasoning}\n"
            f"工具结果：{tool_str}\n\n"
            f"请生成最终回答。"
        )

        messages = [{"role": "system", "content": REPLY_SYSTEM_PROMPT}]

        # 注入对话历史
        if history:
            for m in history[-10:]:
                messages.append({"role": m["role"], "content": m["content"]})

        messages.append({"role": "user", "content": user_message})

        try:
            reply = self._call_deepseek(messages, temperature=0.7)
            return reply or "抱歉，我暂时无法生成回复，请稍后再试。"
        except Exception as e:
            logger.error(f"生成回复失败: {e}")
            return "抱歉，生成回复时遇到了问题，请您换个方式再问一次。"

    # ----------------------------------------------------------
    # 5. 上下文构建
    # ----------------------------------------------------------

    def _build_recent_context(self, intent: str, params: dict) -> dict:
        """从最近一次工具调用中构建可用于补全参数的上下文摘要。"""
        ctx = {"last_intent": intent}
        if intent == "get_directions":
            ctx["last_origin"] = params.get("origin", "")
            ctx["last_destination"] = params.get("destination", "")
            ctx["last_mode"] = params.get("mode", "driving")
        elif intent == "get_weather":
            ctx["last_city"] = params.get("city", "")
        elif intent == "search_poi":
            ctx["last_keywords"] = params.get("keywords", "")
            ctx["last_city"] = params.get("city", "")
        return ctx

    # ----------------------------------------------------------
    # 6. 主流程控制
    # ----------------------------------------------------------

    def process_query(self, user_query: str, history: Optional[list[dict]] = None,
                       recent_context: Optional[dict] = None) -> tuple[str, Optional[dict]]:
        """
        完整流程（支持多轮对话记忆）：
        1. COT 推理 → 结构化计划（结合历史 + recent_context 补全参数）
        2. 工具执行（如需要）
        3. 生成最终回复（结合对话历史）
        4. 构建新的 recent_context 供下轮使用

        Returns:
            (最终回复文本, 新的 recent_context 或 None)
        """
        logger.info(f"====== 处理查询: {user_query} ======")

        # Step 1: COT 推理（传入历史 + 上下文）
        plan = self.plan_with_cot(user_query, history=history, recent_context=recent_context)
        intent = plan.get("intent", "general_chat")
        params = plan.get("parameters", {})

        new_context = None

        # Step 2: 工具执行
        if intent == "general_chat":
            # 闲聊直接返回 COT 中生成的回复，保持原有上下文不变
            tool_result = None
        else:
            tool_result = self.execute_amap_action(intent, params)
            # 构建新的上下文，供下轮追问使用
            new_context = self._build_recent_context(intent, params)

        # Step 3: 生成最终回复（传入对话历史）
        final_answer = self.generate_final_answer(user_query, plan, tool_result, history=history)
        return final_answer, new_context


# ============================================================
# 命令行入口
# ============================================================

def main():
    """命令行交互入口。"""
    try:
        assistant = TourismAssistant()
    except ValueError as e:
        print(f"初始化失败: {e}")
        print("请设置环境变量 DEEPSEEK_API_KEY 和 AMAP_API_KEY")
        return

    print("=" * 50)
    print("  旅游助手智能体 (基于高德 + DeepSeek)")
    print("  输入 'quit' 或 'exit' 退出")
    print("=" * 50)

    while True:
        try:
            user_input = input("\n请问你想去哪？: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("再见！")
            break

        reply = assistant.process_query(user_input)
        print(f"\n助手: {reply}")


if __name__ == "__main__":
    main()
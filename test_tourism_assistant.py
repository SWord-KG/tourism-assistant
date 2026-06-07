"""
旅游助手智能体 - 单元测试
使用 mock 模拟外部 API 调用，无需真实 API Key 即可运行。
"""

import json
import unittest
from unittest.mock import patch, MagicMock

# 在导入模块前设置假的 API Key
import os
os.environ["DEEPSEEK_API_KEY"] = "test-deepseek-key"
os.environ["AMAP_API_KEY"] = "test-amap-key"

from tourism_assistant import TourismAssistant, COT_SYSTEM_PROMPT, REPLY_SYSTEM_PROMPT


class TestExtractJson(unittest.TestCase):
    """测试 JSON 提取逻辑"""

    def test_direct_json(self):
        """直接 JSON 字符串"""
        text = '{"intent": "search_poi", "parameters": {"keywords": "故宫"}}'
        result = TourismAssistant._extract_json(text)
        self.assertEqual(result["intent"], "search_poi")
        self.assertEqual(result["parameters"]["keywords"], "故宫")

    def test_json_in_markdown(self):
        """被 ```json 包裹的 JSON"""
        text = '''好的，分析如下：
```json
{
  "intent": "get_weather",
  "parameters": {"city": "杭州"},
  "reasoning": "用户想查天气"
}
```
希望有帮助！'''
        result = TourismAssistant._extract_json(text)
        self.assertEqual(result["intent"], "get_weather")
        self.assertEqual(result["parameters"]["city"], "杭州")

    def test_bare_json_snippet(self):
        """文本中直接包含 {...}"""
        text = "我决定调用 search_poi {\"intent\": \"general_chat\", \"parameters\": {\"response\": \"你好\"}} 结束。"
        result = TourismAssistant._extract_json(text)
        self.assertEqual(result["intent"], "general_chat")

    def test_invalid_json_raises(self):
        """无效 JSON 抛异常"""
        text = "这不是 JSON"
        with self.assertRaises(ValueError):
            TourismAssistant._extract_json(text)


class TestPlanWithCOT(unittest.TestCase):
    """测试 COT 推理模块"""

    def setUp(self):
        self.assistant = TourismAssistant()

    @patch.object(TourismAssistant, "_call_deepseek")
    def test_valid_cot_parsing(self, mock_call):
        """正常 COT 返回 → 正确解析"""
        mock_call.return_value = '''```json
{
  "intent": "search_poi",
  "parameters": {"keywords": "西湖", "city": "杭州", "limit": 3},
  "reasoning": "用户查询杭州西湖的景点信息"
}```'''
        result = self.assistant.plan_with_cot("杭州西湖有什么好玩的？")
        self.assertEqual(result["intent"], "search_poi")
        self.assertEqual(result["parameters"]["keywords"], "西湖")
        self.assertEqual(result["parameters"]["city"], "杭州")

    @patch.object(TourismAssistant, "_call_deepseek")
    def test_general_chat_intent(self, mock_call):
        """COT 判断为闲聊"""
        mock_call.return_value = '''```json
{
  "intent": "general_chat",
  "parameters": {"response": "你好！有什么可以帮您的？"},
  "reasoning": "普通问候，无需工具调用"
}```'''
        result = self.assistant.plan_with_cot("你好")
        self.assertEqual(result["intent"], "general_chat")
        self.assertIn("response", result["parameters"])

    @patch.object(TourismAssistant, "_call_deepseek")
    def test_fallback_on_parse_failure(self, mock_call):
        """DeepSeek 返回非 JSON → 降级为 general_chat"""
        mock_call.return_value = "我无法理解你的问题，抱歉。"
        result = self.assistant.plan_with_cot("¥#%#@!乱码")
        self.assertEqual(result["intent"], "general_chat")
        self.assertIn("response", result["parameters"])

    @patch.object(TourismAssistant, "_call_deepseek")
    def test_fallback_on_api_error(self, mock_call):
        """DeepSeek API 异常 → 降级为 general_chat"""
        mock_call.side_effect = RuntimeError("API 超时")
        result = self.assistant.plan_with_cot("北京天气")
        self.assertEqual(result["intent"], "general_chat")

    @patch.object(TourismAssistant, "_call_deepseek")
    def test_directions_detection(self, mock_call):
        """路线规划意图识别"""
        mock_call.return_value = '''```json
{
  "intent": "get_directions",
  "parameters": {"origin": "上海虹桥站", "destination": "外滩", "mode": "driving"},
  "reasoning": "用户想知道驾车时间"
}```'''
        result = self.assistant.plan_with_cot("从上海虹桥站到外滩开车多久？")
        self.assertEqual(result["intent"], "get_directions")
        self.assertEqual(result["parameters"]["mode"], "driving")


class TestExecuteAmapAction(unittest.TestCase):
    """测试工具执行模块"""

    def setUp(self):
        self.assistant = TourismAssistant()

    @patch.object(TourismAssistant, "_search_poi")
    def test_search_poi_dispatched(self, mock_search):
        """search_poi 意图正确分发"""
        mock_search.return_value = {"count": "2", "pois": [{"name": "故宫"}, {"name": "天安门"}]}
        result = self.assistant.execute_amap_action(
            "search_poi", {"keywords": "故宫", "city": "北京", "limit": 2}
        )
        self.assertTrue(result["success"])
        self.assertEqual(result["data"]["count"], "2")
        mock_search.assert_called_once()

    @patch.object(TourismAssistant, "_get_weather")
    def test_weather_dispatched(self, mock_weather):
        """weather 意图正确分发"""
        mock_weather.return_value = {"city": "杭州", "lives": [{"temperature": "25"}]}
        result = self.assistant.execute_amap_action(
            "get_weather", {"city": "杭州"}
        )
        self.assertTrue(result["success"])
        self.assertEqual(result["data"]["city"], "杭州")

    @patch.object(TourismAssistant, "_geocode")
    def test_directions_with_geocode(self, mock_geocode):
        """路线规划（含地理编码 mock）"""
        mock_geocode.side_effect = lambda addr: {
            "上海虹桥站": "121.320,31.194",
            "外滩": "121.490,31.240",
        }.get(addr)

        with patch.object(TourismAssistant, "_geocode", mock_geocode):
            with patch("tourism_assistant.requests.get") as mock_get:
                # 模拟高德路线 API 返回
                mock_resp = MagicMock()
                mock_resp.json.return_value = {
                    "status": "1",
                    "route": {"paths": [{"distance": "15000", "duration": "1800"}]},
                }
                mock_get.return_value = mock_resp

                result = self.assistant._get_directions("上海虹桥站", "外滩", "driving")
                self.assertIn("route", result)
                self.assertEqual(result["mode"], "driving")

    def test_unknown_intent(self):
        """未知意图返回错误"""
        result = self.assistant.execute_amap_action("unknown_intent", {})
        self.assertFalse(result["success"])
        self.assertIn("未知", result["error"])


class TestGenerateFinalAnswer(unittest.TestCase):
    """测试回复生成模块"""

    def setUp(self):
        self.assistant = TourismAssistant()

    @patch.object(TourismAssistant, "_call_deepseek")
    def test_generates_reply_with_data(self, mock_call):
        """有工具结果 → 生成回复"""
        mock_call.return_value = (
            "杭州西湖是中国著名的风景名胜区，以下是您可能感兴趣的信息：\n"
            "1. 西湖风景区 - 评分 4.8\n"
            "2. 雷峰塔 - 评分 4.6\n"
            "注意出行安全，祝您旅途愉快！"
        )
        plan = {"intent": "search_poi", "reasoning": "搜索西湖景点"}
        tool_result = {
            "success": True,
            "data": {"count": "2", "pois": [{"name": "西湖风景区"}, {"name": "雷峰塔"}]},
        }
        reply = self.assistant.generate_final_answer("西湖有什么好玩的？", plan, tool_result)
        self.assertIsInstance(reply, str)
        self.assertGreater(len(reply), 0)
        # 验证传给 DeepSeek 的消息包含必要信息
        args = mock_call.call_args[0][0]  # messages
        user_msg = args[1]["content"]  # 第二条消息是 user 消息
        self.assertIn("西湖有什么好玩的？", user_msg)
        self.assertIn("工具结果", user_msg)

    @patch.object(TourismAssistant, "_call_deepseek")
    def test_generates_reply_on_error(self, mock_call):
        """工具执行失败 → 生成友好回复"""
        mock_call.return_value = "很抱歉，暂时无法获取天气信息。建议您查看天气预报 App 或稍后再试。"
        plan = {"intent": "get_weather", "reasoning": "查询杭州天气"}
        tool_result = {"success": False, "error": "网络超时"}
        reply = self.assistant.generate_final_answer("杭州天气", plan, tool_result)
        self.assertIsInstance(reply, str)
        self.assertGreater(len(reply), 0)

    @patch.object(TourismAssistant, "_call_deepseek")
    def test_no_tool_result(self, mock_call):
        """无工具结果（general_chat）→ 正常处理"""
        mock_call.return_value = "你好！有什么旅游相关的问题可以问我哦~"
        plan = {"intent": "general_chat", "reasoning": "普通问候"}
        reply = self.assistant.generate_final_answer("你好", plan, None)
        self.assertIsInstance(reply, str)


class TestProcessQueryIntegration(unittest.TestCase):
    """主流程集成测试"""

    def setUp(self):
        self.assistant = TourismAssistant()

    @patch.object(TourismAssistant, "_call_deepseek")
    @patch.object(TourismAssistant, "_search_poi")
    def test_full_poi_flow(self, mock_search, mock_deepseek):
        """完整 POI 查询流程"""
        # COT 返回
        # 第一次调用：COT 推理
        # 第二次调用：回复生成
        mock_deepseek.side_effect = [
            '''```json
{
  "intent": "search_poi",
  "parameters": {"keywords": "故宫", "city": "北京", "limit": 2},
  "reasoning": "用户想了解故宫"
}```''',
            "故宫是北京必游景点！为您找到以下信息：1. 故宫博物院 评分4.9  2. 故宫角楼 评分4.7",
        ]
        mock_search.return_value = {
            "count": "2",
            "pois": [
                {"name": "故宫博物院", "biz_ext": {"rating": "4.9"}},
                {"name": "故宫角楼", "biz_ext": {"rating": "4.7"}},
            ],
        }

        reply = self.assistant.process_query("北京故宫怎么玩？")
        self.assertIsInstance(reply, str)
        self.assertIn("故宫", reply)
        self.assertEqual(mock_deepseek.call_count, 2)
        mock_search.assert_called_once()

    @patch.object(TourismAssistant, "_call_deepseek")
    def test_full_general_chat_flow(self, mock_deepseek):
        """完整闲聊流程（不调用工具）"""
        mock_deepseek.return_value = '''```json
{
  "intent": "general_chat",
  "parameters": {"response": "你好呀！今天想去哪里玩呢？"},
  "reasoning": "用户问候"
}```'''
        reply = self.assistant.process_query("你好")
        self.assertIn("你好", reply)
        # 闲聊只调用一次 DeepSeek（COT 推理即返回回复）
        self.assertEqual(mock_deepseek.call_count, 1)


class TestHighamapMocked(unittest.TestCase):
    """高德 API 调用 Mock 测试"""

    def setUp(self):
        self.assistant = TourismAssistant()

    @patch("tourism_assistant.requests.get")
    def test_search_poi_success(self, mock_get):
        """POI 搜索成功"""
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "status": "1",
            "count": "1",
            "pois": [{
                "name": "西湖",
                "address": "杭州市西湖区",
                "biz_ext": {"rating": "4.8"},
            }],
        }
        mock_get.return_value = mock_resp

        result = self.assistant._search_poi("西湖", "杭州", limit=1)
        self.assertEqual(result["count"], "1")
        self.assertEqual(result["pois"][0]["name"], "西湖")

    @patch("tourism_assistant.requests.get")
    def test_search_poi_failure(self, mock_get):
        """POI 搜索失败"""
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"status": "0", "info": "INVALID_KEY"}
        mock_get.return_value = mock_resp

        with self.assertRaises(RuntimeError) as ctx:
            self.assistant._search_poi("测试", "")
        self.assertIn("INVALID_KEY", str(ctx.exception))

    @patch("tourism_assistant.requests.get")
    def test_geocode_success(self, mock_get):
        """地理编码成功"""
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "status": "1",
            "geocodes": [{"location": "116.397,39.908", "adcode": "110000"}],
        }
        mock_get.return_value = mock_resp

        coord = self.assistant._geocode("北京")
        self.assertEqual(coord, "116.397,39.908")

    @patch("tourism_assistant.requests.get")
    def test_weather_success(self, mock_get):
        """天气查询成功"""
        # 模拟两次 requests.get 调用：第一次 geocode，第二次 weather
        geo_resp = MagicMock()
        geo_resp.json.return_value = {
            "status": "1",
            "geocodes": [{"location": "120.153,30.287", "adcode": "330100"}],
        }
        weather_resp = MagicMock()
        weather_resp.json.return_value = {
            "status": "1",
            "lives": [{
                "province": "浙江",
                "city": "杭州市",
                "weather": "晴",
                "temperature": "28",
                "winddirection": "东",
                "reporttime": "2026-06-07 10:00:00",
            }],
        }
        mock_get.side_effect = [geo_resp, weather_resp]

        result = self.assistant._get_weather("杭州")
        self.assertEqual(result["city"], "杭州")
        self.assertEqual(result["lives"][0]["weather"], "晴")


if __name__ == "__main__":
    unittest.main(verbosity=2)
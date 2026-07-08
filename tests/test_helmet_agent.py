import sys
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import helmet_agent


class CleanVoiceResponseTests(unittest.TestCase):
    def test_clean_voice_response_removes_think_robot_and_user_tail(self):
        config = helmet_agent.AgentConfig(fallback_reply="备用回复。")
        response = (
            "<think>这里是推理过程，不应播报。</think>\n"
            "robot: 立刻撤离。保持低姿态。\n"
            "user: 下一轮输入"
        )

        self.assertEqual(
            helmet_agent.clean_voice_response(response, config),
            "立刻撤离。保持低姿态。",
        )

    def test_clean_voice_response_filters_meta_and_falls_back_when_empty(self):
        config = helmet_agent.AgentConfig(fallback_reply="收到。")

        self.assertEqual(
            helmet_agent.clean_voice_response("思考：我需要先分析现场。", config),
            "收到。",
        )
        self.assertEqual(helmet_agent.clean_voice_response("", config), "收到。")

    def test_clean_voice_response_limits_length(self):
        config = helmet_agent.AgentConfig(max_reply_chars=8, fallback_reply="收到。")

        self.assertEqual(
            helmet_agent.clean_voice_response("请沿右侧墙壁低姿态撤离到安全出口", config),
            "请沿右侧墙壁低姿。",
        )

    def test_clean_voice_response_limits_to_two_sentences(self):
        config = helmet_agent.AgentConfig(max_reply_chars=80, fallback_reply="收到。")

        self.assertEqual(
            helmet_agent.clean_voice_response("一号队进入。二号队待命。三号队支援。", config),
            "一号队进入。二号队待命。",
        )


class BuildAgentClientTests(unittest.TestCase):
    def test_disabled_provider_does_not_construct_client(self):
        self.assertIsNone(
            helmet_agent.build_agent_client(helmet_agent.AgentConfig(provider="disabled"))
        )

    def test_api_provider_missing_required_config_returns_none(self):
        with mock.patch("builtins.print"):
            self.assertIsNone(
                helmet_agent.build_agent_client(
                    helmet_agent.AgentConfig(provider="api", api_url="", model="qwen")
                )
            )
            self.assertIsNone(
                helmet_agent.build_agent_client(
                    helmet_agent.AgentConfig(provider="api", api_url="http://localhost", model="")
                )
            )

    def test_api_provider_builds_client_without_network_request(self):
        config = helmet_agent.AgentConfig(
            provider="api",
            api_url="http://127.0.0.1:9999/v1/chat/completions",
            model="test-model",
        )

        with mock.patch("helmet_agent.APIAgentClient.start", side_effect=AssertionError):
            client = helmet_agent.build_agent_client(config)

        self.assertIsInstance(client, helmet_agent.APIAgentClient)

    def test_local_provider_builds_client_without_starting_process(self):
        config = helmet_agent.AgentConfig(provider="local")

        with mock.patch("helmet_agent.subprocess.Popen", side_effect=AssertionError):
            client = helmet_agent.build_agent_client(config)

        self.assertIsInstance(client, helmet_agent.DeepSeekAgentClient)
        self.assertIsNone(client.process)


if __name__ == "__main__":
    unittest.main()

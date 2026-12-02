from __future__ import annotations

from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore


def make_config(tmp_path: Path):
    """TODO CP5: build an isolated config for tests."""

    # 1. Gọi load_config(), chuyển state_dir sang tmp_path / "state".
    # 2. Đặt ngưỡng compact thấp và giữ 2 tin gần nhất để test chạy nhanh.
    # 3. Trả config; khi tạo agent ở dưới, truyền force_offline=True.
    config = load_config()
    config.state_dir = tmp_path / "state"
    config.compact_threshold_tokens = 80
    config.compact_keep_messages = 2
    return config


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """TODO CP5: verify `User.md` can be created, updated, and edited."""

    # 1. Tạo UserProfileStore dưới tmp_path; ghi cùng một cụm hai lần cho user A.
    # 2. Sửa cụm đó rồi mở lại store từ cùng đường dẫn.
    # 3. Assert chỉ lần xuất hiện đầu thay đổi; tìm chuỗi không có phải trả False.
    root = tmp_path / "profiles"
    store = UserProfileStore(root)
    store.write_text("reader", "trà sen và trà sen")
    assert store.edit_text("reader", "trà sen", "trà gừng") is True
    reopened = UserProfileStore(root)
    assert reopened.edit_text("reader", "trà đào", "trà chanh") is False
    assert reopened.read_text("reader") == "trà gừng và trà sen"


def test_compact_trigger(tmp_path: Path) -> None:
    """TODO CP5: verify long threads trigger compaction."""

    # 1. Tạo CompactMemoryManager với ngưỡng thấp và keep_messages=2.
    # 2. Thêm lời giới thiệu tên rồi nhiều tin dài vào cùng thread.
    # 3. Assert nén ít nhất hai lần, summary còn tên, hai tin cuối còn nguyên thứ tự.
    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    manager.append("training", "user", "Tôi tên là Hải An.")
    turns = [f"Ghi chú {index}: " + "bối cảnh kỹ thuật cần phân tích. " * 20 for index in range(6)]
    for turn in turns:
        manager.append("training", "user", turn)
    context = manager.context("training")
    assert context["compactions"] >= 2
    assert "Hải An" in context["summary"]
    assert context["messages"] == [{"role": "user", "content": turn} for turn in turns[-2:]]


def test_cross_session_recall(tmp_path: Path) -> None:
    """TODO CP5: verify advanced remembers across sessions and baseline does not."""

    # 1. Dạy cả hai agent cùng một tên trong thread cũ.
    # 2. Assert Baseline nhớ tên ở thread cũ nhưng không nhớ ở thread mới.
    # 3. Tạo Advanced instance mới với cùng state_dir, hỏi trong thread mới
    #    và assert phản hồi chứa đúng tên; không tái sử dụng instance cũ.
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for agent in (baseline, advanced):
        agent.reply("reader", "training", "Tôi tên là Hải An.")
    question = "Tôi tên gì?"
    assert "Hải An" in baseline.reply("reader", "training", question)["response"]
    assert "Hải An" not in baseline.reply("reader", "recall", question)["response"]
    restarted = AdvancedAgent(config, force_offline=True)
    assert "Hải An" in restarted.reply("reader", "recall", question)["response"]


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """TODO CP5: compare prompt load of baseline vs advanced on a long thread."""

    # 1. Gửi cùng danh sách tin nhắn dài theo cùng thứ tự cho cả hai agent.
    # 2. Assert Advanced đã thực sự compact trong thread đang đo.
    # 3. So sánh prompt_token_usage: 0 < Advanced < Baseline.
    #    Không dùng token_usage ở đây vì nó chỉ đếm nội dung user/assistant mới.
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for index in range(12):
        message = f"Nhật ký {index}: " + "Bối cảnh về một hệ thống phần mềm. " * 30
        baseline.reply("reader", "long", message)
        advanced.reply("reader", "long", message)
    assert advanced.compaction_count("long") > 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")

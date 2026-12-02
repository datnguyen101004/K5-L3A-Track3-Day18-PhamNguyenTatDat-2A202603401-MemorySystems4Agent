from dataclasses import replace

from agent_advanced import AdvancedAgent


def test_confidence_threshold_controls_persistent_recall(config, tmp_path):
    loose = replace(config, state_dir=tmp_path / "loose", confidence_threshold=0.4)
    strict = replace(config, state_dir=tmp_path / "strict", confidence_threshold=0.7)
    question = "Hiện tại tôi đang ở đâu?"
    for settings in (loose, strict):
        AdvancedAgent(settings, force_offline=True).reply(
            "reader", "train", "Có lẽ, tôi đang sống ở Pleiku."
        )

    low_gate = AdvancedAgent(loose, force_offline=True)
    high_gate = AdvancedAgent(strict, force_offline=True)
    assert "Pleiku" in low_gate.reply("reader", "new", question)["response"]
    assert "Pleiku" not in high_gate.reply("reader", "new", question)["response"]
    assert high_gate.memory_file_size("reader") == 0

    high_gate.reply("reader", "train", "Tôi đang sống ở Quy Nhơn.")
    high_gate.reply("reader", "train", "Tôi có lẽ sống ở Pleiku.")
    restarted = AdvancedAgent(strict, force_offline=True)
    answer = restarted.reply("reader", "recall", question)["response"]
    assert "Quy Nhơn" in answer and "Pleiku" not in answer


def test_decay_boundary_persists_and_never_expires_identity(config, tmp_path):
    question = "Nhắc lại giúp tôi tên và mối quan tâm của tôi."
    enabled = replace(config, state_dir=tmp_path / "decay", compact_threshold_tokens=10_000)
    control = replace(config, state_dir=tmp_path / "control", compact_threshold_tokens=10_000)
    expiring = AdvancedAgent(enabled, force_offline=True)
    durable = AdvancedAgent(control, force_offline=True)
    expiring.enable_profile_decay(3)
    for agent in (expiring, durable):
        agent.reply("reader", "training", "Tôi tên là Hải An. Tôi quan tâm đến hệ phân tán.")
        agent.reply("reader", "training", "Xin chào.")
        agent.reply("reader", "training", "Tôi quan tâm đến hệ phân tán.")
        assert "hệ phân tán" in agent.reply("reader", "training", question)["response"]
        assert "hệ phân tán" in agent.reply("reader", "training", question)["response"]

    # The old thread still contains the original claim, but cannot resurrect it at expiry.
    expired = expiring.reply("reader", "training", question)["response"]
    retained = durable.reply("reader", "training", question)["response"]
    assert "Hải An" in expired and "hệ phân tán" not in expired
    assert "hệ phân tán" in retained
    assert "hệ phân tán" not in expiring.profile_store.read_text("reader")

    expiring.reply("reader", "training", "Tôi quan tâm đến hệ phân tán.")
    expiring.reply("reader", "training", "Xin chào.")
    restarted = AdvancedAgent(enabled, force_offline=True)
    restarted.enable_profile_decay(3)
    assert "hệ phân tán" in restarted.reply("reader", "new", question)["response"]
    assert "hệ phân tán" not in restarted.reply("reader", "new", question)["response"]

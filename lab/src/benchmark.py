from __future__ import annotations

import argparse
import json
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import LabConfig, load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def _match_count(answer: str, expected: list[str]) -> int:
    normalized = unicodedata.normalize("NFC", answer).casefold()
    return sum(unicodedata.normalize("NFC", fact).casefold() in normalized for fact in expected)


def _recall_score(matches: int, total: int) -> float:
    if not matches:
        return 0.0
    return 1.0 if matches == total else 0.5


def _quality_score(answer: str, matches: int, total: int) -> float:
    coverage = matches / total if total else 0.0
    concise = 1 <= len(answer.split(maxsplit=50)) <= 50
    return 4.0 * coverage + concise


def recall_points(answer: str, expected: list[str]) -> float:
    """Score exact substring recall after NFC normalization and case folding."""
    return _recall_score(_match_count(answer, expected), len(expected))


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Score 4 × matched fraction plus 1 for a nonempty answer of at most 50 words."""
    return _quality_score(answer, _match_count(answer, expected), len(expected))


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Evaluate a fresh agent; its state persists only within this suite."""
    users = {conversation["user_id"] for conversation in conversations}
    memory_before = sum(agent.memory_file_size(user) for user in users)
    agent_tokens = prompt_tokens = compactions = recall_count = 0
    recall_total = quality_total = 0.0

    def count_thread(thread_id: str) -> None:
        nonlocal agent_tokens, prompt_tokens, compactions
        agent_tokens += agent.token_usage(thread_id)
        prompt_tokens += agent.prompt_token_usage(thread_id)
        compactions += agent.compaction_count(thread_id)

    for conversation_index, conversation in enumerate(conversations):
        user_id = conversation["user_id"]
        training_thread = f"training-{conversation_index}"
        for message in conversation["turns"]:
            agent.reply(user_id, training_thread, message)
        count_thread(training_thread)

        for question_index, recall in enumerate(conversation["recall_questions"]):
            recall_thread = f"recall-{conversation_index}-{question_index}"
            answer = agent.reply(user_id, recall_thread, recall["question"])["response"]
            expected = recall["expected_contains"]
            matches = _match_count(answer, expected)
            recall_total += _recall_score(matches, len(expected))
            quality_total += _quality_score(answer, matches, len(expected))
            recall_count += 1
            count_thread(recall_thread)

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens,
        prompt_tokens_processed=prompt_tokens,
        recall_score=recall_total / recall_count if recall_count else 0.0,
        response_quality=quality_total / recall_count if recall_count else 0.0,
        memory_growth_bytes=sum(agent.memory_file_size(user) for user in users) - memory_before,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    lines = [
        "| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall "
        "| Response quality | Memory growth (bytes) | Compactions |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    lines.extend(
        f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} "
        f"| {row.recall_score:.3f} | {row.response_quality:.3f} "
        f"| {row.memory_growth_bytes} | {row.compactions} |"
        for row in rows
    )
    return "\n".join(lines)


def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    suites = (
        ("Standard", "conversations.json"),
        ("Long-Context Stress", "advanced_long_context.json"),
    )
    for title, filename in suites:
        conversations = load_conversations(config.data_dir / filename)
        with TemporaryDirectory(prefix="memory-benchmark-") as state:
            suite_config = replace(config, state_dir=Path(state))
            rows = [
                run_agent_benchmark("Baseline", BaselineAgent(suite_config, force_offline=True), conversations, suite_config),
                run_agent_benchmark("Advanced", AdvancedAgent(suite_config, force_offline=True), conversations, suite_config),
            ]

        turns = sum(len(conversation["turns"]) for conversation in conversations)
        recalls = sum(len(conversation["recall_questions"]) for conversation in conversations)
        print(f"## {title} ({len(conversations)} conversations, {turns} turns, {recalls} recall questions)")
        print(format_rows(rows))
        print()


def _live_demo(config: LabConfig) -> None:
    """Compare offline and live Advanced on synthetic facts only."""
    print("| Mode | Recall | Estimated prompt tokens | Elapsed seconds |")
    print("|---|---:|---:|---:|")
    for force_offline in (True, False):
        mode = "Offline" if force_offline else f"Live ({config.model.provider})"
        with TemporaryDirectory(prefix="memory-live-demo-") as state:
            isolated = replace(config, state_dir=Path(state))
            start = perf_counter()
            writer = AdvancedAgent(isolated, force_offline=force_offline)
            writer.reply("synthetic", "train", "Tôi đang sống ở Huế.")
            writer.reply("synthetic", "train", "Tôi không còn sống ở Huế; giờ tôi sống ở Pleiku.")
            reader = AdvancedAgent(isolated, force_offline=force_offline)
            answer = reader.reply("synthetic", "recall", "Hiện tại tôi đang ở đâu?")["response"]
            elapsed = perf_counter() - start
            recall = int(recall_points(answer, ["Pleiku"]) == 1.0 and recall_points(answer, ["Huế"]) == 0.0)
            prompt = writer.prompt_token_usage("train") + reader.prompt_token_usage("recall")
            print(f"| {mode} | {recall} | {prompt} | {elapsed:.3f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run offline memory benchmarks or a synthetic live comparison.")
    parser.add_argument("--live-demo", action="store_true")
    args = parser.parse_args()
    if args.live_demo:
        config = load_config()
        if not config.live_mode:
            parser.error("--live-demo requires an enabled provider; see lab/config/env.example")
        _live_demo(config)
    else:
        main()

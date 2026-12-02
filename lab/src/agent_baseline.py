from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import estimate_tokens, extract_profile_updates, requested_profile_fields
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """TODO CP2: implement Agent A.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: return the agent response and token accounting.

        Pseudocode:
        - If a live agent exists, call the live path.
        - Otherwise use a deterministic offline path.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        # CP2 chạy offline: chuyển thread_id và message cho _reply_offline,
        # rồi trả nguyên dict kết quả. Không đọc User.md hay lịch sử thread khác.
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        # TODO CP2: return cumulative agent token count for one thread.
        # Dùng sessions.get(thread_id); thread chưa tồn tại trả 0, không tạo state.
        session = self.sessions.get(thread_id)
        return session.token_usage if session is not None else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        # TODO CP2: estimate how much prompt context this baseline kept processing.
        # Đọc prompt_tokens_processed của thread; chưa có thread thì trả 0.
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session is not None else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: implement a simple offline behavior.

        Suggested behavior:
        - Store the new user message in the session
        - Generate a short deterministic reply
        - Update token counts
        - Never remember facts across different thread ids
        """

        # 1. Lấy hoặc tạo SessionState riêng cho thread_id.
        # 2. Thêm {"role": "user", "content": message} vào lịch sử.
        # 3. Tính prompt bằng tổng estimate_tokens(content) của lịch sử lúc này.
        #    Message hiện tại đã nằm trong lịch sử, không cộng thêm lần nữa.
        # 4. Sinh phản hồi xác định từ dữ kiện user đã nói trong thread này.
        #    Có thể dùng extract_profile_updates cho các tin user trước đó;
        #    nếu không có dữ kiện được hỏi, nói chưa biết, không đoán.
        # 5. Thêm phản hồi với role "assistant" sau khi đã tính prompt lượt này.
        # 6. Cộng token của cặp user/assistant mới vào token_usage.
        #    Cộng token prompt bước 3 vào prompt_tokens_processed.
        # 7. Trả dict có "response" là chuỗi.
        session = self.sessions.get(thread_id)
        if session is None:
            session = self.sessions[thread_id] = SessionState()
        session.messages.append({"role": "user", "content": message})

        prompt_tokens = sum(estimate_tokens(item["content"]) for item in session.messages)
        response = self._respond_from_history(session, message)
        session.messages.append({"role": "assistant", "content": response})
        session.prompt_tokens_processed += prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response}

    def _respond_from_history(self, session: SessionState, message: str) -> str:
        requested = requested_profile_fields(message)
        if requested is None:
            return "Mình đã ghi nhận thông tin trong cuộc trò chuyện này."

        if not requested:
            return "Mình chưa có đủ thông tin để trả lời."

        pending = set(requested)
        recalled: dict[str, str] = {}
        # Duyệt ngược để chỉ lấy giá trị mới nhất của từng trường được hỏi.
        for index in range(len(session.messages) - 2, -1, -1):
            item = session.messages[index]
            if item["role"] != "user":
                continue
            for key, value in extract_profile_updates(item["content"]).items():
                if key in pending:
                    recalled[key] = value
                    pending.remove(key)
            if not pending:
                break

        if not recalled:
            return "Mình chưa biết thông tin đó trong cuộc trò chuyện này."
        values = "; ".join(recalled[key] for key in requested if key in recalled)
        return f"Theo thông tin bạn đã chia sẻ: {values}."

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError

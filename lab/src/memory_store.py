from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import cast

from vi_text import normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}


def estimate_tokens(text: str) -> int:
    """TODO CP1: implement a simple token estimator.

    Example idea:
    - Strip whitespace
    - Return 0 for empty text
    - Approximate tokens from character count, e.g. len(text) / 4
    """

    # Bỏ khoảng trắng ở hai đầu, rồi chia số ký tự cho 4 và làm tròn lên.
    # Dùng phép chia nguyên: chuỗi trắng trả 0, chuỗi có nội dung trả ít nhất 1.
    return (len(text.strip()) + 3) // 4


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`.

    TODO CP1:
    - Map each user id to one markdown file
    - Support read / write / edit operations
    - Optionally expose helpers like `facts()` or `upsert_fact()`
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        # Đổi ID thành một thành phần đường dẫn an toàn, không làm hai ID trùng nhau.
        # Ví dụ: mã hóa UTF-8 rồi chuyển sang hex; từ chối ID rỗng.
        # Trả root_dir / tên_thư_mục / "User.md".
        if not user_id:
            raise ValueError("user_id must not be empty")
        directory = user_id.encode("utf-8").hex()
        path = self.root_dir / directory / "User.md"
        if not path.resolve().is_relative_to(self.root_dir.resolve()):
            raise ValueError("profile path must stay inside root_dir")
        return path

    def read_text(self, user_id: str) -> str:
        # Lấy đường dẫn từ path_for rồi đọc bằng UTF-8.
        # Chỉ bắt FileNotFoundError để trả ""; để lỗi quyền truy cập hiện ra.
        try:
            return self.path_for(user_id).read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    def write_text(self, user_id: str, content: str) -> Path:
        # Lấy đường dẫn từ path_for, tạo thư mục cha rồi ghi UTF-8.
        # Trả lại Path của file vừa ghi.
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        # Đọc hồ sơ; nếu không có search_text thì trả False.
        # Nếu có, dùng replace(..., 1), ghi lại rồi trả True.
        text = self.read_text(user_id)
        if search_text not in text:
            return False
        self.write_text(user_id, text.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        # Lấy số byte bằng Path.stat().st_size; trả 0 nếu file chưa tồn tại.
        try:
            return self.path_for(user_id).stat().st_size
        except FileNotFoundError:
            return 0


_SELF = r"(?:mình|tôi|tớ|em)"
_CURRENT = r"(?:(?:bây giờ|hiện tại|hiện|giờ|vẫn|đang)\s+)*"
_SELF_CURRENT = rf"{_CURRENT}(?:{_SELF}\s+)?{_CURRENT}"
_PROFILE_PATTERNS = {
    "name": rf"(?:{_SELF}\s+tên(?:\s+là)?|tên\s+của\s+{_SELF}\s+là)",
    "location": (
        rf"(?:{_SELF_CURRENT}(?:(?:chuyển\s+sang\s+)?sống\s+ở|chuyển\s+(?:đến|tới)|ở)"
        r"|nơi\s+ở(?:\s+hiện\s+tại)?\s+là"
        r"|(?:bạn\s+nhớ\s+là\s+)?nơi\s+ở\s+(?:đã\s+)?(?:cập\s+nhật|đổi)\s+từ\s+.+?\s+sang)"
    ),
    "profession": (
        rf"(?:{_SELF_CURRENT}(?:chuyển\s+sang\s+)?làm(?:\s+nghề)?(?!\s+việc\b)"
        rf"|nghề(?:\s+nghiệp)?(?:\s+của\s+{_SELF})?\s+{_CURRENT}là)"
    ),
    "response_style": (
        rf"(?:{_SELF_CURRENT}muốn\s+(?:bạn\s+)?(?:trả lời|câu trả lời|style trả lời)"
        r"|hãy\s+trả lời|(?:style|phong cách)\s+trả lời\s+(?:vẫn\s+)?(?:là|giữ nguyên:))"
    ),
    "favorite_drink": rf"(?:đồ uống|thức uống)(?:\s+yêu thích)(?:\s+của\s+{_SELF})?\s+là",
    "favorite_food": rf"món(?:\s+ăn)?\s+yêu thích(?:\s+của\s+{_SELF})?\s+là",
    "pet": rf"{_SELF}\s+(?:đang\s+)?nuôi",
    "interests": rf"(?:{_SELF}\s+(?:thích|quan tâm(?:\s+đến)?)|mối quan tâm(?:\s+kỹ thuật)?\s+là)",
}
_PROFILE_RULES = tuple(
    (key, re.compile(rf"{pattern}\s+(.+)", re.IGNORECASE))
    for key, pattern in _PROFILE_PATTERNS.items()
)
_PROFILE_CLAUSES = re.compile(
    rf";\s*|,\s*(?={_SELF}\b|bây giờ\b|giờ\b|hiện\b|nghề\b|hãy\b|nhưng\b)"
    rf"|\s+và\s+(?={_SELF}\b|đang\s+làm\b)|,\s+(?=chưa\b)",
    re.IGNORECASE,
)
_PROFILE_JOKE = re.compile(r"\b(?:chỉ\s+là\s+câu\s+đùa|nói\s+đùa|đùa\s+rằng)\b", re.IGNORECASE)
_OLD_PROFESSION = re.compile(rf"{_SELF_CURRENT}không\s+còn\s+làm\b", re.IGNORECASE)
_CAREER_CHANGE = re.compile(rf"{_SELF_CURRENT}chuyển\s+sang\s+(?!làm\b)(.+)", re.IGNORECASE)
_TEMPORARY_LOCATION = re.compile(
    r"\b(?:hôm nay|đi họp|để họp|họp|công tác|du lịch|ghé qua|tạm thời)\b",
    re.IGNORECASE,
)
_TENTATIVE_CLAUSE = re.compile(
    rf"^(?:(?P<subject>{_SELF})\s+)?(?:có lẽ|có thể|hình như|chắc là)\b[,\s]+",
    re.IGNORECASE,
)


def _without_tentative_prefix(text: str, match: re.Match[str]) -> str:
    subject = match["subject"]
    return (f"{subject} " if subject else "") + text[match.end():]


def extract_profile_updates(message: str) -> dict[str, str]:
    """Extract affirmative profile updates without reading or writing stored facts."""
    return extract_profile_updates_at_threshold(message, 1.0)


def extract_profile_updates_at_threshold(message: str, threshold: float) -> dict[str, str]:
    """Accept explicit claims at 1.0 and hedged claims at 0.45; not calibrated probabilities."""
    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if sentence.endswith("?"):
            continue
        tentative = _TENTATIVE_CLAUSE.match(sentence)
        if tentative:
            if threshold > 0.45:
                continue
            sentence = _without_tentative_prefix(sentence, tentative)
        elif threshold > 1.0:
            continue
        clauses = _PROFILE_CLAUSES.split(sentence)
        # Lời đùa không phải fact; vẫn xét mệnh đề đính chính đứng sau nó.
        start = max((i + 1 for i, clause in enumerate(clauses) if _PROFILE_JOKE.search(clause)), default=0)
        correcting_profession = False
        for clause in clauses[start:]:
            clause = re.sub(r"^(?:chào bạn,\s*|nhưng\s+|thực ra\s+)", "", clause, flags=re.IGNORECASE)
            clause = re.split(r"\s+chứ\s+không\b", clause, maxsplit=1, flags=re.IGNORECASE)[0]
            clause = clause.strip(" \t.,!")
            tentative = _TENTATIVE_CLAUSE.match(clause)
            if tentative:
                if threshold > 0.45:
                    correcting_profession = False
                    continue
                clause = _without_tentative_prefix(clause, tentative)
            if re.search(r"\b(?:là gì|ở đâu|phải không|đúng không|không)$", clause, re.IGNORECASE):
                continue
            if _OLD_PROFESSION.match(clause):
                correcting_profession = True
                continue
            change = _CAREER_CHANGE.fullmatch(clause) if correcting_profession else None
            correcting_profession = False
            for key, pattern in _PROFILE_RULES:
                match = pattern.fullmatch(clause)
                if not match:
                    continue
                value = match.group(1)
                if key == "location":
                    if _TEMPORARY_LOCATION.search(value):
                        break
                    value = value.split(",", 1)[0].strip()
                elif key == "name":
                    value = re.split(r",|\s+và\s+", value, maxsplit=1)[0].strip()
                elif key == "profession":
                    value = re.split(r",|\s+(?:ở|tại|cho)\s+", value, maxsplit=1, flags=re.IGNORECASE)[0]
                elif key == "interests" and value.casefold().startswith(("tin này", "bài này", "cách ")):
                    break
                if value:
                    updates[key] = value
                break
            else:
                if change:
                    updates["profession"] = change.group(1)
    return updates


_RECALL_TERMS = {
    "name": ("tên",),
    "location": ("ở đâu", "nơi ở", "đang ở", "đang sống", "sống ở"),
    "profession": ("nghề", "làm gì"),
    "response_style": ("style", "kiểu trả lời", "phong cách trả lời"),
    "interests": ("mối quan tâm", "quan tâm"),
    "favorite_drink": ("đồ uống", "thức uống"),
    "favorite_food": ("món ăn",),
    "pet": ("thú cưng", "nuôi con gì"),
}
_RECALL_REQUEST = re.compile(
    r"\b(?:hãy nhắc|nhắc lại (?:giúp|cho)|tóm tắt .{0,30}về mình)\b"
)


def requested_profile_fields(message: str) -> list[str] | None:
    """Return requested fields, or None for a message that is not a question."""
    question = normalize_text(message).casefold()
    if not (
        "?" in question
        or question.startswith(("nhắc lại", "tóm tắt"))
        or _RECALL_REQUEST.search(question)
    ):
        return None
    return [key for key, terms in _RECALL_TERMS.items() if any(term in question for term in terms)]


_SUMMARY_MAX_ITEMS = 6
_SUMMARY_NOTE_CHARS = 72


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Keep stable facts and up to max_items short notes from older messages."""
    return _merge_summary("", messages, max_items)


def _merge_summary(
    previous: str, messages: Iterable[dict[str, str]], max_items: int
) -> str:
    facts: dict[str, str] = {}
    notes: dict[str, None] = {}
    # Dòng "key: value" lưu dữ kiện; dòng "- ..." lưu ghi chú theo thứ tự.
    for line in previous.splitlines():
        if line.startswith("- "):
            notes[line[2:]] = None
        else:
            key, _, value = line.partition(": ")
            facts[key] = value

    for message in messages:
        content = message["content"]
        if message["role"] == "user":
            updates = extract_profile_updates(content)
            if updates:
                facts.update(updates)
                continue
        if max_items <= 0:
            continue
        content = content.lstrip()
        if not content:
            continue
        excerpt = content[:_SUMMARY_NOTE_CHARS]
        if len(content) > _SUMMARY_NOTE_CHARS:
            excerpt = (excerpt.rpartition(" ")[0] or excerpt) + "…"
        note = " ".join(excerpt.split())
        notes.pop(note, None)
        notes[note] = None
        if len(notes) > max_items:
            del notes[next(iter(notes))]

    return "\n".join([
        *(f"{key}: {value}" for key, value in facts.items()),
        *(f"- {note}" for note in notes),
    ])


@dataclass
class CompactMemoryManager:
    """Keep recent messages verbatim and compact older messages per thread."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self.state.get(thread_id)
        if thread is None:
            thread = {"messages": [], "summary": "", "compactions": 0}
            self.state[thread_id] = thread

        messages = cast(list[dict[str, str]], thread["messages"])
        messages.append({"role": role, "content": content})
        split_at = len(messages) - self.keep_messages
        if split_at <= 0:
            return

        summary = cast(str, thread["summary"])
        tokens = estimate_tokens(summary) + sum(estimate_tokens(msg["content"]) for msg in messages)
        if tokens <= self.threshold_tokens:
            return

        # Nén phần cũ trước khi xóa; không tóm tắt lại hoặc sửa tin nhắn gần nhất.
        thread["summary"] = _merge_summary(summary, islice(messages, split_at), _SUMMARY_MAX_ITEMS)
        del messages[:split_at]
        thread["compactions"] = cast(int, thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return thread

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return 0 if thread is None else cast(int, thread["compactions"])

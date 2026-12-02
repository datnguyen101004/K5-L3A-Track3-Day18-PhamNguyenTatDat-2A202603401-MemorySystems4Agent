# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Phạm Nguyễn Tất Đạt
- MSSV: 2A202603401
- Repo: [GitHub](https://github.com/datnguyen101004/K5-L3A-Track3-Day18-PhamNguyenTatDat-2A202603401-MemorySystems4Agent). Commit chứa code và log đã kiểm thử: `ca3df00ce4b3917fd4559a85404ab3bee5632ff8`.
- Môi trường: Windows, Python 3.12.2. Cài phụ thuộc bằng `python -m pip install -r lab/config/requirements.txt`; từ root repo chạy `python lab/tools/check_frozen.py`, `python lab/tools/test_lab.py -q` và `python lab/src/benchmark.py`.

## Thiết kế CP1–CP3

- Baseline giữ toàn bộ hội thoại trong RAM theo thread và không ghi hồ sơ. Advanced tách lịch sử theo người dùng và thread; `UserProfileStore` lưu `User.md` riêng cho từng người dùng, với ID mã hóa hex để tránh trùng tên và kiểm tra đường dẫn không thoát thư mục gốc.
- `extract_profile_updates` dùng mẫu câu tiếng Việt để lấy dữ kiện khẳng định, bỏ câu hỏi và nhiễu như địa điểm đi họp hoặc nghề nói đùa. Hồ sơ dùng các dòng `key: value`; đính chính cập nhật cùng key thay vì giữ đồng thời hai giá trị.
- `CompactMemoryManager` giữ các tin gần nhất nguyên văn. Khi vượt ngưỡng và có tin cũ để tách, manager gộp dữ kiện vào summary trước đó, giữ một số ghi chú ngắn và tăng bộ đếm của thread. Cả hai agent dùng `estimate_tokens`: độ dài chuỗi sau khi bỏ khoảng trắng hai đầu, chia 4 và làm tròn lên.

## Hai bảng benchmark CP4

Nguồn: [benchmark.txt](../../lab/results/benchmark.txt).

### Standard — 10 hội thoại, 101 lượt, 14 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3314 | 14884 | 0.000 | 1.000 | 0 | 0 |
| Advanced | 2966 | 19436 | 0.750 | 4.048 | 296 | 0 |

### Long-Context Stress — 1 hội thoại, 16 lượt, 3 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2660 | 22279 | 0.000 | 1.000 | 0 | 0 |
| Advanced | 2642 | 8825 | 1.000 | 5.000 | 281 | 8 |

Hai lần chạy với state tạm mới cho đầu ra giống nhau. Mỗi câu recall chạy ngay sau hội thoại, trên một thread riêng; `expected_contains` chỉ dùng trong bộ chấm. Recall dùng NFC và `casefold()`, chấm `0`, `0.5` hoặc `1` cho không khớp, khớp một phần hoặc khớp hết, rồi lấy trung bình. Quality bằng `4 × tỷ lệ chuỗi khớp + 1` nếu phản hồi có từ 1 đến 50 từ (không cộng 1 ngoài khoảng này); tỷ lệ là 0 nếu không có chuỗi kỳ vọng.

Token hội thoại cộng mỗi cặp user–assistant một lần. Token prompt cộng ngữ cảnh thực sự dùng trước khi sinh phản hồi; Advanced tính cả hồ sơ và summary, không cộng riêng tin hiện tại nếu nó đã nằm trong lịch sử gần nhất. Cả hai phép đếm và số lần nén đều bao gồm thread recall. Memory growth là chênh lệch tổng số byte hồ sơ của các user trước và sau mỗi suite.

## Phân tích và test CP5

- Baseline nhớ trong thread cũ nhưng không mang lịch sử sang thread mới. Advanced đọc `User.md` từ đĩa khi tạo instance mới, nên vẫn trả lời được ở thread mới. Ca đính chính trong autograder xác nhận agent trả nơi ở mới và không nhắc lại nơi ở cũ, địa điểm đi họp hay nghề nói đùa.
- Standard: Advanced tăng khoảng 31% token prompt, thêm 296 byte hồ sơ và không nén lượt nào. Stress: hồ sơ thêm 281 byte, nhưng 8 lần nén giúp giảm khoảng 60% token prompt. Đây là token ước lượng, không phải chi phí API.
- Summary cắt ngắn ghi chú nên có thể mất chi tiết; quy tắc trích xuất có thể bỏ sót hoặc lưu sai dữ kiện khi gặp cách diễn đạt mới. Điểm khớp chuỗi không phát hiện trường hợp nêu đúng dữ kiện mới lẫn dữ kiện cũ. Baseline được 1 điểm quality nhờ trả lời ngắn, dù recall bằng 0.
- [Core: 27 test](../../lab/results/pytest-core.txt); [test cá nhân: 6 test](../../lab/results/pytest-student.txt), gồm 4 test bắt buộc và 2 test bonus. Bốn test CP5 kiểm tra sửa đúng lần xuất hiện đầu trong `User.md`, giữ tên qua các lần nén mà không mất tin gần nhất, recall qua instance mới, và giảm token prompt trên cùng chuỗi hội thoại dài. Các test dùng dữ liệu tự tạo ngoài dataset và state tạm.

## Bonus và tự đánh giá

### B1 — Ngưỡng tin cậy

Khẳng định rõ ràng có điểm 1,0; câu chứa dấu hiệu không chắc như “có lẽ” có điểm 0,45. Đây là điểm heuristic, không phải xác suất đã hiệu chuẩn. `PROFILE_CONFIDENCE_THRESHOLD` mặc định 0,7. Ca đối chứng cho thấy ngưỡng 0,4 lưu và nhớ lại nơi ở chưa chắc chắn, còn ngưỡng 0,7 không lưu câu đó; cả hai loại câu hỏi vẫn không được ghi thành dữ kiện. Test còn kiểm tra câu khẳng định rõ được lưu và không bị câu kém chắc chắn ghi đè. Rủi ro: ngưỡng cao có thể bỏ sót thông tin thật khi người dùng diễn đạt dè dặt.

### B2 — Memory decay

Decay mặc định tắt. Bật `agent.enable_profile_decay(3)` để hết hạn `interests` và `response_style` sau 3 lượt tiếp theo của cùng người dùng nếu không khẳng định lại. Tuổi dữ kiện lưu trong comment của `User.md`, không tính vào prompt. Bật lại cùng giới hạn khi tạo instance mới để tiếp tục dùng thông tin tuổi đã lưu. Test đối chứng cho thấy nhánh có decay không còn trả sở thích đã hết hạn dù thread cũ vẫn giữ lời khai, trong khi nhánh không decay vẫn nhớ; tên không hết hạn. Nhắc lại sở thích đặt lại tuổi, còn chỉ hỏi recall không đặt lại tuổi. Rủi ro: sở thích còn đúng cũng có thể hết hạn nếu người dùng không nhắc lại.

Chạy B1/B2: `python lab/tools/test_lab.py lab/tests/student/test_bonus_memory.py -q -rA`. Kết quả: [bonus-memory.txt](../../lab/results/bonus-memory.txt).

### B3 — Advanced live với Ollama

Demo dùng `llama3.2:1b` trên Ollama cục bộ, cùng dữ kiện tổng hợp cho hai chế độ. Cả hai pass ca recall nơi ở sau đính chính và sau khi tạo agent mới. Offline dùng 50 token prompt ước lượng, live dùng 299. Lần đo mất khoảng 0,04 giây ở offline và 23,65 giây ở live, gồm khởi tạo và ba lượt; đây là một lần đo, không phải độ trễ trung bình. [Log đã loại secret](../../lab/results/bonus-live.txt) chỉ ghi mode, điểm recall, token ước lượng và thời gian.

Tái hiện: dùng một môi trường Python riêng có `langchain-ollama`, chạy Ollama local với model `llama3.2:1b` đã cài, rồi đặt các biến sau trong PowerShell:

```powershell
$env:LLM_PROVIDER = 'ollama'
$env:LLM_MODEL = 'llama3.2:1b'
$env:OLLAMA_BASE_URL = 'http://127.0.0.1:11434'
$env:LLM_TEMPERATURE = '0'
$env:LAB_FORCE_OFFLINE = '0'
python lab/src/benchmark.py --live-demo
```

Ollama local không phát sinh phí API trong demo, nhưng tốn tài nguyên máy. Với provider từ xa, hồ sơ, summary và tin nhắn có thể được gửi ra ngoài và phát sinh phí; prompt cũng không bảo đảm model luôn tuân thủ chỉ dẫn. Không gửi hồ sơ thật vào demo. Benchmark bắt buộc vẫn ép offline, không cần SDK live hay API key.

### Tự đánh giá theo rubric

Điểm ước lượng dựa trên code và log đã chạy, không phải điểm chấm chính thức.

| Tiêu chí | Tự chấm | Bằng chứng hoặc giới hạn |
|---|---:|---|
| C1 — Estimator | 5/5 | Hai agent dùng chung estimator; chuỗi trắng trả 0. |
| C2 — Hồ sơ | 10/10 | Đọc lại từ đĩa, sửa đúng lần xuất hiện đầu, tách user và kiểm tra đường dẫn. |
| C3 — Compact | 15/15 | Nén lặp vẫn giữ dữ kiện và tin gần nhất; Stress giảm khoảng 60% token prompt. |
| C4 — Baseline | 10/10 | Nhớ trong thread, quên ở thread mới, không tạo hồ sơ; kiểm tra hai bộ đếm. |
| C5 — Persistent recall | 15/15 | Advanced đọc hồ sơ sau khi tạo lại instance; prompt tính cả hồ sơ và lịch sử đã nén. |
| C6 — Correction và nhiễu | 8/10 | Các ca đính chính, nhiễu và tách user đã kiểm tra đều pass; quy tắc theo mẫu câu còn có thể bỏ sót cách diễn đạt khác. |
| C7 — Chỉ số | 10/10 | Hai bảng đủ sáu chỉ số; công thức và giới hạn phép đo được ghi rõ. |
| C8 — Giao thức benchmark | 10/10 | Recall ngay sau mỗi hội thoại, thread riêng, state sạch; chạy lại khớp log. |
| C9 — Test cá nhân | 5/5 | Bốn test bắt buộc có assertion kiểm tra hành vi và đều pass. |
| C10 — Báo cáo và bằng chứng | 8/10 | Đủ log và phân tích; học viên xem code và kết quả, còn các lượt chạy trong log do AI hỗ trợ thực hiện. |
| **Phần bắt buộc** | **96/100** | |
| B1 — Ngưỡng tin cậy | 3/3 | Có đối chứng ngưỡng 0,4 và 0,7. |
| B2 — Memory decay | 3/3 | Có đối chứng bật/tắt, kiểm tra đúng lượt hết hạn và qua lần tạo lại agent. |
| B3 — Live mode | 4/4 | Có log Ollama thật, so với offline và giải thích chi phí, rủi ro. |
| **Bonus** | **10/10** | Chấm riêng, không bù điểm phần bắt buộc. |

## AI, tài liệu tham khảo và khó khăn

- AI hỗ trợ triển khai code CP1–CP4, viết test CP5 và bonus, chạy kiểm tra, lưu log và soạn phần mô tả kỹ thuật từ kết quả thật. Nguồn tham khảo: [hợp đồng phép đo](../../docs/contracts.md), [checkpoint](../../docs/CHECKPOINTS.md) và scaffold trong `lab/src/`.
- Kiểm chứng: học viên đã xem code và quan sát kết quả. Các lượt chạy do AI hỗ trợ: `python lab/tools/test_lab.py -q` pass 53/53, `check_frozen.py` xác nhận 39/39 file khóa, và benchmark chạy lại khớp [log đã lưu](../../lab/results/benchmark.txt).
- Khó khăn ghi nhận khi triển khai bonus: máy có Ollama và model local nhưng endpoint mặc định không nhận kết nối lúc kiểm tra. Cách xử lý là khởi động một tiến trình Ollama riêng trên cổng loopback khác, dùng môi trường Python riêng có `langchain-ollama`, rồi cấu hình agent trỏ vào endpoint đó. [Log live](../../lab/results/bonus-live.txt) ghi nhận cả hai chế độ trả đúng nơi ở mới sau khi tạo lại agent.
- Quyết định thiết kế: chỉ cho sở thích và phong cách trả lời hết hạn, không áp decay cho tên hay nơi ở. Khi bật decay, Advanced không lấy lại sở thích đã hết hạn từ lịch sử cũ trong chế độ offline; nếu cho phép, cơ chế fallback sẽ làm mất tác dụng của hết hạn. Đổi lại, sở thích còn đúng có thể bị quên nếu người dùng không nhắc lại.

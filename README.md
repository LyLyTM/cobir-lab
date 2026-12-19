# cobir-lab

Mô phỏng đồ chơi của **COBIR** — định tuyến chế độ can thiệp
(Guidance vs Takeover) cho suy luận cộng tác mô hình yếu/mạnh — từ bài báo
*COBIR: Adaptive Intervention-Mode Routing for Cost-Efficient Reasoning*
(arXiv:2612.28357, nộp 17/12/2026).

> **English summary.** A pure-Python toy simulation of COBIR
> (arXiv:2612.28357): reasoning trajectories with a latent health state
> (clean / misconception / derailed), verifier-intercepted route points,
> and two strong-model intervention modes — Takeover (rewrite the step;
> reliable locally, leaves the misconception, adds context shift) and
> Guidance (targeted feedback, weak model revises; clears misconceptions,
> fails when derailed, costs more tokens, budget-limited). Optimal
> policies and policy evaluation are exact backward DP; Monte Carlo is
> used only for the paper's own supervision pipeline (paired
> counterfactual forks, backward-recurrence labels Eq. 11–12, logistic
> router on a noisy hidden-state signal + structured features).
> Findings: the oracle spends its single Guidance only on misconception
> states and prefers late route points (early Guidance value is negative
> under a one-Guidance budget — opportunity cost), while the learned
> router spends early (24% at step 0) and recovers about half the oracle
> gain; single-sample counterfactual labels are rescue events, not
> expected-gain estimates (Guidance label rate 0.14 vs expected-utility
> advantage rate 0.44, label agreement 0.70), averaging forks against a
> single realised base trajectory makes labels *worse* (agreement 0.49),
> while averaging paired Guidance-minus-Takeover differences fixes them
> (0.89 at 32 repeats); backward-recurrence labels can mark several
> route points Guidance in one trajectory (173/1656 here) although only
> the first is reachable under the budget; the paper's utility
> U = Correct − C/(1+C) is lexicographic in (correctness, cost) for any
> cost scale, so cost never trades against correctness in single-sample
> labels; structured features and weak-model self-assessment carry
> almost no routing signal beyond "spend early", the hidden-state signal
> carries nearly all of it.

## Bài báo nói gì

Suy luận cộng tác theo bước: mô hình yếu sinh hầu hết các bước, verifier
(PRM, ngưỡng τ_v = 0,7) chặn bước không đáng tin thành *route point*.
Cách cũ luôn **Takeover** — mô hình mạnh viết lại bước. COBIR thêm
**Guidance** — mô hình mạnh đọc bản nháp bị chặn, góp ý đúng lỗi, mô hình
yếu tự sửa. Tác giả đo: thay một Takeover bằng Guidance cải thiện đánh
đổi accuracy–cost ở 43,8% route point và cứu 28,8% quỹ đạo sai; nhưng
Always-Guidance lại kém accuracy hơn và tốn hơn gấp đôi token mô hình
mạnh — không chế độ nào thắng tuyệt đối. COBIR học một router nhẹ trên
hidden state của bước bị chặn + 9 đặc trưng cấu trúc quỹ đạo. Supervision:
từ quỹ đạo Always-Takeover, tại mỗi route point fork một quỹ đạo
one-Guidance (Guidance tại đó, Takeover sau đó), chấm utility
U(Y) = Correct − C_s/(1 + C_s) (Eq. 10), rồi nhãn **backward recurrence**
(Eq. 11–12): Guidance tại i chỉ khi U_i^G thắng mọi lựa chọn tương lai và
không tiêu, dưới ngân sách Guidance (cài đặt chính: tối đa 1 lần/quỹ
đạo). Trên 5 benchmark toán, tác giả báo +5,00 điểm phần trăm accuracy
trung bình so với baseline mạnh nhất từng chỉ số; oracle chọn chế độ trên
OpenR1-Math nâng accuracy 59,4% → 71,1% đồng thời giảm token 1.047 → 741.

## Mô hình đồ chơi

Quỹ đạo 12 bước, trạng thái ẩn *health* ∈ {clean, misconception,
derailed}. Verifier chặn bước với xác suất theo health (0,08/0,45/0,70).
Takeover (100 token) sửa bước tại chỗ nhưng từ misconception chỉ về clean
35% (ngộ nhận còn nguyên + context shift), từ derailed về clean 20%.
Guidance (180 token, ngân sách giới hạn) từ misconception về clean 75%
(chỉ đúng lỗi), từ derailed chỉ 5% (mô hình yếu bám chặt lập luận sai).
Bước không bị chặn vẫn có thể âm thầm làm health xấu đi. Đúng/sai cuối
theo health cuối (0,92/0,45/0,08).

Mọi thứ tính chính xác được đều tính chính xác: chính sách tối ưu bằng
DP ngược trên (bước, health, ngân sách Guidance), đánh giá chính sách
(accuracy/cost/lượt Guidance) bằng đệ quy kỳ vọng, utility phản thực kỳ
vọng bằng DP. Monte Carlo chỉ dùng đúng chỗ bài báo dùng: dựng quỹ đạo
phản thực ghép cặp, suy nhãn backward/naive từ utility *thực hiện* một
mẫu, huấn luyện router logistic trên tín hiệu proxy hidden-state nhiễu +
đặc trưng cấu trúc (vị trí bước, số lần chặn, streak, điểm verifier).
Ngưỡng router hiệu chuẩn trên đánh giá chính xác.

## Phát hiện chính (benchmark 15 bảng, ~95 giây)

1. **Oracle chỉ tiêu Guidance vào misconception, và thích tiêu muộn.**
   Always-Takeover: acc 0,826, cost 233. Always-Guidance ngân sách 1:
   0,836/281; không giới hạn: 0,847/380. Oracle DP ngân sách 1 (biết
   health thật): **0,857/243**, chỉ 0,30 lượt Guidance/quỹ đạo, toàn bộ
   trên misconception. Giá trị Guidance−Takeover tại misconception tăng
   theo bước (−0,017 ở bước 0 → +0,207 ở bước cuối): dưới ngân sách 1,
   tiêu sớm *âm* vì chi phí cơ hội — để dành cho route point muộn, nơi
   Takeover không còn thời gian tự sửa vòng lặp ngộ nhận. Không giới
   hạn ngân sách thì Guidance trên misconception dương mọi bước; trên
   clean/derailed âm mọi bước. Router học được: 0,843/253, tiêu 0,53
   lượt/quỹ đạo, 73% vào misconception thật — nhưng 24% ngay bước 0,
   ngược hẳn oracle. Nó thu hồi khoảng nửa khoảng cách
   always-Takeover → oracle; tín hiệu hoàn hảo (biết health qua feature)
   đạt 0,852, vẫn dưới oracle vì nhãn và ngưỡng, không chỉ vì tín hiệu.

2. **Nhãn phản thực một mẫu là sự kiện cứu hộ, không phải ước lượng lợi
   ích kỳ vọng.** Tỉ lệ route point mà Guidance thắng Takeover *theo kỳ
   vọng* là 0,438; tỉ lệ nhãn Guidance mẫu đơn chỉ 0,138 (backward
   0,154), độ khớp nhãn với nhãn kỳ vọng 0,696. Lý do cấu trúc: utility
   một mẫu gần như nhị phân, nên U_i^G > U^T đòi hỏi fork đúng *và* quỹ
   đạo gốc sai — nhãn mã hoá "fork này đã cứu quỹ đạo này", phần lớn
   route point có lợi ích kỳ vọng dương nhưng quỹ đạo gốc vẫn đúng đều
   nhận nhãn Takeover. Hệ quả đo được: **trung bình nhiều fork độc lập
   mà vẫn so với một quỹ đạo gốc một mẫu làm nhãn tệ đi** (khớp
   0,696 → 0,489 ở 32 fork: nhãn thoái hoá thành chỉ báo "quỹ đạo gốc
   có sai không"). Cách sửa đúng là trung bình **hiệu ghép cặp**
   Guidance−Takeover từ cùng route point với số ngẫu nhiên chung mới
   mỗi lần lặp: khớp 0,717 (1 lần) → 0,758 (8) → **0,894 (32)**. Bài
   báo dùng đúng một fork một gốc cho mỗi route point — trong đồ chơi,
   đó là nguồn nhiễu nhãn chi phối, và tăng dữ liệu huấn luyện không
   chữa được (200 → 8.000 bài: router 0,841 → 0,843).

3. **Backward recurrence chỉ hơn naive một chút, và nhãn của nó không
   phải "một Guidance mỗi quỹ đạo".** Router nhãn backward 0,843 so với
   naive (U_i^G > U^T) 0,842; nhãn kỳ vọng backward 0,844, naive kỳ
   vọng 0,843 — trần của supervision hoàn hảo chỉ hơn nhãn mẫu đơn
   ~0,001 trong đồ chơi này, vì tín hiệu feature mới là nút thắt.
   Eq. 11–12 gắn nhãn Guidance cho *mọi* kỷ lục hậu tố của U_i^G vượt
   U^T: 173/1.656 quỹ đạo có >1 nhãn Guidance, dù ngân sách 1 khiến chỉ
   nhãn đầu tiên tới được khi triển khai — phần supervision còn lại dạy
   router về trạng thái nó sẽ không bao giờ định tuyến (đã tiêu ngân
   sách). Vị trí nhãn backward trung bình bước 4,36 so với naive 4,28 —
   cơ chế để dành ngân sách hoạt động đúng hướng nhưng yếu.

4. **Utility Eq. 10 là thứ tự từ điển (lexicographic).** Vì
   C/(1+C) ∈ [0,1) với mọi thang đo chi phí, một quỹ đạo đúng luôn thắng
   mọi quỹ đạo sai bất kể token, và khi cùng đúng/sai thì rẻ hơn thắng
   bất kể thang đo — đổi thang chi phí (token thô / 10 / 100 / 1.000)
   lật **0,000** nhãn backward trong mô phỏng. Chênh utility giữa 741
   và 1.047 token (số oracle của bài báo) là 0,00039 ở thang token thô,
   0,086 ở thang nghìn token — nhưng không thang nào cho phép chi phí
   đánh đổi với correctness trong nhãn một mẫu. Muốn cost thật sự tham
   gia quyết định, utility phải là dạng tuyến tính theo token hoặc nhãn
   phải dựa trên utility kỳ vọng/trung bình nhiều mẫu.

5. **Tín hiệu hidden-state gánh gần như toàn bộ; đặc trưng cấu trúc và
   tự đánh giá gần như không.** Router chỉ tín hiệu: 0,843; mọi feature:
   0,843; chỉ đặc trưng cấu trúc: 0,836 — bằng đúng always-Guidance
   ngân sách 1 (tiêu ở route point đầu tiên); không feature: 0,836;
   tín hiệu tự đánh giá của mô hình yếu (ngộ nhận trông như clean):
   0,836. Trong đồ chơi, 9 đặc trưng cấu trúc của bài báo không thay
   thế được biểu diễn ẩn — khớp động cơ bài báo chọn hidden state, và
   cảnh báo rằng tự đánh giá của mô hình yếu vô dụng cho định tuyến này
   (bài báo cũng ghi nhận mô hình yếu quá tự tin).

6. **Chế độ nào thắng phụ thuộc mạnh vào cơ chế, không phải khẩu hiệu.**
   Guidance sửa misconception 0,45 → always-Guidance thua always-Takeover
   (0,812 so với 0,826, cost 435) đúng dạng bài báo; 0,75 → thắng
   (0,847). Takeover sửa misconception càng tốt (context shift càng ít)
   thì lợi thế Guidance càng teo: 0,65 → always-Takeover 0,862 vượt
   always-Guidance 0,847, oracle ngân sách 1 chỉ còn +0,006. Ngân sách
   Guidance: 0→1 cho +0,031 accuracy oracle, 1→2 +0,010, 2→3 +0,004 —
   ngân sách 1 của bài báo nằm đúng điểm gãy trong đồ chơi. Router huấn
   luyện cho ngân sách 1 triển khai ngân sách 2 vẫn tốt lên (0,852,
   oracle 0,867) dù nhãn chưa từng thấy hai Guidance tương tác.

7. **Router bền với dịch chuyển phân phối trong đồ chơi.** Huấn luyện ở
   mặc định rồi kiểm tra dưới Guidance yếu đi (fix 0,75→0,50), verifier
   chặn dày hơn ×1,5, khởi đầu derailed nhiều hơn, tín hiệu nhiễu hơn:
   router cũ ngang hoặc hơn router huấn luyện lại trên phân phối mới
   trong cả 4 ca, hiệu chuẩn lại ngưỡng không đổi gì — vì quyết định
   cốt lõi "Guidance khi trông giống misconception" không đổi dấu dưới
   các dịch chuyển này. Verifier chặn càng dày, lợi ích oracle của một
   Guidance càng nhỏ (+0,040 ở q×0,5 → +0,024 ở q×1,5): route point
   càng nhiều, một Guidance càng loãng.

## Giới hạn

Health 3 trạng thái và mọi xác suất chuyển trạng thái là giả định đồ
chơi chọn để tái lập *dạng* cơ chế bài báo (Guidance thắng ở trạng thái
sửa được tại chỗ, thua khi đã hỏng nặng; Takeover để lại ngộ nhận),
không phải số đo từ mô hình thật. Router logistic trên tín hiệu rời rạc
3 mức nghèo hơn nhiều so với router hidden-state của bài báo; kết luận
về nhiễu nhãn, tính lexicographic của utility và kỷ lục hậu tố của
backward recurrence là tính chất của *giao thức supervision*, không phụ
thuộc tham số đồ chơi. Không tái lập số liệu benchmark của bài báo.

## Chạy

```bash
python3 -m unittest discover -s tests      # 20 test
python3 benchmarks/bench_cobir.py          # 15 bảng, ~95 giây
```

Không phụ thuộc thư viện ngoài (Python ≥ 3.10).

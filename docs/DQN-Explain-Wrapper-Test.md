
# 1. Đầu vào – Cách thực hiện – Đầu ra của thuật toán DDQN + Dueling

## 1.1. Đầu vào

- **Trạng thái môi trường (`sₜ`):** Vector 7 chiều liên tục ở mỗi bước 15 phút, gồm:
  - Mức pin hiện tại (`SoCₜ`).
  - Phụ tải chuẩn hóa.
  - Công suất điện mặt trời PV chuẩn hóa.
  - Giá điện lưới TOU chuẩn hóa.
  - Cặp `(sin, cos)` biểu diễn giờ trong ngày.
  - Cờ ngày làm việc/cuối tuần.

- **Tập hành động rời rạc:** `K = 11` mức công suất ứng với chỉ số `k ∈ {0, 1, …, 10}` (từ xả tối đa `-1`, qua pin nghỉ `0` tại `k = 5`, đến sạc tối đa `+1`).

- **Phản hồi từ môi trường:** Phần thưởng tức thời `rₜ` (tính từ tiền điện, chi phí hao mòn pin, phạt vượt đỉnh và phạt vi phạm), trạng thái kế tiếp `sₜ₊₁` và cờ kết thúc `terminated`.

## 1.2. Đầu ra

- **Khi suy luận / đánh giá:** Chính sách tất định chọn chỉ số có Q cao nhất:

  `k* = arg maxₖ Q(sₜ, k)`

  Sau đó quy đổi về lệnh công suất liên tục `aₜ ∈ [-1, 1]` gửi vào môi trường (vẫn đi qua Safety Guardrail).

- **Thông tin giải thích kèm theo:** Bộ 11 giá trị `Q(s, k)`, `V(s)` và `A(s, k)` tại từng bước thời gian để hiển thị trên Dashboard và giao diện 3D.

---

# 2. Tại sao cần DiscretizeActionWrapper cho DDQN?

### 2.1. Khác biệt bản chất giữa môi trường và thuật toán

Môi trường `MicrogridBessEnv` gốc định nghĩa không gian hành động liên tục `Box([-1, 1])` (vô số giá trị), phù hợp cho các thuật toán Actor–Critic liên tục như SAC, TD3, PPO.

Ngược lại, DDQN là thuật toán dựa trên hàm giá trị (value-based): phải dự đoán Q-value cho từng hành động và chọn hành động có Q-value lớn nhất, nên không thể trực tiếp hoạt động trên không gian liên tục vô hạn điểm.

### 2.2. Vai trò cầu nối của DiscretizeActionWrapper

Wrapper này chia đoạn `[-1, 1]` thành `K = 11` mức cách đều nhau `0.2` (tương ứng bước nhảy 10% công suất định mức 50 kW, giữ đúng điểm nghỉ `a = 0` tại `k = 5`).

Nhờ đó, DDQN chỉ cần chọn chỉ số nguyên `k ∈ {0..10}`, còn wrapper tự động giải mã thành lệnh liên tục `[a]` để môi trường gốc thực thi và vẫn đưa qua Safety Guardrail giống hệt SAC, TD3, PPO.

---

# 3. Ý nghĩa của file `configs/ddqn.yaml`, `train_ddqn.py` và `evaluate_ddqn.py`

## 3.1. Ý nghĩa của `configs/ddqn.yaml`

Đây là file cấu hình chuẩn hóa toàn bộ thí nghiệm DDQN, tách tham số ra khỏi code để dễ tái lập và so sánh.

File gồm 3 phần:

1. **`agent`:** Cố định kiến trúc mạng và siêu tham số thuật toán (7 chiều quan sát, 11 hành động, ...).
2. **`training`:** Quyết định "chạy bao lâu": 300.000 bước, đánh giá validation mỗi 10.000 bước, danh sách seed.
3. **`evaluation`:** Định nghĩa các kịch bản: SoC ban đầu, mức giảm PV của S3, độ nhiễu của S4.

## 3.2. Ý nghĩa của `train_ddqn.py`

Đây là kịch bản điều phối quá trình huấn luyện và chọn mô hình tốt nhất:

- Khởi tạo môi trường tập train (255 ngày) và `DDQNAgent` theo seed chỉ định.
- Chạy vòng lặp tương tác 300.000 bước với lịch khám phá ε-greedy và cập nhật mạng liên tục sau bước `learning_starts`.
- Định kỳ chạy kiểm định trên tập validation (54 ngày) để lưu `best.pt` theo chi phí tổng hợp điều chỉnh thấp nhất (tuyệt đối không chạm vào tập test trong lúc học), đồng thời ghi log `training.csv`, `validation.csv`, TensorBoard và đồ thị `learning_curve.png`.
- Lưu `metadata.json` (chứa hash SHA-256 của file CSV dữ liệu, cấu hình và phiên bản thư viện) và từ chối ghi đè thư mục đã có kết quả để tránh trộn lẫn các lần thí nghiệm.

## 3.3. Ý nghĩa của `evaluate_ddqn.py`

Đây là công cụ đánh giá và đối chuẩn công bằng sau huấn luyện:

- Nạp `best.pt` của một hoặc nhiều seed DDQN (và có thể kèm `--sac-runs` của SAC tự viết) để đánh giá đồng thời trên cả 5 kịch bản S1–S5 (mặc định trên val; chỉ chạy `--split test` một lần khi mô hình đã chốt).
- Tự động kiểm tra `protocol_fingerprint` để chắc chắn mọi mô hình được so sánh đều dùng đúng cùng một tập dữ liệu CSV và cấu hình môi trường.
- Trên mỗi ngày của từng kịch bản, cho DDQN chạy cùng mức pin đầu ngày (`0.5`) và cùng seed nhiễu với hai mốc chuẩn là No-battery và Rule-Based (RBC).
- Tổng hợp kết quả theo từng ngày, từng seed và tính trung bình ± độ lệch chuẩn giữa các seed ra các file CSV (`daily_metrics.csv`, `seed_metrics.csv`, `summary.csv`) cùng biểu đồ so sánh (`comparison.png`, `example_day.png`) phục vụ đưa thẳng vào báo cáo.


=========
Tab 1 · Quá trình học ("Agent có học được không?")                                               
                                                                                                   
  1. Biểu đồ chính — Validation: chi phí điều chỉnh                                                
      • Trục hoành (step): Số bước huấn luyện từ 0 đến 300.000 (mỗi chấm tròn là 1 lần kiểm định   
      sau 10.000 bước).                                                                            
      • Trục tung (Tổng chi phí điều chỉnh, đ/ngày): Trung bình trên toàn bộ 54 ngày validation    
      (gồm tiền điện + hao mòn + phạt + quy đổi tồn kho pin).                                      
      • Cách đọc: Đường càng đi xuống và ổn định ở mức thấp chứng tỏ mô hình học càng tốt.         
          • Tại bước 0 (chưa học): chi phí là 904.006 đ/ngày.                                      
          • Giảm xuống điểm thấp nhất tại bước 210.000 với 786.865 đ/ngày → đây chính là điểm được 
          lưu làm best.pt (khung thông báo đầu trang cũng xác nhận điều này).                      
          • Cuối quá trình (300.000 bước) dao động nhẹ lên 809.626 đ/ngày → việc chọn best.pt theo 
          validation giúp tránh lấy nhầm checkpoint bị dao động ở cuối.                            
                                                                                                   
  2. Biểu đồ đôi bên dưới — Huber loss và ε (khám phá)                                             
      • Trái (Huber loss): Đo sai số giữa Q_{online}(s, k) và mục tiêu Double DQN. Nó thể hiện độ ổn định khi huấn luyện, không cần về 0.    
      •  ε (khám phá) giảm từ 1 xuống 0,05 trong 50.000 bước đầu, cho thấy agent chuyển từ chọn ngẫu nhiên sang chọn theo Q.

Tab 2 · So sánh trong ngày ("Học xong thì có rẻ hơn không?")                                     
                                                                                                   
  1. Bảng so sánh (ví dụ S1 · Ngày đầu tiên, day=1, SoC đầu 50%)                                   
      • No-battery: Tiền điện gốc = 1.721.996 đ, Tổng chi phí điều chỉnh = 1.721.996 đ, Đỉnh mua = 
      68,85 kW, SoC cuối = 50,0%.                                                                  
      • Theo luật (RBC): Tiền điện gốc = 1.551.098 đ, Tiền điện điều chỉnh = 1.559.222 đ, Tổng chi 
      phí điều chỉnh = 1.688.593 đ, Đỉnh mua = 68,85 kW, SoC cuối = 47,6%.                         
      • DDQN: Tiền điện gốc = 1.547.156 đ, Tiền điện điều chỉnh = 1.648.707 đ, Tổng chi phí điều   
      chỉnh = 1.685.416 đ, Đỉnh mua = 87,23 kW, SoC cuối = 20,0%.                                  
      • Cách đọc nhanh để thuyết trình:                                                            
          • Đừng chỉ nhìn cột Tiền điện gốc: ở đây DDQN xả pin về 20,0% nên tiền điện gốc nhìn rất 
          thấp (1.547.156 đ).                                                                      
          • Luôn đối chiếu cột Tổng chi phí điều chỉnh: đây là cột công bằng nhất vì đã cộng lại   
          giá trị lượng điện bị xả hụt từ 50% xuống 20% (+101.552 đ) và cả chi phí hao mòn pin.    
          Trên ngày này, DDQN (1.685.416 đ) vẫn rẻ hơn cả RBC (1.688.593 đ) và No-battery (1.721.  
          996 đ).                                                                                  
          • Khi chuyển sang kịch bản S2 (ngày chủ nhật đầu tiên, day=0) để minh họa điểm yếu: tiền 
          điện gốc của DDQN rất thấp (301.860 đ so với 480.754 đ), nhưng vì pin xả nhiều trả hao   
          mòn nên Tổng chi phí điều chỉnh của DDQN là 483.042 đ, cao hơn No-battery (480.754 đ) và 
          RBC (482.128 đ).                                                                         
                                                                                                   
  2. Biểu đồ 2 tầng theo giờ (chung trục hour từ 0 đến 24)                                         
      • Tầng trên (Mua lưới — kW):                                                                 
          • Khoảng 00h–04h (giờ thấp điểm, giá rẻ): đường DDQN có thể nhô cao hơn đường No-battery 
          → pin đang sạc tích điện từ lưới.                                                        
          • Khoảng 09h30–11h30 và 17h–20h (giờ cao điểm, giá đắt 3.000 đ/kWh): đường DDQN tụt thấp 
          xuống dưới đường No-battery → pin đang xả điện nuôi tải thay cho mua lưới.               
      • Tầng dưới (SoC — %):                                                                       
          • Đường đi lên là đang sạc, đi xuống là đang xả, đi ngang ở 20% hoặc 90% là chạm giới hạn
          an toàn của Guardrail. Đường No-battery luôn nằm ngang ở 50%. 
      Hai tầng cho thấy DDQN sạc lúc nào (giờ thấp điểm, lúc PV dư) và xả lúc nào (giờ cao điểm), và đỉnh mua lưới thấp hơn hay không



Tab 3 · Q(s,k), V(s), A(s,k) ("Mở hộp đen tại 1 thời điểm")                                      
                      
  1. Dòng tóm tắt ngay dưới thanh trượt                                                            
      • Hiện: "Lệnh -10.0 kW, pin thực hiện -10.0 kW (+ sạc, − xả); SoC 55.8% → 54.4%."            
      • Cách đọc: Dấu âm (-10.0 kW) nghĩa là xả 20% công suất định mức (a = -0.2). Vì hai con số   
      lệnh và thực hiện bằng nhau (-10.0 và -10.0), lệnh của DDQN hoàn toàn hợp lệ, không bị Safety
      Guardrail cắt. (Nếu thấy khác nhau, ví dụ lệnh -50.0 kW nhưng thực hiện -15.0 kW, tức là pin 
      sắp chạm đáy 20% nên Guardrail đã cắt lại).                                                  
  2. Biểu đồ cột Q(s,k) (11 cột từ -1.0 đến +1.0)                                                  
      • Trục ngang: 11 mức hành động rời rạc của DiscretizeActionWrapper (-1.0 xả hết cỡ, 0.0 nghỉ,
      +1.0 sạc hết cỡ).                                                                            
      • Trục dọc: Giá trị Q(s, k) (là số âm vì phần thưởng là âm của chi phí; cột nào ít âm nhất / 
      cao nhất là tốt nhất).                                                                       
      • Tại 09:30: cột tím nằm ở a = -0.2 (k = 4) với Q = -54, 503 (cao hơn mức kém nhất ở Qmin = -
      55,169). Nghĩa là agent đánh giá xả nhẹ 10 kW lúc này lợi hơn xả mạnh hoặc sạc thêm.         
  3. Giá trị V(s) và biểu đồ cột A(s,k)                                                            
      • V(s) = -54.762: Giá trị trung bình của trạng thái lúc 09:30.                               
      • Biểu đồ A(s,k): Thể hiện độ chênh của từng mức so với trung bình. Ở mức được chọn a = -0.2,
      A = +0, 839 (trong khi mức kém nhất chỉ có A = +0, 172, hay các mức sạc có thể âm), và khi   
      kiểm tra theo công thức Q(s, k) = V(s) + A(s, k) - meanₖA(s, k) thì khớp đúng với cột tím    
      trên biểu đồ Q.                                                                              
  4. Biểu đồ đường bậc thang cuối tab — Mức hành động DDQN chọn trong 96 bước                      
      • Cách đọc: Trục dọc nhảy bậc đúng trên 11 nấc rời rạc từ -1.0 đến +1.0. Nhìn toàn cảnh 24h  
      bạn sẽ thấy ngay "chiến lược ngày" của DDQN: ban đêm nhảy lên các nấc dương (+0.2 đến +1.0)  
      để sạc, giữa trưa nắng giữ quanh 0 hoặc sạc từ PV, và vào hai khung giờ cao điểm thì nhảy    
      xuống các nấc âm (-0.2 đến -1.0) để xả cắt tiền điện. 



       Tab 2 · So sánh trong ngày — S1 thắng rõ, S2 thua nhẹ vì hao mòn                                                   
                                                                                                                     
   Tiêu chí trên Tab 2 (ngày  │ S1 · Ngày làm việc (day=1)                 │ S2 · Chủ nhật (day=0)
   đầu tiên của từng kịch     │                                            │
   bản)                       │                                            │
  ────────────────────────────┼────────────────────────────────────────────┼─────────────────────────────────────────
   Đặc điểm ngày              │ Tải cao, có 2 khung giờ cao điểm (3.000    │ Tải thấp, không có giờ cao điểm
                              │ đ/kWh)                                     │
   Tiền điện gốc (DDQN vs No- │ 1.547.156 đ vs 1.721.996 đ                 │ 301.860 đ vs 480.754 đ
   battery)                   │                                            │
   Tổng chi phí điều chỉnh    │ DDQN 1.685.416 đ < RBC 1.688.593 đ < No-   │ DDQN 483.042 đ > RBC 482.128 đ > No-bat
   (cột công bằng nhất)       │ bat 1.721.996 đ (Thắng)                    │ 480.754 đ (Thua)
   Đỉnh mua lưới (kW)         │ 87,23 kW (cao hơn No-bat 68,85 kW ở ngày   │ 43,22 kW (thấp hơn No-bat 48,67 kW và
                              │ 1, nhưng trung bình 46 ngày S1 giảm còn    │ RBC 65,98 kW)
                              │ 46,9 kW)                                   │
   SoC cuối ngày (%)          │ 20,0% (xả gần hết phần điện có sẵn)        │ 38,4% (RBC tích đầy lên 90,0%)
   Ý nghĩa nhìn trên biểu đồ  │ Đường SoC của DDQN giữ phẳng phần lớn thời │ Đường SoC của DDQN lên xuống biên độ
   SoC 2 tầng                 │ gian và hạ dốc gọn vào giờ cao điểm → tốn  │ lớn (sạc lên gần 90% rồi lại xả xuống
                              │ ít hao mòn (36.694 đ).                     │ 38,4%) → tốn tới 141.738 đ tiền hao
                              │                                            │ mòn, làm tổng chi phí bị đội lên cao
                              │                                            │ hơn No-battery.
                                                                                                                     
  (Lưu ý khi kết luận cả tập: trên toàn bộ 46 ngày S1 của 3 seed trên validation, DDQN thắng RBC +8,0%; còn trên 8   
  ngày S2, DDQN thua RBC -2,9% và thua No-battery -3,2%).                                                            
  ──────                                                                                                             
  Tab 3 · Q(s,k), V(s), A(s,k) — Khác nhau cả về độ lớn lẫn hành vi 96 bước                                          
                                                                                                                     
   Thành phần trên Tab 3        │ S1 · Ngày làm việc (day=1)                 │ S2 · Chủ nhật (day=0)
  ──────────────────────────────┼────────────────────────────────────────────┼───────────────────────────────────────
   Giá trị V(s) lúc 09:30 (bước │ -54,762 (âm sâu hơn vì ngày làm việc có    │ -23,252 (ít âm hơn nhiều vì Chủ nhật
   38)                          │ tải cao và giờ cao điểm đắt)               │ tải nhẹ, giá điện rẻ)
   Quyết định tại 09:30 (bước   │ Chọn a = -0,2 (xả -10,0 kW) để tránh giá   │ Chọn a = +0,6 (sạc +30,0 kW) vì không
   38)                          │ cao điểm sáng; SoC 55,8% → 54,4%; Qmax = - │ có cao điểm; SoC 33,8% → 37,3%; Qmax
                                │ 54,503, Amax = +0,839.                     │ = -23,017, Amax = +0,914.
   Quyết định lúc 18:00 (bước   │ Chọn a = -0,2 (xả -10,0 kW), V = -39,818,  │ Chọn a = -0,6 (xả mạnh -30,0 kW từ
   72)                          │ Qmax = -39,603.                            │ SoC 87,3% → 83,2%), V = -33,048.
   Lệnh bị Guardrail cắt?       │ Tại bước 38 và 72 đều không cắt (cmd ==    │ Tại bước 38 và 72 đều không cắt (cmd
                                │ batt). Cả ngày cắt 19/96 bước.             │ == batt). Cả ngày cắt 17/96 bước.
   Hình dáng biểu đồ đường bậc  │ Gọn, tiết chế: 61 bước nghỉ (0.0), 34 bước │ Nhảy nhiều bậc: 32 bước sạc (+0.2 đến
   thang 96 bước                │ xả (-0.2 đến -0.8), 1 bước sạc (+1.0).     │ +1.0), 27 bước xả (-0.2 đến -0.6),
                                │                                            │ chỉ 37 bước nghỉ (0.0).
  ──────                                                                                                             
  Tóm tắt 1 câu để nói khi chuyển từ S1 sang S2                                                                      
                                                                                                                     
  │ "Ở S1 (ngày làm việc), DDQN học đúng quy luật né giờ cao điểm nên đường hành động rất gọn (61/96 bước nghỉ) và   
  │ tiết kiệm hơn RBC lẫn không pin; còn sang S2 (Chủ nhật), vì không còn giờ cao điểm mà agent vẫn giữ thói quen sạc
  │ xả nhiều (27 bước xả, 32 bước sạc), dẫn tới chi phí hao mòn pin lớn hơn tiền điện tiết kiệm được."
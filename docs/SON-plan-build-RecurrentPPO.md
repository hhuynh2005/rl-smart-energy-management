
File mới
- sems_rl/agents/recurrent_ppo.py: phần thuật toán. Đầu file có bảng ánh xạ Dòng 1–23 của mã giả, trong code có comment [Dòng N] ở từng bước. File gồm:
  - mạng LSTM cho actor và critic (có thể dùng chung một LSTM);
  - bộ nhớ rollout T×W lưu hidden state trước mỗi bước, tính advantage bằng GAE;
  - ba hàm build_sequences, pad_sequences, select_initial_hidden cho Dòng 6–13;
  - RecurrentPPOAgent với collect_rollouts, masked_loss, recompute_rollout, train_on_rollout, predict, reset_state, save, load.
- train_recurrent_ppo.py: vòng lặp iteration (Dòng 1), validate định kỳ, lưu best.pt và last.pt. Lệnh mẫu có trong docstring. Thêm tuỳ chọn --sequence-length (nhận số nguyên hoặc none).
- configs/recurrent_ppo.yaml: nội dung đúng như kế hoạch.
- tests/test_recurrent_ppo.py: 22 test, phủ cả 13 mục trong kế hoạch. Test dùng môi trường giả nên chạy nhanh.

File sửa
- sems_rl/experiments/protocol.py: đánh giá giờ xoá hidden state ở đầu mỗi ngày nếu policy có reset_state, và nạp được best.pt của recurrent_ppo. Mình thêm cả nhãn và màu hiển thị. Các thuật toán không có reset_state chạy như cũ.
- sems_rl/agents/__init__.py: export thêm hai lớp mới.

Khác với kế hoạch (4 điểm)
1. Kế hoạch định dùng lại TrainingRecorder của train_sac.py, nhưng lớp đó đánh giá qua sac_experiment.py chứ không qua protocol.py. Dùng lại thì LSTM sẽ không được reset đầu mỗi ngày. Vì vậy script có recorder riêng RecurrentPPORecorder, dùng protocol.evaluate_policy.
2. Ở epoch cuối, code bỏ qua Dòng 19 và Dòng 21, vì kết quả của chúng không được dùng nữa (rollout sắp bị bỏ). Thuật toán không đổi, chỉ đỡ tính toán; trong docstring có ghi chú.
3. Thêm cờ normalize_advantage: true. Advantage được chuẩn hoá chỉ trên các bước thật (bỏ phần đệm).
4. Ngoài các mục trong kế hoạch, mình thêm vài test: hai test về recompute_rollout (đổi trọng số thì hidden đổi, giữ trọng số thì kết quả giữ nguyên), test hidden được giữ trong cùng một ngày, test từ chối quan sát NaN, và test config mặc định khớp với file YAML.

Code chưa từng chạy, nên trước khi huấn luyện thật bạn nên chạy:
python -m unittest tests.test_recurrent_ppo -v
python train_recurrent_ppo.py --seeds 0 --steps 3840 --eval-freq 1920 --eval-days 2 --output runs/recurrent_ppo_smoke


# Kế hoạch xây dựng RecurrentPPO (Truncated BPTT) — Lý Đình Sơn

> Nguồn mã giả: `docs/SON-recurrentPPO.md` (Algorithm 1 — Recurrent PPO using Truncated BPTT).
> Phạm vi: **chỉ viết code** (thuật toán, script huấn luyện, config, test, chỗ nối vào pipeline đánh giá).
> **Không** huấn luyện, **không** chạy thử, **không** chạy test.

## 0. Các quyết định đã chốt

| # | Vấn đề | Quyết định |
|---|--------|------------|
| 1 | Cách cài đặt | **Tự viết bằng PyTorch** (giống `ddqn.py`), mỗi bước có comment `[Dòng N]` trỏ về mã giả. Không dùng `sb3-contrib`. |
| 2 | Nhánh `if fixed sequence length` | Hỗ trợ cả hai. `sequence_length: null` (mặc định) → **sequences = episodes** (96 bước/ngày); đặt số nguyên → cắt chuỗi cố định. |
| 3 | `Recompute hidden states and advantages w.r.t. θ` | Có, bật/tắt bằng cờ `recompute_hidden: true` (mặc định bật). |
| 4 | `θ_old ← θ` nằm trong vòng epoch | **Đúng mã giả**: sau mỗi epoch cập nhật lại log π_old; cờ `update_old_policy_each_epoch: true` (đặt `false` → PPO chuẩn, θ_old cố định suốt iteration). |
| 5 | Đánh giá | Sửa nhẹ `sems_rl/experiments/protocol.py` để reset hidden state LSTM ở đầu mỗi ngày và nạp được checkpoint `recurrent_ppo`. |
| 6 | Test | Viết `tests/test_recurrent_ppo.py` (chỉ viết, không chạy). |

## 1. Đánh số mã giả và vị trí cài đặt

Bảng này sẽ được chép vào docstring đầu file `sems_rl/agents/recurrent_ppo.py` (cùng phong cách `ddqn.py`).

| Dòng | Mã giả | Vị trí cài đặt |
|------|--------|----------------|
| 1 | `for iteration = 1, 2, ... do` | `train_recurrent_ppo.py` — vòng lặp ngoài cho đến `total_timesteps` |
| 2 | `for worker = 1..W do` | `RecurrentPPOAgent.collect_rollouts` — W môi trường (`n_envs`) chạy song song kiểu đồng bộ |
| 3 | `Run policy π_θold in environment for T timesteps` | `collect_rollouts` — T = `n_steps`; lưu obs, action, reward, value, log π_old, `episode_start`, hidden state (h, c) **trước** mỗi bước |
| 4 | `end for` | — |
| 5 | `Compute advantage estimates Â_{1,1}..Â_{T,W}` | `RecurrentRolloutBuffer.compute_returns_and_advantages` — GAE(γ, λ) |
| 6 | `Split trajectories into episodes` | `build_sequences` — tách theo cờ `episode_start` của từng worker |
| 7–8 | `if fixed sequence length: split episodes into sequences of fixed length` | `build_sequences(..., sequence_length=int)` |
| 9–10 | `else: sequences = episodes` | `build_sequences(..., sequence_length=None)` |
| 12 | `Zero pad sequences that are too short` | `pad_sequences` — đệm 0 tới độ dài lớn nhất, sinh `mask` (1 = bước thật, 0 = đệm) |
| 13 | `Select initial hidden states of each sequence` | `select_initial_hidden` — lấy (h, c) đã lưu ở bước đầu mỗi chuỗi (bằng 0 nếu bước đó là đầu episode) |
| 14 | `for epoch do` | `RecurrentPPOAgent.train_on_rollout` — `n_epochs` lần |
| 15 | `for minibatch = 1..MB with size M ≤ WT` | trộn chỉ số **chuỗi**; mỗi minibatch ≈ `batch_size` bước (≈ `batch_size // độ dài chuỗi` chuỗi) |
| 16 | `Optimize L^mask(θ)` | `RecurrentPPOAgent.masked_loss` + một bước Adam (cắt gradient `max_grad_norm`) |
| 18–19 | `if epoch > 0: Recompute hidden states and advantages w.r.t. θ` | `RecurrentPPOAgent.recompute_rollout` (nếu `recompute_hidden`) — chạy lại mạng θ hiện tại trên toàn bộ rollout theo thời gian, ghi đè hidden/value, tính lại GAE, chọn lại hidden đầu chuỗi |
| 21 | `θ_old ← θ` | `train_on_rollout` — nếu `update_old_policy_each_epoch`, tính lại log π_θ(a_t) cho mọi bước và dùng làm log π_old cho epoch sau |
| 22–23 | `end for` / `end for` | — |

Ghi chú diễn giải (sẽ ghi trong docstring):
- Chỉ số `epoch` trong code đếm từ 0, nên `epoch > 0` nghĩa là từ epoch thứ hai trở đi mới tính lại — đúng nghĩa đen của mã giả.
- Bước 19 và 21 dùng chung một lần forward toàn rollout (hidden, value, log-prob) để tránh chạy mạng hai lần.
- Khi `update_old_policy_each_epoch=true` nhưng `recompute_hidden=false`, vẫn phải chạy một lần forward để lấy log π_θ mới.

## 2. Các file sẽ tạo / sửa

| File | Loại | Nội dung |
|------|------|----------|
| `sems_rl/agents/recurrent_ppo.py` | **Mới** | Config, mạng LSTM actor-critic, rollout buffer, hàm cắt/đệm chuỗi, agent (thu thập, huấn luyện, suy luận, lưu/nạp) |
| `train_recurrent_ppo.py` | **Mới** | Script huấn luyện ở gốc repo, CLI giống `train_ddqn.py` |
| `configs/recurrent_ppo.yaml` | **Mới** | Siêu tham số agent + training/evaluation (khối training/evaluation giống `ppo.yaml`/`ddqn.yaml` để so sánh công bằng) |
| `sems_rl/experiments/protocol.py` | Sửa nhẹ | Reset hidden state đầu mỗi episode; nạp `best.pt` của `recurrent_ppo`; nhãn hiển thị |
| `sems_rl/agents/__init__.py` | Sửa nhẹ (nếu cần) | Xuất `RecurrentPPOAgent`, `RecurrentPPOConfig` nếu file đang xuất các agent khác |
| `tests/test_recurrent_ppo.py` | **Mới** | Unit test (chỉ viết) |

Không đụng tới `sems_rl/agents/ddqn.py` (đang có thay đổi chưa commit) và các file của thành viên khác ngoài `protocol.py`.

## 3. Thiết kế chi tiết `sems_rl/agents/recurrent_ppo.py`

Thứ tự trong file bám mã giả: Config → mạng → buffer (Dòng 3, 5) → cắt chuỗi (Dòng 6–13) → Agent (Dòng 2–3 thu thập, Dòng 14–21 huấn luyện) → suy luận/lưu nạp.

### 3.1 `RecurrentPPOConfig` (dataclass)
Các trường (mặc định = giá trị trong YAML ở mục 5):
- Không gian: `algorithm="recurrent_ppo"`, `observation_dim=7`, `action_dim=1`.
- Mạng: `lstm_hidden_size=64`, `n_lstm_layers=1`, `shared_lstm=False` (False → actor và critic mỗi bên một LSTM riêng), `mlp_hidden=[64]`, `activation="tanh"`, `log_std_init=0.0`.
- Rollout: `n_envs` (W), `n_steps` (T).
- BPTT: `sequence_length: Optional[int] = None`, `batch_size` (M, đơn vị **bước**), `n_epochs`.
- PPO: `learning_rate`, `gamma`, `gae_lambda`, `clip_range`, `ent_coef`, `vf_coef`, `max_grad_norm`, `target_kl: Optional[float]`.
- Cờ mã giả: `recompute_hidden=True`, `update_old_policy_each_epoch=True`.
- Đánh giá: `clip_action_eval=True`.
- `__post_init__` kiểm tra: kích thước dương; `batch_size ≤ n_envs*n_steps` (M ≤ WT); `sequence_length` là `None` hoặc ≥ 1; γ, λ ∈ [0, 1]; lr, clip, max_grad_norm > 0; activation ∈ {tanh, relu}; `target_kl` > 0 hoặc None.

### 3.2 `RecurrentActorCritic(nn.Module)`
- Actor: `LSTM(obs → H)` → MLP → `mean` (1 chiều); `log_std` là tham số độc lập trạng thái → phân phối Gaussian `Normal(mean, exp(log_std))`.
- Critic: `LSTM(obs → H)` riêng (hoặc dùng chung khi `shared_lstm=True`) → MLP → `V`.
- Hidden state dạng tuple `((h_pi, c_pi), (h_vf, c_vf))`, mỗi tensor `(n_layers, batch, H)`.
- Hai hàm forward:
  - `step(obs, hidden, episode_start)`: một bước cho W môi trường; trước khi đưa vào LSTM nhân hidden với `(1 - episode_start)` để reset ở đầu episode. Trả `dist, value, new_hidden`.
  - `forward_sequence(obs_seq, hidden0, episode_start_seq, mask)`: chạy theo thời gian trên batch chuỗi đã đệm `(L, B, obs_dim)`; lặp từng bước để reset hidden đúng chỗ (cần cho trường hợp chuỗi cố định mà vẫn có thể chứa ranh giới episode khi rollout cắt giữa ngày — xem 3.4). Trả `log_prob, entropy, value` cho mọi bước.
- Hành động gửi cho môi trường: `clip(a, -1, 1)`; log-prob tính trên `a` **chưa cắt** (giống SB3 PPO).

### 3.3 `RecurrentRolloutBuffer` — Dòng 3, 5
Mảng kích thước `(T, W, ...)`: `observations`, `actions`, `rewards`, `episode_starts`, `values`, `log_probs`, `hidden_pi_h/c`, `hidden_vf_h/c` (hidden **trước** khi xử lý bước t), cùng `last_values`, `last_episode_starts`, `rollout_initial_hidden` (hidden ở t = 0, dùng cho Dòng 19).

`compute_returns_and_advantages(last_values, last_dones)` — GAE chuẩn:
`δ_t = r_t + γ V_{t+1} (1 − done_{t+1}) − V_t`, `Â_t = δ_t + γλ(1 − done_{t+1}) Â_{t+1}`, `R_t = Â_t + V_t`.

Xử lý hết ngày: môi trường trả `truncated=True` ở bước 96 (không bao giờ `terminated`). Đây là cắt theo thời gian nên **bootstrap** giống SB3: `r_t += γ V(s_final)` với `s_final` là quan sát cuối trước `reset`, V tính bằng critic với hidden hiện tại. Nhờ đó GAE vẫn coi bước tiếp theo là đầu episode mới (`episode_start = 1`).

### 3.4 Cắt chuỗi — Dòng 6–13 (hàm thuần NumPy, dễ test)
- `build_sequences(episode_starts (T, W), sequence_length) -> list[(worker, start, end)]`
  - Dòng 6: với mỗi worker, ranh giới episode là các t có `episode_start[t, w] = 1`, cộng biên t = 0 và t = T (episode có thể bị rollout cắt ngang khi T không chia hết 96).
  - Dòng 7–8: nếu `sequence_length` là số → cắt mỗi episode thành các đoạn dài tối đa `sequence_length`.
  - Dòng 9–10: nếu `None` → mỗi episode là một chuỗi.
- `pad_sequences(buffer, sequences) -> dict` — Dòng 12: tạo tensor `(L_max, N_seq, ...)` cho obs, action, log π_old, advantage, return, value cũ, `episode_start`; đệm 0 và `mask (L_max, N_seq)`.
- `select_initial_hidden(buffer, sequences)` — Dòng 13: lấy hidden đã lưu tại `(start, worker)`; nếu đó là đầu episode thì hidden đã là 0 (do bước reset), vẫn nhân thêm `(1 − episode_start)` cho chắc.
- Advantage được chuẩn hoá (trừ mean, chia std) trên các bước thật trong **minibatch** (chỉ bước có mask = 1).

### 3.5 `RecurrentPPOAgent`
- `__init__(config, seed, device)`: seed torch/numpy, tạo `policy`, `optimizer = Adam`, `buffer`, `train_hidden` (hidden đang chạy của W worker, giữ xuyên các iteration), `eval_hidden` (hidden riêng cho suy luận — **tách biệt** để việc validate giữa chừng không làm hỏng hidden của rollout huấn luyện).
- `collect_rollouts(envs, observations, episode_starts)` — Dòng 2–4: T bước × W env; với mỗi bước lưu hidden trước, gọi `policy.step`, lấy mẫu a, `env.step(clip(a))`, xử lý truncated (bootstrap + reset env đó + `episode_start = 1`). Trả obs/episode_start cuối để iteration sau dùng tiếp, cùng thống kê episode (thưởng trung bình mỗi ngày đã xong).
- `train_on_rollout()` — Dòng 5–21:
  ```
  buffer.compute_returns_and_advantages(...)                 # Dòng 5
  seqs  = build_sequences(...)                               # Dòng 6–11
  batch = pad_sequences(...); h0 = select_initial_hidden(...)# Dòng 12–13
  for epoch in range(n_epochs):                              # Dòng 14
      for mb in shuffled_sequence_minibatches(seqs, batch_size):  # Dòng 15
          loss, stats = masked_loss(batch[mb], h0[mb])      # Dòng 16
          optimizer step (clip grad)
      if epoch > 0 and (recompute_hidden or update_old_policy_each_epoch):  # Dòng 18
          recompute_rollout()   # chạy lại θ trên toàn rollout theo thời gian
          if recompute_hidden: cập nhật hidden + value, tính lại GAE, pad lại, chọn lại h0   # Dòng 19
      if update_old_policy_each_epoch: log π_old ← log π_θ mới  # Dòng 21
      dừng sớm nếu target_kl đặt và approx_kl > 1.5·target_kl
  ```
  (Ghi chú: với `update_old_policy_each_epoch=true` ở epoch 0 vẫn cần một lần forward để lấy log π_θ — xử lý bằng cách cho phép forward không cập nhật hidden khi `epoch == 0`.)
- `masked_loss(mb, h0)` — Dòng 16, `L^mask`:
  - `ratio = exp(log π_θ − log π_old)`; `L_clip = −mean_mask(min(ratio·Â, clip(ratio, 1±ε)·Â))`.
  - `L_vf = mean_mask((V_θ − R)²)`; `L_ent = −mean_mask(entropy)`.
  - `L = L_clip + vf_coef·L_vf + ent_coef·L_ent`, với `mean_mask(x) = Σ(x·mask)/Σmask`.
  - Trả thêm số liệu log: `policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clip_fraction`, `explained_variance`.
- `recompute_rollout()` — Dòng 19/21: với mỗi worker chạy `forward_sequence` liên tục từ `rollout_initial_hidden` trên cả T bước (có reset ở `episode_start`), ghi đè hidden/value/log-prob trong buffer, tính lại `last_values` rồi gọi lại Dòng 5, 12, 13.
- Suy luận / tương thích pipeline đánh giá:
  - `reset_state()` — đặt `eval_hidden` = 0 (gọi ở đầu mỗi ngày đánh giá).
  - `predict(observation, deterministic=True) -> (action, None)` — một quan sát `(7,)` → action `(1,)` float32; dùng và cập nhật `eval_hidden`; deterministic dùng `mean`; cắt [-1, 1] nếu `clip_action_eval`. Kiểm tra NaN/vô cực như `DDQNAgent._observations`.
  - `save(path)` / `classmethod load(path, device)` — lưu `config`, `seed`, `policy.state_dict()`, `optimizer.state_dict()`, `num_timesteps`; nạp bằng `torch.load(..., weights_only=True)`.

## 4. Script `train_recurrent_ppo.py`

Khung giống `train_ddqn.py`, nhưng vòng ngoài là **iteration** (Dòng 1):

```
envs = [make_env(settings, "train", data_pipeline=shared) for _ in range(n_envs)]  # W worker
obs  = reset từng env với seed + w; episode_starts = 1
recorder = RecurrentPPORecorder(...)          # kế thừa TrainingRecorder của train_sac.py, backend "custom" -> .pt
recorder.validate(agent, 0)
while num_timesteps < total_timesteps:        # Dòng 1
    obs, episode_starts, ep_stats = agent.collect_rollouts(envs, obs, episode_starts)  # Dòng 2–4
    num_timesteps += n_envs * n_steps
    stats = agent.train_on_rollout()          # Dòng 5–21
    log mỗi khi vượt mốc log_freq; validate mỗi khi vượt mốc eval_freq
recorder.finish(agent, num_timesteps)
```

- `RecurrentPPORecorder.progress` ghi các cột: `policy_loss, value_loss, entropy, approx_kl, clip_fraction, explained_variance, std, rollout_reward_mean`.
- Validation dùng `evaluate_policy` → nhờ sửa `protocol.py` (mục 6), hidden state được reset ở đầu mỗi ngày; mô hình tốt nhất theo `adjusted_total_cost_vnd_mean` lưu ra `best.pt` (logic sẵn có của `TrainingRecorder`).
- CLI: `--config` (mặc định `configs/recurrent_ppo.yaml`), `--env-config`, `--seeds`, `--steps`, `--eval-freq`, `--eval-days`, `--sequence-length` (số nguyên hoặc `none`), `--device {cpu,cuda}`, `--output` (mặc định `runs/recurrent_ppo`).
- Kiểm tra trước khi chạy giống `train_ddqn.py`: config hợp lệ, seed không âm/không trùng, CUDA có sẵn, thư mục output chưa có kết quả.
- Metadata: `protocol.experiment_metadata(settings, "recurrent_ppo", "custom", seed)`; thư mục mỗi seed `recurrent_ppo_seed{seed}`. Không đánh giá trên test.
- Docstring đầu file có ví dụ lệnh chạy (để sau này dùng), ghi rõ chưa chạy thử.

## 5. `configs/recurrent_ppo.yaml`

```yaml
# Cấu hình Recurrent PPO (LSTM, Truncated BPTT) của Lý Đình Sơn — mã giả docs/SON-recurrentPPO.md.
# Khối training/evaluation giữ giống configs/ppo.yaml và configs/ddqn.yaml để so sánh công bằng.
agent:
  algorithm: recurrent_ppo
  observation_dim: 7
  action_dim: 1
  # Mạng
  lstm_hidden_size: 64
  n_lstm_layers: 1
  shared_lstm: false          # false: actor và critic mỗi bên một LSTM
  mlp_hidden: [64]
  activation: tanh
  log_std_init: 0.0
  # Rollout (Dòng 2–3): W = n_envs, T = n_steps
  n_envs: 4
  n_steps: 480                # 480 = 5 ngày × 96 bước; WT = 1.920 bước/iteration
  # Truncated BPTT (Dòng 7–10, 15)
  sequence_length: null       # null: sequences = episodes (96 bước); số nguyên: cắt chuỗi cố định
  batch_size: 384             # M (đơn vị bước) ≤ WT; = 4 chuỗi 96 bước mỗi minibatch
  n_epochs: 10
  # PPO
  learning_rate: 0.0003
  gamma: 0.99
  gae_lambda: 0.95
  clip_range: 0.2
  ent_coef: 0.005
  vf_coef: 0.5
  max_grad_norm: 0.5
  target_kl: null
  # Cờ theo mã giả
  recompute_hidden: true                 # Dòng 18–19
  update_old_policy_each_epoch: true     # Dòng 21 (false = PPO chuẩn)
  clip_action_eval: true

training:
  total_timesteps: 300000
  seeds: [0, 1, 2, 3, 4]
  eval_freq: 10000
  eval_days: 54
  log_freq: 1920              # mỗi iteration (n_envs × n_steps)
  torch_threads: 1

evaluation:
  initial_soc: 0.5
  pv_scale_cloudy: 0.5
  sigma_load: 0.08
  sigma_pv: 0.15
```

## 6. Sửa `sems_rl/experiments/protocol.py` (tối thiểu, tương thích ngược)

1. `policy_function(...)`: nếu `model` có `reset_state`, gắn thuộc tính `_predict.reset_state = model.reset_state` lên hàm trả về.
2. `episode(...)`: ngay sau `env.reset(...)` thêm
   `reset = getattr(policy, "reset_state", None); if callable(reset): reset()`.
   Các policy cũ không có thuộc tính này → hành vi không đổi.
3. `load_policy_from_run(...)`: thêm `"recurrent_ppo": ("sems_rl.agents.recurrent_ppo", "RecurrentPPOAgent")` vào `loader_candidates` (nếu không, nhánh mặc định sẽ tìm sai tên lớp `RECURRENT_PPOAgent`).
4. `METHOD_LABELS` / `METHOD_ORDER`: thêm `recurrent_ppo` (nhãn "Recurrent PPO (LSTM)", xếp sau PPO). Kiểm tra `_KNOWN_ALGOS` để `infer_run_identity` nhận đúng.

## 7. `tests/test_recurrent_ppo.py` (chỉ viết, không chạy)

1. `RecurrentPPOConfig` từ chối: `batch_size > n_envs*n_steps`, `sequence_length = 0`, `gamma > 1`, activation lạ.
2. `build_sequences` với `sequence_length=None`: T = 10, episode_start tại t = 0, 4 → chuỗi `[0,4)`, `[4,10)` mỗi worker.
3. `build_sequences` với `sequence_length=3` → `[0,3) [3,4) [4,7) [7,10)`.
4. `pad_sequences`: chuỗi ngắn được đệm 0, `mask` đúng số bước thật.
5. `select_initial_hidden`: chuỗi bắt đầu ở đầu episode có hidden = 0; chuỗi cắt giữa episode lấy đúng hidden đã lưu.
6. GAE: so với tính tay trên rollout nhỏ (có một lần hết ngày).
7. `masked_loss`: thay giá trị ở bước đệm không làm đổi loss.
8. `recompute_rollout`: sau khi đổi trọng số, hidden/value trong buffer thay đổi; với `recompute_hidden=False` thì không đổi.
9. `update_old_policy_each_epoch`: bật → log π_old sau epoch khác ban đầu; tắt → giữ nguyên.
10. `predict` + `reset_state`: chạy 2 lần cùng chuỗi quan sát sau mỗi lần reset cho kết quả giống nhau; action shape `(1,)`, nằm trong [-1, 1].
11. `save`/`load` khứ hồi cho cùng hành động.
12. `protocol.episode` gọi `reset_state` ở đầu mỗi ngày (policy giả đếm số lần gọi) và `load_policy_from_run` ánh xạ `recurrent_ppo` → `RecurrentPPOAgent`.
13. Smoke test nhỏ dùng môi trường giả (gymnasium Box 7 chiều, 8 bước/episode): `collect_rollouts` + `train_on_rollout` chạy hết không lỗi, loss hữu hạn.

## 8. Thứ tự thực hiện

1. Viết `RecurrentPPOConfig` + `RecurrentActorCritic`.
2. Viết `RecurrentRolloutBuffer` + GAE (Dòng 3, 5).
3. Viết `build_sequences` / `pad_sequences` / `select_initial_hidden` (Dòng 6–13).
4. Viết `RecurrentPPOAgent`: `collect_rollouts`, `masked_loss`, `recompute_rollout`, `train_on_rollout` (Dòng 2–4, 14–21), rồi `predict`/`reset_state`/`save`/`load`.
5. Viết docstring đầu file với bảng ánh xạ mã giả (mục 1) và comment `[Dòng N]` trong code.
6. Viết `configs/recurrent_ppo.yaml`.
7. Sửa `protocol.py` (mục 6) và `sems_rl/agents/__init__.py` nếu cần.
8. Viết `train_recurrent_ppo.py`.
9. Viết `tests/test_recurrent_ppo.py`.
10. Tự rà soát code bằng mắt (không chạy): khớp shape `(L, B, ...)`, mask, thứ tự hidden trước/sau bước, reset ở `episode_start`, đối chiếu từng dòng mã giả.

## 9. Rủi ro / lưu ý

- **Chi phí Dòng 19**: tính lại cả rollout mỗi epoch ≈ thêm `n_epochs` lần forward trên 1.920 bước — nhỏ với LSTM 64, chấp nhận được; có cờ để tắt.
- **Dòng 21 khác PPO chuẩn**: cập nhật θ_old mỗi epoch làm ràng buộc clip "trượt" theo epoch, chính sách có thể đi xa hơn so với PPO chuẩn; đã có cờ để so sánh và nên ghi chú trong báo cáo.
- **Hidden state khi validate**: dùng `eval_hidden` riêng để không làm hỏng `train_hidden` đang dùng trong rollout.
- **Episode bị cắt bởi rollout** (khi `n_steps` không chia hết 96): đã xử lý bằng hidden đã lưu ở đầu chuỗi + reset theo `episode_start` trong `forward_sequence`.
- **Sửa `protocol.py` là file dùng chung**: chỉ thêm nhánh, không đổi hành vi các thuật toán khác; test số 12 kiểm tra điều này.
- Không chạy thử nên có thể còn lỗi khi chạy lần đầu; nên chạy `pytest tests/test_recurrent_ppo.py` và một lệnh smoke (`--steps 3840 --eval-days 2`) trước khi huấn luyện chính thức.

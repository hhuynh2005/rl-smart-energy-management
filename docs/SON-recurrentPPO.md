**Algorithm 1** Recurrent PPO using Truncated BPTT

---

- **for** iteration $= 1, 2, \ldots$ **do**
  - **for** worker $= 1, 2, \ldots, W$ **do**
    - Run policy $\pi_{\theta_{old}}$ in environment for $T$ timesteps
  - **end for**
  - Compute advantage estimates $\hat{A}_{1,1}, \ldots, \hat{A}_{T,W}$
  - Split trajectories into episodes
  - **if** fixed sequence length **then**
    - Split episodes into sequences of fixed length
  - **else**
    - sequences = episodes
  - **end if**
  - Zero pad sequences that are too short
  - Select initial hidden states of each sequence
  - **for** epoch **do**
    - **for** minibatch $= 1, 2, \ldots MB$ with size $M \leq WT$ **do**
      - Optimize $L^{mask}(\theta)$
    - **end for**
    - **if** epoch $> 0$ **then**
      - Recompute hidden states and advantages w.r.t. $\theta$
    - **end if**
    - $\theta_{old} \leftarrow \theta$
  - **end for**
- **end for**

---
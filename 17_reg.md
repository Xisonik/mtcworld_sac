# 17 формульных заданий для Cursor: регуляризаторы Continual RL

Общий интерфейс для всех вариантов:

\[
L_{\mathrm{actor}}=L_{\mathrm{SAC,actor}}+\lambda_\pi R_\pi,
\qquad
L_{\mathrm{critic}}=L_{\mathrm{SAC,critic}}+\lambda_Q R_Q.
\]

Каждый регуляризатор реализовать независимо. Коэффициенты \(\lambda_\pi,\lambda_Q\) настраиваемые. Не изменять базовые формулы SAC. Оригинальные и адаптированные к SAC реализации явно разделять.

## 1. L2 — сохранение предыдущих весов

Источник: [Continual World — Methods](https://sites.google.com/view/continualworld/methods)

Реализовать:

\[
R_{\mathrm{L2}}(\theta)=
\sum_i(\theta_i-\theta_i^*)^2.
\]

- После задачи \(k\) сохранить \(\theta_k^*=\operatorname{stopgrad}(\theta)\).
- На следующей задаче штрафовать отклонение от \(\theta_k^*\).
- Предусмотреть actor-only и actor+critic варианты.
- Не включать новые task-specific heads в штраф до их обучения.

## 2. EWC — Elastic Weight Consolidation

Источник: [Overcoming catastrophic forgetting in neural networks](https://arxiv.org/abs/1612.00796)

Реализовать:

\[
R_{\mathrm{EWC}}=
\frac12\sum_{j<k}\sum_i
F_{j,i}(\theta_i-\theta_{j,i}^*)^2.
\]

Оценка диагональной Fisher для стохастического actor:

\[
F_{j,i}=
\mathbb E_{s,a}
\left[
\left(
\frac{\partial\log\pi_{\theta_j^*}(a\mid s)}
{\partial\theta_i}
\right)^2
\right].
\]

- После каждой задачи сохранить \(\theta_j^*\) и \(F_j\).
- Использовать `stop_gradient` для обоих.
- Fisher оценивать до начала следующей задачи.
- Если уже существует EWC, не создавать вторую несовместимую реализацию.

## 3. MAS — Memory Aware Synapses

Источник: [Memory Aware Synapses](https://arxiv.org/abs/1711.09601)

Реализовать:

\[
\Omega_{j,i}
=
\frac1N\sum_{s\in D_j}
\left|
\frac{\partial
\|f_{\theta_j^*}(s)\|_2^2}
{\partial\theta_i}
\right|,
\]

\[
R_{\mathrm{MAS}}=
\sum_{j<k}\sum_i
\Omega_{j,i}
(\theta_i-\theta_{j,i}^*)^2.
\]

- Для SAC-адаптации определить \(f_\theta(s)=\mu_\theta(s)\), среднее pre-tanh Gaussian actor.
- Считать важность без градиентов reward/Q-loss.
- Сохранять \(\Omega_j\) и \(\theta_j^*\) после завершения задачи.
- Не заменять MAS на Fisher: здесь производная нормы выхода.

## 4. VCL — Variational Continual Learning

Источник: [Variational Continual Learning](https://arxiv.org/abs/1710.10628)

Реализовать обучаемое распределение весов:

\[
q_k(\theta)=
\prod_i\mathcal N(\theta_i;\mu_{k,i},\sigma_{k,i}^2).
\]

Полный вариационный objective:

\[
L_{\mathrm{VCL}}=
-\mathbb E_{\theta\sim q_k}
[\log p(D_k\mid\theta)]
+
D_{\mathrm{KL}}(q_k\|q_{k-1}).
\]

Диагональная Gaussian KL:

\[
D_{\mathrm{KL}}=
\frac12\sum_i
\left[
\log\frac{\sigma_{k-1,i}^2}{\sigma_{k,i}^2}
+
\frac{\sigma_{k,i}^2+
(\mu_{k,i}-\mu_{k-1,i})^2}
{\sigma_{k-1,i}^2}
-1
\right].
\]

- Реализовать reparameterization trick для sampling весов.
- Сохранять старые \(\mu,\sigma\).
- В исходном VCL первый член является log-likelihood. Для SAC нельзя молча заменить его на actor loss и заявить точное воспроизведение VCL.
- SAC-вариант через ожидаемый SAC-loss пометить как вариационную адаптацию.

## 5. Online EWC

Источник: [Progress & Compress](https://proceedings.mlr.press/v80/schwarz18a.html)

Реализовать накопление importance:

\[
\bar F_k=
\gamma_F\bar F_{k-1}+F_k,
\]

\[
R_{\mathrm{OnlineEWC}}=
\frac12\sum_i
\bar F_{k-1,i}
(\theta_i-\theta_{k-1,i}^*)^2.
\]

- Хранить один суммарный Fisher, а не список всех задач.
- На границе задач обновлять \(\bar F\) и reference weights.
- Сделать \(\gamma_F\) настраиваемым коэффициентом забывания importance.

## 6. SI — Synaptic Intelligence

Источник: [Continual Learning Through Synaptic Intelligence](https://arxiv.org/abs/1703.04200)

Во время обучения задачи накапливать:

\[
\omega_i^{(k)}
=
-\sum_{t\in k}
g_i^{(t)}\Delta\theta_i^{(t)},
\]

где \(g_i^{(t)}\) — градиент task loss, а \(\Delta\theta_i^{(t)}\) — фактическое изменение веса оптимизатором.

После задачи:

\[
\Omega_i^{(k)}
=
\Omega_i^{(k-1)}
+
\frac{\omega_i^{(k)}}
{(\theta_{k,i}^*-\theta_{k-1,i}^*)^2+\xi}.
\]

На следующей задаче:

\[
R_{\mathrm{SI}}=
\sum_i\Omega_i^{(k-1)}
(\theta_i-\theta_{k-1,i}^*)^2.
\]

- Накапливать \(\omega_i\) на каждом обновлении, а не только на конце задачи.
- Отделять task gradient от регуляризационного градиента.
- Обеспечить численную стабильность при малых изменениях весов.

## 7. L2 Init — Regenerative Regularization

Источник: [Maintaining Plasticity in Continual Learning via Regenerative Regularization](https://proceedings.mlr.press/v274/kumar25a.html)

Реализовать:

\[
R_{\mathrm{Init}}=
\sum_i(\theta_i-\theta_{i,0})^2.
\]

- Сохранить \(\theta_0\) до начала первой задачи.
- Не менять reference при переключениях задач.
- Применять к выбранным trainable-параметрам actor/critic.
- Не путать \(\theta_0\) с весами после предыдущей задачи.

## 8. Weight Decay

Источник: [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101)

Реализовать два раздельных варианта.

Обычный L2 penalty:

\[
R_{\mathrm{WD}}=
\frac12\|\theta\|_2^2.
\]

И AdamW:

\[
\theta_{t+1}
=
\theta_t-
\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
-
\eta\lambda_{\mathrm{WD}}\theta_t.
\]

- Не складывать оба варианта в одном запуске.
- В AdamW не включать weight decay в вычисление \(m_t,v_t\).
- Отдельно настраивать исключение bias и normalization parameters.

## 9. Behavioral Cloning — ClonEx-SAC

Источник: [Disentangling Transfer in Continual Reinforcement Learning](https://arxiv.org/abs/2209.13900)

Реализовать сохранение экспертных пар:

\[
D_{\mathrm{expert}}
=
\{(s_i,a_i^*,k_i)\}.
\]

Квадратичный вариант actor cloning:

\[
R_{\mathrm{BC}}=
\mathbb E_{(s,a^*,k)\sim D_{\mathrm{expert}}}
\left[
\|\mu_\theta(s,k)-a^*\|_2^2
\right].
\]

- На конце задачи сохранять примеры её экспертного поведения.
- Во время обучения следующих задач добавлять BC-loss к actor.
- Critic не регуляризовать этим членом.
- Сохранять правильную task head для каждого примера.
- При точном воспроизведении ClonEx использовать правило выбора expert samples и вариант cloning loss из оригинального кода; приведённый MSE — отдельный SAC-совместимый вариант.

## 10. Policy KL Distillation — RECALL

Источник: [Replay-enhanced Continual Reinforcement Learning](https://arxiv.org/abs/2311.11557)

Реализовать:

\[
R_{\mathrm{KD}}=
\mathbb E_{s\sim D_{\mathrm{old}}}
\left[
D_{\mathrm{KL}}
\left(
\pi_\theta(\cdot\mid s)
\|
\pi_{\mathrm{old}}(\cdot\mid s)
\right)
\right].
\]

Для диагональных Gaussian до tanh:

\[
D_{\mathrm{KL}}(p\|q)
=
\frac12\sum_d
\left[
\log\frac{\sigma_{q,d}^2}{\sigma_{p,d}^2}
+
\frac{\sigma_{p,d}^2+(\mu_{p,d}-\mu_{q,d})^2}
{\sigma_{q,d}^2}
-1
\right].
\]

- Сохранить старые actor параметры или teacher network.
- Вычислять KL только на состояниях старых задач.
- Не менять направление KL.
- Для одинаковой обратимой tanh-трансформации Gaussian KL математически совпадает с KL преобразованных распределений.
- Полный RECALL также использует replay и PopArt; один KL-loss — только отдельный компонент RECALL.

## 11. Value Cloning — CLEAR

Источник: [Experience Replay for Continual Learning](https://arxiv.org/abs/1811.11682)

Реализовать:

\[
R_{\mathrm{VC}}=
\mathbb E_{s\sim D_{\mathrm{old}}}
\left[
(V_\theta(s)-V_{\mathrm{stored}}(s))^2
\right].
\]

- Сохранять value predictions вместе с replay-состояниями.
- В loss `V_stored` должен быть константой.
- В оригинальном CLEAR используется value function \(V\).
- Для SAC без отдельной \(V\)-сети можно создать адаптацию через soft value:

\[
V_{\mathrm{soft}}(s)
=
\mathbb E_{a\sim\pi_\theta}
[
\min(Q_1,Q_2)(s,a)
-\alpha\log\pi_\theta(a\mid s)
].
\]

- Этот SAC-вариант маркировать как адаптацию, не как точный CLEAR.

## 12. Feature Distillation — C-NAV

Источник: [C-NAV: Towards Self-Evolving Continual Object Navigation in Open World](https://arxiv.org/abs/2510.20685)

Реализовать:

\[
R_{\mathrm{FD}}=
\frac1N\sum_{s\in D_{\mathrm{old}}}
\|h_\theta(s)-h_{\mathrm{old}}(s)\|_2^2.
\]

- Сохранять frozen encoder / frozen actor backbone.
- Вычислять loss на соответствующих скрытых слоях.
- Требовать одинаковую размерность сравниваемых признаков.
- Градиенты должны идти только через текущую сеть.
- Для SAC это адаптация feature distillation из C-NAV.

## 13. Feature Replay — C-NAV

Источник: [C-NAV: Towards Self-Evolving Continual Object Navigation in Open World](https://arxiv.org/abs/2510.20685)

Реализовать replay сохранённых последовательностей признаков и действий.

Основной loss:

\[
R_{\mathrm{FR}}=
-\frac1T\sum_{t=1}^{T}
w_t\log\pi_\theta(a_t\mid h_{1:t}).
\]

Где \(h_{1:t}\) — сохранённая история признаков.

Для SAC-адаптации с непрерывными действиями определить повышенный вес моментов изменения действий:

\[
w_t=
1+\gamma_{\mathrm{FR}}
\mathbf1[
\|a_t-a_{t-1}\|_2>\delta
].
\]

- Параметры \(\gamma_{\mathrm{FR}},\delta\) настраиваемые.
- Использовать log-probability непрерывного actor, а не MSE между признаками.
- Если текущая SAC-архитектура не содержит последовательного decoder, явно реализовать одношаговый вариант \(-w_t\log\pi_\theta(a_t\mid s_t)\) как упрощённую адаптацию.
- Точное воспроизведение C-NAV требует его исходного способа отбора признаков и весов \(w_t\).

## 14. Parseval Regularization

Источник: [Parseval Regularization for Continual Reinforcement Learning](https://arxiv.org/abs/2412.07224)

Реализовать для каждого подходящего скрытого слоя:

\[
R_{\mathrm{Parseval}}(W)
=
\|WW^\top-sI\|_F^2.
\]

Полный штраф:

\[
R_{\mathrm{Parseval,total}}
=
\sum_{\ell=1}^{L-1}
R_{\mathrm{Parseval}}(W_\ell).
\]

- \(s>0\) — настраиваемый target squared norm.
- Исключить последний линейный слой actor и critic.
- Реализовать отдельно для actor и обеих Q-сетей.
- Для версии с дополнительным диагональным слоем использовать:

\[
h_{\ell+1}
=
\sigma(
g_\ell\odot(W_\ell h_\ell)+b_\ell
).
\]

- Не заменять штраф на \(W^\top W-I\) без явного выбора другой версии: это отдельное отличие от формулы Parseval в статье.

## 15. Dynamical Isometry / AdamO

Источник: [Preserving Plasticity in Continual Learning via Dynamical Isometry](https://arxiv.org/abs/2606.09762)

Реализовать для \(W_\ell\in\mathbb R^{m\times n}\):

\[
R_{\mathrm{iso}}(W_\ell)=
\begin{cases}
\|W_\ell^\top W_\ell-I_n\|_F^2,&m\ge n,\\
\|W_\ell W_\ell^\top-I_m\|_F^2,&m<n.
\end{cases}
\]

\[
R_{\mathrm{total}}
=
\sum_\ell R_{\mathrm{iso}}(W_\ell).
\]

Оптимизатор AdamO:

\[
g_t=\nabla_\theta L_{\mathrm{SAC}},
\quad
r_t=\nabla_\theta R_{\mathrm{total}},
\]

\[
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,
\]

\[
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,
\]

\[
\theta_{t+1}
=
\theta_t
-
\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
-
\eta_{\mathrm{iso}}\lambda_{\mathrm{iso}}r_t.
\]

- Adam moments обновлять исключительно по \(g_t\).
- \(r_t\) применять отдельным шагом.
- Не заменять Gram penalty на штраф полного input-output Jacobian.
- Не смешивать AdamO с обычным Adam от суммы двух градиентов.

## 16. Policy Churn — C-CHAIN

Источник: [Mitigating Plasticity Loss in Continual Reinforcement Learning by Reducing Churn](https://proceedings.mlr.press/v267/tang25g.html)

Код: https://github.com/bluecontra/C-CHAIN

Реализовать независимый reference batch:

\[
B_{\mathrm{ref}}\cap B_{\mathrm{train}}=\varnothing.
\]

Сохранить параметры до task update:

\[
\theta_{\mathrm{before}},
\]

после обычного шага:

\[
\theta_{\mathrm{after}}
=
\theta_{\mathrm{before}}+\Delta\theta.
\]

Churn:

\[
C_\pi(s)=
f_{\theta_{\mathrm{after}}}(s)
-
f_{\theta_{\mathrm{before}}}(s).
\]

Штраф:

\[
R_{\mathrm{PC}}
=
\frac12
\mathbb E_{s\in B_{\mathrm{ref}}}
\|C_\pi(s)\|_2^2.
\]

Для SAC использовать в качестве \(f_\theta(s)\) выходные параметры actor, например pre-tanh \(\mu_\theta(s)\). Это адаптация PPO-реализации C-CHAIN.

Адаптивный коэффициент из C-CHAIN:

\[
\lambda_\pi=
\beta
\frac{\operatorname{EMA}(|L_{\mathrm{actor}}|)}
{\operatorname{EMA}(|R_{\mathrm{PC}}|)+\epsilon}.
\]

- Старый выход должен вычисляться с `stop_gradient`.
- Штрафовать изменение на reference batch, а не на том же training batch.
- Не подменять C-CHAIN обычным KL относительно предыдущей задачи: churn относится к изменению функции из-за текущего градиентного шага.

## 17. Value Churn — CHAIN

Источник: [Improving Deep Reinforcement Learning by Reducing the Chain Effect of Value and Policy Churn](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1bd8a2967508c5cf068ac204151b6ecd-Abstract-Conference.html)

Реализовать для каждого critic \(Q_j\):

\[
R_{\mathrm{VC},j}
=
\frac12
\mathbb E_{(s,a)\in B_{\mathrm{ref}}}
\left[
Q_{j,\mathrm{after}}(s,a)
-
Q_{j,\mathrm{before}}(s,a)
\right]^2.
\]

\[
R_{\mathrm{VC}}
=
R_{\mathrm{VC},1}
+
R_{\mathrm{VC},2}.
\]

\[
L_{\mathrm{critic,total}}
=
L_{\mathrm{SAC,critic}}
+
\lambda_QR_{\mathrm{VC}}.
\]

- Сравнивать Q на фиксированном reference batch.
- Значения `Q_before` отсоединять от градиентного графа.
- Вычислять churn относительно обновления в рамках текущей задачи, не относительно предыдущей задачи CW10.
- Сохранять исходные target networks и Bellman target SAC без изменений.
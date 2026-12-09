# ARES-XTS — Regime-Aware Crypto Market Maker

A regime-aware market maker for Binance spot (BTCUSDT first). It earns the bid–ask spread by quoting both sides, and it changes how wide and how skewed it quotes according to which market regime a hidden Markov model says we are in.

Source of this plan: *ARES-XTS: Regime-Aware Crypto Market Maker — Design & Mathematics* (Nov 1, 2026). The full design lives in [docs/design.md](docs/design.md) once exported; this README carries the plan, the mathematics, the build phases and the current status of this repository.
---

## Contents

1. [Why market making](#1-why-market-making)
2. [Ground rules](#2-ground-rules)
3. [System architecture](#3-system-architecture)
4. [Microstructure features](#4-microstructure-features)
5. [Regime model: jump-diffusion HMM](#5-regime-model-jump-diffusion-hmm)
6. [Event propagation: multivariate Hawkes](#6-event-propagation-multivariate-hawkes)
7. [Quoting policy: regime-aware Avellaneda–Stoikov](#7-quoting-policy-regime-aware-avellanedastoikov)
8. [Numerical HJB (research ring)](#8-numerical-hjb-research-ring)
9. [Execution optimisation](#9-execution-optimisation)
10. [Parameter estimation](#10-parameter-estimation)
11. [Execution engine and the Python–C++ link](#11-execution-engine-and-the-pythonc-link)
12. [TypeScript gateway](#12-typescript-gateway)
13. [Risk management](#13-risk-management)
14. [Tail risk: EVT and CVaR](#14-tail-risk-evt-and-cvar)
15. [Model health](#15-model-health)
16. [Objective function](#16-objective-function)
17. [Backtesting, verification and statistical validation](#17-backtesting-verification-and-statistical-validation)
18. [Models considered and verdicts](#18-models-considered-and-verdicts)
19. [The mathematical stack](#19-the-mathematical-stack)
20. [Repository structure](#20-repository-structure)
21. [Build plan, phase by phase](#21-build-plan-phase-by-phase)
22. [Status of this repository](#22-status-of-this-repository)
23. [Quick start](#23-quick-start)
24. [Risks](#24-risks)
25. [References](#25-references)

---

## 1. Why market making

Backtests showed that a short-term direction model with a real out-of-sample signal (rank correlation 0.25–0.5) still loses money when it crosses the spread and pays taker fees of 0.075% per side. A market maker is paid the spread instead of paying it. Its main risks — inventory and toxic flow — are exactly what the regime model and the Avellaneda–Stoikov formulas are built to control.

Three languages, each doing what it is best at:

| Language | Role |
| --- | --- |
| **Python** | Research and the regime brain: features, the jump-diffusion HMM, Baum–Welch training, backtests, parameter estimation |
| **C++** | The hot path: order book, features, quote formulas, risk limits, execution simulator |
| **TypeScript** | The exchange edge and the console: Binance streams, order-book sync, signed orders, live dashboard |

## 2. Ground rules

- Every number the bot acts on comes from a formula you can test, and every formula has a test proving the code matches it.
- Nothing trades until it is profitable **after fees** on data it has never seen.
- The bot steps away from the market by itself when conditions turn toxic.
- The design grows in two rings. The **core** (microstructure features, jump-diffusion HMM, Avellaneda–Stoikov quoting, hard risk limits) goes live first. The **research ring** (Hawkes, EVT/CVaR, entropy, Bayesian filtering, numerical HJB with joint price and size, queue-reactive fills, impact-aware unwinding, model health, adversarial simulation, robust optimisation) is admitted model by model.
- **Admission rule:** a research-ring model is admitted only if it beats the version without it on unseen data, after fees, by a margin that survives the overfitting tests in §17. Mathematics that does not move a measured number stays out.
- **Out of scope:** the "Inter-universal Teichmüller / Motivic Galois Stacks / HoTT" framework. It defines no computation that can be coded.

## 3. System architecture

Three clocks, so slow work never blocks fast work:

| Clock | Where | What runs | Output |
| --- | --- | --- | --- |
| Offline, daily or weekly | Python | Baum–Welch training, estimation of k, A, γ, walk-forward backtests | Parameter file (per-regime σ, k, transition matrix, jump parameters) |
| Online, every 100 ms | Python | HMM forward filter on the latest returns, direction-model score | Regime probabilities π and an alpha skew |
| Real time, every book event | C++ | Order book, microprice, volatility, quote formula, risk checks | Bid/ask prices and sizes, or "pull quotes" |
| Real time, network edge | TypeScript | Binance WebSocket streams, book sync, signed orders, user-data stream | Clean events in, orders and fills out |

Data path: **Binance → TypeScript gateway → C++ engine (book + features) → Python regime filter → C++ quote formula + risk → TypeScript gateway → Binance.** Fills come back the same way and update inventory in the C++ portfolio.

**Only the C++ engine creates orders.** Python can widen, skew or pull quotes through π, σ, k and α, but never sends an order itself.

## 4. Microstructure features

Binance spot publishes Level 2 data (aggregated levels at 100 ms), so every feature is defined on L2.

**Multi-level order-flow imbalance**, matched price by price. With $v_{t}(p)$ the resting volume at price p (0 if absent), each side's flow between two book states is

$$
\Delta V_{bid,t} = \sum_{p \,\in\, P_{bid}} w_{r(p)} \big( v_{bid,t}(p) - v_{bid,t-1}(p) \big)
\qquad
OFI_t = \Delta V_{bid,t} - \Delta V_{ask,t}
$$

so a new price counts +v, a vanished price −v(t−1), an unchanged price its volume change. $P_{bid}$ is the set of prices, walked from the touch, down to the first price either K-level view cannot see: a level pushed out of the view is not a cancel. Weights $w_r \propto \text{decay}^r$ follow the rank r of the price in that walk. The Cont–Kukanov–Stoikov rule compares levels by rank instead; at the touch it gives the same answer, but deeper down any insertion or removal above a level makes it compare two different prices and count resting volume as flow. The sum is normalised by an EWMA of |OFI| so the feature is scale-free.

**Microprice** (Stoikov): $s = \dfrac{p_{bid}\,q_{ask} + p_{ask}\,q_{bid}}{q_{bid} + q_{ask}}$

**Depth imbalance** over the top n levels, in [−1, 1]: $I_n = \dfrac{\sum_{k\le n} v^{(k)}_{bid} - \sum_{k\le n} v^{(k)}_{ask}}{\sum_{k\le n} v^{(k)}_{bid} + \sum_{k\le n} v^{(k)}_{ask}}$

**Volatility σ:** EWMA of squared microprice log-returns, in price units per √second so it plugs straight into the quote formula.

Implemented in C++ (`engine/include/ares/features.hpp`) so research replay and live trading use byte-identical feature code.

## 5. Regime model: jump-diffusion HMM

An HMM labels every 100 ms interval with a regime (three in the design: **calm**, **volatile**, **liquidation**) and outputs the probability of each, π_t. The number of regimes K ∈ {2, 3, 4} is chosen by out-of-sample likelihood on held-out days (`python -m ares fit`); states are sorted by volatility and the last one is the liquidation regime the pull rule applies to.

- Observations: x_t = microprice log-return over one interval, in bps, Δt = 0.1 s.
- Hidden states: z_t ∈ {0, 1, 2}, transition matrix A, A_ij = P(z_{t+1} = j | z_t = i).
- Continuous-time model: a regime-switching jump-diffusion with compound Poisson jumps of intensity λ_Z and log-jump sizes Y ~ N(μ_J, σ_J²):

$$
dS_t = \mu_{Z_t} S_t\,dt + \sigma_{Z_t} S_t\,dW_t + S_{t^-}\,dJ_t
$$

By Itô's lemma, log-returns over Δt have drift (μ − σ²/2)Δt, variance σ²Δt and a jump with probability ≈ λΔt, which is exactly the emission density below. The HMM is the discretised, estimable form of the SDE.

**Emission density.** Given n jumps in the interval, Δx ~ N(μᵢΔt + nμ_J,i, σᵢ²Δt + nσ_J,i²), and the number of jumps is Poisson. The implementation uses the exact mixture, truncated where P(N > n_max) < 10⁻¹²:

$$
L_i(\Delta x) = \sum_{n\ge 0} e^{-\lambda_i\Delta t}\frac{(\lambda_i\Delta t)^n}{n!}\,\mathcal{N}(\Delta x;\ \mu_i\Delta t+n\mu_{J,i},\ \sigma_i^2\Delta t+n\sigma_{J,i}^2)
$$

The design's first-order form (zero or one jump, λΔt capped at 0.5) is kept as an option:

$$
L_i(\Delta x) = (1-\lambda_i\Delta t)\,\mathcal{N}(\Delta x;\ \mu_i\Delta t,\ \sigma_i^2\Delta t) + \lambda_i\Delta t\,\mathcal{N}(\Delta x;\ \mu_i\Delta t+\mu_{J,i},\ \sigma_i^2\Delta t+\sigma_{J,i}^2)
$$

λΔt < 1 does not make it accurate: its total-variation distance from the exact density is about 0.3(λΔt)² (0.0009 at λΔt = 0.05, 0.012 at 0.2), and `jump_approximation_error` reports it per state.

**Online filter** (causal, log space with log-sum-exp): $\pi_t(j) \propto L_j(\Delta x_t)\sum_i \pi_{t-1}(i)A_{ij}$

**Training: Baum–Welch (ECM).**

1. E-step: forward–backward in log/scaled space → γ_t(i) and expected transitions ξ_ij.
2. Inside each state, the jump indicator has posterior r_{t,i} = jump term / L_i(Δx_t).
3. M-step: split weights into no-jump γ(1−r) and jump γr. Re-estimate λ_i, μ_i, σ_i, μ_J,i, σ_J,i block by block, and A from ξ.
4. Repeat until the log-likelihood stops improving; sort states by σ (state 0 calm, state 2 most violent).

**Proof before money:** emission matches the formula to 10 decimals; recovery on 30,000 simulated intervals (σ within 15%, non-decreasing log-likelihood, causal filter names the true regime > 85% of the time); crash test on recorded cascades.

**Implemented checks** (`strategy/tests/test_regime.py`): σ recovered within 5% and the transition matrix within 0.01; jump intensities within 20% and within 3 standard errors where jumps carry information; out-of-sample causal classification > 90% on unseen data; EM monotone, with non-convergence raised as a warning; log-space stability on ±10⁶ bps inputs and 200,000-interval series; separation (emission overlap, posterior confidence); multi-start agreement; the number of states chosen by out-of-sample likelihood; a Dirichlet transition prior (one pseudo-count per transition, MAP-EM, monotone in the penalised objective) so a transition the training day never showed is not estimated as impossible — with maximum likelihood an exact zero stays zero forever and the live filter could never enter that regime; robustness to outliers, heavy-tailed noise and 40% exact-zero returns (a volatility floor stops a state collapsing onto zeros). Identifiability is measured, not assumed: standard errors from the observed information flag parameters the data cannot pin down — on realistic data the calm state's jump intensity is one of them.

**Extensions, in order of expected value:**

1. **Regime entropy.** $\bar H_t = -\frac{1}{\ln 3}\sum_i \pi_t(i)\ln\pi_t(i)$. Spread × (1 + c_H·H̄), size × (1 − c_H′·H̄). Gate: lower adverse selection at equal or better PnL.
2. **Hidden semi-Markov durations** (negative binomial). Gate: higher out-of-sample likelihood, earlier liquidation detection.
3. **Bayesian online change-point detection** (Adams–MacKay). Run-length collapse → pull quotes + re-fit. Gate: catches shocks the HMM missed, < 1 false alarm/day.
4. **Particle filter over parameters.** Widens quotes via σ²_eff + Var(σ²). Gate: smaller drawdowns after regime shifts.

## 6. Event propagation: multivariate Hawkes

The HMM says which regime we are in; a Hawkes process says how fast events are feeding on each other right now.

Event types (d = 4): market buys, market sells, bid cancellations, ask cancellations.

$$
\lambda_i(t) = \mu_i + \sum_{j=1}^{d}\int_0^{t}\alpha_{ij}\,e^{-\beta_{ij}(t-u)}\,dN_j(u),
\qquad G_{ij} = \frac{\alpha_{ij}}{\beta_{ij}},\quad \rho(G) < 1
$$

β is shared per row (β_ij = β_i) to keep the problem well conditioned. The fit enforces ρ(G) < 1, and the live ρ(G) is itself a signal.

**Maximum likelihood**, computed recursively:

$$
\ln L = \sum_{m=1}^{n}\ln\lambda_{k_m}(t_m) - \sum_{i=1}^{d}\int_0^{T}\lambda_i(t)\,dt
$$

**Toxicity score** (updated in O(1) per event in C++):

$$
\text{tox}_t = \frac{\lambda_{\text{sell}}(t) + \lambda_{\text{bid cancel}}(t)}{\mu_{\text{sell}} + \mu_{\text{bid cancel}}}
$$

and its mirror for the buy side. It skews the reservation price away from the pressure, widens the threatened side, and above a fitted threshold pulls that side alone. Parameters are fitted per regime.

**Proof before use:** Ogata-thinning simulation and recovery within 10%; time-rescaling residuals Exp(1) (KS test); toxicity must alarm earlier than the HMM on recorded cascades.

## 7. Quoting policy: regime-aware Avellaneda–Stoikov

$$
r(s,q,t) = s - q\,\gamma\,\sigma^2\,(T-t)
\qquad
\delta^a + \delta^b = \gamma\,\sigma^2\,(T-t) + \frac{2}{\gamma}\ln\!\left(1+\frac{\gamma}{k}\right)
$$

Quotes: bid = r − (δᵃ+δᵇ)/2, ask = r + (δᵃ+δᵇ)/2, rounded away from r to the tick.

| Symbol | Meaning | Units | Source |
| --- | --- | --- | --- |
| s | Microprice | USDT | C++ feature engine |
| q | Net inventory | BTC | C++ portfolio |
| γ | Risk aversion | 1/USDT | Calibrated offline |
| σ | Volatility | USDT/√s | Regime-blended |
| k | Liquidity density, fills decay as e^(−kδ) | 1/USDT | Per regime, from fills |
| T − t | Horizon | s | Rolling constant τ (e.g. 60 s) |

**Rolling horizon:** crypto never closes, so T − t is held at a constant τ (Guéant–Lehalle–Fernandez-Tapia: the infinite-horizon solution has the same shape).

**Regime blending:** $\sigma^2_{\text{eff}} = \sum_i \pi_t(i)\,\sigma_i^2$, $k_{\text{eff}} = \sum_i \pi_t(i)\,k_i$.

**Safety rules on top of the formula:**

- Pull both quotes if π_t(liquidation) > 0.6.
- Inventory cap: at q ≥ q_max stop bidding; at q ≤ −q_max stop offering.
- Minimum half-spread of one tick; post-only orders.
- Fee floor: total spread must exceed twice the maker fee, or no quote.
- Optional alpha skew (Phase 3): r′ = r + c·a·σ√τ, capped.

## 8. Numerical HJB (research ring)

With CARA utility, u = −exp(−γ(x + qs + θ(t,q,z))), the problem reduces to 63 numbers θ(q, z) for Q = 10:

$$
\partial_t\theta - \tfrac12\gamma\sigma_z^2 q^2
+ \sup_{\delta^b}\tfrac{A_z e^{-k_z\delta^b}}{\gamma}\big(1-e^{-\gamma(\delta^b+\theta_{q+1,z}-\theta_{q,z})}\big)
+ \sup_{\delta^a}\tfrac{A_z e^{-k_z\delta^a}}{\gamma}\big(1-e^{-\gamma(\delta^a+\theta_{q-1,z}-\theta_{q,z})}\big)
+ \sum_{z'}\tfrac{Q_{zz'}}{\gamma}\big(1-e^{-\gamma(\theta_{q,z'}-\theta_{q,z})}\big)
+ \tfrac{\lambda_z}{\gamma}\big(1-e^{-\gamma q m_z+\frac12\gamma^2q^2v_z}\big)=0
$$

$$
\delta^{b*}_{q,z} = \tfrac{1}{\gamma}\ln\!\big(1+\tfrac{\gamma}{k_z}\big) + \theta_{q,z}-\theta_{q+1,z},
\qquad
\delta^{a*}_{q,z} = \tfrac{1}{\gamma}\ln\!\big(1+\tfrac{\gamma}{k_z}\big) + \theta_{q,z}-\theta_{q-1,z}
$$

Solved backward with implicit Euler until the differences θ_q − θ_{q±1} settle (the infinite-horizon solution), shipped to C++ as a lookup table δ(q, z). **Proof:** with one regime and no jumps it must match the Guéant–Lehalle–Fernandez-Tapia matrix-exponential solution to 6 decimals. **Gate:** beats the closed form out-of-sample with lower inventory variance.

## 9. Execution optimisation

**Joint price and size.** Quote sizes Δ ∈ {0,…,V}, fill intensity Λ_z(δ,Δ) = A_z(Δ)e^(−k_z δ), cost ε per unit:

$$
\sup_{\delta,\;\Delta\in\{0,\dots,V\},\;|q+\Delta|\le Q}\;\frac{\Lambda_z(\delta,\Delta)}{\gamma}\Big(1-e^{-\gamma\left(\Delta(\delta-\varepsilon)+\theta_{q+\Delta,z}-\theta_{q,z}\right)}\Big),
\qquad
\delta^{*}(\Delta) = \varepsilon + \frac{1}{\gamma\Delta}\ln\!\Big(1+\frac{\gamma\Delta}{k_z}\Big) + \frac{\theta_{q,z}-\theta_{q+\Delta,z}}{\Delta}
$$

Proof: with V = 1 and ε = 0 it reproduces the price-only table.

**Queue-reactive fills** (Huang–Lehalle–Rosenbaum): $P(\text{fill before } t) = 1-\exp\big(-\int_0^t h(u \mid X_u, Q_u)\,du\big)$. Markouts at 1, 5, 30 s; ε = maker fee + expected markout; quotes with too low a fill probability are not sent.

**Optimal unwinding** (Almgren–Chriss) for the kill switch and cap breaches:

$$
\min_{v_t}\;\mathbb{E}[C] + \lambda\,\mathrm{Var}(C), \qquad x(t) = X\,\frac{\sinh\big(\kappa(T-t)\big)}{\sinh(\kappa T)}, \quad \kappa=\sqrt{\frac{\lambda\sigma^2}{\eta}}
$$

Refinements (measured before use): nonlinear impact η|v|^α sgn(v) with α near 0.5; transient (propagator / Obizhaeva–Wang) impact. Participation is capped so the unwind never becomes a cascade. Every slice passes the risk manager.

## 10. Parameter estimation

- **σ:** per regime from Baum–Welch; live EWMA; use the larger. bps/√s → USDT/√s by multiplying by s × 10⁻⁴.
- **k and A:** λ(δ) = A e^(−kδ) ⇒ ln λ = ln A − kδ. Bucket trade reach distances per tick, count per second, weighted least squares per regime (weights π_t), then refit on our own fills.
- **Survival fill model (research ring):** Cox proportional hazards with censoring, $h(t \mid \delta, V, z, \text{tox}) = h_0(t)\exp(-k_z\delta - \eta V + \kappa\,\text{tox})$. Gate: lower Brier score than the exponential curve.
- **γ:** a choice, not a measurement — highest after-fee Sharpe subject to max drawdown under the limit and median |q| < q_max/2, chosen on validation, frozen, checked on test. **τ** and the pull threshold the same way.
- **Re-fit schedule:** HMM and k weekly on the last 4 weeks; γ and τ monthly. A new parameter file only goes live if it beats the current one on the most recent unseen week.

## 11. Execution engine and the Python–C++ link

C++17, no third-party dependencies: `OrderBook`, `FeatureEngine`, `quoting.hpp`, `Portfolio`, `RiskManager`, `Simulator`.

1. **Now:** one process. Python loads the C++ library through a plain C interface (ctypes, ~1 µs per call).
2. **Later (hosted near Binance):** two processes sharing memory with a sequence lock.

| Field | Type | Written by |
| --- | --- | --- |
| seq | uint64, odd while writing | Python |
| ts_ns | int64, regime update time | Python |
| pi[3] | double, regime probabilities | Python |
| sigma[3], k[3] | double, per-regime parameters | Python (on re-fit) |
| alpha | double, direction skew in [−1, 1] | Python |
| kill | uint8, manual kill switch | Dashboard via Python |

Latency target: quote decision < 100 µs after a book event. **Staleness guard:** regime vector older than 1 s → most conservative regime's parameters; older than 5 s → pull quotes.

## 12. TypeScript gateway

The only component that talks to Binance.

- **Market data:** `<symbol>@depth@100ms` + `<symbol>@aggTrade`; Binance's documented book sync (buffer, snapshot, drop u ≤ lastUpdateId, restart on gap); watchdog reconnect after 15 s with back-off to 30 s; recording mode.
- **Orders:** post-only `LIMIT_MAKER`, cancel-and-replace only on ≥ 1 tick moves, user-data stream, tick/lot rounding and min-notional, rate-limit tracking (M6, below). Every request with an unknown outcome is looked up rather than assumed. Missed events are recovered by reconciliation after any reconnect. The gateway pulls its quotes whenever it cannot see fills.
- **Safety:** market data defaults to an offline simulator; orders default to off; mainnet requires `ALLOW_MAINNET_ORDERS=I_UNDERSTAND_REAL_MONEY`; order venue must match the market-data venue.
- **Dashboard:** price with quotes, inventory, equity, regime probabilities, fills, event log, risk status, kill switch.

## 13. Risk management

Risk lives in C++ and is checked twice: before every order, and on every price update even when no order is sent.

| Control | Starting value | Action when hit |
| --- | --- | --- |
| Max inventory q_max | 0.01 BTC | Stop quoting the side that would grow it |
| Max notional | 1,000 USDT | Reject orders that would exceed it |
| Daily loss | 50 USDT | Kill switch: cancel quotes, flatten, stop |
| Drawdown from peak equity | 3% | Kill switch |
| Order rate | 20 per minute | Reject until the window rolls |
| Liquidation regime | π > 0.6 | Pull quotes (resumes when π falls) |
| Stale data | book or regime older than 5 s | Pull quotes |
| Manual kill | dashboard button | Kill switch |

**Kill switch:** cancel all quotes, flatten (one order if it fits the opposite touch, else Almgren–Chriss), refuse new orders until a human resumes. Flattening bypasses the other checks. **Exchange side:** cancel-on-disconnect or a cancel-all heartbeat.

## 14. Tail risk: EVT and CVaR

Peaks over threshold on volatility-standardised one-minute returns (McNeil–Frey), u ≈ 97.5th percentile:

$$
P(X-u \le x \mid X>u) = 1-\Big(1+\xi\frac{x}{\beta}\Big)^{-1/\xi}
$$

$$
\text{VaR}_p = u + \frac{\beta}{\xi}\left[\Big(\frac{n}{N_u}(1-p)\Big)^{-\xi}-1\right],
\qquad
\text{CVaR}_p = \frac{\text{VaR}_p}{1-\xi} + \frac{\beta-\xi u}{1-\xi}\quad(\xi<1)
$$

Uses: q_max = largest inventory whose one-minute CVaR₉₉ stays under 20% of the daily loss limit; liquidation-regime GPD sets the HJB jump moments (m_z, v_z); live loss above VaR₉₉.₉ pulls quotes and flags a re-fit. **Proof:** recover ξ, β from simulated data; Kupiec test on VaR₉₉ exceedances; Acerbi–Székely test on CVaR.

## 15. Model health

Prequential log-loss of the HMM:

$$
\ell_t = -\ln p(x_t\mid x_{1:t-1}) = -\ln \sum_j \Big(\sum_i \pi_{t-1}(i)A_{ij}\Big)L_j(x_t)
$$

CUSUM on e_t = ℓ_t − ℓ̄: $S_t = \max(0,\; S_{t-1} + e_t - \nu)$, alarm when S_t > h. PIT uniformity for calibration. Wasserstein-1 distance $W_1(P,Q) = \int |F_P(x)-F_Q(x)|\,dx$ as a model-free market-shift alarm.

| Model | Live statistic | Alarm |
| --- | --- | --- |
| HMM regimes | Prequential log-loss, PIT uniformity | CUSUM over h; PIT p < 0.01 |
| Hawkes | Time-rescaled residuals ~ Exp(1) | Rolling KS p < 0.01 |
| Fill model | Predicted vs realised fill rate (Brier) | CUSUM on Brier excess |
| EVT tail | VaR exceedances vs 1% | Binomial p < 0.01 |
| Whole market | W₁ of returns, spread, depth vs training | Above the 99th pct of training values |

**Health ladder:** Green (normal) → Amber (one alarm: spread ×1.5, size halved, re-fit queued) → Red (HMM alarm or two alarms: pull, unwind, re-fit) → two reds in a day: stop for a human. Red overrides every model output.

## 16. Objective function

$$
\max_{\theta}\; \mathbb{E}[\text{PnL}] - \lambda_1\,\text{CVaR}_{0.99}(\text{loss}) - \lambda_2\,\mathbb{E}[q_t^2] - \lambda_3\,\text{TC}
$$

λ₁, λ₂, λ₃ are fixed before tuning. CVaR is optimised via Rockafellar–Uryasev, CVaR_α = min_t t + E[(L − t)⁺]/(1 − α). Hard constraint: P(daily loss breach) < 1%.

**Robust version:** $\max_{\theta}\min_{P\in\mathcal{P}}\mathbb{E}_P[R(\theta)]$, with 𝒫 = block-bootstrap resamples, history with the liquidation share doubled, and models with σ +50% and k −30%. Score = worst scenario (or 10th percentile). Used offline only.

## 17. Backtesting, verification and statistical validation

**Simulator must model:** queue position (join at the back, proportional cancels), adverse selection (markouts 1/5/30 s per regime), latency (150 ms from Nairobi, then measured), real fees, rate limits.

**Data split:** time-ordered train (HMM, k) / validation (γ, τ, pull threshold) / test (touched once). Walk-forward over rolling windows.

**Sanity checks:** zero-fee zero-latency run matches hand-computed PnL; absurdly wide spread fills nothing, zero spread is run over; PnL breakdown adds up (spread − adverse selection − fees − inventory MTM = total).

**Adversarial scenarios** (scored by the worst case, $\min_{\pi}\max_{\omega\in\Omega}\mathcal{L}(\pi,\omega)$):

| Scenario | Generated by | Must hold |
| --- | --- | --- |
| Liquidity disappears | Remove 50–90% of one side for 5–60 s | Quotes widen/pull; no fill beyond the cap |
| Spread explodes | Widen the touch 10–50× | No quote in a crossed/locked book; fee floor |
| Volatility explosion | Scale returns 3–10× | Kill/pull before the daily loss limit |
| Jump cascade | Hawkes sell bursts with ρ(G) near 1 | Toxicity alarm; one-sided pull |
| Spoof-like walls | Orders vanish before trades reach them | Imbalance does not drive a losing skew |
| Cancellation race | Delay our cancels 0.5–3 s | Stale-quote cost under budget |
| Exchange disconnect | Drop data or order channel mid-position | Heartbeat cancels; no orphaned orders |
| Correlated shock | Vol, toxicity and depth loss together | Loss under the limit |

**Go / no-go gates:**

| Gate | Pass condition |
| --- | --- |
| 1. Backtest | Positive after fees on test; Sharpe > 2 on 1-min returns; max DD inside limit; profit not from one day; DSR > 0.95; PBO < 0.2 |
| 2. Stress | Quotes pulled before the worst losses on recorded crashes; loss under the daily limit |
| 3. Testnet | 2+ weeks, no unexplained fills, no orphaned orders, kill switch fired and recovered |
| 4. Small live | 2+ weeks at minimum size; realised spread and adverse selection within 25% of backtest |

If gate 1 fails at retail fees, the next lever is a lower fee tier, not more parameters.

**Verification lab — every engine, the same eleven steps:**

1. Written mathematical definition.
2. Python reference implementation.
3. C++ implementation where it runs live.
4. Numerical equivalence: C++ and Python agree to 1e-9.
5. Synthetic recovery from known parameters.
6. Historical validation on unseen recordings.
7. Stress tests on recorded crash and outage periods.
8. Performance benchmark.
9. Identifiability (multi-start agreement, well-conditioned Fisher information).
10. Numerical stability and convergence (non-decreasing EM likelihood, grid convergence, no NaN on extremes).
11. Adversarial robustness.

**Statistical validation:**

- Purged walk-forward with embargo.
- Block-bootstrap confidence intervals (95% interval must exclude zero).
- Deflated Sharpe ratio:

$$
\text{DSR} = \Phi\!\left(\frac{(\widehat{SR}-SR_0)\sqrt{T-1}}{\sqrt{1-\gamma_3\widehat{SR}+\frac{\gamma_4-1}{4}\widehat{SR}^2}}\right),
\quad
SR_0 = \sqrt{V[\widehat{SR}_n]}\left((1-\gamma_E)\,\Phi^{-1}\!\Big(1-\frac1N\Big)+\gamma_E\,\Phi^{-1}\!\Big(1-\frac{1}{Ne}\Big)\right)
$$

- Probability of backtest overfitting via CSCV.
- Multiple-testing correction (Holm, Benjamini–Hochberg); paired block bootstrap of PnL difference vs baseline must have a lower bound above zero.
- Every configuration ever tried is logged (N enters the DSR).

## 18. Models considered and verdicts

| Model | Job | Verdict | Admission gate |
| --- | --- | --- | --- |
| Jump-diffusion HMM | Regime probabilities π | Adopt now | Recovery; earlier liquidation detection |
| Avellaneda–Stoikov | Bid and ask quotes | Adopt now | Matches closed form; profitable after fees OOS |
| Regime entropy | Widen/shrink when unclear | Adopt now | Lower adverse selection at equal PnL |
| CVaR-penalised robust objective | Choosing every tuned parameter | Adopt now | Used from day one |
| Queueing + survival fill model | Realistic fills; better k | Phase 3 | Brier beats exponential curve |
| Multivariate Hawkes | Cascade toxicity, one-sided pulls | Phase 3 | Alarms before the HMM on cascades |
| EVT (GPD) | Tail inventory cap; jump sizes | Phase 3 | Kupiec and Acerbi–Székely pass |
| Queue-reactive fills | Fill probability, outbid risk | Phase 3 | Brier beats exponential curve |
| Markout-priced adverse selection | Cost of being picked off | Phase 3 | Lower realised AS at equal PnL |
| Adversarial simulator | Min-max test | Phase 3 | Built before gate 1 |
| Bayesian change-point | Shocks outside the regimes | Phase 4–5 | < 1 false alarm/day |
| Hidden semi-Markov | Regime durations | Phase 4–5 | Higher OOS likelihood |
| Numerical HJB | Exact quotes with regimes, jumps, cap | Phase 4–5 | Beats closed form OOS |
| Joint price-and-size HJB | Price, size, whether to quote | Phase 4–5 | Reproduces price-only at V = 1 |
| Almgren–Chriss unwind | Kill-switch flattening | Phase 4–5 | Cheaper than one market order above touch |
| Model health (prequential, CUSUM, PIT) | Detect stale models | Phase 4–5 | < 1 false alarm/week |
| Wasserstein shift | Model-free change alarm | Phase 4–5 | Fires on recorded breaks |
| Particle filter | Parameter uncertainty | Later | Smaller post-shift drawdowns |
| Stochastic volatility | Volatility clustering | Later | Beats HMM + EWMA (QLIKE) |
| Kalman fair value | Blend microprice and trades | Later | Lower next-mid error |
| Model predictive control | Extra constraints | Later | Only if HJB breaks limits |
| Optimal stopping | When to stop quoting | Later | Must beat pull thresholds |
| Mutual / transfer information | Feature selection, lead–lag | Later | Offline diagnostic |
| Nonlinear / transient impact | Better unwinds | Later | Needs our aggressive fills |
| Constrained RL | Bounded residual on HJB table | Later | Research only, four rules |
| Copulas, RMT, spectral graph theory | Multi-asset structure | Not adopting | Revisit for multi-asset |
| Fractional Brownian motion / calculus | Long memory | Not adopting | Unstable, drives no decision |
| Spectral analysis | Periodic patterns | Not adopting | Time-of-day factor suffices |
| Optimal transport beyond W₁, information geometry | Distribution distances | Not adopting | W₁ / KL suffice |
| Stochastic differential games | Strategic interaction | Not adopting | No estimable opponent model |

**RL, fenced in:** bounded residual on the HJB table only; offline then simulator training with all adversarial scenarios; CVaR and drawdown as constraints; must beat the HJB table and count in the DSR's N; always through the risk manager.

## 19. The mathematical stack

Information only flows downward; a research-ring model can only change numbers passed to the next layer.

| Layer | Core (live first) | Research ring | Language |
| --- | --- | --- | --- |
| 1 · Microstructure | OFI, microprice, depth imbalance, EWMA σ | Queueing and survival fill model | C++ |
| 2 · Probabilistic intelligence | Jump-diffusion HMM, regime entropy | Hawkes, semi-Markov, change-point | Python; Hawkes intensities in C++ |
| 3 · Stochastic models | Regime-switching jump-diffusion | EVT, particle filter, stochastic vol | Python |
| 4 · Optimal control | Avellaneda–Stoikov, regime-blended | HJB with size, queue fills, impact-aware unwind | Python offline, C++ lookup |
| 5 · Risk engine | Hard limits, continuous monitoring, kill switch | EVT cap, model-health ladder, adversarial tests | C++ |
| 6 · Execution | Post-only quotes, cancel/replace, fills | — (the only layer that sends orders) | C++ engine, TypeScript gateway |

## 20. Repository structure

Target layout (✓ = exists in this repo now):

```
ARES-XTS/
├── README.md                     ✓ this plan
├── .gitignore                    ✓
├── config/
│   ├── base.yaml                 fees, sampling, risk limits, horizons
│   ├── testnet.yaml / live.yaml
│   └── params/                   fitted, versioned, read by C++ and Python
├── engine/                       C++17 hot path (Layers 1, 5, 6)
│   ├── CMakeLists.txt            ✓
│   ├── include/ares/
│   │   ├── orderbook.hpp         ✓ flat sorted arrays per side, best bid/ask, sweep
│   │   ├── features.hpp          ✓ multi-level OFI, microprice, imbalance, σ
│   │   ├── hawkes.hpp            ✓ O(1) intensities, toxicity ratio
│   │   ├── quoting.hpp           ✓ Avellaneda–Stoikov, blending, entropy, pulls
│   │   ├── portfolio.hpp         ✓ inventory, entry, PnL, fees
│   │   ├── risk.hpp              ✓ limits, continuous monitoring, kill switch
│   │   ├── params.hpp            ✓ parameter file schema 2: parse + the rules JSON Schema cannot express
│   │   ├── quote_manager.hpp     ✓ rounding, post-only, fee floor, min size, staleness, exposure cap, cancel/replace
│   │   ├── simulator.hpp         ✓ simulated exchange (queue, latency, fees, rate limits) + whole-day runner
│   │   ├── trader.hpp            ✓ engine + quote manager + pre-trade check: one loop for backtest and live
│   │   ├── unwind.hpp            ✓ Almgren–Chriss slices with a participation cap
│   │   ├── hmm.hpp               ✓ forward/backward recursions, online regime filter
│   │   └── hjb_table.hpp, shm_regime.hpp
│   ├── src/capi.cpp              ✓ C interface loaded by Python
│   ├── tests/test_engine.cpp     ✓
│   └── bench/                    ✓ bench_features.cpp, std::map baseline book
├── strategy/                     Python research + regime brain (Layers 2–4)
│   ├── pyproject.toml            ✓
│   ├── ares/
│   │   ├── __main__.py           ✓ CLI: convert, quality, fit, backtest
│   │   ├── calibration.py        ✓ `fit`: state selection, starts, final fit, fill curves, crash test, parameter file + report
│   │   ├── core/engine.py        ✓ ctypes bridge to the C++ library
│   │   ├── features/reference.py ✓ readable Python twins of every C++ feature
│   │   ├── data/
│   │   │   ├── observations.py   ✓ 100 ms returns per synced stretch, taker orders and their reach
│   │   │   ├── synthetic.py      ✓ recorded days from known parameters; integer-only golden day
│   │   │   ├── ndjson.py         ✓ recordings reader (multi-member, truncated tail) → event arrays
│   │   │   ├── replay.py         ✓ independent book-sync replay, time accounting, checkpoint verification
│   │   │   ├── store.py          ✓ one columnar file per day (.npz)
│   │   │   └── quality.py        ✓ quality report, high-volatility windows, M1 gate
│   │   ├── models/
│   │   │   ├── regime.py         ✓ jump-diffusion HMM, Baum–Welch (ECM), filter, simulator
│   │   │   ├── entropy.py        ✓ normalised regime entropy
│   │   │   ├── hawkes.py         ✓ simulation, likelihood, constrained fit, residual tests
│   │   │   ├── evt.py            ✓ GPD fit, VaR, CVaR, Kupiec test
│   │   │   ├── fills.py          ✓ k and A per regime from taker reaches (weighted least squares)
│   │   │   ├── hsmm.py, changepoint.py, particle.py, direction.py
│   │   ├── control/
│   │   │   ├── avellaneda.py     ✓ Python reference of the C++ quote formula
│   │   │   ├── objective.py      ✓ CVaR-penalised objective (Rockafellar–Uryasev), robust scores, hard rules
│   │   │   └── hjb.py
│   │   ├── execution/
│   │   │   ├── markout.py        ✓ markouts per horizon and regime, ε
│   │   │   ├── almgren_chriss.py ✓ unwind schedule (reference of unwind.hpp)
│   │   │   └── queue_reactive.py, impact.py
│   │   ├── backtest/
│   │   │   ├── mm_backtest.py    ✓ day -> events -> ares_sim_run -> report; CLI `backtest`
│   │   │   └── pnl_split.py      ✓ spread, adverse selection, fees, inventory (exact)
│   │   ├── adaptive/
│   │   │   ├── model_health.py   ✓ green/amber/red/stop ladder from the monitors' alarms
│   │   │   ├── drift_detection.py ✓ log-loss CUSUM, PIT calibration, Wasserstein drift
│   │   │   └── online_calibration.py ✓ live fill-model check, σ and k/A re-estimates, proposals (never activated)
│   │   ├── live/
│   │   │   ├── runner.py         ✓ the live loop: wire ↔ trader, health, shadow engine, JSON logs, metrics
│   │   │   ├── regime_stream.py  ✓ 100 ms grid regime filter + health monitors (live and backtest)
│   │   │   ├── protocol.py       ✓ wire protocol v1: link client, fast validator
│   │   │   ├── replay_gateway.py ✓ recorded day behind the wire, answered by the simulator (parity tests)
│   │   │   └── soak.py           ✓ soak run: memory and heartbeats of gateway + loop
│   │   ├── api/server.py         ✓ dashboard API, /metrics, the built dashboard
│   │   ├── reinforcement/, research_lab/
│   │   ├── tuning.py             ✓ `tune` and `validate`: no look-ahead, constraints, gates, freeze, archive
│   │   ├── simulation/
│   │   │   ├── scenarios.py      ✓ the eight adversarial scenarios as exact perturbations
│   │   │   └── minmax.py         ✓ worst-scenario score and must-hold rules
│   │   └── validation/
│   │       ├── identifiability.py ✓ multi-start agreement, Fisher information conditioning
│   │       ├── report.py         ✓ HTML report, a pure function of one registry record
│   │       ├── walk_forward.py   ✓ purged, embargoed splits
│   │       ├── bootstrap.py      ✓ block bootstrap intervals
│   │       ├── dsr.py            ✓ deflated Sharpe ratio
│   │       ├── pbo.py            ✓ CSCV probability of backtest overfitting
│   │       ├── multitest.py      ✓ Holm, Benjamini–Hochberg
│   │       └── registry.py       ✓ every trial logged in SQLite, returns included (N for the DSR, PBO)
│   └── tests/                    ✓ one test file per model
├── gateway/                      TypeScript exchange edge (Layer 6)
│   └── src/
│       ├── index.ts, config.ts, types.ts                    ✓ CLI, settings, wire + record formats
│       ├── binance/client.ts                                ✓ endpoints, REST depth snapshot
│       ├── market-data/orderBook.ts                         ✓ L2 book + documented sync
│       ├── market-data/websocket.ts                         ✓ watchdog, exponential back-off
│       ├── market-data/binanceSource.ts, mockSource.ts      ✓ live stream, offline mock exchange
│       ├── recorder/recorder.ts, recordSession.ts           ✓ daily files, sync/gap records
│       ├── orders/quoteExecutor.ts, orderTracker.ts         ✓ place/replace/cancel/market, one message per fact
│       ├── orders/userDataStream.ts, reconcile.ts           ✓ WebSocket API user data, reconnect reconciliation
│       ├── orders/rateLimiter.ts, heartbeat.ts              ✓ header-driven pacing, cancel-all on engine silence
│       ├── orders/rest.ts, signing.ts, filters.ts, decimal.ts ✓ signed REST, exact tick/lot rounding
│       ├── orders/executionGateway.ts, marketFeed.ts        ✓ assembled execution side, book to the engine
│       ├── mock/matching.ts, venueServer.ts, wsServer.ts    ✓ mock venue with queue position, strict API
│       ├── tools/roundTrips.ts                              ✓ testnet / mock round trips + disconnect drill
│       └── tests/                                           ✓
├── dashboard/                    ✓ TypeScript console: API client, canvas charts, health ladder, kill switch (`npm run build` → dist/)
├── deploy/                       ✓ recorder Dockerfile + compose, systemd units, nightly backup, runbook
├── data/                         git-ignored: raw/, clean/, reports/
└── docs/                         design.md, runbooks/
```

**Rules the structure enforces:** production code never imports `research_lab/`, `reinforcement/` or `notebooks/` unless a model passed its gate; every model file has a test file before merge; parameters reach the live bot only through a versioned file in `config/params/`; secrets only from environment variables; `.env` and `data/` are never committed.

## 21. Build plan, phase by phase

About 12 weeks for one developer to take the core live at minimum size, then about 12 more for the research ring. A failed gate sends work back to the phase before it.

### M0 — Engineering setup

- [x] Top-level layout: `engine/`, `strategy/`, `gateway/`, `dashboard/`, `config/`, `deploy/`, `data/`, `docs/` (Python package already `ares`; there was no `botml` prototype in this repo to move)
- [x] C++17, CMake ≥ 3.20, `-Wall -Wextra -Werror`, Release `-O3`, ASan + UBSan Debug build, clang-format and clang-tidy (pinned 18.1.8)
- [x] Python ≥ 3.12, `pyproject.toml` + `uv.lock`, ruff (lint + format), mypy strict on `ares/core`, `ares/live`, `ares/control`, pytest, hypothesis
- [x] TypeScript strict, ES modules, eslint, prettier, node:test in `gateway/` and `dashboard/`
- [x] `.github/workflows/ci.yml`: C++ release + sanitizer jobs, Python against the built library, TypeScript, test-file rule
- [x] Contracts written down and implemented with contract tests on both sides ([docs/contracts](docs/contracts/README.md))
- [x] Trading numbers moved to `config/base.json`; hot-path signatures carry units
- [ ] Push to GitHub and protect `main` with the four CI checks (needs the repository)

### Phase 0 — Foundation

- [x] C++: order book, multi-level features, portfolio, risk manager with continuous monitoring
- [x] C++: execution simulator and backtester (M4)
- [x] C++: Avellaneda–Stoikov quotes with regime blending, entropy, inventory cap, fee floor and quote pulling, tested against the closed form
- [x] Python: jump-diffusion HMM with Baum–Welch and online filter, parameter-recovery tests
- [x] C++: HMM forward/backward recursions behind the C interface (full day: 0.23 s instead of 11 s), Python loops kept as the reference and fallback
- [x] Python: statistical validation toolkit (purged walk-forward, block bootstrap, DSR, PBO, Holm/BH, trial registry)
- [ ] Python: direction model, live runner, dashboard API — *live runner and dashboard API done (M7); direction model pending*
- [x] TypeScript: Binance book sync, offline simulator, recorder
- [x] TypeScript: signed orders (HMAC and Ed25519), exercised end to end on the mock venue (M6); testnet run pending keys
- [x] TypeScript: dashboard live charts (M7)

### Phase 1 / M1 — Recording and data pipeline (weeks 1–2)

Goal: the recorder runs 24/7 from day one, and every recorded day can be replayed exactly.

- [x] `gateway/src/recorder/` — daily-rotating gzip NDJSON, flushed every minute, resync and gap events inline
- [x] Gateway records a REST order-book checkpoint every 10 minutes for replay verification
- [x] Deployment for the recorder alone with automatic restart (`deploy/`: Docker Compose or systemd)
- [ ] Deploy it on a cloud server (needs a host)
- [x] `strategy/ares/data/ndjson.py` — recordings → event arrays
- [x] `strategy/ares/data/store.py` — one compressed columnar file per day
- [x] `strategy/ares/data/quality.py` — gaps, resyncs, crossed books, clock drift, checkpoint verification → daily report
- [x] Nightly copy of `data/raw/` to object storage (`deploy/backup-raw.sh` + systemd timer)
- [ ] Configure the bucket and enable the timer on the server
- [x] Tests: rotation with a fake clock; record → load round-trip identical; injected gap flagged; replay reproduces every checkpoint
- [x] Python: mark high-volatility windows for stress tests
- [x] C++: 10-level OFI matched price by price (withdrawals −v, levels leaving the view ignored)
- [x] Python reference of the features and C++/Python equivalence test (moved into M2, below)

Done when: 7 consecutive days recorded with under 0.1% of time in gaps, and replay matches every checkpoint (`python -m ares quality`). The design's original phase-1 gate (14 days including one high-volatility event) is still reported alongside.

### M2 — Engine split and multi-level features (weeks 2–3)

Goal: the C++ engine in its production shape, behind the frozen C interface.

- [x] Engine split into `orderbook.hpp`, `features.hpp`, `portfolio.hpp`, `risk.hpp` (plus `quoting.hpp`, `hawkes.hpp`, `hmm.hpp`, `engine.hpp`)
- [x] `capi.cpp` implements the `ares_*` contract; Python calls only `ares_*` (no `bc_*` functions exist in this repo, so there are no shims to delete)
- [x] `features.hpp`: 10-level OFI matched price by price (withdrawals −v, levels leaving the view ignored), microprice, depth imbalance, EWMA σ in USDT/√s; allocation-free per event
- [x] Order book on one flat sorted array per side, best price at the back; the std::map book is kept in `engine/bench/map_orderbook.hpp` as the baseline
- [x] `strategy/ares/features/reference.py`: readable Python twins of every feature
- [x] `engine/bench/bench_features.cpp` (`make bench`; registered with ctest in Release with `--check`)
- [x] Property tests: random valid updates never cross the book and leave the flat book identical to the map book; mirroring the book negates OFI and imbalance and reflects the microprice (C++ and, with hypothesis, Python)
- [x] C++ vs Python equivalence to 1e-9: 20 000-state synthetic stream in every run; a recorded hour with `ARES_EQUIV_RECORDING=<raw .ndjson.gz>` (exact agreement on an hour from the mock exchange)
- [x] Per-event features on the live path: `ares_on_depth` applies one exchange depth message in a single call and updates the features at its timestamp (ABI 4); `ares_on_book` remains for single levels, with features caught up at `ares_decide`
- [x] Resyncs and invalid books break continuity: no OFI or return is computed across a snapshot (`replace=1`), an `ares_on_clear`, or an invalid book; the EWMAs keep their history
- [x] Engine book capped at 1000 levels a side (`OrderBook::set_max_levels`), which bounds the cost of deep inserts
- [ ] Equivalence on a recorded hour of real BTCUSDT data (needs the recorder running)
- [ ] Live runner calls `ares_on_depth` once per depth message, with `replace=True` on each REST snapshot

Benchmark (WSL Ubuntu 24.04, GCC 13.3, -O3; 2 M ops on a 5000-level-a-side synthetic BTCUSDT stream, per-op timing includes the clock read):

| | median | p99 | throughput |
| --- | --- | --- | --- |
| std::map book: one level update | 90 ns | 441 ns | 86 ns |
| flat book: one level update | 70 ns | 712 ns | 76 ns |
| std::map book: update + top-10 read | 241 ns | 672 ns | 259 ns |
| flat book: update + top-10 read | 90 ns | 792 ns | 100 ns |
| **flat book: update + all features** | **201 ns** | 891 ns | 212 ns |

The flat book wins where the hot path spends its time, reading the top levels on every event (2.6×). Uncapped, it is worse at p99, where an insert far from the touch shifts a long array. The engine therefore caps the book at 1000 levels a side. On Windows/MinGW (100 ns clock), the same benchmark measured: capped book update, median 100 ns and p99 200 ns (900 ns uncapped); capped book update + features, median 200 ns and p99 400 ns (900 ns uncapped). The stream's mix of near and deep updates is a guess, so rerun on a real recording before relying on the p99.

Done when: equivalence passes on real data (open), the benchmark is in budget (201 ns against 2 µs), and Python calls only `ares_*` functions (done).

### M3 — Regime model and parameter file (weeks 3–4)

Goal: parameter file v1, fitted on real data and readable by both languages.

- [x] `models/regime.py` — Baum–Welch from sufficient statistics over many continuous stretches (one segment in memory at a time, never a return across a gap); K ∈ {2, 3, 4} chosen by out-of-sample likelihood on held-out days; multi-start identifiability
- [x] `models/entropy.py` — normalised regime entropy H/ln K, for any K (Python and C++)
- [x] `models/fills.py` — k and A per regime from taker orders: survival rate of reach distances, weighted least squares on log-rates, orders weighted by the smoothed regime probabilities; the exponential maximum-likelihood estimate reported as a shape check (the survival model comes in M11)
- [x] `data/observations.py` — 100 ms microprice returns per synced stretch in exchange time; taker orders grouped from aggTrades with their reach from the mid before them; daily files now keep their synced intervals
- [x] `core/params.py` and `engine/include/ares/params.hpp` — write (versioned `<date>_v<N>.json`, never overwritten), validate (JSON Schema + the rules it cannot express, identically on both sides) and load; parameter file **schema 2** (2–4 states)
- [x] CLI: `python -m ares fit --from 2026-11-09 --to 2026-12-02` writes `config/params/<date>_v<N>.json` and `data/reports/params/<version>.md/.json` (selection table, starts, regimes, fill curves, crash test, gates); exit 0 when the historical validation passes, 3 when a gate fails
- [x] Filter step: 20 µs per 100 ms step in Python (target 50 µs; tested), so no C++ port was needed
- [x] Tests: emission and recovery (already passing, and still passing on the refactored estimator); schema round trip C++ ↔ Python (the example, 2- and 4-state files and a freshly fitted file load in both, 24 invalid fixtures rejected by both); identifiability, 20 starts: those reaching the best likelihood agree on every volatility within 2%; crash test on the marked high-volatility windows; end-to-end fit on synthetic days recovers K, σ, k and A
- [ ] Run on the real recordings 2026-11-09 → 2026-12-02 (the window ends after today; needs the recorder's files converted with `python -m ares convert`)

Validation block: a freshly fitted file carries `dsr 0`, `pbo 1` and the report path, so the live loop refuses it until the backtest gates (§17) write real numbers; the backtester and both engines load it offline.

Done when: parameter file v1 loads in both languages (done, tested on synthetic recordings) and the HMM passes historical validation on the real window (open: data).

### M4 — Market-making simulator and backtest (weeks 4–6)

Goal: a backtest of passive quoting that can be trusted.

- [x] `simulator.hpp` — resting orders with queue position (join the back; trades at the price consume the queue FIFO; other volume leaving the level is taken proportionally), fills on trade-through, queue depletion and book crossing, partial fills, separate latency for place, cancel and reports (an order can fill while its cancel travels), maker and taker fees (rebates allowed), exchange rate limit, post-only rejection, market orders sweep the book
- [x] `quote_manager.hpp` — tick rounding away from the mid, cancel/replace tolerance, post-only (never crosses), fee floor on the actual pair, minimum size and notional, staleness guard, exposure cap (inventory + every open order, cancels in flight included, never beyond q_max), never cancels an unacknowledged order, one flattening order at a time
- [x] `risk.hpp` — takes the model-health level (red pulls, stop kills, latched), reports why it pulled; cancel-all path; kill-switch flattening order
- [x] `ares_sim_run` — whole-day backtest in one C++ call (ABI 5): fills and an equity curve into caller buffers, 21 summary fields
- [x] `backtest/mm_backtest.py` and `backtest/pnl_split.py` — events from a daily file (book diffs, trades, causal regime vector every 100 ms), the run, PnL split into spread captured, adverse selection, fees and inventory (exact identity, residual ~1e-12 USDT); CLI `python -m ares backtest --day <date>`
- [x] `execution/markout.py` — markouts at 1/5/30 s, per regime, size-weighted, censored at the end of data; ε = maker fee + expected adverse move
- [x] Tests: simulator invariants as property tests (hypothesis, random streams, latencies, rate limits, fees): cash + inventory conserved, no fill worse than its limit, no fill before the queue ahead is consumed, resting orders only ever fill as maker, exposure cap holds at every sample; golden replay (an integer-only day with fixed parameters gives a bit-identical PnL, per-platform golden file); the three sanity checks (zero-fee zero-latency run equals the hand-computed PnL; an absurdly wide spread fills nothing while a one-tick spread is run over by informed flow; the PnL split adds up); C++ unit tests of every queue, latency, rate-limit and fee rule

Done when: sanity checks pass (done), a one-day backtest runs in under 60 seconds (done: a synthetic 24-hour day at 10 levels, 36.8 M events, 17.6 s end to end on a laptop Ryzen 5 4650U — 14.0 s building events in Python, 3.4 s in the C++ simulator; test budget 60 s), and the PnL split sums exactly (done).

### M5 — Validation, tuning and adversarial tests (weeks 6–7)

Goal: a frozen parameter set with honest evidence behind it.

**The loss rule.** No method can promise that a market maker never loses money: prices gap through any quote and venues fail. What the system does instead is make "no loss" a gate it must pass, never a hope: a parameter set is only frozen if it made money on every single unseen test day after fees, and kept every stress rule; live, the C++ risk manager stops the day at the daily loss limit whatever happens. A candidate that never trades loses nothing and is worth nothing, so it is not eligible either.

- [x] `validation/` — walk-forward, block bootstrap, deflated Sharpe ratio, PBO (CSCV), Holm/BH, `identifiability.py` (multi-start agreement and the condition number of the observed Fisher information), and `registry.py` on SQLite: every trial with its config, metrics and return series (exact float64), so DSR, PBO and the report can be recomputed bit for bit
- [x] `control/objective.py` — J = E[PnL] − λ₁ CVaR₉₉(loss) − λ₂ E[q²] − λ₃ TC on one-minute PnL; CVaR by the Rockafellar–Uryasev minimisation (exact for empirical distributions, held equal to the tail mean by property tests); worst-scenario and quantile scoring; the hard rules (no losing day, daily loss limit, Clopper–Pearson bound on P(breach))
- [x] `simulation/` — the eight adversarial scenarios as exact perturbations of a recorded day (liquidity disappears, spread explodes, volatility explosion, Hawkes jump cascade, spoof walls, cancellation race, exchange disconnect, correlated shock) and the min-max test with per-scenario must-hold rules
- [x] CLI: `python -m ares tune` (validation days only; Latin hypercube over γ, τ, pull threshold, entropy widening; feasible = traded at a profit, no losing day, inside the loss limit, every scenario rule held; best by min(J, worst scenario J)) and `python -m ares validate` (test days, one HTML report); `python -m ares report --run <id>` regenerates a report from the registry
- [x] Look-ahead is refused: tuning starts after the HMM's training days, testing after the tuning days; validation must run under the exact config and simulator settings the tuning used (SHA-256 recorded in the tuned file)
- [x] Freeze: when gates 1 and 2 pass, the parameter file gets its real DSR and PBO (so the live loop accepts it) and is archived with its report and registry record under `data/archive/<version>/` with SHA-256 checksums
- [x] Tests: DSR and PBO against hand-computed examples; each scenario generator produces exactly its intended perturbation (and nothing outside its window); reports regenerate byte for byte from the registry; tune → validate → freeze → archive end to end; a never-trading candidate is refused; a failed gate freezes nothing; overlapping periods are refused
- [ ] Freeze parameter set v1 for testnet on the real recordings (needs the M3 fit on real data first)

Gate 1 (test period): positive after fees, Sharpe > 2 on one-minute returns (annualised), max drawdown inside the limit, profit not from one day, DSR > 0.95 with N = every tuning trial, PBO < 0.2, and no losing day. Gate 2: on every test day all eight scenarios keep their rules (loss inside the daily limit, inventory inside the cap, no taker fill in a blown-out book, no fill while disconnected, stale-quote cost under budget).

What the synthetic runs show: at the retail maker fee (0.075%) the fee floor forbids every quote on BTCUSDT, so `tune` honestly finds nothing to freeze; on a market that rewards passive quoting (low volatility, uninformed flow, a maker rebate) it finds feasible candidates and the test period passes both gates. The deciding lever on real data is the fee tier (§17), not more parameters.

Done when: gates 1 and 2 pass on the test period and the report and parameter file are archived together (done on synthetic recordings; real window pending).

### M6 — Gateway execution (weeks 5–7, in parallel with M4–M5)

Goal: every order type the engine can ask for works on Binance testnet, and the gateway recovers cleanly from any disconnect.

- [x] `orders/quoteExecutor.ts` speaks protocol v1:
  - post-only `LIMIT_MAKER` places;
  - cancel;
  - `replace` through `POST /api/v3/order/cancelReplace` (`STOP_ON_FAILURE`, `orderRateLimitExceededMode=CANCEL_ONLY`);
  - `cancel_all` through `DELETE /api/v3/openOrders`;
  - `MARKET` unwind slices.

  A cancel for an order still in flight waits for it, and a `cancel_all` also catches places in flight. A timeout, lost connection or 5xx is an unknown outcome: the order is looked up by clientId before anything is reported, never assumed rejected.
- [x] `orders/userDataStream.ts` uses the method Binance documents at build time: a WebSocket API connection with `userDataStream.subscribe.signature` (the listen-key REST stream is no longer documented). An application ping detects dead links, and the stream reconnects with back-off. Every (re)subscription triggers a reconciliation.
- [x] `orders/rateLimiter.ts` reads `X-MBX-USED-WEIGHT-*` and `X-MBX-ORDER-COUNT-*` on every response (limits from `exchangeInfo.rateLimits`) and counts requests in flight. New orders stop at 80% of a limit; cancels may use up to 95%. A 429 or 418 stops everything until `Retry-After`.
- [x] `orders/heartbeat.ts`: three missed engine heartbeats (or the socket closing) cancel all open orders, retried until it succeeds.
- [x] Reconciliation on every reconnect (`orders/reconcile.ts`):
  1. Fetch open orders and balances.
  2. Recover outcomes missed while blind: fills by trade id from `myTrades`, cancels by order lookup, each delivered exactly once.
  3. Send `reconcile` to the engine and wait for `reconcile_ack`.
  4. Cancel everything the engine does not recognise; nothing is kept if it does not answer.

  While the user-data stream is down the gateway pulls its quotes and refuses new ones.
- [x] `orders/orderTracker.ts` is the single source of order messages: each ack, reject, fill (keyed by trade id, SELL negative) and cancel reaches the engine once, whatever order REST responses, stream events and lookups arrive in. Prices and quantities are exact decimals (`orders/decimal.ts`). `orders/filters.ts` rounds to the tick and lot in the passive direction and refuses locally whatever is illegal after rounding (min quantity, min notional, price band).
- [x] Mock venue (`mock/`): the matching engine has resting orders and queue position (FIFO; visible cancels shrink the queue ahead in proportion; trade-through and book-cross fills; post-only rejection; balances and fees). It sits behind a strict HTTP and WebSocket API server that checks signatures, timestamps and rate limits, returns Binance's headers, and can inject faults (lost responses, 500s, cut user-data links, fills while the gateway is blind).
- [x] `gateway execute`: engine link, synced market data to the engine (`marketFeed.ts`) and order execution in one process. Orders are off unless `--orders on`; mainnet needs `ALLOW_MAINNET_ORDERS=I_UNDERSTAND_REAL_MONEY`; one venue serves both market data and orders.
- [x] Protocol v1 gains `replace`, `reconcile` and `reconcile_ack` (schema, fixtures and both validators; [docs/contracts](docs/contracts/README.md)).
- [x] Tests:
  - signing matches Binance's two documented example signatures (REST and WebSocket API), and Ed25519 signatures verify;
  - tick and lot rounding, including 5,000 random cases checking legal, passive and within one tick and one step;
  - every message is validated against the contract;
  - integration against the mock venue: queue position, lost responses, user-data loss, restart with leftover orders, engine silence, rate-limit pacing;
  - `src/tools/roundTrips.ts` places, replaces, cancels and fills, with a forced-disconnect drill.
- [x] 1,000 round trips on the mock venue (`npm run roundtrips -- --venue mock`): 2,042 orders, zero orphans, every order answered and closed exactly once, no 429. In the forced disconnect, the fill missed while blind was delivered once, the cancel made behind the gateway's back was acknowledged once, and the orphan was cancelled.
- [ ] The same 1,000 round trips and disconnect drill on Binance testnet (`npm run roundtrips -- --venue testnet`; needs testnet keys in `BINANCE_TESTNET_API_KEY` / `BINANCE_TESTNET_API_SECRET`)

Done when: 1,000 order round trips on testnet with zero orphaned orders, and a forced disconnect reconciles correctly (done on the mock venue; testnet run pending keys).

### M7 — Live loop, model health and dashboard (weeks 7–9)

Goal: the live process makes exactly the decisions the backtest makes, watches its own models, and can be watched and stopped by a person.

- [x] One trader for backtest and live (ABI 6). `engine/include/ares/trader.hpp` is the engine, quote manager and pre-trade check that `ares_sim_run` drives; the live loop drives the same object, so a live decision is made by the backtest's code.
- [x] `live/runner.py` turns gateway messages into Trader calls and the Trader's actions into wire orders:
  - depth and snapshots go to `ares_trader_on_depth`, followed by a decision on every book event;
  - the regime filter (`live/regime_stream.py`, the C++ `OnlineFilter`) steps every 100 ms grid point and calls `set_regime`;
  - venue answers map to the backtest exchange's reports. Ack once; reject; fill with absolute size, the order's side and the fee in USDT; cancelled or cancel-reject by reason; market done exactly once for unwind slices;
  - on `reconcile` it keeps the quotes it knows; vanished orders are reported cancelled, and a late ack for one is cancelled again;
  - it sends heartbeats every second and treats gateway silence like a disconnect;
  - kill, resume, hot reload (atomic; refused files leave the old one in force) and manual alarms run on the loop thread.
- [x] Model health (`adaptive/`):
  - `model_health.py`: the green → amber → red → stop ladder. A second red in a UTC day stops trading until a person resumes.
  - `drift_detection.py`: CUSUM on HMM log-loss, PIT calibration, and Wasserstein distance of returns against the training sketch.
  - `online_calibration.py`: live fill-model Brier check, σ and fill-curve re-estimates. A re-fit writes a proposal file (`config/params/proposals/`) and is never activated by the loop.
- [x] Unwinds: `unwind.hpp` and `execution/almgren_chriss.py` slice kill-switch, cap-breach and health-red unwinds on an Almgren–Chriss schedule capped by participation. Each market order carries its cause.
- [x] Shadow mode (`--shadow <file>`): a second Trader with candidate parameters trades on paper against the simulator's exchange on the same live data. Its results are in the dashboard state and in `<date>.shadow.jsonl`.
- [x] Observability:
  - one structured JSON line per decision with its reason code, plan flags and actions, plus fills, rejects, health changes, reconciles, kills and reloads (`data/logs/live/<UTC date>.jsonl`);
  - Prometheus text at `GET /metrics`: counters, gauges and the handling-latency histogram.
- [x] Dashboard (`dashboard/`, no runtime dependencies), served by the API from `dashboard/dist`:
  - price with our bid and ask, inventory against its cap, PnL after fees, stacked regime probabilities, entropy;
  - the health ladder with each alarm, working quotes and counters, and the shadow engine;
  - kill and resume behind the bearer token; light and dark themes; reconnects by itself.

  Dashboard state is v3 ([docs/contracts](docs/contracts/README.md)).
- [x] Tests:
  - **Live/backtest parity** (`test_live_parity.py`): a recorded day goes through the replay gateway (`live/replay_gateway.py`, the simulator's own exchange behind the wire) at 10× into the live runner over TCP. The runner's decision records and actions match `ares_sim_run`'s byte for byte. The suite runs a 2-minute synthetic day, the 30-minute golden day (with health red and its unwinds) and, marked slow, an hour; a 5-minute day run by hand matched on 3,000 decisions, 3,252 actions and 373 fills.
  - **Full stack on the mock venue** (`test_live_integration.py`): the TypeScript gateway (signed REST, user-data stream, reconciliation, heartbeat rule) with the Python loop. Quotes are placed and acked, fills change inventory, the kill switch flattens, resume quotes again, health red pulls quotes and unwinds, and no heartbeat is missed.
  - **Unit tests**: runner message mapping (`test_runner.py`), regime stream (step-wise against vectorized, C++ against Python), drift detectors (CUSUM average run length, PIT, W1), health ladder, online calibration, Almgren–Chriss against the closed form, and the C++ `OnlineFilter` against the forward recursion.
  - **Soak** (`live/soak.py`): the mock gateway and the live loop run for a set time, with a kill/resume drill every 15 minutes and a health-alarm drill every 30. Memory of both processes is sampled: private commit on Windows, RSS elsewhere. The run passes when memory stays flat after warm-up (slope ≤ 1 MB/h, growth ≤ 16 MB) and no heartbeat is missed.
- [ ] The 48-hour soak: `python -m ares.live.soak --hours 48`. Shorter runs pass (see the soak test); the full run needs a machine for two days.

Done when: parity passes (done), and the soak shows no memory growth and no missed heartbeats (short runs pass; the 48-hour run is pending).

### Phase 2 — Regime model and parameters (weeks 3–4)

- [ ] Fit the HMM on real data; choose 2, 3 or 4 states by out-of-sample likelihood — *tool built and tested (M3); real window pending*
- [x] Regime entropy (Python and C++)
- [ ] 100 ms filter wired into the live runner — *filter step 20 µs; live runner pending*
- [x] k and A estimator from trades, per regime
- [ ] Live volatility in USDT/√s, regime-floored
- [x] One versioned parameter file read by both sides

Exit gate: HMM passes historical validation and the crash test; k fit quality reported per regime.

### Phase 3 — Quoting and the market-making simulator (weeks 5–7)

- [x] C++: queue-position fill model; fees, latency, rate limits in the simulator
- [x] C++: quote manager (cancel/replace tolerance, post-only, fee floor, staleness guard)
- [x] Python: market-making backtest with PnL split
- [x] Python: CVaR-penalised robust objective; tune γ, τ, pull threshold on validation only (M5)
- [x] Python: trial registry, DSR, PBO and block-bootstrap reports (library)
- [x] Python: the three sanity checks
- [ ] Python: queue-reactive fill model and markouts; ε = maker fee + expected markout — *markouts and ε done; queue-reactive model pending*
- [x] Python: adversarial simulator (eight scenarios, min-max test) (M5)

Exit gate: go/no-go gates 1 and 2.

### Phase 4 — Testnet (weeks 8–10)

- [x] TypeScript: post-only orders, cancel/replace, rounding, user-data stream, rate limiter, heartbeat (M6)
- [x] TypeScript: dashboard live charts (M7)
- [x] C++ + Python: live loop in market-making mode, parameter hot-reload (M7; on the mock venue, testnet run pending)
- [ ] Ops: Docker, supervisor, alerts
- [ ] Drills: kill switch, network cut, restart mid-position — *kill switch, forced disconnect and restart with leftover orders drilled on the mock venue (M6, M7); testnet pending*
- [x] Python: model-health monitor and ladder; C++ reads the health level (M7)
- [x] Python + C++: Almgren–Chriss unwind through the risk manager (M7)

Exit gate: go/no-go gate 3.

### Phase 5 — Small live (weeks 11–12)

- [ ] Trade-only API key, IP-restricted, withdrawals disabled
- [ ] Minimum quote size; risk limits at the starting values
- [ ] Daily report vs backtest predictions; weekly written go/continue/stop decision

Exit gate: go/no-go gate 4; limits then grow at most 2× per fortnight.

### Phase 6 — Research ring (weeks 13–24)

Each model: the eleven verification steps, then a side-by-side backtest and testnet run against the baseline; admitted only if the paired block-bootstrap lower bound is above zero after multiple-testing correction.

- [ ] Weeks 13–14: survival fill model on our own quotes (censoring handled)
- [ ] Weeks 15–17: multivariate Hawkes toxicity and one-sided pulls — *reference implementation, recovery and residual tests done; live wiring pending*
- [ ] Week 18: EVT inventory cap and HJB jump sizes — *GPD/VaR/CVaR/Kupiec done; wiring pending*
- [ ] Week 19: Bayesian change-point detection
- [ ] Weeks 20–21: hidden semi-Markov durations
- [ ] Weeks 22–24: numerical HJB with joint price and size, lookup-table quotes
- [ ] After week 24 (research only): nonlinear/transient impact; constrained RL residual

## 22. Status of this repository

The design document describes Phase 0 as already built in an earlier session, but that code was not in this directory, so Phase 0 is being rebuilt here from the specification.

| Component | Language | State |
| --- | --- | --- |
| Order book (flat arrays), multi-level features, portfolio, risk manager | C++ + Python feature reference | Built; property tests, 1e-9 C++/Python feature equivalence, benchmark 201 ns median per update + features |
| Avellaneda–Stoikov with blending, entropy, cap, fee floor, pull | C++ + Python reference | Built, tested against the closed form; C++/Python equivalence test |
| Hawkes online intensities and toxicity | C++ | Built, unit-tested |
| Jump-diffusion HMM: exact Poisson emission, Baum–Welch (ECM), filters, simulator, standard errors, multi-start, state selection | Python | Built; 29 tests covering recovery, transitions, unseen-transition floor, jump intensities, out-of-sample classification, stability, robustness |
| Multivariate Hawkes: simulation, likelihood, constrained fit, residuals | Python | Built; recovery and KS tests |
| EVT: GPD fit, VaR, CVaR, Kupiec | Python | Built, tested |
| Validation toolkit: walk-forward, bootstrap, DSR, PBO, Holm/BH, registry | Python | Built, tested |
| Recorder: book sync, reconnecting stream, daily gzip files, 10-minute checkpoints, offline mock exchange | TypeScript | Built, tested; live mainnet runs clean (0 gaps, 0 crossed, 0 missing trades, 7/7 checkpoints matched) |
| Recorder deployment: Docker image + compose, systemd units, nightly backup | Docker, bash | Image built and run live with a clean SIGTERM stop; backup script run against a local remote. Not yet on a server |
| Data pipeline: event arrays, independent sync replay, checkpoint verification, columnar files, quality report, M1 gate | Python | Built, tested, including end-to-end tests against the TypeScript recorder |
| Contracts: C ABI v6 (engine, HMM recursions, K-state quotes, whole-day simulator, live trader, exchange simulator, online regime filter, unwind schedule), wire protocol v1, parameter file schema 2 (2–4 states), dashboard API state v3 / params v1 | All | Built; each side tested against shared fixtures, plus a live Python ↔ TypeScript wire session |
| M0 tooling: Makefile, CI workflow, -Werror, ASan/UBSan, clang-format/tidy, ruff, mypy strict, eslint/prettier, uv lock | All | `make ci` green on a fresh copy under Linux (WSL Ubuntu 24.04, GCC 13.3) |
| Regime fit on recordings (`python -m ares fit`), fill curves per regime, parameter file v1 writer, regime report | Python + C++ loader | Built; end-to-end on synthetic recordings (recovers K, σ, k, A; file loads in both engines); real window pending |
| Market-making simulator (`ares_sim_run`), quote manager, backtest with PnL split and markouts | C++ + Python | Built; property tests, golden replay, the three sanity checks, 24-hour day (36.8 M events) in 17.6 s |
| Validation and tuning: SQLite trial registry, identifiability, CVaR objective, eight adversarial scenarios, min-max, `tune` / `validate` / `report`, freeze and archive | Python | Built; hand-computed DSR/PBO, exact-perturbation tests, byte-identical report regeneration, end-to-end freeze on synthetic recordings |
| Live loop: shared C++ trader, runner, regime stream, model-health ladder and drift monitors, Almgren–Chriss unwinds, shadow engine, JSON decision logs, metrics | C++ + Python | Built; byte-exact live/backtest parity over TCP, full-stack test on the mock venue, short soaks flat; 48-hour soak pending |
| Direction model | Python | Not started |
| Gateway order execution: post-only quotes, cancel-replace, user-data stream, rate limiter, heartbeat cancel-all, reconciliation, mock venue with queue position | TypeScript | Built; signatures match Binance's documented examples; 1,000 mock round trips with zero orphans and a clean forced-disconnect drill; testnet run pending keys |
| Dashboard: price and quotes, inventory, PnL, regime and entropy, health ladder, kill switch | TypeScript | Built; no runtime dependencies, light and dark themes, served by the API |

## 23. Quick start

Requirements (Linux or macOS; on Windows use WSL): CMake ≥ 3.20 with GCC 13 or Clang 17, [uv](https://docs.astral.sh/uv/), Node 22.

```bash
make build test     # build all three languages, run every test (about 10 minutes, mostly statistical recovery tests)
make test-py-fast   # Python without the slow recovery tests, about 2 minutes
make lint           # clang-format, clang-tidy, ruff, mypy (strict on core/live/control), eslint, prettier, tsc
make sanitize       # C++ Debug build with AddressSanitizer + UBSan, tests
make ci             # exactly what CI runs
```

`make test` points Python at the freshly built library and sets `ARES_REQUIRE_ENGINE=1`, so the C++/Python contract and equivalence tests fail rather than skip if the library is missing. Working rules: [CONTRIBUTING.md](CONTRIBUTING.md); interfaces between the languages: [docs/contracts](docs/contracts/README.md).

Native Windows (MinGW) still works for development: `cmake -S engine -B engine/build -G "MinGW Makefiles"`, `cmake --build engine/build`, `ctest --test-dir engine/build`, then `uv sync` and `uv run pytest` in `strategy/`. Set `ARES_ENGINE_LIB` if the library is not in `engine/build/`.

**Recording and the data pipeline** (Node ≥ 22; recording reads public market data only, no API keys):

```bash
cd gateway
npm install
npm test                                                    # sync, rotation, mock end-to-end
npm run record -- --venue mainnet --symbol BTCUSDT          # runs until Ctrl+C; writes ../data/raw/BTCUSDT/<UTC date>.ndjson.gz
npm run record -- --venue mock --duration-s 60              # offline mock exchange (the default venue)
# options: --flush-s 60  --checkpoint-s 600  --exit-if-silent-s 300; mock only: --fast --seed N --start-ms MS --drop-steps 400,900
npm run roundtrips -- --venue mock --n 1000 --disconnect-at 500      # M6 check on the mock venue
npm run roundtrips -- --venue testnet --n 1000 --disconnect-at 500   # needs BINANCE_TESTNET_API_KEY / _API_SECRET
npm run execute -- --venue testnet --orders on              # engine link + market data + orders (engine connects to wire.port)
cd ../dashboard && npm install && npm run build && cd ../gateway   # dashboard -> dashboard/dist, served by the live loop

cd ../strategy
python -m ares convert                                      # data/raw -> data/clean/<SYMBOL>/<date>.npz + data/reports/
python -m ares quality                                      # summary table + M1 gate -> data/reports/quality_summary.md
python -m ares fit --from 2026-11-09 --to 2026-12-02        # parameter file v1 -> config/params/<date>_v<N>.json + data/reports/params/
python -m ares backtest --day 2026-11-10                    # C++ backtest of one day -> data/reports/backtest/
python -m ares tune --params config/params/<fitted>.json --from <d> --to <d>      # validation days only
python -m ares validate --params config/params/<tuned>.json --from <d> --to <d>   # test days; freeze + archive on pass
ARES_DASHBOARD_TOKEN=<16+ chars> python -m ares.live.runner --params config/params/<frozen>.json   # live loop; connects to the gateway
#   --shadow <candidate>.json  paper engine alongside   --proposals  write re-fit proposals   --dashboard-port N
#   dashboard and /metrics on http://127.0.0.1:<dashboard.port> (localhost only; tunnel to reach it)
python -m ares.live.soak --hours 48                         # M7 soak: mock gateway + live loop, memory and heartbeats -> data/reports/soak/
```

The live loop sets `OPENBLAS_NUM_THREADS=1` before numpy loads (unless already set): one OpenBLAS thread pool per core added about 700 MB of committed memory and nothing the loop needs. Backtests now replay model-health rows like the live loop, so the golden backtest file was regenerated.

Each recording line is one JSON record: `meta`, `depth`, `trade`, `snapshot` (REST, or the local book at each UTC rotation), `checkpoint` (REST, every 10 minutes, never applied to the book), `gap` and `status` (start, stop, connect, disconnect, watchdog, synced, error). The Python replay re-runs Binance's sync rules from the file alone, accounts for every millisecond as synced or lost (startup, gap, disconnect, stale, stopped), and rebuilds the book at each checkpoint's update id to compare the top 100 levels per side. Deployment: [deploy/README.md](deploy/README.md).

## 24. Risks

- **Fees:** at retail maker fees a BTCUSDT market maker competes with firms paying near zero; profitability may need a better fee tier.
- **Latency:** quoting from Nairobi means more adverse selection than textbook assumptions; the simulator measures it.
- **Model risk:** three regimes and an exponential fill curve are simplifications; weekly refits and out-of-sample gates limit the damage.
- **Operational:** outages, API changes, key leaks — mitigated by the kill switch, small limits, testnet first, IP-restricted trade-only keys.

## 25. References

- M. Avellaneda and S. Stoikov, "High-frequency trading in a limit order book", *Quantitative Finance*, 2008.
- O. Guéant, C.-A. Lehalle and J. Fernandez-Tapia, "Dealing with the inventory risk", 2013.
- R. Cont, A. Kukanov and S. Stoikov, "The price impact of order book events", 2014.
- S. Stoikov, "The micro-price", 2018.
- R. C. Merton, "Option pricing when underlying stock returns are discontinuous", 1976.
- L. R. Rabiner, "A tutorial on hidden Markov models", 1989.
- A. G. Hawkes, "Spectra of some self-exciting and mutually exciting point processes", 1971.
- E. Bacry, I. Mastromatteo and J.-F. Muzy, "Hawkes processes in finance", 2015.
- A. J. McNeil and R. Frey, "Estimation of tail-related risk measures for heteroscedastic financial time series", 2000.
- R. T. Rockafellar and S. Uryasev, "Optimization of conditional value-at-risk", 2000.
- R. P. Adams and D. J. C. MacKay, "Bayesian online changepoint detection", 2007.
- D. R. Cox, "Regression models and life-tables", 1972.
- D. H. Bailey and M. López de Prado, "The deflated Sharpe ratio", 2014.
- D. H. Bailey, J. Borwein, M. López de Prado and Q. J. Zhu, "The probability of backtest overfitting", 2017.
- R. Almgren and N. Chriss, "Optimal execution of portfolio transactions", 2001.
- A. A. Obizhaeva and J. Wang, "Optimal trading strategy and supply/demand dynamics", 2013.
- W. Huang, C.-A. Lehalle and M. Rosenbaum, "Simulating and analyzing order book data: the queue-reactive model", 2015.
- E. S. Page, "Continuous inspection schemes", 1954.
- O. Guéant, "Optimal market making", 2017.
- Binance Spot API documentation — WebSocket streams and order-book sync procedure.

Paper references are cited from memory in the design document; check titles and years before quoting them elsewhere.

*Done by Enock Isaboke — Principal Software Engineer & Solutions Architect.*

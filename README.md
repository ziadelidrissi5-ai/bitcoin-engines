# Bitcoin Engines: double spend and optimal selfish mining

Scientific programming project for the Majeure FinTech: two computation engines for Bitcoin, each usable from a browser.

| | Engine 1: double spend | Engine 2: optimal selfish mining |
|---|---|---|
| Question | Above what payment does a single double spend beat honest mining? | Which mining policy maximises the long-run share of blocks? |
| Method | Algorithm 1 of Grunspan & Pérez-Marco [1] (backward induction + Dinkelbach + horizon doubling) | Algorithm 1 of Sapirshtein, Sompolinsky & Zohar [2] (bisection on ρ + truncated average-reward MDPs, over-paying MDP for the upper bound) |
| Output | critical payment v\* (block rewards), bracket v_n/(1+β) ≤ v\* ≤ v_n, diagnostics | revenue ρ̂, lower/upper bounds, policy for every state, comparison with α and SM1 |

- **Web application:** https://ziadelidrissi5-ai.github.io/bitcoin-engines/
- **Repository:** https://github.com/ziadelidrissi5-ai/bitcoin-engines
- **Report (PDF):** [`report/report.pdf`](report/report.pdf)
- **Contributor:** Ziad El Idrissi
- **Submitted version:** git tag `v1.0` (see the commit id at the top of the report and in every results file)

## How it works

```
engines/            scientific code (pure Python + NumPy/SciPy), no UI dependency
  double_spend.py     engine 1
  selfish_mining.py   engine 2
index.html, web/    static web interface (GitHub Pages)
  worker.js           loads Pyodide and imports *the same* engines/*.py files
  app.js, style.css   forms, validation, charts (Plotly), exports
tests/              pytest suite (domains, terminal conditions, transition sums,
                    admissibility, honest revenue = α, reproduction cases)
experiments/        scripts regenerating every table/figure in results/ and the report
results/            CSV + JSON (with parameters, settings, commit, versions, timings)
  figures/          PNG figures
  web_exports/      files exported from the web app, used for the parity check
report/             report source (Typst) and PDF
```

There is no server. The browser downloads Pyodide (CPython compiled to WebAssembly), NumPy and SciPy from the jsDelivr CDN, then fetches `engines/*.py` from this repository and runs them in a Web Worker. Online and offline results therefore come from the same source code. `experiments/check_web_parity.py` checks this on files exported from the site (results in `results/web_parity.csv`: all fields identical, ρ̂ to the last bit or within one ulp).

## Installation and commands

Python ≥ 3.10. Versions used are pinned in `requirements.txt`.

```bash
git clone https://github.com/ziadelidrissi5-ai/bitcoin-engines.git
cd bitcoin-engines
python -m venv .venv && source .venv/bin/activate      # or: uv venv && source .venv/bin/activate
pip install -r requirements.txt
```

| Task | Command | Time (Apple M1 Pro) |
|---|---|---|
| All tests | `python -m pytest` | ~75 s |
| Fast tests only | `python -m pytest -m "not slow"` | ~15 s |
| Engine 1, one case | `python -m engines.double_spend --q 0.3 --z 3 --delta 1e-6 --B 3.125` | < 0.1 s |
| Engine 2, one case | `python -m engines.selfish_mining --alpha 0.35 --gamma 0.5 --Lmax 40 --eps 1e-5` | ~1 s |
| Engine 1 experiments | `python -m experiments.ds_experiments` | ~1.5 min |
| Engine 2 experiments | `python -m experiments.sm_experiments` | ~10 min |
| Web/local parity | `python -m experiments.check_web_parity` | ~10 s |
| Report PDF | `python report/build.py` | ~2 s |
| Web app locally | `python -m http.server 8000`, then open http://localhost:8000/ | |

### Examples

```python
from engines.double_spend import critical_payment
r = critical_payment(q=0.3, z=3, delta=1e-6, B=3.125)
r.v_n, r.v_lower, r.beta, r.n_final, r.inductions_total, r.status
# (4.980391364954163, 4.980389924..., 2.89e-07, 256, 11, 'complete')

from engines.selfish_mining import optimal_policy
res, model, policy = optimal_policy(alpha=0.35, gamma=0.5, Lmax=40, eps=1e-5)
res.rho_hat, res.lower_bound, res.upper_bound     # (0.43017..., 0.43016..., 0.43027...)
res.policy_rows[:3]                               # [{'a': 0, 'h': 1, 'fork': 'relevant', 'action': 'adopt'}, ...]
```

## Deployment

The site is served by GitHub Pages from the root of the `main` branch (Settings → Pages → Source: *Deploy from a branch*, `main`, `/ (root)`). `.nojekyll` disables Jekyll processing. Any push to `main` redeploys within about a minute. No build step is needed.

## Main results (details in the report)

- **Engine 1:** all 30 entries of Table 1 of [1] are reproduced within their printed rounding (δ = 10⁻¹⁰), including the three required checks: 4.263158, 4.980391, 5.693999. Against 50-digit arithmetic, rounding error at the final horizon is about 2·10⁻¹⁶ relative.
- **Engine 2:** the four ε-OPT values of Table 2 of [2] (γ = 0, T = 95, ε = 10⁻⁵) are reproduced to 5 decimals: 0.33705, 0.37077, 0.42600, 0.48866. Honest mining gives exactly α, and SM1 converges to the Eyal–Sirer closed form as Lmax grows. For γ = 1 the optimum reaches α/(1−α) (Proposition 1 of [2]).

## Known limitations

- **Floating point, not certified.** The truncation bound β of engine 1 holds in exact arithmetic only. Rounding was measured (about 10⁻¹⁶) but is not bounded, so δ below ~10⁻¹² is not meaningful. The web form refuses δ < 10⁻¹⁴.
- **Domain of engine 1.** Tested for 0.01 ≤ q ≤ 0.48 and 1 ≤ z ≤ 10. The final horizon grows like log(1/δ)/(1−2q)², so near q = 1/2 the cost explodes: runs stopped by the time budget or the horizon cap are flagged *incomplete*, with a valid but wider bracket. For very small q and large z, v\* exceeds 10⁸ block rewards; the value is computed correctly but is economically meaningless.
- **Engine 2 truncation.** Results hold for the truncated model of [2] with the bounds shown. The browser accepts Lmax ≤ 80 (about 16 000 states); larger values must be run locally. Near α = 1/2 the gap between the bounds grows (see the Lmax study).
- **Policy uniqueness.** Several states are near-indifferent: tightening ε can change the action in some states without changing ρ̂ beyond 10⁻¹⁴, so the policy map shows *one* optimal policy, not *the* optimal policy.
- **Over-paying reward.** For truncating states with h > a we use a corrected expected meeting point (see report §4.2). The printed formula of [2] remains selectable (`overpay_variant="paper"`).
- **Models.** Both models ignore propagation delays, stale blocks and difficulty adjustment, as in the references.

## References

1. C. Grunspan, R. Pérez-Marco. *Computing the critical payment of a double spend in a few backward inductions.* Zenodo, v2, 24 Nov. 2026. doi:10.5281/zenodo.24507474.
2. A. Sapirshtein, Y. Sompolinsky, A. Zohar. *Optimal Selfish Mining Strategies in Bitcoin.* Financial Cryptography 2016, LNCS 9603, pp. 515–532. arXiv:1507.06183.
3. R. Bar-Zur, I. Eyal, A. Tamar. *Efficient MDP Analysis for Selfish-Mining in Blockchains.* AFT 2020, pp. 113–131. doi:10.1145/3419614.3423264.
4. I. Eyal, E. G. Sirer. *Majority is not enough: Bitcoin mining is vulnerable.* Financial Cryptography 2014 (SM1 closed form used in the tests).
5. GitHub Docs. *What is GitHub Pages?*

## Code reuse and use of AI tools

- No third-party code is copied. The supplementary Python code of [1] (Zenodo) was read after our implementation and used only as a cross-check; our results agree with Table 1 of [1] to all printed digits. The authors' code of [3] was not used.
- Libraries: NumPy, SciPy, pandas, Matplotlib, mpmath, pytest, Typst (Python package), Pyodide, Plotly.js.
- **AI tools:** an AI coding assistant (Claude, Anthropic) helped write the code, tests, web interface and the first draft of the report. Every algorithm was checked against the papers, every number in the report comes from the scripts in `experiments/`, and the reproductions and tests above were run and checked by the author.

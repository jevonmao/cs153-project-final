# PokerLLAMA — Demo Video Script (3–5 minutes)

Target length **~4 minutes**. Screen-record the terminal + the research website.
Keep energy up; lead with the finding, not the build.

---

## 0:00 – 0:30 · Hook & why I built this

> "Superhuman poker AIs exist — Libratus, ReBeL — but they're heavy, bespoke
> search systems. I wanted to know something simpler and more frontier-relevant:
> **can one general 8-billion-parameter LLM just *learn* equilibrium poker by
> supervised fine-tuning from a solver?** And critically — if it aces a
> benchmark, does it actually *play* better?"

Show the title slide / website hero. State the one-person-lab framing.

---

## 0:30 – 1:30 · How the system works

Walk the architecture diagram (README "Approach").

1. **Data engine** — "I forked an open-source Rust CFR solver and paired it with
   the GTO Wizard API to generate hundreds of thousands of *solver-true*
   (situation → optimal action) examples."
   - Show `solver/` and run the preflop tool live:
     ```bash
     python -c "from gto_lookup.preflop import PreflopGto; \
     print(PreflopGto().lookup_spot('AhKh','SB_FIRST_ACTION').to_tool_json())"
     ```
2. **Fine-tune** — "I LoRA-fine-tuned Llama-3.1-8B on that corpus on an H100
   cluster." Show `scripts/train_*.sbatch` and `configs/`.
3. **Evaluate two ways** — offline action accuracy, and live self-play bb/100.

---

## 1:30 – 2:45 · The result — and the twist

Run the offline benchmark **live on camera** (it's fast and dependency-free):

```bash
python eval/gto_dataset_eval_analyze.py
```

> "Offline, the fine-tuned model is dominant — **90.6% action accuracy vs 27.7%**
> for base Llama and 71% for GPT-4.1. McNemar tests, p < 10⁻⁹⁹. By every standard
> benchmark metric, this looks like a huge win."

Pause. Then the twist (show the website's results/diagnostics sections):

> "But in **live heads-up self-play, the same model loses** — to the very
> baselines it beat. That gap is the actual research contribution."

---

## 2:45 – 3:40 · Why — the diagnosis

> "Five diagnostics point to one cause. The solver target is a *mixed strategy* —
> a probability distribution over actions. Greedy decoding collapses that to its
> **single expected action**. That's approximately Nash against a balanced
> opponent, but it's exploitable against anyone who deviates. And the kicker:
> two intuitive fixes — chain-of-thought, and an explicit preflop chart — both
> made live play *worse*, which rules them out and isolates the real failure."

Emphasize honesty: "I'm reporting a negative result because it's the truth and
it's the interesting part."

---

## 3:40 – 4:15 · Use cases, impact, what's next

- **Use cases / impact:** a reusable solver-distillation data engine; a cautionary,
  quantified case study that **benchmark accuracy ≠ playing strength** for
  decision-making LLMs — directly relevant to any agent trained on expert labels.
- **What I'd add:** train against the *full* mixed strategy instead of its mean;
  add a small inference-time re-solve (DeepStack-style) to test if a little
  test-time search restores live strength; continuous bet sizing in the simulator.

Close on the repo + website link.

---

### Recording checklist
- [ ] Terminal font large enough to read.
- [ ] Run `python tests/smoke_test.py` once before recording (warm caches).
- [ ] Have the website open in a second tab for the results/diagnostics visuals.
- [ ] Keep total under 5:00.

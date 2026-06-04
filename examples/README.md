# Examples

Small, illustrative input/output samples. Nothing here requires a GPU.

## `example_predictions.jsonl`

Four real records (one per street) from the fine-tuned model's evaluation run
on the held-out GTO Wizard test set. Each line shows the exact I/O contract of
the model:

| Field | Meaning |
|-------|---------|
| `street` | preflop / flop / turn / river |
| `position` | hero seat (SB / BB) |
| `gold_raw` | GTO Wizard's solver-true action, in the `<action>…</action>` tag format |
| `gold_type`, `gold_amount` | parsed gold action / bet size (chips) |
| `generated` | the model's raw generation |
| `pred_type`, `pred_amount` | parsed prediction |
| `type_correct`, `dir_correct` | whether the action type / direction matched gold |

This is the unit of supervision and of evaluation throughout the project: the
model sees a natural-language hand narrative and must emit `<action>…</action>`,
which is scored against the solver's mixed-strategy top action.

## Reproduce the full scoring

```bash
python eval/gto_dataset_eval_analyze.py          # re-scores all eval/results/*.jsonl
```

## Preflop GTO tool (no model needed)

```bash
python -c "from gto_lookup.preflop import PreflopGto; \
print(PreflopGto().lookup_spot('AhKh','SB_FIRST_ACTION').to_tool_json())"
# -> {'recommended_action': 'raise', 'raise_to_chips': 225,
#     'frequencies': {'raise': 0.757, 'call': 0.243}, ...}
```

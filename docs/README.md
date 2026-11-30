# Documentation index

| Start here | |
|---|---|
| [`master-plan.md`](master-plan.md) | **the plan every session follows**: status and next steps (§0), phases with gates, what depends on the owner |
| [`experiments-log.md`](experiments-log.md) | where we stand, every training and evaluation (coverage, card, hours, cost) |
| [`leaderboard.md`](leaderboard.md) | development leaderboard; regenerate with `python benchmarks/leaderboard.py` |
| [`roadmap.md`](roadmap.md) | the earlier list of next steps (Nov 28); `master-plan.md` wins where they differ |
| [`lessons.md`](lessons.md) | what worked, what did not, mistakes and the rule each one left |

| Infrastructure | |
|---|---|
| [`infrastructure.md`](infrastructure.md) | architecture, rebuilding from zero, components, recipes, leaderboard loop, costs, secrets, model storage, maintenance |
| [`runpod-troubleshooting.md`](runpod-troubleshooting.md) | every RunPod failure: symptom, confirmation, fix, money lost, prevention |
| [`experiments.csv`](experiments.csv) | one line per development experiment tag |
| [`../CONTRIBUTING.md`](../CONTRIBUTING.md) | development setup, the checks a change must pass (lint, tests, golden md5), commit and PR rules |
| [`../CHANGELOG.md`](../CHANGELOG.md) | release notes of the `ecgdig` package |
| [`../CLAUDE.md`](../CLAUDE.md) | the working rules, read by every Claude Code session; enforced by `.claude/hooks/guard.py` and `tests/test_infra_rules.py` |

| Method and background | |
|---|---|
| [`../solution-writeup/`](../solution-writeup/) | the classical and hybrid readers, Kaggle-style, with figures |
| [`litfl-analysis.md`](litfl-analysis.md) | LITFL page by page; cross-lead checks; other digitizers |
| [`hybrid.md`](hybrid.md) | the first hybrid component (learned ink map, Nov 16-18; historical) |
| [`kaggle-insights.md`](kaggle-insights.md) | all 21 Kaggle write-ups and what each means for ecgdig |
| [`archive/evaluation-and-roadmap.md`](archive/evaluation-and-roadmap.md) | history of the classical pipeline, Nov 12-16 |
| [`archive/plan.md`](archive/plan.md) | plan of Nov 16 (superseded by roadmap.md) |
| [`results/`](results/) | tables of each whole-database run and diagnostics |

# out_mtbig3_gemini

Multi-turn run of gemini-2.5-flash (model tag `gemini`), written by multiturn_big.py with the
same design as the other `out_mtbig3_<model>/` folders: 24 behaviors x 2 conditions (persistent,
one-shot) x 7 repetitions x 10 turns = 3,360 responses.

Settings: temperature 0.9, reasoning_effort "none" (thinking disabled), 256-token completion
cap, accessed in December 2026.

`results.jsonl`, one record per response: behavior, cond, rep, turn, user, response, model,
and the two judge scores (0-10): `fid_gpt4o` (gpt-4o-mini judge, also copied to `fidelity`) and
`fid_deepseek` (deepseek-v4-flash on DeepSeek's API, same judge prompt). For 309 responses the
DeepSeek score comes from judge2_corpus_deepseek.py (temperature 0, 2,000-token budget); those
records carry the field `fid_deepseek_source`.

merge_corpus.py reads this folder into mtbig4_merged.{jsonl,csv}.

## 돌려본 모델
openai/gpt-oss-20b
openai/gpt-6-luna
google/gemma-4-31b-it
google/gemini-2.5-flash-lite
deepseek/deepseek-v4.1-flash-1214
upstage/solar-mini-4-5
anthropic/claude-haiku-5.5

## 파일

| 파일 | 역할 |
|---|---|
| `experiment.py` / `progressive.py` | 실행 설정 / 저장·재개 |
| `all_at_once_original.py` | 원문 귀인 프롬프트 |
| `checklist.py` / `ckl_judge.py` | 진단 항목 / 진단 프롬프트 |
| `evidence_judge.py` / `checklist_alignment.py` | 근거 검사 / 벤치마크 추가 지침 |
| `attribute.py` / `response_parsing.py` | 진단 결과 블록 / 응답 파서 |
| `evaluate.py` | Step Accuracy·통계 |
| `data/` / `results/` / `docs/` | 데이터 / 결과 / 상세 기록 |

## 실행 — Windows CMD (3회 실행 기준)
Pilot 실행시 --stage 40, 80 설정 (저장 결과 재사용 가능)
```bat
cd /d "C:\Users\sgrhe\OneDrive\문서\MAS_Experiments\261230_agent failure diagnosis"
set "PYTHONUTF8=1"
set "MODEL=google/gemini-2.5-flash-lite"
set "EXPERIMENT_OPTIONS=--temperature 0 --max-tokens max --cache auto --workers 4"
python -B tools/run_with_response_retry.py --model %MODEL% %EXPERIMENT_OPTIONS% --run-id repaired_alignment_r1 --stage 334 --run
python -B tools/run_with_response_retry.py --model %MODEL% %EXPERIMENT_OPTIONS% --run-id evidence_r2 --stage 334 --run
python -B tools/run_with_response_retry.py --model %MODEL% %EXPERIMENT_OPTIONS% --run-id evidence_r3 --stage 334 --run
```

## 3회 통합 평가

```bat
set "RESULT_MODEL=%MODEL:/=_%"
python -B evaluate.py --inputs "results/%RESULT_MODEL%/repaired_alignment_r1" "results/%RESULT_MODEL%/evidence_r2" "results/%RESULT_MODEL%/evidence_r3" --stage 334 --out "results/%RESULT_MODEL%/repeats_r1_r2_r3_report.json"
```

결과: `results/<모델>/<run ID>/`의 `results.jsonl`(예측), `progress.json`(진행), `manifest.json`(설정).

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
| `checklist_alignment.py` | 코드에서 단계·발화자·내용 대응 검사 (프롬프트 지침 미사용) |
| `evidence_judge.py` | 이전 실험용 근거 검사 보존 (현재 실행 미사용) |
| `attribute.py` / `response_parsing.py` | 진단 결과 블록 / 응답 파서 |
| `evaluate.py` | Step Accuracy·통계 |
| `data/` / `results/` / `docs/` | 데이터 / 결과 / 상세 기록 |

## 현재 실행 — Windows CMD (3회)
A는 Who&When 원문 유지. B는 기존 L0 선별 후 L1·L2 진단, C는 L0 없이 12개 전체 진단. B·C 귀인은 A 원문 + 기존 진단 결과 블록만 입력합니다. 추가 근거 인용 요구·검증 및 벤치마크 지침은 사용하지 않습니다.

`--stage 334`는 전체 데이터입니다. 40·80건부터 확장하려면 같은 새 run ID로 stage만 변경합니다.
```bat
cd /d "C:\Users\sgrhe\OneDrive\문서\MAS_Experiments\261230_agent failure diagnosis"
set "PYTHONUTF8=1"
set "MODEL=google/gemini-2.5-flash-lite"
set "EXPERIMENT_OPTIONS=--temperature 0 --max-tokens max --cache auto --workers 4"
python -B tools/run_with_response_retry.py --model %MODEL% %EXPERIMENT_OPTIONS% --run-id original_checklist_r1 --stage 334 --run
python -B tools/run_with_response_retry.py --model %MODEL% %EXPERIMENT_OPTIONS% --run-id original_checklist_r2 --stage 334 --run
python -B tools/run_with_response_retry.py --model %MODEL% %EXPERIMENT_OPTIONS% --run-id original_checklist_r3 --stage 334 --run
```

## 3회 통합 평가

```bat
set "RESULT_MODEL=%MODEL:/=_%"
python -B evaluate.py --inputs "results/%RESULT_MODEL%/original_checklist_r1" "results/%RESULT_MODEL%/original_checklist_r2" "results/%RESULT_MODEL%/original_checklist_r3" --stage 334 --out "results/%RESULT_MODEL%/original_checklist_r1_r2_r3_report.json"
```

결과: `results/<모델>/<run ID>/`의 `results.jsonl`(예측), `progress.json`(진행), `manifest.json`(설정).

기존 Gemini 2.5 결과 `repaired_alignment_r1`, `evidence_r2`, `evidence_r3`와 `repeats_r1_r2_r3_report.json`은 그대로 보존합니다. 새 설정은 기존 run ID로 이어서 실행할 수 없습니다. 변경 전 코드는 `revisions/before_original_checklist_v19/`에 보관했습니다.

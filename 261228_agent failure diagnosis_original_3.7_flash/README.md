# 선별된 L1·L2 결과만 전달하는 세 조건 실험

현재 protocol: `2026-12-30-v11-selected-findings-only`.

이번 설계 변경은 **Proposed의 최종 귀인에서 L0 결과를 제외**하는 것이다. L0 판정과 L0 기반 선별은 그대로 유지한다. 두 체크리스트 조건 모두 L1·L2 결과만 동일한 문장형 형식으로 전달한다.

초기 3.7 Flash 결과와 같은 커밋 `5857e6377c52179399630b5fb1f25257c00c86f3`의 common.py, checklist.py, ckl_judge.py, attribute.py를 원문 그대로 사용한다. 기존 원본 함수가 지원하는 L1/L2 전달 옵션을 사용하며 지시문 문구를 재작성하지 않는다.

## CMD 실행 설정
openai/gpt-oss-20b
openai/gpt-6-luna
google/gemma-4-31b-it
```bat
cd /d "C:\Users\sgrhe\OneDrive\문서\MAS_Experiments\261228_agent failure diagnosis_original_3.7_flash"
set "PYTHONUTF8=1"
set "MODEL=google/gemma-4-31b-it"
set "RESULT_MODEL=google_gemma-4-31b-it"
set "EXPERIMENT_OPTIONS=--temperature 0 --max-tokens max --cache auto --workers 4"
```

python -B tools/run_with_response_retry.py --model %MODEL% %EXPERIMENT_OPTIONS% --run-id r1 --stage 40 --run

API 키와 기본 모델 설정은 .env에 복사되어 있다. 다른 모델을 사용하면 MODEL과 RESULT_MODEL을 함께 바꾼다. RESULT_MODEL은 모델 ID의 /를 _로 바꾼 값이다.

## 본 실험 3회

각 명령을 따로 실행한다. 각 회차는 원본 정답을 보존한 334건 × 세 조건이며 API 비용이 발생한다.

```bat
python -B tools/run_with_response_retry.py --model %MODEL% %EXPERIMENT_OPTIONS% --run-id l1_l2_only_r1 --run
python -B tools/run_with_response_retry.py --model %MODEL% %EXPERIMENT_OPTIONS% --run-id l1_l2_only_r2 --run
python -B tools/run_with_response_retry.py --model %MODEL% %EXPERIMENT_OPTIONS% --run-id l1_l2_only_r3 --run
```

| 조건 | 원본 엔진을 사용하는 실행 과정 |
|---|---|
| All-at-Once | 제한된 전체 로그 → 기존 귀인 지시문 |
| Proposed (All-at-Once) | L0로 선별 → 선별된 기존 L1·L2 별도 진단 → **L1·L2 결과만** 귀인에 전달 |
| All 12 Diagnostic Items (All-at-Once) | L0 없이 기존 L1 3항목 전체 → 기존 L2 9항목 전체 → L0 없이 기존 문장형 결과 블록으로 귀인 |

결과 파일의 `l0`는 선별 과정 감사용으로 계속 저장한다. 최종 입력 포함 여부는 `ckl_opts.layers`, `findings_layers` 및 `audit`의 실제 요청 본문으로 확인한다. 두 조건 모두 최종 전달 계층은 L1/L2다.

논문에서 두 오류 계층을 통합해 설명하더라도 실행 코드의 L1/L2 ID·질문·별도 호출은 초기 방식 그대로 둔다. 충족 항목이 없으면 해당 계층 호출을 생략하는 기존 Proposed 규칙도 유지한다. Step-by-Step은 실행하지 않는다.

초기 기본값대로 데이터 4건을 병렬 처리한다. 한 로그 안의 판정 호출은 순서대로 수행한다. 기존처럼 진단 결과를 먼저 저장한 뒤 귀인에 사용한다.

입력 제한은 단계 6,000자·관찰 2,000자·과제 6,000자·전체 약 300,000자다. 필드 앞 70%·뒤 30%, 전체 단계 앞 60%·뒤 40%와 생략 표시를 그대로 사용한다. 출력 예산 계산·요청 라우팅·캐시·재시도·JSON 파싱도 원본 common.py를 사용한다.

원본 엔진 파일의 해시가 다르면 실행 전에 중단한다. 과거 실제 서버 모델 상태·제공자·CLI 인자 전체는 당시 기록에 없으므로 과거 응답 자체의 재현을 보장하지 않는다.

## 평가

```bat
python -B evaluate.py --inputs "results/%RESULT_MODEL%/l1_l2_only_r1" "results/%RESULT_MODEL%/l1_l2_only_r2" "results/%RESULT_MODEL%/l1_l2_only_r3" --out "results/report_l1_l2_only_%RESULT_MODEL%.json"
```

정확도는 **정확한 단계 번호 일치(Step Accuracy)만** 채점한다. 에이전트·모듈·진단 오류는 맞은 단계 점수를 깎지 않는다. 단계 누락·비정수·오답은 0점이다. 같은 단계 점수로 반복 안정성·쌍별 McNemar·Holm 보정·bootstrap 신뢰구간·세 조건 Cochran’s Q를 계산한다. 비용·호출 수·오류는 별도 기록이다. 반복 task/중복에 대한 task 단위 cluster 추론은 구현하지 않았다.

단계 정확도 분모는 사용자 확정대로 334건이다. 범위 밖 원본 정답 1건도 보존하고 오답으로 포함한다. ALFWorld 100, GAIA 50, Hand-Crafted 58, Algorithm-Generated 126만 입력한다.

진단 오류와 최종 귀인 오류는 따로 기록한다. 초기 방식처럼 진단 오류만으로 유효한 최종 귀인 예측을 오답 처리하지 않는다. 보고서의 diagnostic_error_traces는 별도 확인한다.

## 저장·재개

results/<모델 폴더>/<l1_l2_only_r1 또는 l1_l2_only_r2 또는 l1_l2_only_r3>/에 manifest.json, results.jsonl을 저장한다. baseline.jsonl, proposed.jsonl, all_items.jsonl은 조건별 귀인 원본이며, *_diagnostics.jsonl은 진단 원본이다.

Ctrl+C 후 같은 명령으로 재실행하면 저장된 정상 결과를 건너뛴다. 오류가 있는 결과는 초기 재개 규칙대로 다시 수행한다. 데이터·코드·설정을 변경해 같은 run ID를 이어 붙이지 않는다. 같은 run ID를 동시에 실행하지 않는다.

기존 r1/r2/r3 결과는 변경하지 않는다. 이번 설계는 새 l1_l2_only_r1/r2/r3에 처음부터 실행하며, 기존 실행과 이어 붙이지 않는다. 실행기 역시 다른 protocol·코드 해시의 기존 run ID는 거절한다.

## API JSON 응답 오류 후 재개

`Expecting value: line ...` 오류가 완료 응답의 JSON 디코딩에서 발생하면 위 재개용 실행기를 사용한다. 기존 실행 명령에서 experiment.py만 tools/run_with_response_retry.py로 바꾸고 모델·옵션·run ID는 유지한다.

재개용 실행기는 원본 엔진 파일을 수정하지 않는다. 완료 API 응답의 JSONDecodeError에 한해 동일한 요청 본문으로 최대 6회 시도한다. 한도를 넘으면 해당 호출을 오류로 기록하고 전체 실행이 이 예외로 종료되지 않게 한다. 인증·잔액 등 기존 치명적 오류는 원래대로 중단한다.

같은 설계·코드로 실행한 run의 manifest·저장 결과·실험 fingerprint를 그대로 사용한다. 이번 설계 변경 이전의 r1/r2/r3를 재개하는 용도로 사용하지 않는다. 완료 결과를 건너뛰며 미저장·오류 항목은 기존 재개 규칙대로 처리한다. 추가된 통신 복구 도구의 해시·재시도·복구 내역은 실행 폴더의 response_retry_events.jsonl에 별도로 기록한다.

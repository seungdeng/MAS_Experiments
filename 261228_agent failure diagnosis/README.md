# 실패 귀인 본 실험 — 2026-12-28

Windows **CMD(명령 프롬프트)** 기준이다. Python 표준 라이브러리만 사용한다.
기본 모델: **Gemini 3.7 Flash (`google/gemini-3.7-flash`)**.

## 1. 실행 설정
deepseek/deepseek-v4.1-flash-1214
anthropic/claude-haiku-5.5
openai/gpt-6-luna
```bat
cd /d "C:\Users\sgrhe\OneDrive\문서\MAS_Experiments\261228_agent failure diagnosis"
set "PYTHONUTF8=1"
set "MODEL=deepseek/deepseek-v4.1-flash-1214"
set "RESULT_MODEL=deepseek_deepseek-v4.1-flash-1214"
set "EXPERIMENT_OPTIONS=--temperature 0 --max-tokens max"
if not exist .env copy .env.example .env
notepad .env
```

`.env`에 `OPENROUTER_API_KEY`를 입력하고 저장한다. 이미 입력되어 있으면 그대로 사용한다.
다른 모델은 `MODEL`과 `RESULT_MODEL`을 함께 바꾼다. 결과 폴더명은 모델 ID의 `/`를 `_`로 바꾼 값이다.
여러 모델을 비교할 때는 모든 모델이 지원하는 동일한 `--context-budget`을 `EXPERIMENT_OPTIONS`에 추가한다.
출력 한도는 `--max-tokens max`로 모델 metadata의 최대 출력 토큰 수를 사용한다. 옵션을 생략해도 동일하다.
실행 시 실제 한도를 콘솔과 manifest에 기록한다. 최대 출력 정보가 없으면 임의 숫자로 대체하지 않고 중단한다.
입력과 출력을 합친 컨텍스트 한도는 별도로 적용되며, 출력 최댓값을 예약한 만큼 입력에 쓸 수 있는 공간은 줄어든다.
새 CMD 창에서는 위 변수를 다시 설정한다.

## 2. 본 실험 3회 실행

제안 방법의 시스템 메시지·L0 질문 지시·오류 판정 지시·최종 귀인 지시·문장형 결과 전달 블록은 초기 3.7 Flash 코드 원문을 사용한다.
승인된 변경은 기존 L1/L2를 통합 L1 12항목으로 묶고 해당 ID를 대응하는 것이다. L0 프롬프트의 질문 순서·ID·true/false 지시는 원본과 같다.
실행 시작 시 초기 원문에서 만든 해시로 프롬프트 일치를 검사하며, 다르면 호출 전에 중단한다.
기존 재작성 프롬프트 결과와 섞지 않도록 새 run ID original_prompt_r1/r2/r3로 처음부터 실행한다.


현재 실험은 **All-at-Once 세 조건만** 실행한다. 기본·Proposed·전체 12항목 모두 Step-by-Step을 제외했다.
기존 결과를 재사용하지 않고 새 run ID로 처음부터 실행한다.

아래 명령을 하나씩 실행한다. **각 명령은 334건 × 세 조건 전체를 실행하며 API 비용이 발생한다.**

```bat
python -B experiment.py --model %MODEL% %EXPERIMENT_OPTIONS% --run-id original_prompt_r1 --run
python -B experiment.py --model %MODEL% %EXPERIMENT_OPTIONS% --run-id original_prompt_r2 --run
python -B experiment.py --model %MODEL% %EXPERIMENT_OPTIONS% --run-id original_prompt_r3 --run
```

| 데이터셋 | 건수 |
|---|---:|
| AgentErrorBench ALFWorld | 100 |
| AgentErrorBench GAIA | 50 |
| Who&When Hand-Crafted | 58 |
| Who&When Algorithm-Generated | 126 |
| 합계 | 334 |

| 실행 조건 | 처리 과정 |
|---|---|
| All-at-Once | 전체 로그 → 오류 귀인 |
| Proposed (All-at-Once) | 전체 로그 → L0 → 선별한 L1 진단 → 오류 귀인 |
| All 12 Diagnostic Items (All-at-Once) | 전체 로그 → L1 12개 진단 → 오류 귀인 (L0 없음) |

Proposed의 최종 귀인에는 L0와 판단 가능한 L1 결과를 제공한다.
All 12 Diagnostic Items는 L0를 호출·선별·입력하지 않고 L1 12개를 진단한 뒤 판단 가능한 L1 결과만 귀인에 제공한다.

원본 정답은 보존한다. 단계 정확도는 **334건 모두를 분모**로 하며, 원본 정답 단계가 로그 범위를 벗어난 1건은 오답 처리한다.
3.7 Flash 초기 결과가 저장된 커밋 `5857e63`의 입력 제한 함수를 원문 그대로 사용한다.

| 대상 | 초기 입력 제한 | 초과 시 보존 방식 |
|---|---:|---|
| 단계 본문 | 6,000자 | 앞 70%·뒤 30% |
| 관찰 | 2,000자 | 앞 70%·뒤 30% |
| 과제 | 6,000자 | 앞 70%·뒤 30% |
| 전체 로그 | 약 300,000자 | 단계 단위 앞 60%·뒤 40% |

생략 표시는 초기 코드와 같으며, 표시 길이 때문에 제한값을 조금 넘을 수 있다.
동일하게 제한된 로그를 세 조건의 모든 진단·귀인 호출에 제공한다. 컨텍스트가 여전히 부족하면 현재 방식의 추가 앞 70%·뒤 30% 절단을 적용하고 별도로 기록한다.
원본 데이터·정답은 자르지 않는다. 입력을 만들 때만 제한한다. 결과에는 원본/제한 후/최종 글자 수와 절단 여부를 저장한다.
출력 한도는 초기 코드의 기본 설정과 같이 모델 최대이며 입력 글자 수 제한과 별개다.
복원 근거: [초기 Gemini 입력 설정](docs/initial_gemini_settings.md).

## 3. 결과 평가

```bat
python -B evaluate.py --inputs "results/%RESULT_MODEL%/original_prompt_r1" "results/%RESULT_MODEL%/original_prompt_r2" "results/%RESULT_MODEL%/original_prompt_r3" --out "results/report_original_prompt_%RESULT_MODEL%.json"
```

정확도는 Step Accuracy만 채점한다. 예측 단계 번호가 원본 정답과 일치하면 정답이며 에이전트·모듈·진단 오류는 단계 점수를 깎지 않는다. 누락·잘못된 단계 번호는 오답이다. 같은 단계 점수로 McNemar·Holm 보정·bootstrap 신뢰구간·Cochran’s Q와 반복 안정성을 계산한다. 비용·호출 수·오류는 별도 기록이다.
반복 통합은 같은 로그의 세 반복을 묶어 처리한다. 반복 task·중복 궤적을 고려한 task 단위 cluster 검정은 아직 구현하지 않았다.
여러 모델을 함께 평가하려면 각 모델의 original_prompt_r1, original_prompt_r2, original_prompt_r3 폴더를 `--inputs`에 추가한다. 데이터·코드·온도·예산·공통 로그 설정을 맞춘다.

## 결과 저장과 재개

```text
results/google_gemini-3.7-flash/
  original_prompt_r1/manifest.json, results.jsonl
  original_prompt_r2/manifest.json, results.jsonl
  original_prompt_r3/manifest.json, results.jsonl
results/report_original_prompt_google_gemini-3.7-flash.json
```

중단 후 **같은 명령**으로 재실행하면 완료 궤적을 건너뛴다. 미완료·오류 조건만 다시 실행하며 완료된 조건은 건너뛴다.
한 궤적의 결과가 저장되기 전에 중단하면 그 궤적의 미저장 호출은 다시 수행된다. 같은 모델·run ID로 동시에 실행하지 않는다.
코드·설정·데이터가 바뀌면 새 run ID를 사용한다.
콘솔에 조건별 시작·종료가 표시되며, `results.jsonl`의 오류도 확인한다. `manifest.json`에는 실행 설정과 코드·데이터 hash가 기록된다.

Proposed와 All 12 Diagnostic Items의 비교는 L0 기반 선별과 L0 결과 제공을 포함한 전체 절차의 비교다. 순수 선별 효과만 분리한 비교로 해석하지 않는다.

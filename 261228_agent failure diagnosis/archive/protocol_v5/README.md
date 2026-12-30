# AFD 리비전 실험 — 2026-12-27

투고 원고와 대응방안에 맞춘 독립 실험 폴더다. 기존 `260920_agent failure diagnosis`와 문서 원본은 수정하지 않았다.
Python 표준 라이브러리만 사용한다. 실행은 `experiment.py`, 평가는 `evaluate.py`다.
변경 전 코드는 `archive/protocol_v1/`에 보관했다. 현재 protocol은 `2026-12-27-v5-original-gold`이며 기본 데이터는 원본 정답 보존본 `source-gold-original-v1`이다. v2도 `archive/protocol_v2/`에 보관했다.

## 정답 보존 정책 — 사용자 지시

**원본 라벨을 그대로 따른다. 임의 재판정·수정·동일 궤적 라벨 통일을 하지 않는다.**
제가 적용했던 두 건의 로컬 재라벨링은 철회했다. 관련 파일은 archive/rejected_gold_r1/에 보관했고, 적용 도구는 비활성화했다.

- 원본 native 정답: data/source_gold.jsonl 및 data/labels_original/.
- 실험의 gold: 원본 값을 표현 변환만 한다. AEB 단계 1-based→0-based, planning→plan 별칭.
- 범위 초과 정답도 원본 숫자를 보존한다. GAIA GPT-4o 003의 원본 3은 정규화 2로 저장하며 null/0으로 바꾸지 않는다.
- 해당 라벨이 실제 로그 범위 밖이라는 사실은 data/label_validation.json에 별도 기록한다.
- ALFWorld 008은 원본대로 2단계/reflection/outcome_misinterpretation이다. 007과의 충돌도 그대로 보존한다.
- 실행 시 334건의 gold가 원본 스냅샷과 일치하는지 강제 검증한다. 달라지면 유료 호출 전에 중단한다.
- 평가 가능 여부는 정답 내용과 구분한다. 입력은 334건이며 범위 내 단계 정답은 333건이다. 기존 평가 코드는 평가 불가 1건을 단계 지표 분모에서 제외한다.
- 원본 중복·책임자 불일치 등 감사 결과는 참고 정보일 뿐 정답 변경이나 표본 자동 삭제에 사용하지 않는다.

[원본 정답 정책](docs/original_gold_policy.md), [감사 기록](docs/label_audit/review_summary.md), [수동 검토표](docs/label_audit/manual_review_all.csv).

## 데이터와 항목

| 벤치마크 | 하위 집합 | 입력 건수 | 단계 평가 건수 |
|---|---|---:|---:|
| AEB | ALFWorld | 100 | 100 |
| AEB | GAIA | 50 | 49 |
| Who&When | Hand-Crafted (`HC`) | 58 | 58 |
| Who&When | Algorithm-Generated (`AG`) | 126 | 126 |
| 합계 | | 334 | 333 |

`data/traces.jsonl`은 기존 정규화 데이터에서 선택한 334건을 수정 없이 보존한 스냅샷이다. 실행 시 checksum과 구성 건수를 검증한다.
WebShop/TRAIL/AgentRx는 포함하지 않는다. `--subset`, `--sample`은 이 범위 안에서만 선택한다.
원본 라벨 자체는 보존한다. GAIA 1건은 원본 단계가 실제 로그 범위를 벗어나며, 숫자를 지우지 않고 평가 불가로 구분한다.
기존 260920 폴더와 원본 파일은 변경하지 않았다. 임의 재라벨링 정답은 활성 데이터에 남기지 않았다.

L0는 원고 표 2의 순서(모듈별 출력, 행동 결과, 단계 경계, 원시 도구 응답, 과제 명세, 시스템 정보)로 번호를 맞췄다.
L1은 원고 표 1의 `L1-01`~`L1-12`를 사용한다. 표 3의 의존 관계를 그대로 적용한다.
기존 코드와의 의미는 같으며 번호만 재배치했다. `checklist.py`의 LEGACY_IDS/LEGACY_L0_IDS에 이전 번호 대응표가 있다.

## 비교 조건과 해석

| 논문 조건 | CLI 이름 | 처리 |
|---|---|---|
| A: All-at-Once | `aao` | 전체 로그로 한 번에 귀인 |
| B: Proposed | `proposed` | L0 확인 → 요구 정보가 충족된 L1만 오류 판정 → 별도 귀인 |
| C: 전체 L1 | `all12` | 동일 L0 확인 → L1 12개 전체 오류 판정 → 별도 귀인 |
| 추가 baseline: SBS | `sbs` | 해당 단계까지의 누적 로그로 최신 행동 검사, 첫 오류에서 종료 |

첫 번째 ablation 설계인 **전체 12개 판정 후 별도 귀인**을 채택했다. 한 번에 판정과 귀인을 끝내는 조건과 혼용하지 않는다.
B와 C는 궤적/반복별 L0 응답을 공유하고 동일한 오류 판정 문구와 최종 귀인 골격을 사용한다.
둘 다 오류 판정에서 null을 허용하고 귀인에는 L0 및 판단 가능한 L1 결과(오류 있음/없음)를 제공한다. INDETERMINATE는 생략한다.
이 L0 최종 입력은 앞선 대화에서 확인한 설정을 유지한 것이며, 원고 3.5절/4.2절에도 명시해야 한다.
C에서는 요구 L0 미충족이라는 이유만으로 질문을 사전 제외하거나 모델 응답을 덮어쓰지 않는다.
why는 15단어 이내로 요청하고 귀인에 전달하는 근거는 항목당 160자로 동일 제한한다. 원문 응답은 audit에 보관한다.

통계 비교는 다음 다섯 개다. 결과의 delta는 왼쪽 조건 정확도에서 오른쪽 조건 정확도를 뺀 값이다.

- `all12-aao`: C−A, 체크리스트 진단 지원을 추가한 효과. C에는 L0 정보도 있으므로 Phase 2만의 순수 효과라고 단정하지 않는다.
- `proposed-all12`: B−C, L0에 따른 사전 항목 선별 효과. 질문 수와 전달되는 진단 결과가 함께 변한다.
- `proposed-aao`: B−A, 제안 방법 전체 효과.
- `sbs-aao`: SBS−A, 기존 방식 간 비교.
- `proposed-sbs`: B−SBS, 순차 baseline 대비 제안 방법 효과.

## 커버리지의 정의

- `diagnostic_coverage`: 원고 Phase 1. 요구 L0가 모두 확인된 L1 개수 / 12. 오류 판정 응답에 의해 바뀌지 않는다.
- `assessable_fraction`: Phase 2 결과. ERROR 또는 NO_ERROR로 실제 판정된 L1 개수 / 12. null이나 응답 실패가 있으면 낮아질 수 있다.

두 값을 같은 지표로 취급하지 않는다. 동일 L0를 공유하므로 B와 C의 diagnostic_coverage는 같다.
정보 존재는 진단의 정답을 보장하지 않는다. 사람 라벨 없이 커버리지의 precision/recall을 주장하지 않는다.

## 원본 Step-by-Step와 로그 공정성

SBS는 GitHub `Automated_FA/Lib/utils.py`의 **원본 step_by_step 함수를 수정하지 않고 실행**한다.
커밋: `1bcbbd96ba563400cededae6189833b8ea59dcae`.
원본 전체 파일과 MIT 라이선스는 `vendor/whowhen/`에 보관했다. 체크섬과 출처는 SOURCE.json에 기록한다.
의존 SDK/CLI는 실행하지 않고 원본 함수 AST만 로드한 뒤, 데이터 읽기와 API 연결 콜백을 주입한다.
전용 system 메시지, user 프롬프트, `Step N - agent: content` 누적 형식, Yes/No 응답 형식, 0-based 번호, 파싱/종료 조건을 그대로 유지한다.
원본의 문구와 `(Step {idx})` 리터럴도 수정하지 않는다. 임의 JSON 스키마·모듈 질문·문자열 래퍼·공통 system 프롬프트를 덧붙이지 않는다.
원본대로 첫 `1. yes`에서 종료하며 `1. no`는 계속, 비정형 응답도 경고 후 계속한다. 빈 응답/API 오류는 해당 로그 처리를 중단한다.
최종 Yes가 없으면 abstain이며 단계 평가에서 오답이다. 원문 출력과 처리 로그를 보관한다.

Who&When은 정답을 제거한 원본 question/history 184건을 별도 스냅샷으로 보존했다.
Hand-Crafted는 role, Algorithm-Generated는 name 필드를 원본과 동일하게 사용한다.
원본 프롬프트에는 과제 답을 넣는 칸이 있다. 이번 연구는 **without-ground-truth 조건**이므로 그 값은 빈 문자열이다.
과제 정답과 오류 단계/책임자 gold는 서로 다른 정보이며, 둘 다 이 입력 스냅샷에 넣지 않는다.
AEB는 원본 코드가 지원하는 벤치마크가 아니므로, 정규화 단계→history(name/content), task_spec→question 형식으로만 연결한다.
AEB observation은 해당 단계 content에 이어 붙인다. 프롬프트와 절차는 그대로 쓰고 **모듈 예측 질문은 추가하지 않는다**.
따라서 SBS의 AEB module/joint 지표는 평가 불가이며 분모 0으로 표시한다. 단계 지표는 정상 평가한다.
이는 원본 코드의 절차/프롬프트 재사용이며 원 모델·Azure 연결·샘플링 설정·논문 수치의 완전 재현은 아니다.
OpenRouter와 본 실험의 공통 temperature/seed/max_tokens는 별도 명시되는 실행 설정이다.

A/B/C는 동일한 전체 로그 문자열을 쓰며 정답 레이블을 입력하지 않는다.
예전 단계 6,000자·관찰 2,000자·과제 6,000자·전체 30만자 제한은 적용하지 않는다.
컨텍스트 예산 초과 시에만 앞 70%·뒤 30%를 남기고 생략 표시를 넣는다.
UTF-8 bytes를 보수적 token 상한 추정으로 사용하고 시스템/프레이밍 2,048, 출력 예산, 지시문 여유 32,768을 예약한다.
실제 tokenizer 계산이 아니므로 실제로 들어갈 입력도 보수적으로 잘릴 수 있다.
A/B/C는 공통 로그를 한 번만 준비해 재사용한다. 개별 조건만 추가 절단하지 않는다.
SBS는 원문 프롬프트 보존을 위해 **누적 입력을 절단하지 않는다**. 입력이 예산을 넘으면 오류로 기록하고 해당 로그를 중단한다.
따라서 SBS는 알고리즘의 prefix 정보 범위뿐 아니라 컨텍스트 초과 처리도 A/B/C와 구분해 보고한다.
원본 메시지를 OpenRouter에 직접 전달하며 response_format=json_object를 SBS에서만 제외한다.
모델 간 동일 A/B/C 로그를 유지하려면 최소 컨텍스트 이하의 동일 --context-budget을 지정한다.
통합 평가는 공통 로그 hash, protocol 및 원본 SBS 출처/스냅샷이 다른 실행을 섞지 못하게 한다.

## 실행 — Windows CMD

```bat
cd /d "C:\Users\sgrhe\OneDrive\문서\MAS_Experiments\261227_agent failure diagnosis"
set "PYTHONUTF8=1"
if not exist .env copy .env.example .env
notepad .env
python -B test_offline.py
python -X utf8 -B tools/test_original_labels.py
python -B experiment.py --sample 2
python -B experiment.py --context-budget 131072
```

`.env`에 OPENROUTER_API_KEY를 입력한다. 기존 비밀키는 복사하지 않았다.
테스트와 기본 미리보기는 네트워크/유료 호출이 없다. `--run`을 지정하면 유료 추론을 시작한다.
`--context-budget` 미리보기는 A/B/C 공통 로그가 잘리는 건수를 출력한다.

```bat
set "MODEL=YOUR_OPENROUTER_MODEL_SLUG"
python -B experiment.py --model %MODEL% --sample 2 --run-id pilot_r1 --run
python -B experiment.py --model %MODEL% --run-id r1 --run
python -B experiment.py --model %MODEL% --run-id r2 --run
python -B experiment.py --model %MODEL% --run-id r3 --run
```

기본은 temperature=0, max_tokens=4096, 네 조건 전체 실행이다. SBS는 전체 334건에서 최대 7,809회 호출이다.
reasoning tokens도 출력 상한에 포함된다. pilot에서 length 오류가 나면 출력 상한을 늘린 새 설정으로 모든 조건을 맞춘다.
모델은 OpenRouter slug로 교체한다. 반복은 r1/r2/r3로 직접 실행한다.
선택 옵션 예시(각각 대안 명령이며 동일 run ID에 혼용할 수 없음):

```bat
python -B experiment.py --model %MODEL% --run-id r1 --max-tokens 8192 --context-budget 131072 --run
python -B experiment.py --model %MODEL% --run-id r1 --api-seed 42 --require-temperature --provider PROVIDER_SLUG --run
python -B experiment.py --model %MODEL% --subset AEB/GAIA --sample 5 --run-id gaia_pilot --run
```

미지원 temperature는 누락 사실을 기록한다. `--require-temperature`면 중단한다. 명시한 API seed가 미지원이어도 중단한다.
seed와 temperature=0도 완전 결정성을 보장하지 않는다. 데이터 선택 seed와 API sampling seed는 별도다.
API seed를 생략/고정할지 논문에 명시한다. 반복마다 seed를 바꾸면 seed 강건성 실험으로 구분한다.
`provider.require_parameters=true`를 사용한다. 제공자를 지정하면 fallback도 막는다.
manifest에 모델 metadata·요금·지원/전송/누락 파라미터·코드/데이터 hash·시각을 저장한다.
audit에는 응답별 실제 모델·제공자·response ID·finish reason·원문 출력·입력/지시문 hash를 저장한다. 제공자가 누락한 metadata는 null이다.
[OpenRouter provider routing](https://openrouter.ai/docs/guides/routing/provider-selection), [parameters](https://openrouter.ai/docs/api_reference/parameters).

## 재개·비용·통계 평가

출력은 `results/<model_slug>/<run_id>/manifest.json`, `results.jsonl`이다.
같은 명령을 재실행하면 성공한 궤적을 건너뛴다. 일부 조건이 실패하면 해당 궤적 전체를 다시 실행해 공유 L0를 맞춘다.
평가는 마지막 결과 행을 사용한다. 코드/데이터/설정이 달라지면 새 run ID가 필요하다. 같은 run ID로 동시 실행하지 않는다.
궤적 전체 처리가 끝난 뒤 저장하므로 중간 중단 시 해당 궤적의 유료 호출이 반복될 수 있다.
공유 L0 비용은 단독 조건 비용 비교를 위해 B/C usage에 각각 포함한다. 이를 단순 합산하면 실제 청구액과 다르다.
재시도/재실행까지의 실제 비용은 response ID 중복 제거 및 제공자 청구 내역과 대조한다.

```bat
python -B evaluate.py --inputs results/MODEL_SLUG/r1 results/MODEL_SLUG/r2 results/MODEL_SLUG/r3 --out results/report.json
```

MODEL_SLUG는 `/` 등이 `_`로 바뀐 폴더명이다. 같은 설정의 다른 모델 실행 폴더도 inputs에 추가할 수 있다.
데이터/선택 표본/코드/온도/추론 설정/예산/공통 로그 hash가 같아야 통합 평가한다. 온도가 다르면 별도 report를 만든다.

- 주 지표: 단계 exact accuracy. 보조 지표: ±1/±3/±5, Who&When agent/AEB module, joint accuracy, 비용·호출 수, 오류 건수, 절단 건수.
- 반복별·모델별·subset별 결과 및 전체 결과, 반복 평균±표준편차, 유효 예측 쌍의 단계 일치율과 분모.
- 다섯 대비별 **반복별** exact McNemar, paired bootstrap 95% CI, Holm 보정 p. McNemar는 두 조건의 대응 정오답을 비교하며 세 조건을 한 번에 검정하지 않는다.
- A/B/C 전체 차이는 반복별 Cochran’s Q(df=2)를 보조적으로 산출한다. χ² 근사 p이며 informative rows가 적으면 경고를 표시한다. pooled 반복 검정이 아니다.
- 반복 통합은 궤적 내 반복 차이를 평균한 뒤 궤적 단위 bootstrap CI와 paired sign-flip permutation p를 산출한다.
- Holm family는 반복별 쌍별 검정, 반복 통합 쌍별 검정, 반복별 A/B/C 전체 검정의 세 family로 구분한다. CI는 보정 전 percentile CI다.
- 미리 정한 A−C/B−C 비교는 전체 Q 검정의 유의성 여부를 보고 선택하지 않는다. 반복 통합은 McNemar로 부르지 않는다.
- 미완료/실패는 오답으로 분모에 포함한다. 현재 원본 정답 보존본은 334건 입력/333건 단계 평가다. 범위 초과·정답 누락은 정답을 바꾸지 않고 평가 불가로 표시하며 지표별 분모를 기록한다.
- 같은 궤적 3회를 독립 1,002건으로 세지 않는다. 3회 반복만으로 변동을 정밀 추정하거나 온도 효과를 검증했다고 주장하지 않는다.
- 모델 일반화는 모델별 개선 방향과 CI의 일관성으로 검토한다. 소수 모델에 대해 얻은 결과를 모든 모델에 일반화하지 않는다.
- 궤적 간 독립성을 가정한다. 동일 source task의 여러 failure trajectory는 검증한 mapping으로 더 큰 cluster를 구성하는 추가 분석이 필요하다.
- 기존 원고의 네 데이터셋 평균만으로 인과 관계나 강한 상관을 주장하지 않는다.

SBS 원본 적용 상세: [출처와 적용 범위](docs/sbs_upstream.md).
통계 분석 단위: [반복 실험 검정 계획](docs/statistical_plan.md).
원고와 코드의 차이 및 대응 범위: [리비전 대응표](docs/revision_alignment.md).
검증: [VALIDATION.md](VALIDATION.md).
통계 참고: [paired bootstrap](https://web.stanford.edu/~jurafsky/slp3/old_sep21/4.pdf), [Holm 보정](https://stat.ethz.ch/R-manual/R-devel/library/stats/help/p.adjust.html).

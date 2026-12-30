# AFD 리비전 실험 — 2026-12-27

투고 원고와 대응방안에 맞춘 독립 실험 폴더다. 기존 `260920_agent failure diagnosis`와 문서 원본은 수정하지 않았다.
Python 표준 라이브러리만 사용한다. 실행은 `experiment.py`, 평가는 `evaluate.py`다.
변경 전 코드는 `archive/protocol_v1/`에 보관했다. 현재 protocol은 `2026-12-27-v2-manuscript`다.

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
GAIA의 `GPT-4o_003_memory_b000_t00_e03-21a3a421`은 기존 정규화에서 정답 단계가 null인 사례다.
입력에는 유지하고 단계 exact/±k/joint 및 단계 검정에서는 제외한다. module 정확도와 커버리지에는 포함한다.
원고의 '334건 모두 정답 단계가 있다'는 서술과 GAIA 분모는 수정이 필요하다. 정답은 임의 복원하지 않는다.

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

## Step-by-Step와 로그 공정성

SBS는 Who&When Algorithm 1의 **누적 prefix / 최초 오류에서 종료** 구조를 따른다.
각 호출에는 과제·메타데이터와 0~현재 단계까지만 제공하고, 이후 단계나 이전 검사 응답은 넣지 않는다.
Who&When에서는 선택된 단계의 에이전트를 책임자로 사용한다. AEB에서는 모듈 판정을 추가한다.
JSON 출력 형식, 모듈 귀인, 컨텍스트 절단은 본 실험에 맞춘 적용이며 원 논문의 프롬프트/모델/결과를 그대로 재현한 것은 아니다.
모두 오류 없음이면 abstain으로 기록하고 오답으로 센다. API/스키마 오류가 나면 중단·기록한다.
SBS는 알고리즘 자체가 누적 입력을 사용하므로 A/B/C와 정보 범위가 다르다. 이 차이를 숨기지 않는다.
참고: [Who&When Appendix B.2](https://arxiv.org/html/2505.00212v1#A2.SS2).

A/B/C는 같은 궤적에 **같은 전체 로그 문자열**을 제공한다. 정답 레이블은 입력에서 제외한다.
단계 6,000자·관찰 2,000자·과제 6,000자·전체 30만자 제한은 적용하지 않는다.
컨텍스트 예산 초과 시에만 앞 70%·뒤 30%를 남기고 생략 표시를 넣는다.
UTF-8 bytes를 보수적인 token 상한 추정으로 사용하고 시스템/프레이밍 여유 2,048, 출력 예산, 지시문 여유 32,768을 예약한다.
실제 tokenizer 계산이 아니므로 실제로 들어갈 입력도 보수적으로 잘릴 수 있다. 임의 문자 제한으로 되돌린 것은 아니다.
A/B/C 로그는 한 번 준비해서 재사용한다. SBS는 각 prefix에 같은 byte 예산을 적용하고 prefix별 hash/절단 여부를 기록한다.
개별 API가 컨텍스트 초과를 반환해도 그 조건만 추가로 잘라 재호출하지 않는다. 실패로 기록한다.
모델 간에도 같은 전체 로그를 쓰려면 최소 모델 컨텍스트 이하의 동일 `--context-budget`을 지정한다.
평가는 원본 공통 로그 hash가 다른 실행을 섞지 못하게 한다.

## 실행 — Windows CMD

```bat
cd /d "C:\Users\sgrhe\OneDrive\문서\MAS_Experiments\261227_agent failure diagnosis"
set "PYTHONUTF8=1"
if not exist .env copy .env.example .env
notepad .env
python -B test_offline.py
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
- 다섯 대비별 exact McNemar, paired bootstrap 95% CI, Holm 보정 p.
- 반복 통합은 궤적 내 반복 차이를 평균한 뒤 궤적 단위 bootstrap CI와 paired sign-flip permutation p를 산출한다.
- Holm family는 report의 모든 반복별 검정이며, 반복 통합 검정은 별도 family다. CI는 보정 전 percentile CI다.
- 미완료/실패는 오답으로 분모에 포함한다. 정답 단계 null은 단계 지표의 평가 불가로 제외하고 지표별 분모를 기록한다.
- 같은 궤적 3회를 독립 1,002건으로 세지 않는다. 3회 반복만으로 변동을 정밀 추정하거나 온도 효과를 검증했다고 주장하지 않는다.
- 모델 일반화는 모델별 개선 방향과 CI의 일관성으로 검토한다. 소수 모델에 대해 얻은 결과를 모든 모델에 일반화하지 않는다.
- 궤적 간 독립성을 가정한다. 동일 source task의 여러 failure trajectory는 검증한 mapping으로 더 큰 cluster를 구성하는 추가 분석이 필요하다.
- 기존 원고의 네 데이터셋 평균만으로 인과 관계나 강한 상관을 주장하지 않는다.

원고와 코드의 차이 및 대응 범위: [리비전 대응표](docs/revision_alignment.md).
검증: [VALIDATION.md](VALIDATION.md).
통계 참고: [paired bootstrap](https://web.stanford.edu/~jurafsky/slp3/old_sep21/4.pdf), [Holm 보정](https://stat.ethz.ch/R-manual/R-devel/library/stats/help/p.adjust.html).

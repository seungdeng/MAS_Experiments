<h1 align="center">Agent Failure Diagnosis</h1>

<p align="center"><strong>LLM 멀티에이전트 시스템의 실패 귀인을 위한 실행 로그 진단 가능성 측정 방법론</strong></p>

<p align="center">
  <a href="#논문-실험-결과">논문 실험 결과</a> ·
  <a href="#제안-방법">제안 방법</a> ·
  <a href="#저장소-실험-코드">저장소 실험 코드</a>
</p>

---

## 논문 실험 결과

실행 로그에 오류를 판단할 정보가 얼마나 기록되어 있는지 **진단 커버리지**로 측정하고, 체크리스트로 도출한 오류 진단 결과가 실패 단계 식별에 도움이 되는지 평가했습니다.

**실험 조건** · Gemini 3.7 Flash (OpenRouter) · AgentErrorBench 및 Who&When의 실행 로그 **334건**

| 벤치마크 | 데이터셋 | 로그 수 | 진단 커버리지 | (A) AAO | (B) 제안 방법 | 향상 폭 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AgentErrorBench | ALFWorld | 100 | 93.6% | 17.0% (17/100) | **24.0% (24/100)** | **+7.0%p** |
| AgentErrorBench | GAIA | 50 | 90.7% | 32.0% (16/50) | **36.0% (18/50)** | +4.0%p |
| Who&When | Hand-Crafted | 58 | 83.0% | 24.1% (14/58) | **27.6% (16/58)** | +3.5%p |
| Who&When | Algorithm-Generated | 126 | 0.7% | 50.0% (63/126) | 50.0% (63/126) | 0.0%p |

*논문 4.3절 표 5·6 기준. (A)와 (B)는 단계 정확도이며, 예측한 결정적 오류 단계가 정답 단계와 정확히 일치한 로그의 비율입니다.*

평가한 네 데이터셋에서는 진단 커버리지가 높을수록 체크리스트 적용에 따른 단계 정확도 향상 폭이 컸습니다. ALFWorld는 **7.0%p** 향상됐고, 진단 커버리지가 **0.7%**인 Algorithm-Generated는 **50.0%**로 동일했습니다.

## 제안 방법

두 방법에 같은 모델과 정규화된 실행 로그를 사용합니다. **(A) All-at-Once (AAO)**는 실행 로그만 입력으로 받고, **(B) 제안 방법**은 진단 가능한 오류 항목의 발생 여부를 로그와 함께 입력으로 받습니다.

```mermaid
flowchart TD
    A["정규화된 실행 로그"] --> B["L0 · 로그에 필요한 정보가 있는지 확인"]
    B --> C["진단 가능한 L1 항목 선별"]
    C --> D["선별된 항목의 오류 발생 여부 판정"]
    D --> E["로그와 진단 결과로 결정적 오류 단계 예측"]
    A --> F["AAO · 로그만으로 결정적 오류 단계 예측"]
    E --> G["정답 단계와 정확히 일치하는지 평가"]
    F --> G
```

| 구분 | 항목 수 | 확인하는 내용 |
| --- | ---: | --- |
| **L0 · 로그 정보 확인** | 6 | 모듈별 출력, 행동 결과, 단계 경계, 원본 도구 응답, 과제 명세, 시스템 메타데이터 |
| **L1 · 오류 진단** | 12 | 시스템·환경, 메모리, 성찰, 계획, 행동에서 발생하는 오류 |

L1 항목에 필요한 L0 정보가 모두 기록된 경우에만 해당 오류를 진단할 수 있습니다. 예를 들어, 실패 이후 전략을 바꿨는지 판단하려면 **모듈별 출력**, **행동 결과**, **단계 경계**가 모두 필요합니다.

**진단 커버리지**는 로그 하나에서 진단 가능한 L1 항목 수를 전체 12개로 나눈 비율입니다. 데이터셋별 수치는 각 로그의 진단 커버리지를 평균한 값입니다.

## 저장소 실험 코드

이 폴더의 스크립트는 **413건 구성**의 구현을 담고 있습니다. 이 구성에는 AgentErrorBench WebShop 50건과 AgentRx τ-bench 29건이 추가되며, 12개 오류 항목은 코드에서 L1(시스템·실행 오류 3개)과 L2(인지 모듈 오류 9개)로 나뉩니다. 아래 실행 명령은 이 구현을 기준으로 합니다. `evaluate.py --coverage`는 L0와 L1+L2의 커버리지를 집계하므로, 논문 표의 진단 커버리지는 위의 **L1 12개 항목 정의**를 기준으로 읽으면 됩니다.

| 파일 | 역할 |
| --- | --- |
| [normalize.py](normalize.py) | 벤치마크별 실행 로그를 공통 JSONL 형식으로 변환 |
| [checklist.py](checklist.py) · [ckl_judge.py](ckl_judge.py) | 체크리스트 항목과 의존 관계 정의, 로그별 판정 실행 |
| [attribute.py](attribute.py) | AAO 및 체크리스트 기반 실패 귀인 실행 |
| [evaluate.py](evaluate.py) | 정확 일치율, 우연 일치 보정 점수, 같은 로그의 쌍대 비교 및 커버리지 집계 |

<details>
<summary>저장소 코드 실행 방법</summary>

### 1. 오프라인 검증

저장소 루트에서 아래 명령을 실행합니다. Python 표준 라이브러리와 모의 응답으로 파이프라인을 검증하므로 API 키나 원본 데이터가 필요 없습니다.

```bat
cd "260920_agent failure diagnosis"
python test_offline.py
python checklist.py --selftest
```

### 2. 원본 데이터 준비

전체 실험에 필요한 파일은 아래와 같습니다. 공개 저장소에 일부 원본과 정답 파일이 빠져 있어 별도로 준비해야 합니다.

| 벤치마크 | `data/raw/` 기준 경로 |
| --- | --- |
| Who&When | `WhoWhen/Algorithm-Generated/`, `WhoWhen/Hand-Crafted/` |
| AgentErrorBench | `AgentErrorBench/Original_Failure_Trajectory/`, `AgentErrorBench/Label/` |
| AgentRx τ-bench | `AgentRx/tau_retail/tau_dataset_failed.json`, `AgentRx/ground_truth/tau_ground_truth.json` |

```bat
python normalize.py
python ckl_judge.py --dry-run
python attribute.py --method aao --dry-run
```

`normalize.py`는 로그를 `data/traces.jsonl`에 저장합니다. `--dry-run`은 정규화된 로그로 프롬프트를 구성해 보여주며 모델을 호출하지 않습니다.

### 3. 모델 설정과 10건 시험 실행

아래 명령은 **Windows CMD** 기준입니다. `.env`에 `OPENROUTER_API_KEY`를 입력합니다.

```bat
if not exist .env copy .env.example .env
notepad .env
set "PYTHONUTF8=1"
set "MODEL=openai/gpt-6-luna"
set "TAG=v3_fit_gpt6luna"
```

비용을 먼저 확인하려면 `python ckl_judge.py --estimate --model %MODEL%`과 `python attribute.py --method aao --estimate --model %MODEL%`을 실행합니다. 비용 추정은 OpenRouter의 모델·요금 목록을 조회합니다.

`--run`은 유료 모델 호출을 실행합니다. 아래 세 명령은 같은 고정 시드로 동일한 10건을 선택합니다.

```bat
python ckl_judge.py --run --model %MODEL% --sample 10 --out ckl_test_%TAG%.jsonl
python attribute.py --method aao --run --model %MODEL% --sample 10 --out attr_aao_test_%TAG%.jsonl
python attribute.py --method ckl --run --model %MODEL% --sample 10 --ckl-file ckl_test_%TAG%.jsonl --out attr_ckl_test_%TAG%.jsonl
python evaluate.py --ckl ckl_test_%TAG%.jsonl --attr attr_aao_test_%TAG%.jsonl attr_ckl_test_%TAG%.jsonl
```

### 4. 전체 413건 실행

시험 실행과 전체 실행의 출력 파일명을 구분합니다. 중단되면 같은 명령을 다시 실행해 저장된 결과부터 이어갈 수 있습니다. 모델이나 실험 조건을 바꿀 때는 `TAG`도 바꿉니다.

```bat
python ckl_judge.py --run --model %MODEL% --out ckl_%TAG%.jsonl
python attribute.py --method aao --run --model %MODEL% --out attr_aao_%TAG%.jsonl
python attribute.py --method ckl --run --model %MODEL% --ckl-file ckl_%TAG%.jsonl --out attr_ckl_%TAG%.jsonl
python evaluate.py --ckl ckl_%TAG%.jsonl --attr attr_aao_%TAG%.jsonl attr_ckl_%TAG%.jsonl --detail
```

### 저장된 체크리스트 판정 결과 집계

```sh
python evaluate.py --ckl ckl_v3_fit_gpt6luna.jsonl --coverage
```

</details>

[체크리스트 판정 결과](results/ckl/) · [실패 귀인 결과](results/attribution/) · [이전 실험 기록](docs/experiment_details.md)

<details>
<summary>실험 옵션과 실행 기록</summary>

| 옵션 | 용도 |
| --- | --- |
| `--subset AgentRx/tau_retail` | τ-bench만 실행. 판정·AAO·CKL 세 명령에 같은 값을 적용합니다. |
| `--sample N` / `--limit N` | 고정 시드로 무작위 N건 선택 / 앞에서부터 N건 선택 |
| `--max-tokens 32000` | 출력 토큰 상한 지정. 기본값은 모델의 출력 한도이며 컨텍스트 예산에 따라 줄어들 수 있습니다. |
| `--ckl-layers L1,L2` | 귀인 프롬프트에 넣을 체크리스트 계층 선택 |
| `--ckl-view errors` | L1·L2에서 오류로 판정된 항목만 포함 |
| `--ckl-indet` | 기본 설정에서 생략하는 판단 불가 항목도 포함 |
| `--method-label ckl_err` | 변형을 별도 방법으로 집계. `--out`도 별도로 지정합니다. |

- 입력이 컨텍스트 한도를 넘으면 로그의 앞 70%와 뒤 30%를 남기며, 생략된 구간을 표시하고 원래 단계 번호를 유지합니다. API에서 컨텍스트 초과가 반환되면 로그 예산을 절반으로 줄여 최대 8회 재시도합니다. 절단과 재시도는 `usage.input_truncated_calls`, `usage.input_omitted_chars`, `usage.context_retries`에서 확인할 수 있습니다.
- 모델이 지원하면 기본 온도는 0입니다. OpenRouter 제공자나 모델 동작에 따라 출력이 달라질 수 있습니다.
- 단계 정답이 없거나 예측·호출·파싱에 실패한 경우 오답으로 집계합니다. 결과 행 자체가 없는 로그는 집계에서 빠지므로, 완료 건수가 다를 때는 공통 로그의 쌍대 비교를 확인합니다.
- AgentRx 정답은 29건의 `tau_ground_truth.json`에서 가져옵니다. 이 중 사용자 메시지를 가리키는 9건도 원래 라벨을 유지합니다.

</details>

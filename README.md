<h1 align="center">MAS Experiments</h1>

<p align="center"><strong>LLM 멀티에이전트 시스템의 실패 원인 귀속과 실행 로그 진단</strong></p>

<p align="center">
  <a href="#연구-개요">연구 개요</a> ·
  <a href="#체크리스트-실험">체크리스트 실험</a> ·
  <a href="#실행-방법">실행 방법</a> ·
  <a href="#저장소-구성">저장소 구성</a>
</p>

---

## 연구 개요

멀티에이전트 시스템이 과제에 실패했을 때, **어느 에이전트의 어떤 단계가 실패로 이어졌는지** 실행 로그에서 찾는 연구 저장소입니다.

| 연구 주제 | 살펴보는 내용 |
| --- | --- |
| **실패 원인 귀속** (Failure Attribution) | 긴 실행 로그에서 오류 후보 단계를 찾고, 후보 단계 주변의 맥락을 활용해 실패 원인을 좁힙니다. |
| **실행 로그의 진단 가능성** (Diagnosability) | 실행 로그에 오류를 판단할 근거가 충분한지 확인하고, 체크리스트 판정 정보를 함께 제공했을 때 실패 단계 식별 성능이 어떻게 달라지는지 비교합니다. |

## 체크리스트 실험

[체크리스트 실험 코드](260920_agent%20failure%20diagnosis/)는 동일한 실행 로그에 대해 **All-at-Once (AAO)**와 **체크리스트 기반 귀인 (CKL)**을 비교합니다. CKL은 로그에서 진단에 필요한 정보가 있는지 확인하고, 필수 근거가 빠진 항목을 판단 불가로 표시합니다.

```mermaid
flowchart TD
    A["벤치마크 실행 로그"] --> B["공통 형식으로 정규화"]
    B --> C["AAO · 전체 로그로 실패 단계 예측"]
    B --> D["CKL · 체크리스트 판정"]
    D --> E["로그와 판정 결과로 실패 단계 예측"]
    C --> F["정답 단계와 비교"]
    E --> F
```

| 벤치마크 | 실행 로그 |
| --- | ---: |
| Who&When | 184건 |
| AgentErrorBench | 200건 |
| AgentRx τ-bench | 29건 |
| **합계** | **413건** |

평가는 **정답 단계와의 정확 일치 및 ±1·±3·±5단계 이내 일치**를 집계합니다. 정답 라벨이 있는 경우 에이전트·모듈 일치율도 확인할 수 있습니다.

[체크리스트 판정 결과](260920_agent%20failure%20diagnosis/results/ckl/) · [실패 원인 귀속 결과](260920_agent%20failure%20diagnosis/results/attribution/) · [실험 상세 기록](260920_agent%20failure%20diagnosis/docs/experiment_details.md)

## 실행 방법

저장소를 복제한 뒤, 루트에서 체크리스트 실험 폴더로 이동합니다. 아래 두 명령으로 API 키 없이 파이프라인과 체크리스트를 검증할 수 있습니다.

```sh
cd "260920_agent failure diagnosis"
python test_offline.py
python checklist.py --selftest
```

전체 실험을 재현하려면 `data/raw/`에 아래 원본 데이터를 갖춘 뒤 `python normalize.py`를 실행합니다. 공개 저장소에 일부 원본과 정답 파일이 빠져 있어 해당 파일은 별도로 준비해야 합니다.

| 벤치마크 | `data/raw/` 아래에 필요한 경로 |
| --- | --- |
| Who&When | `WhoWhen/Algorithm-Generated/`, `WhoWhen/Hand-Crafted/` |
| AgentErrorBench | `AgentErrorBench/Original_Failure_Trajectory/`, `AgentErrorBench/Label/` |
| AgentRx τ-bench | `AgentRx/tau_retail/tau_dataset_failed.json`, `AgentRx/ground_truth/tau_ground_truth.json` |

정규화된 입력은 `data/traces.jsonl`에 저장됩니다. 모델을 호출하려면 `.env.example`을 `.env`로 복사한 뒤 `OPENROUTER_API_KEY`를 입력합니다. 10건 시험 실행과 전체 실행 명령은 [체크리스트 실험 README](260920_agent%20failure%20diagnosis/README.md)에 있습니다.

## 저장소 구성

| 경로 | 내용 |
| --- | --- |
| [260920_agent failure diagnosis](260920_agent%20failure%20diagnosis/) | 로그 정규화, 체크리스트 판정, AAO·CKL 비교 평가 |
| [260831_agent failure diagnosis](260831_agent%20failure%20diagnosis/) | 초기 진단 가능성 실험과 지표 재현 자료 |
| [260821_failure attribution](260821_failure%20attribution/) | 실패 원인 귀속 선행연구와 초기 실험 자료 |
| [학위논문심사](학위논문심사/) | 국소적 맥락을 활용한 실패 원인 귀속 방법론의 학위논문과 발표 자료 |
| [260709_demo](260709_demo/) | 순차·병렬·반복 실행과 RAG 에이전트 예제 |
| [0820_CODE](0820_CODE/) | 영화 추천에서 잠재축 기반 프로필과 시청 이력 기반 프로필을 비교하는 실험 |

[MIT License](LICENSE)

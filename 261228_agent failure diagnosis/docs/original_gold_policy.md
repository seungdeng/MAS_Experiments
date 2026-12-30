# 원본 정답 보존 — 현재 적용 정책

사용자 지시: 원래 라벨을 그대로 따르고 그 외의 라벨 정답을 훼손하지 않는다.
이 지시를 현재 데이터·실행 검증·문서의 기준으로 한다.

## 철회

로컬 gold-r1의 GAIA GPT-4o 003 및 ALFWorld Qwen3-8B 008 재라벨링을 철회했다.
이전 재라벨링 파일은 archive/rejected_gold_r1/에 보관했으며 현재 실험 입력·평가에는 사용하지 않는다.
기존 apply_gold_corrections.py는 실행 시 중단하는 비활성 도구다.

## 현재 데이터

| 사례 | 원본 native 라벨 | 현재 gold 표현 |
|---|---|---|
| GAIA GPT-4o 003 | 3 / planning / inefficient_plan | 2 / plan / inefficient_plan |
| ALFWorld Qwen3-8B 008 | 3 / reflection / outcome_misinterpretation | 2 / reflection / outcome_misinterpretation |

원본 native 단계는 1-based, 현재 gold 단계는 0-based다. planning→plan은 기존 평가 스키마의 별칭 변환이다.
오류 유형·모듈·책임자·원본 단계 의미를 추론으로 바꾸지 않는다.
범위 밖이어도 숫자를 null로 대체하거나 가능한 범위에 끼워 맞추지 않는다.

- data/source_gold.jsonl: 334건 원본 정답 필드/라벨 레코드와 출처 checksum.
- data/labels_original/: AEB 원본 라벨 파일을 바이트 그대로 보존.
- data/traces.jsonl: 334건의 실험 데이터. gold는 원본에서 정해진 표현 변환만 적용.
- data/label_validation.json: 원본 정답을 수정하지 않는 범위/평가 가능성 표시.
- source_labels.py: 334건 모두 원본과 대조. 임의 변경이면 실행 중단.

입력 334건 중 단계가 실제 로그 범위 안에 있는 것은 333건이다. GAIA 원본 3단계는 단일 단계 로그에 존재하지 않는다.
이는 원본 정답을 바꾸지 않고 평가 가능 여부로만 구분한다. 사용자 확정에 따라 현재 단계 지표는 334건 전체를 분모로 사용하며 범위 초과 1건은 오답 처리한다.
중복 궤적의 상충 정답과 책임자/발화자 불일치도 보존한다. 감사 플래그로 정답을 자동 수정하거나 표본을 삭제하지 않는다.
전체 334건을 분모로 하는 원본 논문 수치와 비교할 때에는 이 평가 분모 차이를 명시해야 한다.

## 검증

```bat
python -B test_offline.py
python -X utf8 -B tools/test_original_labels.py
python -X utf8 -B tools/test_label_audit.py
```

현재 protocol: 2026-12-27-v6-six-full-methods. dataset revision: source-gold-original-v1.
서로 다른 gold 버전의 실행 결과를 자동 혼합하지 않는다. 모든 모델 입력 로그는 이전과 동일하다.


현재 평가 정책 확정: 원본 숫자는 보존하고 334건 전부를 분모에 포함한다. 범위 초과 1건은 단계·허용 오차 지표에서 오답이다. 공식 배포본 대조는 label_audit/official_gaia_source_check.json에 기록했다.

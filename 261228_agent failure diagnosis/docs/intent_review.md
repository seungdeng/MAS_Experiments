> 현재 활성 실험은 All-at-Once 세 조건이며, 초기 Gemini 입력 제한을 적용한다. [현재 설정](initial_gemini_settings.md)을 우선 기준으로 한다. 아래의 Step-by-Step 설명은 보존된 선택 기능에 관한 것이다.

# 사용자 의도와 구현의 대조

현재 코드를 정적으로 읽고, 테스트 35개 및 실제 데이터 4건×여섯 경로의 가짜 응답 점검으로 확인했다.
유료 추론은 실행하지 않았다. 이 문서의 구현 확인은 실제 모델 성능 확인과 구분한다.

| 요구사항 | 현재 구현 | 확인 근거 | 상태 |
|---|---|---|---|
| ALFWorld 100, GAIA 50, Hand-Crafted 58, Algorithm-Generated 126만 사용 | 334건 고정, 다른 집합 선택 불가 | load_data의 구성/checksum 검사 | 확인 |
| 원본 라벨 훼손 금지 | 원본 정답 스냅샷 대조, 추정 정답·범위 보정·null 대체 없음 | 원본 정답 테스트 6개, source_labels.py | 확인 |
| 범위 초과 1건도 334건 분모에 포함 | 단계 및 허용 오차에서 오답, 원본 숫자는 유지 | 사용자 확정, score 회귀 테스트 | 확인 |
| 기본·Proposed·전체 12항목 비교 | 각각 All-at-Once와 Step-by-Step, 총 여섯 조건 | methods.py, 가짜 응답 실행 24개 결과 | 확인 |
| Proposed의 사전 항목 선별 | 필수 L0가 모두 확인된 L1만 판정 | 누락 L0가 있는 가짜 응답에서 질문 수 차이 확인 | 확인 |
| 전체 12항목 판정 후 별도 귀인 | L0 호출·입력 없이 L1 질문 수 12개, 판정과 귀인 호출 분리 | diagnostic_pass와 execute, 질문 수 확인 | 확인 |
| 원본 Who&When Step-by-Step | 원본 함수 AST·시스템/user 프롬프트·분기 보존 | Git blob/checksum 및 원문 메시지 테스트 | 확인 |
| Proposed에도 Step-by-Step | 현재 후보까지의 진단 결과만 추가 | prefix 비노출·조건별 입력 테스트 | 확인 |
| 조건별 귀인 입력 | Proposed: L0+L1, All 12 Diagnostic Items: L1만 | findings_block 및 L0 호출·입력 금지 검사 | 확인 |
| 초기 Gemini 입력 제한 복원 | 단계 6,000·관찰 2,000·과제 6,000·전체 약 300,000자. 세 조건 동일 | 5857e63 원문과 334건 문자열 대조 | 확인 |
| OpenRouter 모델 교체 | 모델 ID·온도·seed·provider 옵션 및 실제 metadata 저장 | 기존 전송/원문 메시지 테스트 | 구현, 실제 제공자 호환성은 pilot 필요 |
| 모델마다 3회 반복 | run ID로 분리, 동일 설정/표본 검증 | 저장/재개·설정 충돌 테스트 | 확인, 실행은 사용자 수동 |
| 통계 지표 | 반복별 McNemar/Holm, 두 그룹의 Cochran Q, 반복 통합 CI/permutation | 수치·분모·반복 묶음 테스트 | 구현 |
| 데이터의 같은 task/중복 상관 반영 | 현재는 반복만 로그 단위로 묶음. task 단위 cluster 추론은 없음 | 실제 감사에서 공유 task·중복 확인 | 추가 작업 필요 |
| 풀네임 표기 | 명령어·결과 method·대비에 풀네임 | 방법 파싱·진행 표시·결과 테스트 | 확인 |

## 해석할 때 확실히 구분할 사항

- Step-by-Step 기본 방법은 원본, Proposed/All 12 Diagnostic Items의 Step-by-Step은 체크리스트 지원 변형이다.
- All-at-Once 진단은 전체 로그, Step-by-Step 진단은 각 시점까지의 로그다. 미래 정보가 섞이지 않도록 의도적으로 다르게 구성했다.
- 전체 12항목 vs 기본 방법은 L0 없이 전체 L1 진단 결과를 추가하는 효과다. Proposed vs 전체 12항목은 선별과 L0 결과 제공을 함께 바꾸는 전체 절차의 비교다.
- 전체 로그 커버리지와 방문 prefix 평균 커버리지는 같은 지표로 합치지 않는다.
- 원본 라벨을 유지하는 것과 그 라벨의 타당성을 보증하는 것은 다르다. 원본의 모순도 유지한다.
- 현재 protocol은 조건 간 L0 공유가 없다. All 12 Diagnostic Items는 L0를 사용하지 않는다.
- 실제 API 정상 실행, 모델 출력 품질, 실제 비용은 아직 확인하지 않았다. 네 하위 집합의 유료 pilot이 다음 검증 단계다.
- 현재 통계의 로그 독립성 가정은 원본 task 반복/중복을 충분히 처리하지 않는다. 논문의 확정적 유의성 근거로 바로 사용하기 전에 task 수준 분석을 보완해야 한다.

기계 판독 결과: implementation_check.json. 재현: `python -X utf8 -B tools/verify_intent.py --write`.

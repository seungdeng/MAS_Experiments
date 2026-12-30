# 풀네임 여섯 조건의 통계 계획

현재 조건은 All-at-Once, Step-by-Step, Proposed (All-at-Once), Proposed (Step-by-Step), All 12 Diagnostic Items (All-at-Once), All 12 Diagnostic Items (Step-by-Step)이다.
원본 정답은 보존하며 입력·단계 평가 분모는 334건이다. 범위 초과 원본 단계 1건은 오답 처리한다. 평가 가능 여부와 정답 내용은 분리한다.

## 귀인 방법 안에서의 비교

All-at-Once 안에서는 다음 세 쌍을 비교한다.

- Proposed (All-at-Once) minus All-at-Once: 제안 방법 전체 효과.
- All 12 Diagnostic Items (All-at-Once) minus All-at-Once: 진단 지원 효과.
- Proposed (All-at-Once) minus All 12 Diagnostic Items (All-at-Once): 사전 항목 선별 효과.

Step-by-Step 안에서도 다음 세 쌍을 비교한다.

- Proposed (Step-by-Step) minus Step-by-Step.
- All 12 Diagnostic Items (Step-by-Step) minus Step-by-Step.
- Proposed (Step-by-Step) minus All 12 Diagnostic Items (Step-by-Step).

추가로 기본 방법, Proposed, All 12 Diagnostic Items 각각의 Step-by-Step minus All-at-Once를 비교한다. 총 아홉 대비다.
저장 결과의 contrast는 왼쪽 풀네임 minus 오른쪽 풀네임으로 표시한다.

## 반복별 및 반복 통합

모델별·반복별 두 조건의 로그 정오답에는 exact McNemar를 적용하고, paired bootstrap 95% CI를 보고한다.
각 귀인 방법의 세 조건 전체 차이는 반복별 Cochran’s Q(df=2)로 보조 확인한다. 작은 informative sample은 근사 경고를 표시한다.
사전 지정 쌍별 비교를 전체 검정의 유의성에 따라 선택적으로 보고하지 않는다.
같은 로그의 반복을 독립 표본으로 합치지 않는다. 반복 통합은 로그 안의 세 반복 차이를 평균하고 로그 단위 bootstrap 및 sign-flip permutation을 사용한다.
세 family를 각각 Holm 보정한다: 모든 반복별 쌍별 검정, 모든 반복 통합 쌍별 검정, 모든 반복별 omnibus 검정.
CI는 보정 전 percentile CI로, 동시 신뢰구간이라고 표현하지 않는다.

## 지표와 해석

주 지표는 단계 exact accuracy다. 보조 지표는 단계 허용 오차, 책임자/모듈, joint, 호출 수·비용, 실패 수다.
Step-by-Step을 사용하는 세 조건은 원본 프롬프트에 없는 AEB 모듈 질문을 추가하지 않으므로 해당 module/joint는 평가 불가다.
전체 로그 커버리지와 방문 prefix 평균 커버리지는 구분한다. 세 Step-by-Step 조건은 서로 다른 시점에 종료할 수 있다.
All 12 Diagnostic Items는 L0 없이 L1 진단만 추가한다. Proposed와의 비교는 L0 기반 선별 및 L0 결과 제공을 포함한 전체 절차의 차이이며 선별만의 효과로 해석하지 않는다.

## 데이터 의존성

동일 source task와 중복 궤적이 실제로 존재한다. 로그 독립성을 충족했다고 가정해 확정적 유의성 결론을 바로 내리지 않는다.
잠정 task mapping을 검증해 task 단위 민감도 분석을 추가하는 작업이 필요하다. 감사 정보로 정답을 임의 수정하지 않는다.
현재 라벨 정책은 original_gold_policy.md를 따른다.

참고: https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html
https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.cochrans_q.html
https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html


현재 평가 정책 확정: 원본 숫자는 보존하고 334건 전부를 분모에 포함한다. 범위 초과 1건은 단계·허용 오차 지표에서 오답이다. 공식 배포본 대조는 label_audit/official_gaia_source_check.json에 기록했다.

# Who&When Step-by-Step 원본 적용 기록

원본: https://github.com/ag2ai/Agents_Failure_Attribution/blob/1bcbbd96ba563400cededae6189833b8ea59dcae/Automated_FA/Lib/utils.py
커밋: `1bcbbd96ba563400cededae6189833b8ea59dcae`.
파일: `Automated_FA/Lib/utils.py` / 함수 `step_by_step`.
저작권: Copyright (c) 2025 Ming Yin. MIT 라이선스 전문은 vendor/whowhen/LICENSE에 포함.

원본 파일의 SHA-256을 확인한 뒤 step_by_step의 원본 AST를 그대로 컴파일한다.
표준 라이브러리만으로 실행하기 위해 외부 SDK import 및 관련 없는 함수는 로드하지 않는다.
데이터 로더는 동일 question/history 구조의 로컬 스냅샷을 반환하며 API 콜백은 원본 messages를 OpenRouter에 전달한다.
원본의 prompt 생성·history 누적·조건 분기·파싱·종료 코드를 다시 작성하지 않는다.
모델명과 max_tokens는 원 함수 호출 인자로 전달하고 API 연결도 같은 설정을 사용한다.

유지 사항:

- system: 원본 전용 메시지.
- user: 원본 프롬프트 문자열과 누적 history 형식. 원본 문구/오탈자/리터럴을 임의 수정하지 않음.
- HC는 role, AG는 name. idx는 0부터 시작.
- 응답의 앞부분을 소문자로 바꿔 `1. yes`/`1. no`로 검사. 예상 밖 응답은 다음 단계로 진행.
- 첫 Yes에서 종료하고 해당 단계의 실제 에이전트를 사용. 모델에 책임자 이름을 다시 고르게 하지 않음.
- API/빈 응답이면 중단. 모든 단계에서 Yes가 없으면 예측 없음.

데이터/환경 적용 사항:

- 과제 정답 칸은 빈 문자열: without-ground-truth 조건. 오류 귀인 gold도 미제공.
- Who&When 원본 question/history만 보존한 184건 스냅샷. attribution label 필드는 제거.
- AEB에는 history schema adapter만 사용. 원본에 없는 모듈 질문은 추가하지 않으므로 module/joint는 평가 불가.
- Azure 대신 OpenRouter. 모델·온도·seed·출력 상한은 manifest에 명시되는 본 실험 설정.
- JSON 출력 강제와 공통 SYSTEM/log wrapper를 제거하고 원본 2-message 배열을 그대로 보냄.
- 원문 prefix가 컨텍스트 예산을 넘으면 잘라 바꾸지 않고 오류 처리. 출력 length finish도 audit에 남기며 원본 파서의 동작은 유지.
- HTTP 수준의 재시도는 공통 전송 계층이 담당. 실험 반복(run ID)과 구분.

회귀 검증: 원본 checksum, 누적 입력 미래 단계 비노출, 시스템/user 형식, 원본 리터럴, 비정형 응답 지속, API 오류 중단, 원문 messages 전송, JSON 강제 제거.

Exact Git blob SHA: `df59f0ea8f642adaf89051504cf1dea458030ed5`. Raw bytes verified against the pinned repository tree.


## 체크리스트 지원 변형

Proposed (Step-by-Step)와 All 12 Diagnostic Items (Step-by-Step)는 원본 루프를 사용하되 user 메시지 끝에 현재 prefix에서만 판정한 체크리스트 결과를 추가한다.
기본 Step-by-Step의 messages는 변경하지 않는다. 두 지원 변형은 원본 프롬프트와 동일하다고 표현하지 않는다.
진단에는 해당 시점 이후의 메시지·전체 로그 판정·추가 메타데이터를 제공하지 않는다.

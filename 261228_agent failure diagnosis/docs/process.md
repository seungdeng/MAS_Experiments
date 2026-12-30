> 현재 활성 실험은 All-at-Once 세 조건이며, 초기 Gemini 입력 제한을 적용한다. [현재 설정](initial_gemini_settings.md)을 우선 기준으로 한다. 아래의 Step-by-Step 설명은 보존된 선택 기능에 관한 것이다.

# 실제 처리 과정

## 실행 전체 흐름

```mermaid
flowchart TD
    Input[지정한 원본 로그 334건] --> Validate[구성과 checksum 및 원본 정답 대조]
    Validate --> Select[모델과 실행 조건 및 반복 ID 고정]
    Select --> Entire[All-at-Once 그룹: 전체 로그를 공통으로 준비]
    Select --> Prefix[Step-by-Step 그룹: 현재 단계까지의 로그]
    Entire --> BasicEntire[All-at-Once: 추가 진단 없이 귀인]
    Entire --> EntireL0[Proposed의 L0 정보 존재 여부 판정]
    EntireL0 --> SelectedEntire[Proposed: 필요한 L0가 충족된 L1만 판정]
    Entire --> AllEntire[All 12 Diagnostic Items: L0 없이 L1 12개 판정]
    SelectedEntire --> ProposedEntire[전체 로그와 L0 및 L1 결과로 귀인]
    AllEntire --> FullEntire[전체 로그와 L1 결과만으로 귀인]
    Prefix --> BasicPrefix[Step-by-Step: 원본 프롬프트로 최신 행동 판정]
    Prefix --> PrefixL0[Proposed의 현재 prefix L0 판정]
    PrefixL0 --> SelectedPrefix[Proposed: 선별된 L1만 판정]
    Prefix --> AllPrefix[All 12 Diagnostic Items: L0 없이 L1 12개 판정]
    SelectedPrefix --> ProposedPrefix[현재 prefix의 진단 결과를 원본 프롬프트에 추가]
    AllPrefix --> FullPrefix[현재 prefix의 L1 결과만 원본 프롬프트에 추가]
    BasicPrefix --> Decision{오류 Yes인지}
    ProposedPrefix --> Decision
    FullPrefix --> Decision
    Decision -->|No| Next[다음 단계로 이동]
    Next --> Prefix
    Decision -->|Yes 또는 단계 소진| Save[방법별 예측과 진단 및 사용량 저장]
    BasicEntire --> Save
    ProposedEntire --> Save
    FullEntire --> Save
    Save --> Repeat[같은 모델 설정으로 독립 호출 3회]
    Repeat --> Evaluate[원본 정답으로 334건 평가]
```

Step-by-Step의 세 조건은 각자 별도의 후보 탐색이다. 그림의 공통 Decision은 같은 판정을 공유한다는 뜻이 아니다.
All 12 Diagnostic Items는 L0를 호출하거나 다른 조건의 L0 결과를 전달받지 않는다. 데이터 간 응답·대화 이력도 공유하지 않는다.

## 단계별로 중요한 구분

1. 입력 정답은 source_labels.validate에서 원본과 대조한다. 정답은 추론 입력에 넣지 않는다.
2. All-at-Once 그룹은 준비된 같은 전체 로그를 사용한다. 문맥 예산 때문에 생략할 때도 같은 문자열을 사용한다.
3. Proposed는 필수 L0 중 하나라도 확인되지 않으면 해당 L1 질문을 제외하고 판단 불가로 둔다. 질문이 없으면 L1 호출을 생략한다.
4. All 12 Diagnostic Items는 L0 호출·입력 없이 L1 12개 모두 질문한다. 모델의 null은 허용한다.
5. Proposed 귀인에는 L0 및 판단 가능한 L1 결과, All 12 Diagnostic Items 귀인에는 판단 가능한 L1 결과만 들어간다. 오류 있음과 없음 모두 제공하며, 판단 불가는 생략한다.
6. Step-by-Step 지원 변형은 진단부터 현재 후보까지의 로그만 사용한다. 미래 진단 결과를 이전 단계로 옮기지 않는다.
7. 기본 Step-by-Step의 시스템/user 프롬프트와 원본 분기·종료 코드는 그대로다. 체크리스트 지원 변형은 추가 블록이 있으므로 원본과 구분한다.
8. 모듈 질문이 없는 원본 Step-by-Step을 따르므로 해당 세 조건의 AgentErrorBench module/joint 지표는 평가 불가다. 주 지표인 단계 정확도는 평가한다.
9. 범위 초과 원본 단계 1건은 정답을 수정하지 않고 단계/허용 오차에서 오답 처리한다. 원본 보존과 평가 분모는 별개다.
10. API/파싱 오류는 결과에 기록한다. 완료 프로세스와 정상 결과를 같다고 보지 말고 errors를 확인한다.

## 코드 연결

- experiment.py: 입력 검증, 여섯 방법 실행, 조건별 진단, 공통 로그, 저장/재개.
- step_by_step_original.py: 고정 커밋의 원본 함수를 로드하고 OpenRouter 콜백 연결.
- vendor/whowhen/utils.py: 변경하지 않는 원본 Step-by-Step 함수/프롬프트.
- source_labels.py: 원본 정답 보존 검사.
- methods.py: 풀네임 여섯 조건과 아홉 대비.
- evaluate.py: 원본 정답 평가, 반복·쌍별·omnibus 보고서.

검토용 프롬프트는 prompt_preview.md에 있다. SIMULATED 예시는 실제 모델 판정이나 실험 결과가 아니다.

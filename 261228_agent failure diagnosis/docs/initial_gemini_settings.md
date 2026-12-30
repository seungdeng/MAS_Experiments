# 3.7 Flash 초기 실험 입력 설정

초기 Gemini 3.7 Flash 결과 파일들이 저장된 Git 커밋 `5857e6377c52179399630b5fb1f25257c00c86f3`의 `260920_agent failure diagnosis/common.py`에서 제한 상수와 clip_ht/render_step/render_log 함수를 원문 그대로 추출했다. 현재 디스크의 common.py는 제한이 제거된 버전이므로 복원 근거로 사용하지 않았다.

- 단계 6,000자, 관찰 2,000자, 과제 6,000자. 초과 시 앞 70%·뒤 30%와 초기 생략 표시.
- 전체 약 300,000자. 필드 제한 이후 계산하며, 단계 단위 앞 60%·뒤 40%를 보존한다. 마커·구분자 때문에 엄격한 최대 글자 수와 같지는 않다.
- 초기 코드 기본값은 temperature=0, max_tokens=max, reasoning 미지정, cache=auto, JSON 모드다. 초기 결과 파일에는 온도·토큰 설정 manifest가 없으므로 당시 실제 CLI 인자 전체를 확정한 것은 아니다.
- 현재 기본 All-at-Once / Proposed (All-at-Once) / All 12 Diagnostic Items (All-at-Once)의 구조와 프롬프트, L1 12개 체계, 334건 원본 정답, 순차 실행을 유지한다. 초기 workers=4 병렬 실행은 현재 구조를 따라 복원 범위에 포함하지 않았다.
- Proposed는 L0+선별 L1을 사용하고 전체 12항목 조건은 L0를 사용하지 않는다.
- 세 조건은 동일한 제한 후 로그를 받는다. 현재 컨텍스트 예산이 더 작으면 추가 절단을 별도로 기록한다.
- 데이터와 정답은 원본 스냅샷 그대로다. 이전 결과를 가져오지 않고 이 폴더의 results/에 처음부터 저장한다.

정확한 원문 함수는 ../legacy_limits.py, 출처와 SHA-256은 initial_gemini_settings.json에 기록했다. 결과의 legacy_net_chars_removed는 생략 표시를 포함한 원본 대비 순감소 글자 수이며 원문에서 삭제한 글자 수와 구분한다.

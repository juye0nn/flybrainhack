# 🪰🐕 Fly-brain Guide Dog: 파리 뇌 회로로 다가오는 장애물 감지

초파리가 다가오는 물체를 피할 때 쓰는 시각 회로(T4/T5 → LPLC2 → Giant Fiber)를 그대로 본떠서,
카메라 영상에서 **"나한테 다가오는 것"만** 골라내고 Bittle 로봇 강아지를 멈추거나 옆으로 피하게 하는 코드입니다.

- 노트북 웹캠으로 지금 바로 돌릴 수 있고, 내일은 소스만 ESP32-S3 카메라 주소로 바꾸면 됩니다.
- 카메라나 로봇이 없어도 **합성 영상**으로 전부 테스트됩니다.
- 비교 기준(baseline): 프레임 차분, MobileNet 물체 감지. 벤치마크가 숫자 표를 CSV/Markdown으로 뽑아 줍니다.

---

## 1. 설치 (오늘 밤, 5분)

Python 3.9 이상이 필요합니다. 터미널(Mac) 또는 PowerShell(Windows)을 열고 이 폴더로 이동하세요.

### Mac
```bash
cd flydog
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt          # numpy, opencv, pyserial
python tests/selftest.py                 # SELFTEST PASSED 나오면 OK
```
- 웹캠 처음 켤 때 **시스템 설정 → 개인정보 보호 및 보안 → 카메라**에서 터미널(또는 VS Code)을 허용해야 합니다. 허용 후 터미널을 재시작하세요.

### Windows
```powershell
cd flydog
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python tests\selftest.py
```
- `activate`에서 "스크립트 실행 안 됨" 에러가 나면: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` 한 번 실행.

### (선택) MobileNet 베이스라인 + 커넥톰 로더
```bash
pip install -r requirements-ml.txt       # torch, torchvision, pandas, bleak (용량 큼, 1~2GB)
```
- Mac(애플 실리콘)·Windows 모두 위 명령 그대로 됩니다. 처음 실행할 때 MobileNet 가중치(약 14MB)를 인터넷에서 받으니 **해커톤 가기 전에 한 번 돌려 두세요**:
  `python benchmark.py --synthetic --seeds 1 --detectors mobilenet`

---

## 2. 오늘 밤 해볼 것 (기기 없이)

```bash
# ① 합성 영상으로 실시간 데모 (카메라 필요 없음). q = 종료
python live.py --source synthetic:all

# ② 노트북 웹캠으로 실시간 데모. 손이나 공을 카메라 쪽으로 쭉 가까이 가져와 보세요
python live.py --source 0

# ③ 베이스라인과 비교
python live.py --source 0 --detector framediff

# ④ 숫자 표 뽑기 (합성 영상 45개 × 감지기 4개)
python benchmark.py --synthetic --detectors fly,fly_noego,fly_noinh,framediff
```

화면 보는 법:
- **하늘색 화살표**: T4/T5 운동 감지기 출력(몸이 흔들리는 성분은 빼고 남은 움직임)
- **빨간 원**: LPLC2 유닛. 커지고 진해질수록 그 자리에서 "팽창"이 감지되는 중
- **오른쪽 막대(GF)**: Giant Fiber 막전위. 노란 선(임계값)을 넘으면 `DANGER from left/center/right`
- 아래 `robot: ...`: 로봇에게 보낸 명령 (기본은 dry-run이라 터미널에 출력만 됨)

키: `q` 종료, `space` 정답 표시 토글("지금 진짜 위험 상황"이라고 로그에 기록), `r` 로봇 on/off, `p` 일시정지.
모든 프레임이 `logs/live_*.csv`에 지연시간·감지 여부와 함께 저장됩니다.

`demo/fly_vs_framediff.mp4`에 왼쪽 파리 회로, 오른쪽 프레임 차분을 나란히 돌린 영상이 있습니다.

---

## 3. 파리 회로 구조와, 무엇이 "진짜 파리"에서 왔는지

```
카메라 → [망막/라미나] 64×48 흑백, 밝아짐(ON)/어두워짐(OFF) 분리
       → [T4(ON), T5(OFF)] Reichardt 운동 감지기, 오른/왼/위/아래 4방향 = 로뷸라 플레이트 4개 층
       → [HS/VS 광역 세포] 화면 전체 움직임(평행이동·회전·확대) 추정해서 빼기 = 자기 몸 흔들림 제거
       → [LPLC2] 각 유닛이 자기 수용장의 4사분면에서 "바깥쪽" 움직임을 모음 (AND처럼 4방향이 다 있어야 반응)
                 + [LPi] 같은 사분면의 "안쪽" 움직임은 억제 → 옆으로 지나가는 물체, 멀어지는 물체 무시
       → [LC4] 어두운 영역이 빠르게 커지는 것
       → [Giant Fiber (DNp01)] LPLC2+LC4 적분, 임계값 → DANGER + 방향(왼/가운데/오른)
       → Bittle: 왼쪽 위협 → 오른쪽으로 비킴, 오른쪽 → 왼쪽, 정면 → 정지
```

### 솔직하게: 커넥톰에서 온 것 vs 손으로 정한 것

| 부분 | 출처 |
|---|---|
| **회로 구조** (어떤 세포가 어떤 세포에 연결되는지: T4/T5 4층 → LPLC2 사분면, LPi 억제, LPLC2·LC4 → Giant Fiber) | 초파리 연구 결과에서 가져온 연결 구조 (Klapoetke et al. 2017 Nature, Ache et al. 2019, FlyWire 커넥톰) |
| **가중치 4종** (`layer_w` 층별 입력 비율, `inh_w` 억제 세기, `gf_w_lplc2`/`gf_w_lc4` GF 입력 비율) | `connectome_weights.json`이 있으면 **FlyWire 실제 시냅스 개수**에서 계산. 없으면 손으로 정한 기본값 |
| 시간 상수, 임계값, 해상도, 수용장 크기, 자기운동 억제 세기 | **손으로 튜닝** (합성 영상 기준) |
| 개별 뉴런 수천 개를 1:1로 시뮬레이션 | **안 함**. 세포 "종류" 단위로 압축한 모델입니다 |

현재 들어 있는 기본값은 **손으로 정한 값**입니다(`weights_source: hand-coded`). 실제 커넥톰 숫자를 넣으려면:

1. https://codex.flywire.ai 에 구글 계정으로 로그인 → Download 메뉴(FAFB 데이터셋)에서
   `consolidated_cell_types.csv.gz`, `connections_princeton.csv.gz` 다운로드 (connections 파일이 크니 시간 여유 있게)
2. `pip install pandas` 후
   ```bash
   python -m flydog.connectome --types consolidated_cell_types.csv.gz --connections connections_princeton.csv.gz
   ```
3. `connectome_weights.json`이 생기고, 이후 `fly` 감지기가 자동으로 사용합니다. `fly_hand`는 계속 손 가중치를 씁니다.
   → 벤치마크에 `--detectors fly,fly_hand,...`를 넣으면 "커넥톰 가중치 vs 손 가중치" 비교도 표로 나옵니다.
   가중치가 바뀌면 임계값을 다시 맞춰야 할 수 있습니다(아래 6번).

로더는 가짜 미니 데이터로만 테스트했습니다. 실제 파일의 컬럼 이름이 다르면 에러 메시지에 실제 컬럼 목록이 나오니, 그걸 보고 `flydog/connectome.py`의 `_pick(...)` 후보에 추가하면 됩니다.

---

## 4. 벤치마크 (발표용 숫자 표)

```bash
python benchmark.py --synthetic                                    # 합성 영상
python benchmark.py --clips clips                                   # 직접 찍은 영상
python benchmark.py --synthetic --clips clips --detectors fly,fly_noego,fly_noinh,framediff,mobilenet
```
결과: `results/trials_*.csv` (영상 1개 × 감지기 1개당 한 줄), `results/summary_*.csv`, `results/summary_*.md` (발표 슬라이드에 바로 붙이는 표).

| 지표 | 뜻 |
|---|---|
| hit_rate | 위협 영상 중 경보가 울린 비율 |
| false_alarm_rate | 위협 없는 영상(옆으로 지나감, 멀어짐, 몸 흔들림, 앞으로 걷기, 정지)에서 경보가 울린 비율 |
| mean_warning_ms | 충돌 몇 ms **전에** 경보가 울렸는지 (클수록 좋음) |
| direction_acc | 왼/가운데/오른 방향을 맞힌 비율 |
| latency_ms, fps | 프레임 1장 처리 시간 |
| params | 조정 가능한 파라미터 수 |

### 지금 합성 영상 결과 (5 seeds, 이 컨테이너 CPU 기준)

| detector | hit_rate | false_alarm_rate | mean_warning_ms | direction_acc | latency_ms | params |
|---|---|---|---|---|---|---|
| **fly** (전체 회로) | 20/20 | **0/25** | 455 | **20/20** | 0.9 | 21 |
| fly_noego (자기운동 억제 끔) | 20/20 | 1/25 | 527 | 19/20 | 1.0 | 21 |
| fly_noinh (LPi 억제 끔) | 20/20 | 5/25 | 525 | 20/20 | 1.0 | 21 |
| framediff (프레임 차분) | 20/20 | 10/25 | 563 | 15/20 | 0.1 | 3 |
| mobilenet (SSDLite-MobileNetV3) | 내일 측정 | | | | 여기선 ~45 | 3,440,060 |

읽는 법: 파리 회로는 경보가 약 0.1초 늦는 대신 **오경보가 0**입니다. 프레임 차분은 몸이 흔들리거나 물체가 멀어질 때도 다 울립니다.
`fly_noinh`가 멀어지는 물체에 오경보를 내는 걸 보면 **LPi 억제 배선이 실제로 일을 한다**는 걸 보여줄 수 있습니다.

⚠️ 주의: 임계값을 이 합성 영상으로 맞췄기 때문에 합성 결과는 파리 회로에 유리합니다. **발표에는 실제 카메라로 찍은 영상 결과를 꼭 같이 넣으세요.**
MobileNet은 이 환경에서 사전학습 가중치를 받을 수 없어 속도만 확인했습니다(정확도 미측정).

### 실제 영상 찍기 (내일)
```bash
python record.py --label loom --source <카메라>        # 공 굴리기, 사람이 걸어오기. r=녹화 시작/끝, c=부딪히는 순간 표시
python record.py --label loom_left --source <카메라>   # 왼쪽에서 다가옴 (방향 정답 포함)
python record.py --label none --source <카메라>        # 옆으로 지나가기, 멀어지기, 로봇 걷기만
```
`clips/labels.csv`에 정답이 자동 기록됩니다. 위협 영상 10개 + 안전 영상 10개 정도면 표가 그럴듯해집니다.

---

## 5. 내일 하드웨어 연결

### ESP32-S3 카메라 (Seeed XIAO ESP32S3 Sense)
1. Arduino IDE → 보드 매니저에서 **esp32 by Espressif** 설치 → 보드: **XIAO_ESP32S3**, Tools → PSRAM: **OPI PSRAM**
2. File → Examples → ESP32 → Camera → **CameraWebServer** 열기
3. 카메라 모델을 `CAMERA_MODEL_XIAO_ESP32S3`로 설정(`board_config.h` 또는 .ino 상단의 #define), `ssid`/`password`에 WiFi 입력
4. 업로드 → 시리얼 모니터(115200)에 IP가 나옴 → 브라우저에서 `http://<IP>` 열어 해상도를 **QVGA(320×240)** 로 설정
5. ```bash
   python live.py --source http://<IP>:81/stream
   ```
- 노트북과 ESP32가 **같은 2.4GHz WiFi**에 있어야 합니다. 해커톤 WiFi가 기기끼리 통신을 막으면 **휴대폰 핫스팟**을 쓰세요.
- 코드가 항상 최신 프레임만 가져오므로 WiFi가 느려도 지연이 쌓이지 않습니다.
- 카메라 없이 이 경로를 테스트하려면: `python tests/fake_esp32_stream.py` 후 `python live.py --source http://127.0.0.1:8081/stream`

### Bittle
```bash
python live.py --source http://<IP>:81/stream --robot dry                # 먼저 dry-run으로 명령만 확인
python live.py --source http://<IP>:81/stream --robot serial             # USB 케이블 (포트 자동 탐색)
python live.py --source ... --robot serial --port /dev/cu.usbserial-XXXX # Mac에서 포트 직접 지정
python live.py --source ... --robot serial --port COM5                   # Windows
```
- 보내는 명령(Petoi 시리얼 프로토콜, 115200 baud): `kbalance` 정지 자세, `kwkL`/`kwkR` 왼/오른쪽으로 걷기(1.2초 후 자동 정지), `kbk` 뒤로.
- 정책: 왼쪽 위협 → 오른쪽으로 비킴, 오른쪽 → 왼쪽, 정면 → 즉시 정지. 연속 반응 방지 2초 쿨다운. `flydog/bittle.py`의 `react()`에서 바꿀 수 있습니다.
- 포트가 안 보이면 USB 어댑터 드라이버(CH340) 설치가 필요할 수 있습니다. Petoi Desktop App에서 연결이 되는지 먼저 확인하세요.
- 블루투스 동글을 페어링해서 시리얼 포트로 잡히면 그 포트를 `--port`에 넣으면 됩니다. `--robot ble`(bleak) 모드는 **테스트하지 못한 코드**입니다. 내일은 USB가 가장 안전합니다.

---

## 6. 튜닝 (실제 카메라에서 너무 예민하거나 둔할 때)

`flydog/fly_circuit.py`의 `FlyParams`:
- `gf_threshold` (기본 0.012): 오경보가 많으면 올리고, 못 잡으면 내리세요. 화면의 GF 막대와 노란 선을 보면서 맞추면 됩니다.
- `ego_gain` (30): 로봇이 걸을 때 오경보가 나면 올리세요.
- `inh_w` (0.8): 옆으로 지나가는 사람에 반응하면 올리세요.
- `lplc2_radius` (8): 멀리서 작은 물체를 더 일찍 잡고 싶으면 줄이세요.

---

## 7. 해커톤 당일 순서 제안 (11시~4시)

| 시간 | 할 일 |
|---|---|
| 11:00–11:45 | ESP32 카메라 펌웨어 올리기, `live.py`로 스트림 확인 |
| 11:45–12:30 | Bittle USB 연결, `--robot dry` → `--robot serial`로 `kbalance`/`kwkL` 동작 확인 |
| 12:30–13:30 | 카메라를 머리에 붙이고 실제 환경에서 `gf_threshold`, `ego_gain` 튜닝 |
| 13:30–14:30 | `record.py`로 위협/안전 영상 각각 10개 이상 녹화 → `benchmark.py` 실행해 표 만들기 |
| 14:30–15:30 | 전체 데모 리허설 (공 굴리기 → 로봇이 피함), 영상 촬영 |
| 15:30–16:00 | 발표 자료: 회로 그림 + 숫자 표 + 커넥톰 출처 정직하게 |

### "기기 위에서 돌아간다" 조건에 대해
지금 구조는 **카메라(ESP32) → WiFi → 노트북에서 계산 → 로봇**입니다. 파리 회로는 64×48 해상도에 파라미터 21개, 노트북에서 프레임당 1ms 정도라서
ESP32-S3에 C로 옮기는 것도 가능한 크기입니다(MobileNet은 파라미터 340만 개). 다만 아직 옮기지는 않았고, 이 부분은 심사 기준을 보고 결정하세요.

### 시간이 남으면 (선택)
- **CPG 걸음 생성**: Bittle의 기본 걸음 대신 진동자 기반 걸음 (`m` 관절 명령)
- **원샷 학습**: 특정 물체(예: 자전거)를 한 번 보여주고 기억해 더 민감하게 반응

---

## 파일 구조

```
flydog/
  fly_circuit.py   파리 회로 (T4/T5, 자기운동 억제, LPLC2, LPi, LC4, Giant Fiber)
  connectome.py    FlyWire Codex 파일 → connectome_weights.json
  baselines.py     프레임 차분, MobileNet, 감지기 선택(make_detector)
  sources.py       웹캠 / ESP32 MJPEG / 영상 파일 / 합성 영상 소스
  synthetic.py     합성 테스트 장면 (다가옴 좌/중/우, 흔들림, 옆으로 지나감, 멀어짐, 앞으로 걷기 ...)
  bittle.py        Bittle 컨트롤러 (dry / serial / ble)
  viz.py           화살표·LPLC2·GF 막대 시각화
live.py            실시간 데모 + 로봇 + CSV 로그
record.py          벤치마크용 영상 녹화
benchmark.py       감지기 비교 → CSV + Markdown 표
tests/selftest.py  카메라 없이 동작 확인
tests/fake_esp32_stream.py  가짜 ESP32 카메라 서버
demo/              합성 영상 데모 (파리 vs 프레임 차분)
```

감지기 이름: `fly`, `fly_hand`(손 가중치 강제), `fly_noego`(자기운동 억제 끔), `fly_noinh`(LPi 억제 끔), `framediff`, `mobilenet`.

## 문제 해결
- `ModuleNotFoundError: cv2` → 가상환경 활성화(`source .venv/bin/activate`) 했는지 확인 후 `pip install -r requirements.txt`
- 웹캠 검은 화면 → `--source 1` 시도, Mac 카메라 권한 확인
- ESP32 스트림 `no frame` → 브라우저에서 `http://<IP>:81/stream`이 열리는지 먼저 확인. 다른 브라우저 탭에서 스트림을 보고 있으면 닫기(ESP32는 동시 접속 1개)
- 창이 안 뜨는 환경 → `--no-window --save-video out.mp4`

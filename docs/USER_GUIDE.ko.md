# 사용설명서

[English](USER_GUIDE.md) | [한국어](USER_GUIDE.ko.md)

**버전:** 0.2.10

## 1. 목적과 안전 범위

Pedicle Screw Simulator는 CT 확인, 척추 자동 분할, 척추경 나사못 계획 및 스크류 방향 MPR 검토를 위한 연구·교육용 데스크톱 프로그램입니다.

> 이 프로그램은 인증된 의료기기가 아닙니다. 진단, 수술, 내비게이션 또는 환자 진료의 단독 근거로 사용하지 마십시오. 모든 결과는 자격을 갖춘 의료진이 독립적으로 확인해야 합니다.

임상 DICOM이나 환자정보가 포함된 스크린샷을 공개하지 마십시오. [로컬 DICOM 데이터 안내](../data/README.md)를 확인하십시오.

## 2. 시스템 요구사항

- Python 3.12
- 제공된 실행 스크립트 사용 시 macOS, Linux 또는 Windows
- 최소 1280×760 이상의 화면 영역
- CT 용량에 맞는 충분한 RAM
- TotalSegmentator 가속을 위한 CUDA 지원 NVIDIA GPU(선택)

Standalone 빌드는 Apple Silicon macOS와 Windows x64용으로 제공합니다. Intel macOS는 지원하지 않습니다.

## 3. 설치와 실행

```bash
git clone https://github.com/grotyx/pedicle-screw-simulator.git
cd pedicle-screw-simulator
./scripts/run_app.sh
```

Windows에서는 PowerShell 실행 스크립트를 대신 사용합니다.

```powershell
git clone https://github.com/grotyx/pedicle-screw-simulator.git
cd pedicle-screw-simulator
powershell -ExecutionPolicy Bypass -File scripts\run_app.ps1
```

TotalSegmentator 선택 설치:

```bash
./scripts/run_app.sh --with-totalseg
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_app.ps1 --with-totalseg
```

점검 명령:

```bash
./scripts/run_app.sh --check
./scripts/run_app.sh --test
./scripts/run_app.sh --setup-only
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_app.ps1 --check
powershell -ExecutionPolicy Bypass -File scripts\run_app.ps1 --test
```

### macOS·Windows 단독 실행 패키지

Standalone 패키지에는 Python이 포함됩니다. Windows 10 또는 11에서 단일 파일 웹 설치
프로그램(`…-Windows-x64-WebSetup.exe`)을 실행합니다. 다운로드 크기(약 4.5 GB)를 표시하고
다운로드와 설치에 필요한 여유 공간을 확인한 뒤 최신 버전을 설치합니다. 관리자 승인 없이
사용자별로 설치되고 시작 메뉴에 RadWright Screw가 생깁니다.

오프라인으로 설치하려면 `…-Setup.exe`와 `.bin` 파일을 같은 폴더에 두고 EXE를 실행합니다.
포터블 ZIP은 전체 폴더를 압축 해제하고 실행 파일 옆에 `_internal` 폴더를 함께 두십시오.
macOS에서는 압축을 풀고 `.app`을 실행합니다.

**업데이트(웹 또는 오프라인으로 설치한 Windows 앱).** 앱을 켜고 약 8초 뒤 새 버전을 확인하고, 내려받기 전에
묻습니다. 바뀐 부분만 받습니다. 프로그램만 바뀐 업데이트는 약 90 MB이고, 4 GB인 CUDA
런타임은 바뀔 때만 다시 받습니다. 업데이트는 앱을 닫을 때(또는 **Restart now**를 고르면 바로)
설치되며, 실패하면 이전 버전으로 되돌립니다. **Help > Check for Updates...**로 직접 확인할 수
있습니다. 포터블 ZIP과 소스 설치본은 스스로 업데이트하지 않습니다.

Standalone 패키지에는 TotalSegmentator, PyTorch와 nnU-Net이 포함됩니다. Windows 설치 프로그램에는 기본 설정인 Spine Only 분할용 모델이 들어 있어 내려받기 없이 실행됩니다. Total task와 Fast 품질은 처음 쓸 때 공개 모델을 내려받고 이후에는 로컬 캐시를 재사용합니다. 자세한 내용은 [데스크톱 빌드 안내](BUILDING_DESKTOP.ko.md)를 참고하십시오.

## 4. 화면 구성

Planning 작업화면은 다음 영역으로 구성됩니다.

- **단계 레일(step rail):** 왼쪽 가장자리에 세로로 놓인 ① Study, ② Segment, ③ Plan, ④ Review 네 단계로 오른쪽 패널을 전환합니다(아래 참고) — 스스로 어떤 동작도 실행하지 않습니다
- **메인 뷰와 썸네일 세 개:** 큰 메인 뷰 하나(기본값은 3D)와 그 아래 작은 썸네일로 놓이는 나머지 세 화면. 썸네일의 확대 버튼을 누르면 그 화면이 메인 뷰로 바뀝니다("메인 뷰와 썸네일" 참고)
- **Axial, Sagittal, Coronal MPR:** crosshair, segmentation, 측정 및 스크류가 표시되는 동기화 CT 단면
- **3D 화면:** CT volume, 척추 메시, 스크류 및 선택적인 MPR plane — **Screw MPR**이 활성화된 동안에는 표준 axial/sagittal/coronal plane 대신 스크류 정렬 plane이 표시됩니다(5.8절 참고). 머리글에는 **Vertebrae / Full CT** 토글이 있습니다(5.2절 참고)
- **오른쪽 단계 패널:** 단계 레일의 각 단계에 대응하는 페이지 — Study, Segment, Plan, Review — 각 페이지는 머리글로 시작하며, 아래에서 페이지별로 설명합니다
- **도구 막대(tool palette):** 화면 왼쪽 바깥에 붙어 있는 작은 세로 도구 버튼 줄. 손잡이로 분리할 수 있고, Select, Add Screw, Distance, Angle, Screw MPR과 화면 맞춤 버튼이 들어 있습니다
- **상단 도구 모음:** 왼쪽에 **Open DICOM**, 오른쪽에 voxel 간격을 보여주는 study chip과 **RESEARCH USE ONLY** 배지

### 단계 레일

왼쪽 가장자리의 레일에는 위에서 아래로 "① Study, ② Segment, ③ Plan, ④ Review"가 나열되며, 각 단계는 이름 위에 번호가 표시됩니다. 단계를 클릭하면 오른쪽 패널에 해당 페이지가 표시됩니다. 어떤 단계든 항상 클릭할 수 있는데, study 상태와 무관하게 모든 페이지에 언제든 접근할 수 있기 때문입니다 — 레일은 이동만 담당하며, Open DICOM, Run Auto Segmentation, Plan Screws를 직접 실행하지 않습니다(해당 버튼들은 각자의 페이지에 있으며, 아래에서 설명합니다).

완료된 단계에는 체크 표시("✓ Study")가 붙습니다. 다음에 할 일은 주요 동작으로 강조되어 레일이 항상 다음 할 일을 가리키며, 현재 화면에 표시된 단계의 버튼에는 표시가 붙어 지금 어떤 페이지가 열려 있는지(다음에 할 일과는 별개로) 보여줍니다. 각 단계에 마우스를 올리면 무엇을 해야 하는지, 또는 무엇이 아직 막고 있는지 알려주는 tooltip이 나타납니다.

| 단계 | 완료 조건 | Tooltip |
|---|---|---|
| ① Study | DICOM study를 불러온 상태 | "Study loaded — open another one here", 또는 "Open a DICOM series folder" |
| ② Segment | TotalSegmentator mask가 존재(threshold fallback은 포함되지 않음) | "Run TotalSegmentator on the loaded study", 또는 "Open a DICOM series first" |
| ③ Plan | 자동으로 계획된 스크류가 존재 | "Plan screws for the selected vertebral levels", "Select vertebral levels in the Plan step", 또는 "Run segmentation first" |
| ④ Review | 스크류가 하나 이상 있고 모든 스크류가 **✓ Reviewed**로 표시됨(5.9절 참고) | "Review the screws level by level", 또는 "Plan or place screws first" |

스크류를 옮기거나 크기를 바꾸거나 다시 등급을 매기면 표시가 해제되어 ④가 다시 열립니다. 수동으로 배치한 스크류는 ③ 완료 조건에 포함되지 않으며, 자동 스크류를 지우면 이 단계는 다시 열립니다. 앞선 단계가 끝나지 않은 상태에서 나중 단계가 완료로 표시되는 일은 없습니다. 새 study를 불러오면 레일 전체가 초기화되고 패널은 Segment 페이지로 전환됩니다. TotalSegmentator 실행이 척추 라벨을 찾으면 패널은 Plan 페이지로 전환됩니다. 목록·MPR·3D에서 스크류를 선택하거나 Screw MPR을 켜면 패널은 Review 페이지로 전환됩니다 — 다만 이렇게 전환되는 것은 Screw MPR을 *켤* 때뿐입니다: 일단 켜진 뒤에는 어느 페이지로 옮겨가든 패널이 그 페이지에 그대로 머무르며, Screw MPR을 다시 끈다고 해서 그 자체로 페이지가 바뀌지는 않습니다.

### 오른쪽 패널, 페이지별 안내

모든 페이지는 머리글로 시작합니다: 작은 "Step N of 4" 줄, 페이지 제목, 한 줄 안내문입니다. 제목은 "Load a study"(Study), "Segment vertebrae"(Segment), "Plan screws"(Plan), "Review screws"(Review)입니다.

- **Study:** **Open DICOM…** 버튼, **Study** 정보 섹션, 그다음 기본적으로 접혀 있는 **Window/Level**(window/level 슬라이더와 Bone/Soft Tissue 프리셋)과 **3D Rendering**(transfer-function 프리셋과 opacity) 섹션.
- **Segment:** **Segmentation** 그룹(**Run Auto Segmentation**, **Refine boundaries against CT**, 상태 표시줄, isolate/restore 버튼 — 5.2절 참고)과 자동 isolation·3D 화면 머리글 토글에 대한 안내문.
- **Plan:** **Planning** 그룹 — 맨 위에 **Levels to plan (also shown in 3D)**(레벨 체크박스와 **All**/**Clear** 버튼, 5.3절 참고)가 있고, 이어서 모드 콤보, 안내 문구, **Plan Screws**, 상태, **Clear All Screws**가 들어 있습니다 — 그 아래에 **Insert at crosshair: Left / Right** 버튼(7절 참고), 접이식 **Planning parameters**와 **Manual Screw Defaults** 섹션이 이어집니다.
- **Review:** **Construct** 지도(아래 "구성 지도" 참고)로 시작하고, 선택한 스크류의 핵심 수치와 **✓ Reviewed** 버튼·경고 줄이 이어지며, 그다음 페이지 대부분을 차지하는 레벨별 스크류 목록이 있습니다(레이아웃은 5.9/5.10절, 수정은 6절 참고). **Measurements**는 하단에 접혀 있습니다(7절 참고).

### 3D 화면 머리글: Vertebrae / Full CT

3D 화면 머리글에는 제목 옆에 두 상태를 오가는 **Vertebrae / Full CT** 토글이 있습니다. 이 토글은 항상 실제로 화면에 보이는 상태를 그대로 반영하며 — 자동 isolation이 실패해 Full CT로 되돌아간 경우도 포함됩니다 — 이제 3D에서 CT volume 표시 여부를 결정하는 유일한 요소입니다(5.2절 참고).

### 구성 지도

Review 페이지 맨 위의 **Construct** 그룹은 계획을 레벨별로 요약합니다. 스크류가 있는 척추 레벨마다 한 행이 있으며 cranial에서 caudal 순서로 정렬됩니다. 각 행은 **Right** | 척추 | **Left** 순서로 읽고, 방사선과 MPR 화면과 맞추기 위해 Right가 지도의 왼쪽에 놓입니다. 각 스크류는 등급과 직경 × 길이를 보여주는 작은 chip입니다(예: "B  6.5×45"). 검토를 마친 스크류에는 "✓"와 얇은 윤곽선이 붙습니다(5.9절 참고). 점선으로 된 빈 칸은 그 레벨의 해당 쪽에 스크류가 없다는 뜻입니다. 레벨 없이 수동으로 배치한 스크류는 **Manual** 행에 나열됩니다. 좌우를 알 수 없는 스크류는 Right나 Left 아래가 아니라 가운데 열에 나타납니다. 스크류가 없으면 지도에 "No screws planned yet"이 표시됩니다.

chip을 클릭하면 그 스크류가 선택되고, 스크류 목록·화면·지도의 강조된 chip이 함께 따라갑니다. 지도는 목록과 같은 스크류를 읽으며, 스크류를 추가·수정·삭제하면 갱신됩니다. 요약을 돕는 도구일 뿐 임상 평가가 아닙니다.

### 메인 뷰와 썸네일

**Planning** 배치에서는 한 화면이 크게 표시되고 나머지 세 화면은 그 아래 썸네일 한 줄로 놓입니다. 둘 사이의 얇은 막대를 위아래로 끌면 크기를 바꿀 수 있고, 바꾼 크기는 기억됩니다. study를 열면 메인 뷰는 3D입니다. 화면을 메인 뷰로 바꾸려면 그 화면 머리글의 확대 버튼(⤢, tooltip "Show in the main view")을 누릅니다. 이전 메인 뷰는 썸네일이 됩니다. 썸네일 안을 클릭하면 원래 의미(crosshair, 선택)가 그대로 유지됩니다. 화면이 썸네일인 동안에는 떠 있는 확대·축소 및 오버레이 조절이 숨겨지며, 메인 뷰가 되면 다시 나타납니다. 머리글을 더블클릭하면 여전히 그 창이 최대화됩니다(아래 참고).

**Screw MPR**을 켜면 axial 화면이 메인 뷰가 됩니다. 스크류를 수정하는 곳이 oblique axial이기 때문입니다(MPR Focus 배치에서는 2×2 격자가 그대로 유지됩니다). 끄면 직접 고른 메인 뷰가 그대로 유지됩니다. 새 study를 열면 메인 뷰는 3D로 돌아가고 최대화된 창은 원래대로 돌아옵니다. MPR Focus 배치는 그대로 유지됩니다.

### 도구 막대

Select, Add Screw, Distance, Angle, Screw MPR, Fit MPR, Fit 3D는 작은 세로 도구 막대에 그룹별로 구분됩니다(Select·Add Screw | Distance·Angle | Screw MPR | Fit MPR·Fit 3D). 강조된 버튼이 현재 도구입니다. 기본 상태에서는 영상 왼쪽 바깥의 별도 줄에 붙어 있습니다. 맨 위 손잡이(⠿)를 줄 밖으로 끌면 화면 위에 떠 있는 막대로 분리됩니다. 손잡이를 왼쪽의 좁은 줄에 놓거나 더블클릭하면 다시 붙습니다. 떠 있는 막대의 이동은 초당 약 30회로 제한됩니다. 부착 상태와 떠 있을 때의 위치는 MPR Focus와 최대화를 포함한 모든 배치에서, 프로그램을 다시 켜도 유지됩니다. 3D 확대·축소와 화면 맞춤 명령은 **View** 메뉴에도 있습니다.

### Study chip과 연구 전용 배지

상단 도구 모음 오른쪽 끝에는 불러온 CT의 voxel 간격을 보여주는 chip이 표시됩니다(예: "CT · 0.39 × 0.39 × 1.00 mm", 또는 "No study loaded"). 간격만 표시하며 환자 정보는 절대 표시하지 않습니다. 그 옆의 **RESEARCH USE ONLY** 배지는 이 프로그램이 인증받은 의료기기가 아니라 연구·교육용 소프트웨어임을 항상 알려줍니다.

### 배치

배치는 **View** 메뉴(**Planning Layout** / **MPR Focus Layout**, 또는 **Layout** 선택 상자)에서 고릅니다. **Planning**은 큰 메인 뷰 하나와 썸네일 세 개를 사용합니다. **MPR Focus**는 MPR 검토를 위한 큰 2×2 배치를 사용하며, 이 배치에는 메인 뷰와 썸네일이 적용되지 않습니다.

### 방향 표시

각 MPR 창의 네 변에는 그 방향으로 바라볼 때의 해부학적 방향이 표시됩니다: **A**nterior(전방), **P**osterior(후방), 환자 **L**eft(좌), 환자 **R**ight(우), **S**uperior(상), **I**nferior(하). Axial 화면은 방사선과 관례대로 열립니다 — 전방이 위쪽, 환자 좌측이 화면 오른쪽 — 따라서 좌측 척추경은 영상의 오른쪽에 나타납니다. 글자 뒤에 작은따옴표가 붙으면 해당 축이 화면에 비스듬하다는 뜻이며, 표시는 가장 가까운 방향일 뿐 정확한 방향이 아닙니다.

계획 전에 표시가 환자의 알려진 좌우와 맞는지 반드시 확인하십시오. 이 표시는 DICOM direction cosine에서 유도하므로, 잘못 기록되었거나 사람이 수정한 시리즈에서는 틀릴 수 있습니다.

### 한 창 최대화

창 머리글을 더블클릭하거나 `Ctrl+M`을 누르면 작업 중인 창이 전체 영역으로 확대됩니다. 같은 동작으로 이전 배치로 돌아갑니다. 창이 최대화된 동안 메인 뷰를 바꾸면 그 창은 최대화된 채로 남고, 복원된 배치에는 새 메인 뷰가 적용됩니다. `Ctrl+M`은 어떤 도구를 쓰고 있든 포인터가 마지막으로 작업한 창을 따라갑니다.

### 테마

**View** 메뉴의 **Theme** 선택 상자에서 밝은 테마 하나(Soft Light)와 어두운 테마 둘(기본값인 Graphite Blue, Graphite Mint) 중 고를 수 있습니다. 선택은 다음 실행에도 유지됩니다. 세 테마 모두 평면(flat) 색을 사용하며, 도구 막대와 화면 위에 떠 있는 조절(확대·축소 조절, 3D 오버레이)은 테마를 따르는 하나의 불투명 평면 스타일을 공유합니다.

## 5. 기본 계획 과정

단계 레일의 네 페이지(4절 참고)는 이 절의 순서와 대략 대응합니다. Study는 5.1절, Segment는 5.2절, Plan은 5.3절(레벨)·5.4절(제안)·5.5절(매개변수)에 해당합니다. 생성된 제안의 검토와 수정은 5.8절 이후, Review 페이지(5.9/5.10절), 6절에서 이어집니다.

### 5.1 CT 열기

1. **Study** 페이지에서 **Open DICOM…**을 누릅니다(상단 도구 모음의 **Open DICOM** 버튼과 File 메뉴의 **Open DICOM Folder**(`Ctrl+O`)도 그대로 사용할 수 있습니다).
2. DICOM 시리즈가 들어 있는 폴더를 선택합니다. 대화 상자는 마지막으로 불러온 폴더에서 열립니다.
3. 여러 시리즈가 있으면 사용할 CT 시리즈를 선택합니다.
4. 세 MPR과 3D에서 해부학 구조와 방향이 올바른지 확인합니다.
5. 상태 표시줄과 **Study** 정보에 **Warning**(슬라이스 간격 불균일 — 대개 누락된 슬라이스 — 또는 갠트리 기울기)이 나타나면 불러오기는 완료되지만 스캔 축 방향 길이가 부정확하거나 볼륨이 기울어져 있을 수 있으니, 측정값을 신뢰하기 전에 시리즈를 확인합니다.

불러온 volume은 표시 전에 LPS(identity 방향)로 재정렬됩니다. Oblique 방식으로 촬영된 volume은 identity 방향 격자로 resampling되며, 이 경우 정보 패널에 "(oblique volume resampled)"가 표시됩니다.

### 5.2 자동 분할

1. **Segment** 페이지에서 **Run Auto Segmentation**을 누릅니다.
2. GPU를 자동으로 확인하고 필요한 경우 CPU로 다시 시도합니다. Advanced options의 **Device**는 읽기 전용 상태이며 **Automatic (not run yet)**, **GPU**, **CPU fallback**으로 표시됩니다.
3. 척추 라벨과 3D 메시가 나타날 때까지 기다립니다.
4. 스크류 계획 전에 segmentation 경계를 확인합니다.

Standalone에는 TotalSegmentator가 이미 포함되어 있습니다. 최초 모델 다운로드나 추론에 실패하면 프로그램이 이유를 표시하고 threshold fallback을 생성합니다. 대체 결과를 임상적으로 정확하다고 가정하면 안 됩니다. 소스 설치에서는 `--with-totalseg`로 AI 실행환경을 추가할 수 있습니다.

분할 라벨은 오버레이, 메시, isolation, 등급 계산, 계획에 사용되기 전에 최근접 이웃 보간으로 정규화된 CT의 identity-LPS 격자에 정렬됩니다. 전경이 CT와 겹칠 수 없는 마스크는 거부합니다. 계획도 정렬된 마스크 파일을 사용합니다. 사용할 수 없던 Guided 작업공간 선택지는 표시하지 않으며 Planning 작업공간을 유지합니다.

#### 자동 isolation과 3D 토글

TotalSegmentator 실행이 실제로 척추 라벨을 찾아내면(성공한 경우) 버튼을 누를 필요 없이 자동으로 척추를 isolate하고 패널을 **Plan** 단계로 전환합니다. Threshold fallback은 isolate할 척추 라벨 자체가 없으므로 절대 자동으로 isolate되지 않습니다. 이때 Segment 페이지의 isolate/restore 버튼은 비활성 상태로 남으며, 3D 화면 머리글 토글도 이와 일치합니다.

상태 표시줄에는 감지된 범위가 함께 표시됩니다. 예를 들어 "Segmentation ready · 7 vertebrae detected (T12–S1) · Refined (CT-guided)"처럼 나오고, 선택적인 pedicle 모델 단계가 실행된 경우 그 결과 문구가 뒤에 붙습니다(5.11절 참고).

isolate된 화면과 전체 화면은 3D 화면 머리글의 **Vertebrae / Full CT** 토글, 또는 Segment 페이지의 같은 기능 버튼(현재 상태에 따라 **Isolate Vertebrae** 또는 **Restore Full Volume**으로 표시됨) 어느 쪽으로도 전환할 수 있으며, 두 컨트롤은 항상 서로 일치합니다. 이제 3D에서 CT volume 자체가 보이는지 여부는 이 토글이 결정합니다 — **Levels to plan**(5.3절)에서 레벨을 체크하거나 해제하면 어떤 척추가 표시되는지는 바뀌지만, Full CT 모드에서 CT 자체를 가리거나 보여주지는 않습니다.

#### CT 기준 경계 정제(Refine boundaries against CT)

TotalSegmentator는 약 1.5 mm에서 추론하고 그 결과를 CT 격자로 업샘플링하므로, 1 mm 미만 해상도 연구에서는 모든 표면에 계단 모양이 남습니다. 이 계단은 해부학적 구조가 아니며, 3D 렌더링과 마스크에서 측정하는 척추경 협부 폭을 모두 왜곡합니다.

**Refine boundaries against CT**를 켜 둔 채로(기본값) 사용하면 경계 부분을 CT 자체로 다시 판정합니다. 라벨마다 안티에일리어싱을 적용하고, 표면에서 1.5 mm 이내의 복셀을 골밀도로 재배정하며, 내부 구멍을 3D로 메우고, 각 척추에서 가장 큰 연결성분만 남깁니다. 512 × 512 × 292 연구에서 약 1–2초가 추가되며 취소할 수 있습니다.

상태 표시줄에 현재 사용 중인 마스크가 `Refined (CT-guided)`, `Refined (anti-alias only)`(CT 기반 단계는 실행되지 못했지만 안티에일리어싱 단계는 라벨을 다듬은 경우), 또는 `Raw mask`로 표시되고, 정제가 건드리지 않기로 한 라벨이 함께 나옵니다. 어떤 라벨의 부피를 30 % 넘게 바꾸는 정제는 교정이 아니라 실패로 보고 거부하며, 원본 라벨을 그대로 씁니다.

모델 출력을 있는 그대로 보고 싶을 때, 예를 들어 다른 도구의 마스크와 비교할 때는 이 옵션을 끄십시오.

**분할을 교체하거나 지우면 이전 마스크의 측정값이 무효화됩니다.** 교체 시 스크류 등급은 새 마스크로 다시 계산됩니다. 척추경 폭·좁음 판정·척추체/척추경 HU·종판 각도·HU 비율과 해당 경고는 다시 측정할 때까지 지워집니다. **Clear Overlay**는 등급 계산도 해제하므로, 기존 스크류와 새로 놓은 스크류 모두 분할이 준비될 때까지 **N/A**로 표시됩니다. 스크류 형상과 최적화 출처 정보는 유지됩니다. 저장한 계획을 불러올 때도 근거 마스크를 확인할 수 없는 측정값은 지우고, 현재 분할로 가능한 등급 계산을 다시 수행합니다.

자동 분할과 자동 계획은 한 번에 하나씩 실행됩니다. 다른 작업은 완료 후 시작하십시오. 결과 적용이 끝날 때까지 다른 연구 불러오기·분할 재실행·창 닫기도 차단됩니다. 이전 연구나 마스크의 대기 중 결과는 폐기됩니다. 마스크 읽기·라벨 목록 생성·VTK 영상 변환·선택적 척추경 마스크 리샘플링·등급 계산기 생성은 백그라운드에서 수행됩니다. 색상 메시 추출·isolation·스크류 재등급은 여전히 GUI 결과 적용 중 수행되므로 큰 연구에서는 잠시 멈출 수 있습니다. 척추 작업 흐름에서는 사용하지 않는 전체 마스크 3D 표면을 만들지 않습니다.

### 5.3 척추 레벨 선택

**Plan** 페이지의 **Levels to plan** 체크박스를 사용합니다.

- 체크한 척추가 3D에 표시됩니다. 3D 화면 머리글 토글이 CT 표시 여부를 담당하므로(5.2절), 레벨 체크를 해제해도 Full CT 모드에서 CT 자체가 가려지지는 않습니다.
- **Plan Screws**는 동일하게 체크한 레벨만 사용합니다.
- **All** / **Clear**로 감지된 모든 레벨을 한 번에 체크하거나 해제할 수 있습니다.

### 5.4 자동 스크류 생성

**Plan** 페이지에서 **Plan Screws**를 누르면 수정 가능한 스크류가 목록에 바로 추가됩니다. 바로 아래의 **Clear All Screws**는 모든 스크류를 한 번에 제거합니다. 계획할 레벨에 이미 자동 계획된 스크류가 있으면 시작하기 전에 **Replace planned screws?** 확인 창이 뜨며, **Cancel**을 누르면 아무것도 바뀌지 않습니다. 직접 조정한 자동 스크류도 여전히 자동 스크류이므로 개수에 포함됩니다. **Replace**를 선택하면 새 계획이 성공적으로 끝났을 때(실패·취소·빈 결과일 때는 모두 그대로 유지) 새 스크류마다 같은 레벨·같은 쪽의 이전 자동 스크류를 대체합니다. 새 계획이 건너뛴 레벨이나 쪽의 자동 스크류는 유지되므로 빈 쪽이 생기지 않습니다. 직접 배치한 스크류와 다른 레벨의 스크류는 항상 유지됩니다.

현재 기본값:

- 길이는 25–55 mm 카탈로그에서 5 mm 간격으로 선택합니다. 팁은 스크류 자체 축을 따라 설정된 Anterior margin을 확보해야 합니다. L5에는 아래의 척추체 깊이 목표도 적용합니다.
- 권장 직경은 S1과 L3–L5에서 6.5 mm, L1–L2에서 6.0 mm, T1–T12에서 5.5 mm입니다.
- 자동 직경은 최대 7.0 mm, 수동 조절은 최대 7.5 mm입니다.

이 값은 작업을 위한 기본 설정이며 모든 환자에게 적용되는 임상 권고가 아닙니다.

#### 진입점과 스크류 길이

모든 후보의 헤드는 스크류 자체 축을 따라 뒤로 옮겨져, 그 중심선이 마지막으로 만나는 뼈 — 실제로 드릴이 시작될 후방 피질골(dorsal cortex) — 위에 놓입니다. traditional 궤적에서는 이것이 후면(posterior surface)의 lateral facet 영역, 즉 횡돌기(transverse process)와 상관절돌기(superior articular process)가 만나는 전형적인 지점에 놓입니다. 플래너는 이 지점을 segmentation mask 위에서 기하학적으로 찾는 것이며, **facet이나 transverse process를 해부학적 랜드마크로 인식하는 것이 아닙니다 — 이 지점을 신뢰하기 전에 반드시 MPR에서 entry를 확인하십시오.**

헤드 뒤쪽으로 스크류 축을 따라 15 mm 이내에 같은 척추의 뼈가 있으면(예: lamina 밑에 있고 그 사이에 공기층이 있는 경우) 도달 불가능한 것으로 보고 후보에서 제외합니다. 실제 드릴은 그 뼈를 먼저 통과해야 하기 때문입니다. 이것이 후방 접근로(dorsal approach) 규칙이며, **Optimizer**가 후보 헤드 위치에 적용하는 유일한 도달 가능성 검사입니다.

헤드가 정해지면, 기본 길이는 팁이 설정된 Anterior margin(기본 4.0 mm)만큼의 뼈를 여전히 앞쪽에 남기는 가장 긴 카탈로그 길이입니다. 이 margin은 팁에서 anterior 척추체 피질골까지 스크류 자체 축을 따라 잰 거리이며, 원위 원통 전체를 둘러싼 여유거리가 아니라 술자가 말하는 그대로의 margin입니다. 각 궤적에서는 길이 하나를 선택하며, Length 가중치(5.6절)는 궤적 간 비교에 사용합니다.

두 계획 모드에서 L5는 헤드가 안착한 궤적과 분할에서 추정한 척추체 영역의 교점을 계산합니다. 후방 교점부터 전방 교점까지 거리의 80% 지점을 목표로 삼고, 조건을 충족하는 카탈로그 길이 중 가장 가까운 값을 선택합니다. 거리가 같으면 더 짧은 길이를 선택합니다. 두 교점을 뚜렷하게 찾지 못하면 기존 최장 규격을 사용합니다. 모든 후보에 전방 여유거리를 요구합니다.

**Legacy** 플래너와 자동 per-side legacy fallback(5.6절)은 자체 탐색으로 궤적(entry, target, 직경)을 고르고 검증한 다음에야 헤드와 팁을 옮깁니다. 이때 세 가지 후보를 차례로 검토해, 검증된 스크류보다 천공이 늘지 않는 첫 번째 후보를 사용합니다. 첫째는 헤드를 스크류 자체 축을 따라 후방 피질골(dorsal cortex)에 재배치하고 팁을 Anterior margin을 남기는 가장 긴 카탈로그 길이까지 늘린 스크류로, 재배치한 헤드가 Optimizer와 같은 15 mm 후방 접근로 검사를 통과할 때만 후보가 됩니다. 둘째는 원래 헤드에서 팁만 같은 방식으로 늘린 스크류이고, 마지막은 검증된 스크류 그대로입니다. 천공이 늘지 않는다는 것은 medial 천공이 검증된 스크류보다 작거나, 같으면서 전체 천공도 늘지 않는다는 뜻입니다. 안착 조건을 충족하는 후보가 없으면 검증된 스크류를 유지합니다. Legacy는 안착한 스크류의 상위 척추 후관절 침범 등급을 확인합니다. 직경을 줄이기 전에 검증된 진입점과 목표 궤적에서 더 짧은 카탈로그 길이도 검토합니다. **Cortical bone trajectory(CBT)** 모드는 영향받지 않습니다. CBT는 자신의 진입 랜드마크(5.7절)를 그대로 유지하며, 자체 full-length 실현 가능성 검사로 후보를 선택합니다.

정제된 mask와 당시 기본 설정을 사용한 프로젝트 샘플 연구에서(0.2.4 이전 측정값이며, 0.2.4의 천공 0 기본값으로 수치가 줄 수 있습니다), 이 변경으로 스크류 수는 12개에서 13개로(S1-left가 새로 계획됨), legacy fallback은 1건에서 0건으로, 등급은 A 10 / B 2에서 A 13으로 바뀌었습니다. L5-right의 1.41 mm medial breach가 사라져 모든 스크류에서 0이 되었고, 헤드 매몰은 5–21 mm에서 0–0.2 mm로 줄었습니다. 길이(좌/우)는 L1 35/35, L2 50/45, L3 35/40, L4 40/35, L5 45/35, T12 35/25 mm가 되었으며, 이전에는 대부분의 side가 25 mm로 제한되어 있었습니다(좌측 L1, L2, L4 포함).

### 5.5 계획 매개변수(Planning parameters)

**Plan** 페이지의 접이식 **Planning parameters** 섹션에서는 자동 플래너가 스크류 크기와 위치를 정할 때 사용하는 설정을 조정할 수 있습니다(바로 옆의 접이식 **Manual Screw Defaults** 섹션에는 수동으로 추가하는 스크류의 기본 길이·직경이 있습니다). 각 값은 입력 즉시 검증되고 저장되므로(Qt `QSettings`), 프로그램을 다시 시작해도 유지됩니다.

| 항목 | 기본값 | 의미 |
|---|---:|---|
| Pedicle fill | 0.80 | 측정된 척추경 협부(isthmus) 폭 대비 스크류 직경의 비율 |
| Wall clearance | 0.0 mm | 스크류와 피질골 사이에 유지하는 최소 거리 |
| Anterior margin | 4.0 mm | 팁에서 anterior 척추체 피질골까지 남겨 두는 거리(스크류 축을 따라 측정) |
| Max convergence | 35° | 플래너가 사용할 수 있는 최대 medial 수렴각 |
| HU threshold | 123 HU | 이완(loosening) 위험 경고가 표시되는 궤적 HU 기준값 |
| Narrow pedicle (mm) | 5.0 mm | 이보다 좁으면 진입점 탐색 범위를 넓히고 해당 레벨을 narrow로 표시하는 척추경 폭 기준값 |
| Accepted breach | A 등급만 — 천공 없음 | 자동 계획에서 허용하는 가장 낮은 Gertzbein 등급입니다. "Up to B (< 2 mm)" 또는 "Up to C (< 4 mm)"를 선택할 수 있습니다. 정확히 2.0 mm인 천공은 C 등급입니다. 좁은 척추경 탐색은 외측 천공을 허용하며, Legacy의 상하 방향 예외는 아래 행에 설명되어 있습니다. 모든 스크류는 선택한 등급을 충족하고 척추관 쪽 내측 벽을 보존해야 합니다 |
| Place narrow screws even if not contained | 꺼짐 | 목표 수렴각 범위 밖까지 탐색해도 후관절 0–1등급에서 좁은 척추경 규칙을 충족하는 궤적이 없으면, Legacy는 상하 방향 천공이 있는 카탈로그 최소 규격을 경고와 함께 배치할 수 있습니다. 선택한 천공 등급과 내측 벽 여유 기준을 충족해야 합니다 |
| Parallel to upper endplate | 켜짐 | 궤적을 수평 대신 상위 종판(upper endplate)을 따라 정렬함 |
| Endplate band | 10° | 위 옵션이 켜져 있을 때 최적화기가 종판 방향에서 얼마나 벗어난 각도까지 허용하는지. 스크류와 종판 평면 사이의 실제 3차원 각도로 측정하므로, 관상면으로 기울어진 종판도 좌우를 똑같이 판정함 |
| Construct alignment | 0.30 | 스크류 헤드를 로드에 맞춰 정렬하고 레벨 간 수렴각을 맞추는 데 주어지는 가중치(5.6절 참고) |

**Reset Defaults**를 선택하면 이 표의 모든 값과 아래에서 설명하는 플래너 모드, 궤적 방식, Safety·Density 목적함수 가중치까지 모두 기본값으로 즉시 복원되고 저장됩니다. 흉추 T1–T12의 전통적 계획은 수렴각 하한을 −5°로 유지합니다. L1–L5와 S1의 전통적 계획은 기본 하한 0°를 적용합니다. 두 하한은 패널에 표시되지 않습니다.

#### 종판(endplate) 상태가 나쁠 때의 기준(reference)

"Parallel to upper endplate"는 각 레벨을 그 레벨 자체의 상위 종판(upper endplate) 적합 평면(fit)을 따라 정렬합니다 — 다만 실제 증례에서는 일부 레벨의 상연(上緣)이 애초에 깔끔한 평면이 아닐 수 있습니다: 압박골절(compression fracture)이나 Schmorl node가 표면을 평면 적합이 따라갈 수 없는 형태로 변형시키며, 이렇게 망가진 적합에 맞춰 스크류를 정렬하면 실제 종판이 아니라 그 불규칙한 형태에 맞춰 기울어지게 됩니다. 플래너는 적합 자체의 잔차(RMSE)로 두 경우를 구분합니다.

- **RMSE 1.5 mm 이하:** 적합을 신뢰하고 그대로 사용합니다 — `endplate_reference` = `own`, 경고 없음.
- **1.5–3.0 mm:** 여전히 해당 레벨 자체의 적합(`own`)을 사용하지만, rough-fit 경고("Upper endplate fit is rough (RMSE _x_.x mm) — check the sagittal view")가 함께 표시됩니다. 요추 CT 한 복셀이 약 1 mm이고, 1.5 mm는 적합이 mask 자체의 계단 노이즈와 더 이상 구별되지 않기 시작하는 지점이기 때문입니다.
- **3.0 mm 초과, 또는 적합 자체가 없음:** 이제 해당 레벨 자체의 적합은 정렬 기준으로 신뢰하지 않습니다. 이 임계값은 요추 CT 슬라이스로 두세 장 깊이에 해당하며 — 1.5 mm 경고가 다루는 계단 노이즈보다 훨씬 깊고, 실제 압박골절이나 Schmorl node가 도달하는 깊이와 비슷합니다. 대신 플래너는 위아래 두 레벨 이내에 있는 가장 가까운 적합이 양호한(well-fitted, "신뢰 가능한") 레벨들의 역거리 가중 평균을 따라 정렬합니다 — `endplate_reference` = `neighbours` — 이때 경고에는 어느 레벨에서 빌려왔는지가 함께 표시됩니다. 자체 적합이 rough했던 경우는 "Endplate reference: own upper-endplate fit too rough (RMSE _x_.x mm); aimed along T12 and L3 — check the sagittal view"이고, 자체 적합 자체가 없었던 경우는 "Endplate reference: no upper-endplate fit; aimed along T12 and L3 — check the sagittal view"입니다. 도달 범위 안에 신뢰 가능한 이웃 레벨이 전혀 없으면 — `endplate_reference` = `none` — Legacy 플래너는 수평(horizontal) 궤적으로 대체하고, Optimizer는 척추경 축을 중심으로 시상면 각도를 탐색합니다. 이때도 각각 고유의 경고가 표시됩니다: "...and no well-fitted neighbour; used horizontal sagittal trajectory"(Legacy) 또는 "...and no well-fitted neighbour; sagittal angle searched around the pedicle axis"(Optimizer)이며, 애초에 적합 자체가 없어 rough라고 할 것도 없는 경우에는 "Upper endplate unavailable; " 뒤에 같은 문구가 붙습니다.

S1과 sacrum은 이웃 레벨 기준 차용에서 양방향 모두 제외됩니다. 요천추각(lumbosacral angle)은 L5 자체의 각도와 15–30° 차이가 나므로, S1은 자신의 적합 상태와 무관하게 L5에 법선(normal)을 빌려주지도, L5로부터 빌리지도 않습니다.

실제로 어떤 기준이 쓰였든, 플래너는 종판각을 그 기준에 대해 보고합니다 — 신뢰하지 않기로 한 자체 적합을 기준으로 보고하는 일은 없습니다 — 그리고 이후 스크류의 재등급(5.9절, ScrewTool)도 같은 기준으로 같은 각도를 측정하므로 두 값이 서로 어긋나지 않습니다. 이 기준은 스크류마다 `endplate_reference`(`own` / `neighbours` / `none`)로 기록되어 Review 페이지의 Details 섹션(5.9절)에 표시되고, CSV의 `endplate_reference` 열로 내보내집니다(9절 참고).

### 5.6 궤적 최적화기(Trajectory Optimizer)

Planning parameters의 **Planner** 콤보박스는 **Plan Screws**가 사용할 두 가지 백엔드 중 하나를 선택합니다.

- **Optimizer(기본값)** — 척추경 하나마다 entry 오프셋 × 수렴각(convergence) × 두미측각(craniocaudal) × 카탈로그 길이로 이루어진 촘촘한 직선 궤적 후보 그리드를 만들고, 모든 후보를 한 번에 채점한 뒤 실현 불가능한 후보를 제외하고, 다섯 개의 정규화된(0–1) 목적함수의 가중합으로 나머지를 순위 매깁니다.
  - **Safety(안전성)** — 최소 피질골 여유거리이며 3 mm에서 포화됩니다.
  - **Density(밀도)** — 궤적 평균 HU를 100–600 HU 범위로 정규화한 값입니다. 스크류 원통 중 계획한 척추 안에 있는 복셀만 계산하므로, 원통이 뼈 밖에서 지나가는 연부조직·지방·뇌척수액은 이 값을 낮추지 않으며, 척추 안에 표본이 하나도 없는 후보는 가장 낮은 density 점수를 받습니다. CBT 플래너(아래)도 같은 값을 씁니다.
  - **Length(길이)** — 카탈로그의 가장 긴 길이 대비 스크류 길이의 비율입니다.
  - **Endplate(종판)** — 상위 종판(upper endplate)과 궤적이 얼마나 평행한지를 15° 허용오차 안에서 나타낸 값입니다.
  - **Centering(중심성)** — 궤적이 척추경 협부(isthmus) 중심에 얼마나 가깝게 지나가는지를 협부 반폭 대비로 나타낸 값입니다.
- **Legacy** — 최적화기가 추가되기 전부터 사용하던 원래의 탐욕적(greedy) entry/target 탐색 방식입니다.

기본 가중치(패널에는 명목 가중치 대비 백분율, 0–300%로 표시): Safety 100%(1.0), Density 50%(0.5), Length 20%(0.2), Endplate 30%(0.3), Centering 30%(0.3)입니다. 여섯 번째 가중치인 **Construct alignment**(기본값 30% / 0.3, 내부적으로는 `rod` 가중치)는 스크류 한 개의 채점에는 영향을 주지 않으며, 아래에서 설명하듯 여러 스크류를 계획할 때 스크류 헤드를 같은 선상에 맞추고 수렴하는 레벨들의 각도를 서로 맞추기 위해 개별 스크류 점수를 얼마나 양보할 수 있는지만 제어합니다. 패널에는 Safety, Density, Construct alignment 가중치만 슬라이더로 노출되며, Length, Endplate, Centering 가중치는 이번 버전에서 기본값으로 고정되어 있습니다.

두 전통적 플래너는 최종 진입점과 팁이 모두 척추체 중심을 기준으로 요청한 측에 있는 궤적만 배치합니다. 이 조건을 충족하는 적격 궤적이 없으면 해당 측을 건너뜁니다. 다른 적격 조건을 통과한 궤적이 있을 때만 로그에 동측 제한을 사유로 기록합니다. 이미 골내 포함 또는 카탈로그 직경 사유가 있으면 그 사유가 우선합니다. CBT는 제외합니다.

어떤 후보가 실현 가능하려면 설정된 최소 벽 여유거리를 유지해야 하고, 수렴각이 설정 범위 안에 있어야 하며, 팁 앞쪽에 설정된 Anterior margin만큼의 뼈를 스크류 자체 축을 따라 anterior 척추체 피질골까지 확보해야 합니다 — 원위부 shaft도 나머지 shaft와 마찬가지로 골내 포함(containment) 조건과 설정된 Wall clearance만 만족하면 됩니다(5.4절 "진입점과 스크류 길이" 참고). 척추경 폭이 정상 범위이면 최적화기는 피질골 천공이 없는 궤적을 요구합니다. 척추경 폭이 "Narrow pedicle" 임계값(기본 5.0 mm)보다 작거나 측정값이 불확실하면, 플래너는 해당 레벨의 기본 권장 직경부터 시작하고 진입점 탐색 범위를 넓힙니다. 정상 폭 척추경에서는 기본 격자에 선호 수렴각 범위를 충족하는 실현 가능한 후관절 0–1등급 궤적이 없으면 최적화기가 ±3 mm 격자도 탐색합니다. 대체 궤적이 필요하면 두 격자의 결과를 비교합니다. 좁은 척추경에서 최적화기는 medial(척추관 쪽) 벽과 craniocaudal 벽이 온전한 궤적을 요구합니다. 기본 설정에서는 천공을 허용하지 않습니다. "Accepted breach"를 "Up to B (< 2 mm)" 또는 "Up to C (< 4 mm)"로 설정하면 해당 등급 범위 안의 lateral(in-out-in) 천공을 허용합니다. 허용된 외측 천공이 있으면 Wall clearance를 내측 벽에 적용합니다. 골내에 포함된 스크류는 평가한 몸통 전체에서 이 여유를 확보해야 합니다. 헤드 자체는 스크류 축을 따라 후방 피질골(dorsal cortex)에 배치되며(5.4절 참고), 그 축을 따라 뒤쪽 15 mm 이내에 같은 척추의 뼈가 여전히 있으면 도달 불가능한 것으로 제외합니다. 실제 드릴이 그 뼈를 먼저 통과해야 하기 때문입니다. 5.4절의 길이 규칙에 따라 궤적마다 선택한 길이로 점수를 계산합니다. 최적화기는 단일 스크류 등급을 확인한 뒤 궤적 선택과 종판 허용 범위 완화를 결정합니다. 두 방식 모두 후관절과 수렴각 우선순위가 같으면 직경보다 좋은 등급과 작은 천공을 먼저 고려합니다. 권장 직경부터 카탈로그 최소 직경까지 어떤 직경으로도 실현 가능한 궤적을 찾지 못하면 해당 척추경은 legacy 방식으로 대신 계획되며, 스크류의 경고 목록에 "Optimizer found no feasible trajectory; legacy planner used"가 추가됩니다. 척추경 폭이 정상 범위이면 legacy 방식은 천공이 없어질 때까지 — "Up to B" 또는 "Up to C"에서는 그 등급 범위 안이면서 medial 방향이 아닌 천공이 될 때까지 — 카탈로그를 따라 직경을 줄이며, 조건을 만족하는 직경이 없으면 "no contained _side_ screw diameter in the catalogue" 이유와 함께 해당 side를 건너뜁니다. narrow 척추경에서 legacy 대체 경로도 카탈로그 최소 직경까지 직경을 줄여 보며 entry를 lateral로 옮겨 척추관 쪽으로 가장 덜 들어가는 entry를 고릅니다. 그 결과가 최적화기의 narrow 규칙을 통과할 때 — medial(척추관 쪽)·craniocaudal 천공이 없고 lateral 천공이 "Accepted breach" 등급 범위 안일 때(기본 설정에서는 천공이 전혀 없을 때) — 몸통에 설정된 벽 여유도 확인한 뒤 스크류를 배치합니다. 그렇지 않으면 기본 설정에서는 해당 side를 계획하지 않습니다: "No screw planned" 상태 문구에 그 side가 표시되고, 로그에 기준을 넘은 수치를 밝힌 이유가 남습니다(예: "narrow left pedicle: no contained trajectory (grade C, medial breach 1.2 mm) — not placed" 또는 "… (grade B, lateral breach 1.5 mm beyond the accepted grade A) — not placed"). Planning parameters에서 "Place narrow screws even if not contained"를 켜면 목표 수렴각 범위 밖을 포함해 후관절 0–1등급에서 narrow 규칙을 통과하는 궤적을 모두 확인한 뒤에만 해당 스크류를 검토합니다. 카탈로그 최소 규격의 상하 방향 천공이 선택한 등급 안에 있고 설정된 내측 벽 여유를 충족하면 배치할 수 있습니다. 해당 천공 및 배치 경고가 붙습니다. 후관절 단계(0등급과 1등급은 같은 단계), 스크류 등급, 천공 거리, 목표 수렴각 범위까지의 거리, 직경 순으로 후보를 비교합니다.

Optimizer는 종판 허용 각도를 적용하기 전에 상위 척추 후관절 0–1등급 후보를 선별합니다. 1등급 후보의 총점은 Safety 가중치의 0.25배만큼 감소합니다. 최종 후보로 남은 1등급에만 `score_components`의 `facet` 항목에 가중치를 곱하기 전의 감점을 기록합니다. 상위 척추 라벨이 없으면 0등급으로 처리합니다. 두 계획 모드에서 좁은 스크류 배치 옵션으로 허용되는 후보를 포함해 0–1등급 후보가 모두 소진되면, 다른 조건을 충족하는 2–3등급 스크류를 등급을 명시한 Safety 경고와 함께 제안할 수 있습니다. 후관절 대체 후보를 평가할 때 Optimizer는 단일 스크류 등급 검사를 통과한 후보의 가장 낮은 후관절 등급부터 종판 규칙을 적용합니다. 두 계획 모드는 낮은 후관절 등급을 우선한 뒤 목표 수렴각 범위 충족 여부를 비교합니다. 두 대체 후보가 모두 선호 범위 안에 있고 후관절 등급과 천공이 같으면 작은 Legacy 스크류가 큰 Optimizer 스크류를 대체할 수 없습니다. 우선순위, 천공, 직경이 같으면 공통 신뢰도 점수로 선택합니다.

L1–L5와 S1의 전통적 스크류 계획에서는 수렴각이 음수인 후보를 제외합니다. L5는 15–35°, S1은 20–35°를 설정 범위와 교차 적용합니다. Optimizer는 후관절 등급을 검사하고 음수 수렴각 후보를 제외한 뒤 종판 후보군을 구성하고 레벨별 수렴각 범위를 적용합니다. 기존 진입점 탐색과 카탈로그 한도에서 가능한 직경과 목표 궤적을 확인하고 목표 범위 내에서 척추체 기준 탐색을 수행합니다. 목표 범위가 비어 있거나 범위 내에서 검사에 통과하는 궤적이 없으면 설정이 허용하는 0° 이상 범위로 척추체 기준 탐색을 이어 갑니다. S1의 완화 범위는 0–35°이며 설정 범위와 교차 적용합니다. 이전 폭 판정으로 재검증할 수 있는 경우 이때도 목표 범위를 먼저 탐색합니다. 표시 폭은 현재 측정값을 유지하며, 좁음 표시와 직경 축소 경고는 스크류 선택에 적용한 판정을 따릅니다. 완화 후보의 후관절 단계, 천공 등급, 천공 거리가 같으면 목표 수렴각 범위와의 거리가 가장 작은 후보를 우선합니다. 거리가 같으면 더 큰 직경을, 직경도 같으면 더 높은 점수를 우선합니다. 설정 범위와 레벨별 범위가 겹치지 않으면 레벨의 원래 범위를 기준으로 거리를 계산합니다. 다른 조건을 충족하는 0° 이상 후보가 목표 범위 밖에 있으면 실제 각도와 범위를 담은 "Convergence window relaxed" Safety 경고를 표시합니다. 탐색에 실패하고 다른 실현 가능 조건을 충족한 발산 경로가 있으면 "no converging trajectory found" 사유로 해당 측을 보류할 수 있습니다. CBT는 설계상 외측으로 발산하므로 전통적 계획의 발산 금지 규칙에서 제외합니다(5.7절).

S1 궤적은 협부 탐색 대신 조준 방식으로 정합니다. S1 라벨에는 척추체와 후궁이 척추관을 사이에 두고 함께 들어 있고, 천골익은 대부분 sacrum으로 라벨됩니다. 그래서 협부 탐색은 후궁에 자리 잡고 천골익 방향 축을 내기 쉽습니다. 대신 목표점의 높이와 좌우 위치마다 국소 전방 피질에서 안쪽으로 들어간 점을 잡습니다. 20–40°로 수렴하고 S1 상부 종판과 평행한 해부학적 시드 직선을 이 점에서 뒤쪽으로 따라갑니다. 시드는 탐색 시작점과 축을 정합니다. 실제 S1 스크류에는 별도의 35° 상한을 적용합니다. 연속 S1 골 구간이 30 mm 이상인 직선 중 중앙 구간의 최소 골 여유가 가장 큰 직선으로 S1 척추경 중심과 축을 정합니다. 폭은 선택한 직선의 중앙 구간 골 여유의 25백분위수입니다. 그런 직선이 없거나 어떤 탐색에서도 찾지 못한 측은 이전 결과를 유지하며, 직선 방향의 종판 기울기가 45°를 넘으면 그 직선은 축상면(axial plane)에 둡니다. 골내 포함 판정은 여전히 S1 라벨만 사용하므로, sacrum으로 라벨된 천골익으로 들어가는 스크류는 천공으로 판정됩니다. "High convergence angle" 검토 경고는 S1에서 35° 초과, 다른 레벨에서 30° 초과부터 표시합니다.

같은 방향(side)에 스크류가 두 개 이상 계획되는 경우, 최적화기는 각 척추경의 상위 후보들을 다시 순위 매겨 스크류 헤드가 공통의 한 직선에 가깝게 놓이고 이웃 레벨의 수렴각이 서로 맞도록 조정합니다 — 이는 로드를 얼마나 구부리고 비틀어야 하는지를 대신 나타내는 값입니다. 이때 Construct alignment 슬라이더 가중치에 따라 스크류 자신의 최고 점수 중 최대 10%까지만 양보할 수 있습니다. 계획이 끝나면 상태 표시줄과 auto-screw 상태 줄에 "Construct: rod fit *x* mm (L), *y* mm (R) · convergence spread *a*° (L), *b*° (R)" 형식으로 결과가 표시되고, 각 스크류의 metrics에는 `score`, `score_components`, `rod_misalignment_mm`, `convergence_deviation_deg`가 함께 기록됩니다. 구조물 정렬 요약은 Optimizer 모드에서 표시합니다.

전통적 계획에 같은 측의 L5와 S1이 함께 있고 진입점의 좌우 편차가 3 mm를 초과하면, 최종 L5 진입점과 같은 좌우 좌표(LPS X)에서 S1 후방 표면을 탐색합니다. 교체 후보는 편차를 2 mm 이상 줄이고, 기존 길이 이상이어야 하며, 천공 등급과 깊이, 후관절 등급, 직경, 수렴각 범위 적합도가 같아야 합니다. 기존 궤적이 종판 허용 범위 안에 있으면 교체 후에도 이를 충족해야 합니다. 종판 허용 범위를 사용하는 경우, 교체 조건을 충족하는 후보는 범위 충족 여부를 먼저 비교한 다음 좌우 편차가 작은 순서로 선택합니다. 정렬된 스크류가 범위 밖에 있으면 "Endplate band relaxed" 경고에 측정된 편차와 설정된 허용 오차가 표시됩니다. 탐색에 실패하면 기존 스크류를 유지합니다. 전후와 높이 차이는 로드 굽힘과 다축 헤드로 조정합니다. 프로젝트 코디네이터가 정한 검토 기준은 10 mm이며, 남은 좌우 편차가 이를 초과하면 "Rod line to L5 deviates laterally by *N* mm" 경고를 표시합니다.

실행 시간은 일반적인 CT 기준 척추경 한 개당 약 2–3초이며, 다중 레벨 증례는 척추경을 하나씩 순서대로 계획하기 때문에 그만큼 더 걸립니다. 현재 버전에는 계획 중 레벨별 진행 표시가 없으며, "Analyzing vertebral pedicles...", "Analyzed N vertebrae, M with pedicle data. Planning screws...", "Planned N screw trajectories." 세 개의 큰 단계 메시지만 표시됩니다.

### 5.7 피질골 궤적(Cortical Bone Trajectory, CBT) 모드

Planning parameters의 **Trajectory** 콤보박스는 **Plan Screws**가 목표로 하는 궤적 방식을 선택합니다.

- **Traditional(기본값)** — 척추경 축을 따라가는 수렴형(convergent) 척추경 나사못이며, 위의 두 백엔드 중 어느 쪽으로도 계획할 수 있습니다.
- **Cortical bone trajectory** — pars/lamina 접합부, 즉 척추경 협부(isthmus)보다 약간 inferior·medial 지점에서 시작해 cranial·lateral 방향으로 척추체 안쪽으로 들어가는 짧고 가는 나사못으로, traditional 궤적과 정반대 방향입니다. 척추경을 가득 채우는 대신 지나가는 경로 상의 피질골 접촉에서 뽑힘 강도(pull-out strength)를 얻으며, 이 점이 골다공증 뼈에서 이 술식이 갖는 장점입니다. CBT를 선택하면 Planner 모드 설정과 무관하게 궤적 탐색 자체가 완전히 바뀌며, 최적화기의 후보 그리드도 legacy 플래너의 medial 탐색도 사용되지 않습니다.

시작 각도는 CBT 문헌을 따릅니다: cranial 각도 ≈25°, lateral 각도 ≈12°이며, 각각 ±5° 범위를 2.5° 간격으로 훑어 가장 점수가 높은 방향을 찾습니다. 임플란트 카탈로그는 직경 5.0/5.5/6.0 mm, 길이 30/35/40 mm로 traditional 카탈로그보다 가늘고 짧습니다. 후보는 safety와 density를 동일한 비중으로 채점해 순위를 매기며(피질골과의 접촉이 이 술식의 핵심이기 때문입니다), 실현 가능하려면 천공이 전혀 없고 설정된 벽 여유거리를 만족하며, 스크류 자체 축을 따라 팁 앞쪽에 설정된 Anterior margin만큼의 뼈를 남겨야 합니다 — Optimizer와 같은 전방 규칙입니다(5.6절). 동점일 경우 더 긴 스크류, 그다음 더 굵은 스크류를 우선합니다.

계획된 모든 CBT 스크류에는 다음과 같은 고정 경고가 함께 표시되어, CT에서 이 술식의 금기사항을 직접 확인하도록 안내합니다. 플래너 스스로는 이를 자동으로 판별할 수 없기 때문입니다: "CBT consensus contraindications: spondylolisthesis grade >= 3, pars defect, absent lamina/isthmus, degenerative scoliosis with vertebral rotation above grade II (Zhang 2024)". 회전 항목은 퇴행성 척추측만증의 척추 회전 등급이 II를 초과하는 경우를 뜻합니다. 실현 가능한 CBT 궤적이 없는 방향(side)은 traditional 궤적으로 대체되지 않고 그대로 제외됩니다. 두 술식은 헤드 위치가 서로 다르므로 섞어 쓰면 구조물(construct) 전체가 어긋나기 때문입니다.

CBT 스크류도 traditional 스크류와 완전히 동일한 마무리 경로를 거쳐 등급이 매겨집니다 — 5.9절과 5.10절에서 설명한 것과 같은 mask 기반 Gertzbein-Robbins 천공·벽 여유거리 판정, HU 통계, 골질 경고, facet/Heary 분류를 그대로 사용하므로, CBT 스크류의 등급과 지표는 Review 페이지와 내보내기에서 traditional 스크류와 직접 비교할 수 있습니다. 시작 각도의 근거는 Zeng 등(2024, *Orthopaedic Surgery*, CT 기반 CBT 궤적 형태계측 연구)이며, 금기사항 안내문의 근거는 Zhang 등(2024, *Asian Spine Journal*, CBT 적응증에 대한 Delphi 합의)입니다.

### 5.8 Screw MPR 검토

1. 목록, MPR 또는 3D에서 스크류를 선택합니다.
2. **Screw MPR**을 선택합니다.
3. Oblique Axial, Oblique Sagittal, Cross-section 영상을 확인합니다.
4. **Position**을 entry에서 tip 방향으로 이동하며 궤적을 확인합니다.
5. **Std MPR**을 선택하면 기본 단면으로 돌아갑니다.

Screw MPR에는 선택한 스크류가 표시됩니다. Standard MPR에는 현재 단면과 만나는 스크류가 표시됩니다.

#### 스크류 정렬 단면 움직이기

Oblique 단면은 고정되어 있지 않습니다. 스크류 정렬 검토를 벗어나지 않고 스크류 주변을 살펴볼 수 있습니다.

| 조작 | 동작 |
|---|---|
| 마우스 휠 | 스크류 축을 따라 단면 이동(**Position**과 같은 이동) |
| `Shift` + 휠 | 스크류 축을 중심으로 단면 회전 |
| 가운데 버튼 드래그 | 스크류 방향을 유지한 채 단면을 옆으로 평행이동 |
| `Ctrl/Cmd` + 휠 | 확대·축소 |
| 오른쪽 버튼 드래그 | Window/Level 조정 |

각 창의 판독값에 현재 회전각과 오프셋이 표시되므로, 움직여 놓은 화면을 기준 화면으로 착각할 일이 없습니다. 회전은 스크류가 정의하는 평면에서만이 아니라 궤적 전체에 걸쳐 medial 벽을 확인할 때 유용하고, 옆으로의 오프셋은 궤적을 몇 밀리미터 옆의 척추경 벽과 비교할 때 쓸 수 있습니다.

다른 스크류를 선택하거나 **Std MPR**로 갔다가 돌아오면 회전과 오프셋은 0으로 돌아갑니다.

#### 3D에서 보는 Screw MPR

Screw MPR이 활성화되어 있는 동안 3D 화면은 이 모드에서는 어느 창에도 나오지 않는 표준 axial/sagittal/coronal plane 표시를 세 개의 스크류 정렬 plane으로 대체합니다. 각 plane은 스크류를 중심으로 한 80 mm 정사각형으로 그려지며, 그것을 보여주는 창의 머리글 색과 같은 색으로 표시됩니다: Oblique Axial은 axial 창의 색, Oblique Sagittal은 sagittal 창의 색, Cross-section은 coronal 창의 색입니다.

Cross-section 자체는 단순한 색상 표시가 아니라 실제 텍스처가 입혀진 CT 단면으로 3D에 표시됩니다. Cross-section 창과 똑같이 **Position**, 회전, plane 오프셋을 그대로 따라가며, Study 페이지의 Window/Level 슬라이더(8절)로 렌더링됩니다. MPR 창 안에서 오른쪽 버튼 드래그로 바꾼 window/level은 그 창에만 적용되고 슬라이더 자체는 바뀌지 않으므로 3D 단면에는 반영되지 않습니다 — 3D와 창의 모습을 일치시키려면 슬라이더를 사용하십시오. 이는 **Vertebrae**와 **Full CT** 두 모드 모두에서 동일합니다(4절 참고).

선택한 스크류의 Gertzbein-Robbins 등급과 Endplate 각도를 실제로 측정하는 바로 그 척추만 해당 평면에서 열립니다. 장면 안의 다른 모든 레벨은 두 3D 모드 어느 쪽에서도 완전히 그대로 남습니다. 단면(slice) 자체는 잘린 척추 부분을 완전 불투명하게 보여주고 주변 해부 구조는 흐리게 처리하여, 지금 살펴보는 단면이 주변과 뚜렷이 구분되도록 합니다. 스크류 자체는 절대 잘리지 않습니다. Screw MPR이 열려 있는 동안 다시 만들어진 척추 메시(예: segmentation을 다시 실행한 경우)도 같은 평면에서 잘리며, **Position**을 entry에서 tip 방향으로 옮기면(또는 Cross-section 창에서 마우스 휠을 한 칸 돌릴 때마다 1 mm씩) 절단면도 함께 이동합니다. 선택한 스크류의 척추를 segmentation에서 확정할 수 없는 경우에는 단면은 그대로 표시되지만 절단은 일어나지 않습니다.

**Planes On / Off**(8절)는 현재 표시 중인 plane 세트가 표준이든 스크류 정렬이든 그대로 표시하거나 숨기며, 텍스처 단면 자체에는 영향을 주지 않습니다. Screw MPR이 활성화된 동안 3D 화면 왼쪽 위에 나타나는 **Cut View**는 카메라를 entry 쪽에서 스크류를 따라 곧장 cross-section을 내려다보도록 맞춰 줍니다 — 절단면 안에서 궤적의 위치를 한눈에 파악할 때 유용합니다. 요청했을 때만 카메라를 다시 맞추며, 스스로 화면을 움직이는 일은 없습니다. **Std MPR**은 절단과 단면을 모두 없애고 표준 plane으로 되돌립니다.

### 5.9 스크류 측정값과 등급

#### Review 페이지 구성

**Review** 페이지는 페이지 대부분을 차지하는 레벨별 스크류 목록을 중심으로 구성됩니다. 맨 위에는 **Construct** 지도가 있습니다(4절 참고). 목록 위에는 선택한 스크류의 핵심 수치가 크게 표시됩니다: 레벨과 side, 직경(그 자리에서 바로 수정 가능), 길이, 색이 있는 Gertzbein-Robbins 등급 chip, 그리고 선택한 스크류를 직접 확인했다고 표시하는 토글 버튼 **✓ Reviewed**입니다. 그 바로 아래에는 "⚠ 1 safety · 2 image"처럼 category별 경고 개수를 보여 주는(또는 "✓ No warnings") 한 줄이 접힌 채로 있다가 클릭하면 **Safety**, **Image**, **Info** 제목 아래로 묶인 전체 경고 문구로 펼쳐집니다 — 앱의 다른 모든 경고 목록과 같은 경고 문장이며, 위쪽의 핵심 수치와 공간을 다투지 않도록 기본적으로 접혀 있을 뿐입니다. ‹ › 이전/다음 이동, **Screw MPR** / **Std MPR**, **Edit**(메뉴, 6절 참고), 그리고 두 번째 줄에 단독으로 놓이는 **Delete Screw** — 이 동작 버튼들은 목록 바로 아래에 고정된 두 줄 구성으로 놓입니다. Screw MPR이 활성화되어 있는 동안에는 이 동작 버튼 아래에 두 줄이 추가로 나타납니다. 첫 줄에는 Position 슬라이더, 둘째 줄에는 Rotation 스핀박스와 Reset view 버튼이 있습니다(5.8절 참고).

목록의 열은 **#**, **Level**, **Side**(**L** 또는 **R**, 알 수 없으면 `--`), **Ped.**(측정한 척추경 폭, 머리글 tooltip에 전체 이름 표시), **Ø**, **Len**, **Grade**, **⚠**입니다. **⚠** 열은 해당 스크류의 경고 개수(0이면 빈칸)를 chip으로 표시하며, chip 색은 그 스크류가 가진 가장 심각한 category의 색(빨강 Safety, 주황 Image, 회색 Info)이고 tooltip에는 경고 문장이 category별로 묶여 나오므로, 각 행을 열지 않고도 어느 스크류를 다시 살펴봐야 하는지 한눈에 알 수 있습니다. **✓ Reviewed**로 표시한 스크류는 **#** 열에 "1 ✓"로 나타나고, Construct chip에 "✓"와 얇은 윤곽선이 붙으며, 머리글에도 집계됩니다("Screw 2 of 6 · 3 reviewed"). 스크류의 위치·크기·등급이 바뀌면 — MPR/3D에서 끌기, 진입점·끝점 수정, 직경 변경, Screw MPR 수정, 다시 계획, 등급이 달라지는 재채점 — 표시가 자동으로 해제되며, 다른 스크류를 선택하는 것만으로는 해제되지 않습니다. 모든 스크류를 검토하면 레일의 ④ Review 단계가 완료로 표시됩니다. 이 표시는 계획 JSON에 스크류별 `reviewed` 값으로 저장되며, 이전에 저장한 계획은 검토하지 않은 상태로 불러옵니다. 검토자의 기록용 표시일 뿐 임상적 검증이 아닙니다. auto/manual 출처 정보는 아래의 접이식 Details 섹션(**Source**)과 CSV 내보내기(9절)에 있습니다.

경고는 심각한 순서대로 세 category로 나뉘며, 경고 문장의 키워드로 분류합니다(알 수 없는 문장은 Info로 분류):

- **Safety** — 손상을 일으킬 수 있거나 계획이 스스로의 규칙에 반해 수용한 경우: 추정 천공 또는 "Breach distance", "Medial breach … canal side", "Narrow pedicle", "Not contained — placed only because …", "Facet violation", "Convergence window relaxed", "Cortical clearance … below …".
- **Image** — 계획의 근거가 되는 측정을 신뢰하기 어렵거나 스크류가 등급 판정을 받지 못한 경우: "Pedicle width uncertain", 종판 관련 경고("Upper endplate fit is rough", "Endplate reference: …", "Upper endplate unavailable", "Endplate band relaxed"), "PCA axis unreliable", "Not graded" / "Grade N/A", 그리고 study 단위의 "Gantry tilt", "Slice spacing is not uniform".
- **Info** — 스크류를 어떻게 골랐는지 또는 알림: "Diameter reduced …", "Prior pedicle width judgement used for planning", "Entry moved … laterally", CBT consensus 금기사항 안내, "Rod line to L5 deviates laterally by …", "Optimizer found no feasible trajectory; legacy planner used", "High convergence angle", 골질(HU) 경고, 그리고 "No estimated breach" 상태 문장(표시만 하고 개수에는 포함하지 않음).

이 category는 읽기 쉽게 경고를 분류할 뿐 임상적 위험도 평가가 아니며, 모든 계획은 여전히 CT에서 검토해야 합니다.

동작 버튼 아래에는 나머지 스크류별 지표(Convergence, Craniocaudal, Endplate, Alignment, Trajectory HU, Surface HU, Source, Body HU, Wall margin, Facet, Heary, Trajectory, Pedicle)가 접이식 **Details** 섹션에 들어 있으며, 아래에서 자세히 설명합니다 — Gertzbein-Robbins 등급 자체는 여기에 다시 나오지 않습니다. 이미 목록 위에 크게 표시되는 chip이 그 역할을 하기 때문입니다. **Measurements**(7절)는 같은 페이지 하단에 접혀 있습니다.

**Review** 페이지에는 다음 값이 표시됩니다.

- **Convergence(수렴각):** 정중선 방향으로의 axial 각도이며 부호가 있습니다. 양수는 medial(팁이 정중선을 향함), 음수는 lateral을 의미합니다.
- **Craniocaudal(두미측각):** axial 평면 위로의 궤적 상승각이며 부호가 있습니다. 양수는 cranial입니다. 스크류가 수렴하는 경우 이 값은 sagittal 투영각과 약간 다를 수 있습니다.
- **Endplate(종판각):** 실제로 측정 기준이 된 대상에 대한 궤적의 부호 있는 각도이며, 양수는 팁이 cranial 쪽, 0은 평행을 뜻합니다. "Parallel to upper endplate" 계획 옵션을 켜면 설정된 endplate band 안에서 0°를 직접 목표로 삼습니다. 기준은 보통 그 레벨 자체의 상위 종판 적합이지만, 적합이 rough하거나 없으면 대신 가장 가까운 적합이 양호한 이웃 레벨(들)이 됩니다 — 5.5절 "종판(endplate) 상태가 나쁠 때의 기준(reference)" 참고. 기준이 `own`이면 이 행은 그냥 "+2.3°"처럼 표시되고, `neighbours`이면 "+2.3° vs T12, L3"처럼 표시되며 tooltip에 빌려온 레벨이 표시됩니다. `none`은 비교할 기준 자체가 없어 각도도 없으므로 "--"로 표시됩니다.
- **Alignment(정렬):** 이 스크류가 다중 스크류 construct 안에서 어떻게 놓이는지 — 로드 선 대비 오프셋(`rod _x_ mm`)과 이웃 레벨과의 수렴각 차이(`conv ±_y_°`)를 나타냅니다. 두 값 모두 개별 스크류가 아니라 해당 쪽 전체를 설명하므로, 스크류를 하나라도 끌면 같은 쪽 모든 스크류에 대해 다시 측정되고, 하나를 지우면 남은 것들로 로드 선을 다시 맞춥니다. Optimizer가 construct를 조정한 경우에만 채워지며(5.6절 참고), Legacy 모드 스크류와 사용자가 직접 배치한 스크류는 이 행이 비어 있습니다.
- **Safety(등급):** TotalSegmentator mask 위에서 원통 표면과 척추 경계 사이 거리로 계산한 Gertzbein-Robbins 등급입니다. 등급 계산에는 HU가 전혀 사용되지 않으며, 함께 표시되는 궤적의 평균·최소 HU는 참고용 정보일 뿐입니다. 해당 스크류의 척추에 TotalSegmentator mask가 없으면 등급은 `N/A`로 표시됩니다.
- **Pedicle(척추경):** 측정된 척추경 협부(isthmus) 폭입니다. 관상 단면 및 척추경 세부영역의 폭은 협부 단면의 내접 직경으로 측정합니다. 해당 레벨이 "Narrow pedicle" 임계값보다 좁으면 빨간색으로 표시되며, 이는 플래너가 진입점 탐색 범위를 넓히고 medial 벽을 보호하면서 lateral(in-out-in) 천공은 "Accepted breach" 등급 범위 안에서만 허용했다는 뜻입니다. 폭 뒤에 `?`가 붙고 행에 "width not trusted"라고 표시되면서 같은 빨간색이 나타나는 경우는, 분석기가 그 측정값 자체를 신뢰할 수 없다고 판단한 것입니다(해당 레벨의 타당 범위를 위아래 어느 쪽으로든 벗어난 경우). 두 경우 모두 narrow 정책이 적용되지만, 신뢰할 수 있는 폭만 임상 수치로 인용됩니다.

**진입부 피질골.** 등급 산정은 헤드가 아니라, 스크류의 축이 척추에 처음 들어가는 지점에서 3 mm 지난 곳부터 시작합니다. 후방 피질골(dorsal cortex)에 배치된 헤드(5.4절)는 뼈에 들어가는 표면에 걸쳐 있으므로, 헤드를 기준으로 등급을 매기면 척추경에 도달하기도 전에 모든 스크류가 최대 자기 반경만큼의 breach로 읽히게 됩니다 — 프로젝트 샘플 연구에서 재배치된 12개 스크류 중 11개가 진입부 피질골만으로 B 또는 C 등급을 받았습니다. Gertzbein-Robbins는 척추경 벽을 평가하는 등급이며 진입부 피질골을 평가하는 것이 아니므로, 이 3 mm 진입 구간은 검사에서 제외됩니다. 이 구간은 헤드가 아니라 축이 실제로 뼈에 들어가는 지점을 기준으로 측정됩니다 — 뼈 밖으로 나와 있는 헤드는 축이 척추에 들어가기 전의 공중 구간까지 건너뛰게 되고, 뼈에 묻힌 헤드는 medial breach가 실제로 문제가 되는 협부에 한참 못 미치는 처음 3 mm만 관대하게 처리됩니다. 축이 척추 안으로 전혀 들어가지 않는 스크류는 헤드를 기준으로 등급이 매겨지므로, 그 자체로 breach로 읽힙니다. 같은 3 mm는 등급 산정에서 나오는 모든 수치 — 등급 자체, breach distance와 방향 구분, Wall margin, Trajectory HU 행의 평균/최소 HU(CSV `mean_hu` / `min_hu`) — 에서 동일하게 제외됩니다. 이는 등급이 매겨지는 모든 스크류에 적용됩니다: Optimizer와 Legacy 플래너의 자동 제안, CBT 스크류에 표시되는 등급, 수동으로 배치한 스크류, 드래그나 다른 방식으로 수정한 스크류, segmentation 이후나 계획 불러오기 시 다시 등급이 매겨지는 스크류 — 그러므로 계획된 스크류를 드래그한다고 해서 처음 계획했을 때보다 더 엄격한 규칙으로 다시 등급이 매겨지지 않습니다. 한 가지 결과로, 예전 빌드가 저장한 계획을 지금 다시 등급 매기면(이미 segmentation이 있는 상태에서 불러올 때, 또는 segmentation을 다시 실행한 뒤) 진입부 피질골이 더 이상 채점되지 않으므로 더 좋은 등급이 나올 수 있습니다(9절도 참고).

신뢰할 수 있는 척추경 폭이 Narrow pedicle 임계값 이상이면 카탈로그 최소 직경을 고려해 측정된 협부(isthmus) 폭의 80% 이하를 목표로 합니다. 폭이 좁거나 측정값이 불확실하면 해당 레벨의 기본 권장 직경부터 탐색합니다. 팁을 스크류 자체 축을 따라 anterior cortex보다 최소 4 mm 뒤쪽에 위치시키며, 길이는 25–55 mm 카탈로그에서 5 mm 간격으로 선택합니다. Wall clearance의 기본값은 이제 0 mm이며, 무천공(zero-breach) 요건(5.6절)보다 더 넉넉한 여유를 두고 싶다면 Planning parameters에서 값을 올리면 됩니다. 예전 빌드가 저장한 1.0 mm는 사용자가 고른 값이 아니라 당시 기본값이므로 최초 1회에 한해 0 mm로 이관되며 상태 표시줄에 안내가 나옵니다. 그 밖의 저장값(0.5 mm, 1.5 mm 등)과 이관 이후 사용자가 직접 지정한 1.0 mm는 그대로 존중되어 해당 스핀박스에 계속 표시됩니다. "Parallel to upper endplate" 체크박스와 그 허용오차 스핀박스(endplate band, 기본 10°)는 스크류 크기와 별개로 궤적을 수평 대신 상위 종판(upper endplate)에 맞춰 정렬하며, 두 항목 모두 Planning parameters의 크기 관련 필드 옆에 있습니다. 이 값은 작업을 위한 기본 설정이며 모든 환자에게 적용되는 임상 권고가 아닙니다.

### 5.10 스크류 골질(骨質) 지표(Screw Quality Metrics)

스크류가 segmentation을 기준으로 등급이 매겨지면, Review 페이지의 Details 섹션(Body HU, Wall margin, Facet, Heary 행)과 CSV/JSON 내보내기에 문헌에 근거한 골질·안전성 지표 모음이 표시됩니다.

- **Trajectory HU(평균/최소; 내보내기 필드 `trajectory_mean_hu`(CSV·JSON), `trajectory_min_hu`(JSON `metrics`에만)):** 스크류의 원통형 궤적을 따라(진입 구간 포함) 측정한 HU(Hounsfield unit)의 평균값과 최소값이며, 해당 스크류가 속한 척추의 label 안에 있는 복셀만 사용합니다(연부조직·지방·척추관은 제외되므로 피질골 밖에 놓인 헤드가 수치를 낮추지 않습니다). label 안에 샘플이 하나도 없으면 값이 비어 있습니다(N/A). 이는 Details의 **Trajectory HU** 행(CSV `mean_hu` / `min_hu`, 5.9절 참고)과는 별개의 수치입니다. 그 행도 같은 label 안의 복셀만 쓰지만 3 mm 진입 구간은 제외하며, label 안에 샘플이 없으면 마찬가지로 비어 있습니다.
- **Pedicle HU:** 척추경 협부(isthmus) 중심에서 10 mm 이내에 있는 궤적 샘플만으로 계산한 평균 HU입니다. 자동 계획된 스크류에서만 제공됩니다 — 수동 스크류는 기준이 될 isthmus 중심이 없기 때문입니다.
- **Vertebral body HU(척추체 HU):** 척추체 중심에 위치한 8×8×6 mm 타원체 관심영역을 해당 척추의 segmentation label과 교차시켜 계산한 평균 HU입니다. 같은 이유로 자동 계획된 스크류에서만 제공됩니다.
- **Trajectory/body HU 비율:** 궤적 평균 HU를 척추체 HU로 나눈 값입니다.
- **최소 피질골 여유거리("Wall margin"):** 스크류와 피질골 사이의 가장 가까운 거리(mm)입니다(3 mm 진입 구간 이후, 5.9절 참고).
- **Heary breach 방향:** 가장 심한 피질골 천공의 해부학적 방향 — medial, lateral, anterior, posterior, superior, inferior 중 하나입니다(Heary 2004). Side 정보가 없는 수동 스크류에서 medial/lateral 방향의 breach가 발생하면 "mediolateral"로, breach가 없으면 "none"으로 표시됩니다.
- **후관절(facet) 침범 등급(0–3):** Babu(2012) 등급을 근사한 값으로, 스크류 근위부(entry에서 가까운 1/3) 구간과 상위(cephalad) 척추의 segmentation label 사이 관계로 판정합니다 — 0은 접촉 없음, 1은 1 mm 이내로 후관절에 접함, 2는 1 mm 이하 침범, 3은 1 mm 초과 침범을 의미합니다.
- **표면 HU(Details의 "Surface HU" 행, CSV `surface_hu_low_pct` / `surface_hu_mid_pct` / `surface_hu_high_pct` / `surface_hu_samples` / `surface_hu_coverage_pct`):** 스크류 바깥 표면에서 얻은 CT 샘플 가운데 130 HU 미만, 130–249 HU, 250 HU 이상인 샘플의 비율을 "low / mid / high %"로 표시합니다. tooltip에 샘플 수가 나옵니다. 끝에 `*`가 붙으면 표면 일부가 CT 밖에 있어서, 비율은 CT 안쪽 부분만 나타냅니다. 얼마나 들어왔는지는 tooltip과 `surface_hu_coverage_pct`에 나옵니다. 샘플 구간은 축이 척추에 들어간 지점에서 3 mm 지난 곳(5.9절과 같음)부터 tip까지이며, trajectory HU와 달리 척추 label 밖의 샘플도 셉니다 — 나사산에 닿은 연부조직이나 척추관을 보여 주려는 값이기 때문입니다. 샘플마다 가장 가까운 voxel 값을 읽으므로 표면적이 아니라 샘플의 비율입니다. CT 수치일 뿐 조직 분류나 고정력 추정이 아닙니다. CT나 segmentation이 없거나 CT 안에 들어오는 샘플이 하나도 없으면 "--"로 비워 둡니다. 구간 경계는 공개된 3D Slicer 척추경 나사 교육 모듈을 따랐습니다.

측정값이 문헌 기준값을 넘으면 Details와 내보내기에 경고가 함께 표시됩니다.

| 지표 | 기준값 | 경고 | 참고문헌 |
|---|---|---|---|
| Trajectory HU (`trajectory_mean_hu`) | 123 HU 미만 | 이완(loosening) 위험 | Yamamoto 2025; Dhar 2026 |
| Vertebral body HU | 132 HU 미만 | 골다공증 | Sankar 2026 |
| Vertebral body HU | 141 HU 미만(골다공증에 해당하지 않는 경우) | 저골밀도 | Sankar 2026 |
| Trajectory/body HU 비율 | 1.0 미만 | 이완 위험 | Yang 2026 |
| 후관절 침범 등급 | 2 이상 | 후관절 침범 | Babu 2012 |

이러한 골질 관련 경고는 자동 계획된 스크류에서만 생성됩니다. 수동으로 배치한 스크류도 전체 지표 모음은 제공받지만 골질 경고는 받지 않습니다. Segmentation을 다시 실행하거나 계획을 불러올 때(이미 segmentation이 있는 경우) 계획을 다시 등급 매기면 모든 스크류의 breach distance·피질골 여유 경고가 다시 생성됩니다.

### 5.11 척추경 세부영역(Subregion) 모델(선택 사항)

**Segment** 페이지의 **Advanced options** 토글을 누르면 기본적으로 꺼져 있는 **Use pedicle subregion model** 옵션이 나타납니다. 이를 켜면 척추를 pedicle/corpus/lamina/spinous/transverse/articular 세부영역으로 분할하는 로컬 nnU-Net 모델([MICN-Lab/Spine_Subregions](https://github.com/MICN-Lab/Spine_Subregions); Da Mutten et al., *J Imaging Inform Med* 2026)을 **Model directory** 입력란(또는 `PSS_SUBREGION_MODEL_DIR` 환경변수)이 가리키는 경로에서 찾습니다. 이 경로는 `dataset.json`과 `fold_*/checkpoint_final.pth`가 있는 nnU-Net results 폴더여야 합니다.

이 기능은 소스 설치 전용입니다. `nnunetv2`가 설치된 non-frozen Python 환경이 필요하며, 메모리 요구량은 TotalSegmentator의 `3d_fullres` 설정과 비슷합니다(GPU 권장). macOS·Windows standalone 패키지는 이 기능을 지원하지 않습니다. [데스크톱 빌드 안내](BUILDING_DESKTOP.ko.md)를 참고하십시오. 참고: 현재 upstream에 공개된 Spine_Subregions release는 이 프로그램이 기대하는 nnU-Net v2 폴더 구조가 아니라 nnU-Net v1 방식의 폴더 구조를 사용하므로, 재출력(재변환)되기 전까지는 인식되지 않습니다 — 자세한 내용은 데스크톱 빌드 안내를 참고하십시오.

모델이 정상적으로 실행되면 각 방향의 척추경 협부(isthmus)를 먼저 해당 label에서 측정하고, label이 그 방향을 찾지 못한 경우에만 coronal 단면 탐색으로 대체합니다. Segmentation 상태 표시줄에는 "· pedicle model used"가 표시되거나, 모델은 실행되었지만 결과에 pedicle label이 전혀 없을 때는 "· pedicle model ran but found no pedicle voxels"가, 실행되지 못했을 때는 이유와 함께 "· pedicle model unavailable: <reason>"이 표시됩니다 — 2단계 실패가 그 아래 TotalSegmentator 결과 자체를 막지는 않습니다.

관상면 탐색은 척추체 중심 높이 주변에서 정중선이 열리는 위치를 확인하고 척추체 후벽 바로 뒤에서 협부를 측정합니다. L5에서는 정중선에 복셀이 드문드문 남은 구간도 열린 것으로 볼 수 있습니다. 열린 지점 뒤의 첫 5 mm에서 협부를 찾고, 추정 축의 삽입 방향이 발산하면 척추체 중심과 협부를 잇는 축을 사용합니다. 해당 측의 측정값이 없으면 축상면에서 실제 면적과 폭의 최솟값을 충족하고 척추체 중심과 같거나 뒤쪽에 있는 성분을 찾습니다. 척추경 분석에서는 척추 본체에서 멀리 떨어진 분리 조각을 제외합니다. L5의 기본 탐색은 관상면 높이 6 mm 이상을 요구합니다. 이전 L5 탐색에서는 높이가 더 낮은 통로도 측정하며, 기본 탐색과 축상면 탐색에서 모두 측정값을 얻지 못하면 이전 측정값을 사용합니다. L5 전통적 계획은 이전 관상면 측정값도 보관합니다. 현재 탐색에 실패하거나 후관절 2–3등급 대체 후보를 채택하기 전에 이전 형상으로 재탐색합니다. 재탐색으로 배치한 스크류에는 “Earlier L5 coronal geometry used for planning” 안내가 표시됩니다. 화면에 표시되는 분할과 스크류 채점에 쓰이는 마스크는 원래 라벨을 유지합니다.

### 5.11 기준(reference) 계획과 비교

**File → Reference Plan** 메뉴는 지금의 스크류를 같은 CT의 다른 계획과 비교합니다 — 전문가의 계획, 내 이전 계획, 비교용으로 저장해 둔 자동 제안 등입니다. 교육과 자가 점검을 위한 기능이며, 기준은 사용자가 고른 계획일 뿐 검증된 정답(ground truth)이 아닙니다.

1. **Load Reference Plan...**을 골라 계획 JSON(**File → Save Plan**으로 저장한 파일)을 엽니다. 기준 스크류는 3D에 주황색 반투명 원기둥으로 나타나며 선택하거나 수정할 수 없고, 비교 창이 열립니다. 기준 계획의 어떤 것도 내 계획에 추가되거나 함께 저장·내보내지지 않습니다.
2. 창에는 레벨과 side로 짝지은(대소문자와 공백 무시) 스크류 쌍마다 한 줄씩 나옵니다: head와 tip 거리(mm), 두 축 사이 각도, convergence·craniocaudal·길이·직경 차이(Δ = 현재 − 기준), 두 스크류 부피의 Dice 겹침. 한쪽 계획에만 있는 스크류, 레벨이나 side가 없는 스크류(서로끼리도 짝짓지 않음), 형상을 비교할 수 없는 스크류(길이 0, 직경 없음)는 그 뒤에 이유와 함께 나옵니다. 요약에는 쌍의 수와 평균이 나오고, 표준편차(±)와 95% 일치 한계는 쌍이 두 개 이상일 때만 나옵니다. 쌍이 하나도 없으면 "No comparable screws"로 표시됩니다.
3. 결과는 그 시점의 스냅샷입니다. 스크류를 움직인 뒤에는 창의 **Recompare**(또는 **File → Reference Plan → Compare with Reference**)를 누르십시오.
4. **Show Reference Screws**로 주황색 기준 스크류를 숨기거나 보이고, **Clear Reference**로 기준을 지웁니다. 다른 study를 불러와도 지워집니다.

다른 CT series에서 저장한 기준 계획은 거부합니다. 어느 한쪽 계획에 series ID가 없으면 비교는 하지만, 창에 좌표계가 확인되지 않았다고 표시됩니다 — 3D에서 주황색 스크류가 제자리에 있는지 확인하십시오. 내보낸 HTML 보고서에는 기준 스크류가 나오지 않습니다.

## 6. 스크류 수정

### 6.1 Edit 메뉴

Review 페이지의 **Edit** 버튼을 누르면 **Move entry point**, **Move tip point**, **Move whole screw**, **Cancel edit** 네 항목이 있는 메뉴가 열립니다. 앞의 세 항목 중 하나를 선택하면 head·tip·shaft를 더블클릭했을 때(6.2절)와 똑같이 선택한 스크류에서 해당 수정 모드가 시작됩니다. **Cancel edit**은 수정 모드를 종료하며, 스크류는 마지막으로 이동된 위치에 그대로 남습니다 — 이동을 취소하지 않으며, 직접 수정(6.2절)의 `Esc`와 동일하게 동작합니다. **Delete Screw**와 ‹ › 이전/다음 버튼도 같은 두 줄짜리 동작 구성 안에 있으며, **Delete Screw**는 두 번째 줄에 단독으로 놓입니다(5.9절 참고).

### 6.2 직접 수정

더블클릭 방식은 Edit 메뉴와 함께 그대로 사용할 수 있습니다.

1. 큰 head를 더블클릭하면 entry point만 이동합니다.
2. 뾰족한 tip 또는 원위부 shaft를 더블클릭하면 tip만 이동합니다.
3. 중간 shaft를 더블클릭하면 entry와 tip이 함께 이동합니다.
4. 파란 guide 손잡이를 더블클릭하면 entry를 중심으로 스크류가 회전합니다. 손잡이는 head 뒤 60 mm, 뼈 바깥쪽의 초록 guide 선 끝에 있고, 선택한 스크류에만 보입니다. 회전하는 동안 entry와 길이는 고정되고, 상태 표시줄에 convergence와 craniocaudal 각도가 표시됩니다(side가 없는 스크류는 convergence를 부호 없이 표시). guide는 조작용일 뿐이며 채점·저장·내보내기에 포함되지 않습니다.
5. 왼쪽 버튼을 누른 채 드래그합니다. 누르고 있는 동안만 움직이고, 놓으면 멈춥니다. 여러 번 다시 드래그할 수 있으며, 매번 지금 위치에서 시작하므로 다른 곳을 눌러도 튀지 않습니다.
6. 다시 더블클릭하면 이동을 종료합니다.

등급과 경고는 버튼을 놓을 때 다시 계산합니다. 이동 중에는 표, construct map, inspector에 **grading after release**가 표시되며 이전 안전 지표는 숨겨집니다. 실제로 처음 움직이면 **✓ Reviewed**가 해제됩니다. 형상이 바뀌지 않은 조작은 검토 표시를 유지하고 실행 취소 단계를 만들지 않습니다. 버튼을 놓을 때마다 하나의 실행 취소 단계가 생깁니다. 계획 저장이나 CSV/HTML 내보내기를 시작하면 진행 중인 수정을 먼저 마무리하고 최종 위치를 채점합니다. 다른 뷰로 전환하거나 다른 창을 클릭하거나 선택을 바꾸거나 `Esc`를 누르면 진행 중인 드래그를 먼저 마무리하고 해당 이동 모드를 종료합니다. 채점 후 행에는 감지된 척추 레벨이 표시되며, 새 레벨에서 측정할 수 없는 이전 레벨의 지표는 제거됩니다.
7. `Esc`를 누르면 마지막 유효 위치를 유지하고 이동 모드를 종료합니다. **Edit → Undo**(6.5)로 드래그를 시작하기 전 위치로 되돌릴 수 있습니다.

MPR에서 수정할 때 CT는 고정되고 스크류가 움직입니다. 수정 후 Screw MPR은 변경된 궤적에 다시 정렬됩니다.

Screw MPR에서는 Oblique Axial과 Oblique Sagittal 창에도 선택한 스크류의 guide 선과 파란 손잡이가 같은 모양으로 표시됩니다(Cross-section에는 없음). 손잡이를 더블클릭하고 왼쪽 버튼을 누른 채 드래그한 뒤 다시 더블클릭하면, entry와 길이를 고정한 채 그 창의 평면 안에서 entry를 중심으로 스크류가 회전합니다. 손잡이가 CT 영상 바깥에 있어도 포인터를 따라갑니다. 움직이는 동안 창은 고정되고, 끝내면 다시 정렬됩니다.

### 6.3 직경 입력

직경 입력칸에는 값을 그대로 쓰거나 축약해서 입력할 수 있습니다.

| 입력 | 결과 |
|---:|---:|
| `6.5` 또는 `6,5` | 6.5 mm |
| `65` | 6.5 mm |
| `55` | 5.5 mm |
| `60` | 6.0 mm |
| `7` | 7.0 mm |

4.0–7.5 mm 범위에서 0.5 mm 간격으로 정규화됩니다.

### 6.4 삭제

스크류를 선택하고 **Delete Screw** 또는 `Delete` 키를 사용합니다.

### 6.5 실행 취소와 다시 실행

메뉴 막대의 **Edit** 메뉴에 스크류 목록 변경을 위한 **Undo**(`Ctrl+Z`)와 **Redo**(`Ctrl+Shift+Z` 또는 `Ctrl+Y`)가 있습니다. 스크류 추가(클릭 또는 **Insert at crosshair**), 삭제, 이동(guide 손잡이 회전을 포함해 드래그 한 번 또는 편집 모드 클릭 한 번이 한 단계), 선택한 스크류의 직경 변경(같은 스크류에 연달아 바꾼 값은 한 단계), 자동 계획 결과 반영(한 번에 추가된 전체가 한 단계)이 대상입니다. 메뉴 항목에는 "Undo Delete Screw"처럼 되돌릴 단계 이름이 표시되고, 되돌릴 단계가 없으면 비활성화됩니다. 상태 표시줄에는 "Undo: delete screw"처럼 각 단계가 표시됩니다. 되돌린 스크류는 목록의 같은 위치로 돌아와 현재 분할 기준으로 grade를 다시 매기고(분할이 없으면 "N/A") 선택됩니다. 검토 표시는 undo 단계가 아닙니다. 되돌리기로 움직이지 않는 스크류는 **✓ Reviewed** 표시를 유지하고, 되살아난 스크류는 검토 전 상태로 돌아옵니다. 최근 50단계까지 보관합니다. 실행 취소 후 새로 변경하면 다시 실행할 수 있던 단계는 사라집니다. 새 검사를 열거나 계획을 불러오면 기록이 지워집니다. 스크류를 드래그하는 동안에는 실행 취소가 동작하지 않으며, 측정과 분할 편집은 기록 대상이 아닙니다.

## 7. 수동 도구

Add Screw, Distance, Angle은 도구 막대의 버튼입니다(4절 참고). **Measurements**(모드 콤보, 목록, Show Cut / Edit / Delete 버튼)는 **Review** 페이지 하단에 접이식 섹션으로 있습니다(5.9절 참고).

### Add Screw

1. **Add Screw**를 선택합니다.
2. MPR에서 entry point를 클릭합니다.
3. 같은 MPR에서 target point를 클릭합니다.
4. 새 스크류를 확인하고 수정합니다.

### 십자선에 삽입 (Insert at crosshair)

**Manual Screw Defaults**(길이, 직경, convergence, craniocaudal)로 현재 MPR 십자선 위치에 클릭 한 번으로 스크류를 놓습니다.

1. 표준 MPR에서 십자선을 entry point로 옮깁니다.
2. **Plan** 페이지의 **Insert at crosshair** 옆 **Left** 또는 **Right**를 선택합니다. side는 반드시 골라야 하며, 환자가 영상 안에서 어디에 있든 "내측" 방향을 이 선택으로 정합니다.
3. 스크류가 만들어지고 채점된 뒤 선택됩니다. convergence 양수는 tip을 내측으로, craniocaudal 양수는 두측으로 향하게 합니다. 둘 다 기본값은 0°이며 −89°~+89° 범위에서 정할 수 있습니다.

tip이 CT 밖으로 나가면 스크류를 놓지 않고 상태 표시줄에 이유를 표시합니다. 검사를 불러오기 전과 Screw MPR 사용 중에는 버튼이 비활성입니다. Screw MPR 단면은 저장된 십자선 위치를 지나지 않기 때문입니다. Manual Screw Defaults의 네 값은 다음 실행에도 기억됩니다.

### 거리와 각도

- **Distance:** 한 MPR에서 두 점을 클릭합니다.
- **Angle:** 세 점을 클릭하며 두 번째 점이 꼭짓점입니다.

측정값은 생성한 단면에 속합니다. 다른 단면으로 이동하면 숨겨지고 원래 단면으로 돌아오면 다시 표시됩니다.

- **Show Cut**으로 측정한 단면으로 돌아갑니다.
- 측정선을 클릭하면 선택되고 노란 조절점이 표시됩니다.
- 조절점을 드래그해 한 점을 수정합니다.
- **Edit**으로 전체 측정을 다시 합니다.
- **Delete** 또는 `Delete` 키로 제거합니다.
- Screw MPR이 활성화된 동안 한 측정은 점이 측정과 함께 저장되지 않는 스크류 정렬 plane 위에 있으므로 절단 위치 없이 `(screw view)`로 표시됩니다. **Show Cut**은 이동하지 않으며, 수정할 수도 조절점으로 옮길 수도 없습니다. 삭제한 뒤 Screw MPR에서 다시 측정하십시오.

### 수술 후 CT에서 스크류 추출

**Tools > Extract Screws from Post-op CT**는 불러온 CT에 이미 삽입된 스크류를 찾아 수정 가능한 스크류(source `extracted`)로 계획에 추가합니다. 다른 스크류처럼 grade가 매겨지고, MPR과 3D 화면에 그려지며, Review 페이지 목록에 나옵니다.

- 2000 HU 이상인 복셀을 금속으로 봅니다. 실제 CT에서는 금속 블루밍 때문에 rod와 tulip이 스크류 shaft보다 두껍게 보이므로, 두꺼운 금속(표면에서 3-5 mm보다 깊은 부분을 같은 거리만큼 되살린 것)을 찾아 빼면 shaft가 따로 떨어집니다. 빼기에서 건드리지 않은 금속(예: rod보다 굵은 스크류)은 단계적으로 깎아(erosion) 각 스크류를 떼어 냅니다. 길쭉하고 길이 20-70 mm, 굵기 3-10 mm이며 끝이 가늘고 head가 뒤쪽에 있으며 주로 앞뒤 방향으로 놓인 조각만 스크류로 남기고(위아래로 놓인 rod나 좌우로 놓인 cross-link는 제외), 한 축 위에서 10 mm 이내로 떨어진 두 조각은 하나로 합칩니다. 클립 같은 작은 금속은 무시합니다.
- 진입점은 shaft가 head와 만나는 뒤쪽 끝이므로 tulip은 길이에 들어가지 않습니다. 잰 직경이 4.0-7.5 mm를 벗어나면(블루밍으로 shaft가 넓어 보임) 그 범위로 맞추고, 잰 값은 스크류 메모에 남깁니다.
- 스크류마다 grade, 레벨, 좌우를 얻으려면 먼저 분할을 실행하십시오. 분할이 없으면 grade, 레벨, 좌우 없이 추가됩니다. 수술 후 CT에서는 금속이 분할을 왜곡하고 블루밍이 스크류를 넓혀 보이게 하므로, 추출한 스크류에는 grade가 참고용이라는 메모가 붙습니다. 척추경 폭은 플래너의 척추경 분석에서 오므로, 그 레벨을 자동 계획하지 않았다면 **Ped.** 열은 비어 있습니다.
- 실제 수술 후 CT 12건(1-4개 레벨의 척추경 나사 고정)에서 11건은 스크류를 모두, 나머지 1건은 8개 중 7개를 찾았고, rod나 connector를 스크류로 잘못 잡은 경우는 없었으며, 한 건에 0.4-7초 걸렸습니다(검색은 백그라운드에서 실행되므로 창은 계속 반응합니다). 진입점은 shaft와 head의 경계에 놓이고, 블루밍 때문에 직경이 0.5-1 mm 정도 크게 나옵니다. 금속 인공물 때문에 축이나 직경이 어긋날 수 있습니다. 추출한 스크류는 모두 영상과 대조해 확인하고 드래그(6.2)로 고치십시오. 결과는 임상적으로 검증되지 않았습니다.
- 이 스크류들은 Details → **Source**에 "Extracted from CT"로 표시됩니다. **Edit → Undo**(6.5) 한 번으로 추출한 스크류 전체를 되돌립니다. 도구를 다시 실행하면 같은 스크류가 한 번 더 추가됩니다.

## 8. 화면 조작

**Window/Level**(window/level 슬라이더, Bone·Soft Tissue 프리셋)과 **3D Rendering**(transfer-function 프리셋, opacity — 이전 이름은 **Validation**)은 모두 **Study** 페이지의 접이식 섹션입니다(4절 참고).

오버레이 조절(MPR 확대·축소 버튼과 3D 창의 떠 있는 버튼)은 메인 뷰와 최대화된 창에 표시되고, 화면이 썸네일인 동안에는 숨겨집니다. 사용하려면 썸네일의 확대 버튼으로 그 화면을 메인 뷰로 바꾸십시오.

### MPR

| 조작 | 기능 |
|---|---|
| 마우스 휠 | 기본 MPR 단면 이동 |
| Ctrl/Cmd + 휠 | 확대·축소 |
| `Pan` 후 왼쪽 드래그 | 영상과 표시 이동 |
| `− / + / Fit` | 축소, 확대, 화면 맞춤 |
| 오른쪽 드래그 | Window/level 조절 |
| 머리글 더블클릭 또는 `Ctrl+M` | 이 창을 최대화, 다시 누르면 복원 |

Screw MPR에서는 휠과 가운데 버튼 드래그가 스크류 정렬 단면을 움직입니다. 5.8절을 참고하십시오.

### 3D

| 조작 | 기능 |
|---|---|
| 왼쪽 드래그 | 회전 |
| 마우스 휠 | 확대·축소 |
| 오른쪽·가운데 버튼 드래그, Shift+드래그, 또는 `Pan` 후 드래그 | 모델 이동 |
| 해부학 구조 더블클릭 | 해당 위치로 초점 이동 |
| `Reset View` | 초기 sagittal 방향 복원 |
| `Vertebra Transparency` | 내부 스크류 표시 정도 조절 |
| `Planes On / Off` | MPR plane 표시·숨김 — Screw MPR이 활성화되어 있으면 스크류 정렬 plane |
| `Rod Line` | 각 쪽 로드 선을 3D와 sagittal·coronal plane(점선)에 표시·숨김 (기본값 꺼짐, 아래 참고) |
| 머리글 더블클릭 또는 `Ctrl+M` | 3D 창을 최대화, 다시 누르면 복원 |

Screw MPR이 이 plane들의 내용과 절단 방식을 어떻게 바꾸는지는 5.8절을 참고하십시오.

**Rod Line**(왼쪽 위, Reset View 옆)은 스크류가 두 개 이상인 쪽마다 스크류 head를 지나는 최적 직선을 첫 head와 마지막 head보다 5 mm씩 더 길게 그립니다. Alignment 수치가 기준으로 삼는 바로 그 선이며(5.9절 Alignment 참고), 스크류를 추가·이동·크기 변경·삭제할 때마다 다시 맞추고 새 study를 열면 지워집니다. 3D에서는 가늘고 반투명한 튜브로, sagittal과 coronal plane에서는 선이 단면 안에 놓이는 일이 드물기 때문에 점선 투영으로 그립니다. Axial과 Screw MPR plane에는 표시하지 않습니다. 정렬을 판단하기 위한 이상화된 직선일 뿐 로드 벤딩 계획이 아닙니다. 토글 상태는 세션 사이에 저장되지 않습니다.

볼륨 렌더링은 Windows와 Linux에서 GPU를, macOS에서는 CPU 레이캐스터를 사용합니다. macOS는 OpenGL→Metal 변환 계층이 3D 텍스처 업로드에서 멈추기 때문입니다. 선택은 자동이며 로그에 기록됩니다.

### Virtual X-ray

**View → Virtual X-ray...** 를 누르면 불러온 CT의 투영 영상 두 장을 나란히 보여 주는 별도 창이 열립니다. 계획이 수술 중 투시 영상에서 어떻게 보일지 확인하는 용도입니다. **AP**(빔이 환자의 전후 방향, 환자 오른쪽이 화면 왼쪽)와 **Lateral**(빔이 좌우 방향, 앞쪽이 화면 왼쪽)이며, 두 영상 모두 위쪽이 상방입니다. 가장자리 글자는 MPR 화면과 같은 방식으로 환자 축을 표시합니다.

| 조작 | 기능 |
|---|---|
| `Ray-sum` | 빔 방향의 평균 감쇠값, 방사선 사진과 비슷함(기본값) |
| `MIP` | 빔 방향에서 가장 밝은 복셀 |
| `Screws` | 계획된 스크류 표시/숨김. 직경 그대로 3D와 같은 색으로 그리며, 선택한 스크류는 노란 테두리로 강조 |
| `Refresh` | 두 투영 영상을 다시 계산 |

창은 작업하는 동안 열어 둘 수 있습니다. 스크류를 추가·이동·크기 변경·삭제·선택하거나 새 study를 열면 다시 그립니다. 이 영상은 CT의 평행 투영이며 보정된 투시 영상이 아닙니다. 빔 발산이나 확대 효과가 없습니다. CT 축이 환자 축에서 2°보다 많이 기울어져 있으면 창에 그 사실을 표시하며, 이때 가장자리 글자는 근사값입니다.

### 키보드 단축키

| 키 | 기능 |
|---|---|
| `Ctrl+O` | DICOM 폴더 열기 |
| `Ctrl+S` | 계획 저장 |
| `Ctrl+L` | 계획 불러오기 |
| `Ctrl+Z` | 마지막 스크류 변경 실행 취소(6.5) |
| `Ctrl+Shift+Z`, `Ctrl+Y` | 마지막으로 취소한 스크류 변경 다시 실행(6.5) |
| `Ctrl+Q` | 종료 |
| `Ctrl+M` | 마지막으로 작업한 창 최대화, 다시 누르면 복원 |
| `R` | Reset Camera: MPR 화면과 3D 화면 맞춤(입력란에 입력 중에는 동작하지 않음) |
| `Esc` | 스크류 편집, 스크류 포인터 이동 잠금, 진행 중인 측정 편집 취소 |
| `Delete` | 선택한 스크류 또는 측정 삭제(입력란에 입력 중에는 동작하지 않음) |

## 9. 저장과 내보내기

- 계획을 JSON 형식으로 저장하고 불러옵니다.
- 지원되는 계획 표를 CSV로 내보냅니다.
- 지원되는 골 표면을 STL로 내보냅니다.
- 계획을 단일 HTML 보고서 파일로 내보냅니다(아래 참고).

계획 파일은 schema version 3을 사용하며, 각 스크류에 5.10절 "스크류 골질 지표"에서 설명한 골질·안전성 지표(trajectory/pedicle/body HU, HU 비율, 최소 wall 거리, Heary breach 방향, facet 침범 등급)를 담는 `metrics` 필드가 추가되었습니다. schema version 2에서는 각 스크류에 `mean_hu`, `min_hu`, `warnings`, `source`가 추가되었습니다. 이전 버전으로 저장한 계획 파일도 계속 불러올 수 있으며, 이미 segmentation이 있는 상태에서 계획을 불러오면 즉시 다시 등급이 매겨져 측정 가능한 schema v3 지표가 다시 계산됩니다. 근거 마스크를 확인할 수 없는 분석 측정값은 지워집니다. 이렇게 다시 등급이 매겨지면 진입부 피질골이 더 이상 채점되지 않으므로(5.9절 참고) 예전 빌드가 저장한 계획이 더 좋은 등급으로 나올 수 있습니다 — 계획 파일 자체는 바뀌지 않습니다. CSV 내보내기에는 이름이 변경된 `convergence_angle_deg`, `craniocaudal_angle_deg` 열, `mean_hu`, `min_hu`, `source`, `warnings` 열, schema v3 지표 열인 `trajectory_mean_hu`, `pedicle_mean_hu`, `body_mean_hu`, `hu_ratio`, `min_wall_mm`, `heary_direction`, `facet_grade`에 더해, 새로 추가된 마지막 열 `endplate_reference`(`own` / `neighbours` / `none`; 해당 스크류에 종판 기준이 기록된 적이 없으면 빈칸 — 예를 들어 척추경 분석이 없는 레벨에 수동으로 배치한 스크류(계획된 적도 없고 계획된 레벨에서 두 레벨 이내도 아닌 경우, 또는 segmentation을 다시 실행한 뒤에 배치되어 분석이 폐기된 경우), 또는 이전 버전이 저장한 계획에서 온 스크류)가 포함됩니다. 이 열은 `endplate_angle_deg` 열이 어느 기준을 대상으로 측정되었는지 나타냅니다(5.5절 "종판(endplate) 상태가 나쁠 때의 기준(reference)" 참고). 그 뒤에 표면 HU 열 다섯 개(`surface_hu_low_pct`, `surface_hu_mid_pct`, `surface_hu_high_pct`, `surface_hu_samples`, `surface_hu_coverage_pct`, 5.10절 참고)가 붙습니다. 같은 분할 안에서는 재등급 시 다시 측정할 수 없는 플래너 측정값을 유지합니다. 분할을 교체·삭제하거나 저장한 계획을 불러오면 해당 측정값이 무효화됩니다(5.2절). 불러온 스크류는 다시 검토해야 합니다. 각 스크류에는 **✓ Reviewed** 표시를 담는 `reviewed` 값도 저장됩니다(5.9절). schema version 3 안에서 추가된 키이므로, 이 값 없이 저장된 계획을 불러오면 모든 스크류가 검토하지 않은 상태가 됩니다.

저장·불러오기·내보내기 대화상자는 마지막으로 계획에 사용한 폴더(처음에는 문서 폴더)에서 열리며, 응용 프로그램 폴더에서는 열리지 않습니다. 계획 파일은 DICOM Series Instance UID를 일방향 SHA-256 해시(`series_uid_sha256`)로만 기록합니다. 다른 series에 계획을 불러올 때 경고하기에는 충분하지만 PACS에서 조회할 수는 없습니다. 원본 UID가 들어 있는 이전 계획도 그대로 불러오며 같은 방식으로 검사하고, 다시 저장하면 해시만 기록됩니다.

**File > Export Report...**(CT를 불러오면 활성화)는 하나로 완결된 HTML 파일을 만듭니다. 프로그램 버전과 날짜, 연구 전용 안내 문구, voxel 간격과 영상 크기, 계획에 영향을 준 플래너 설정(플래너 모드, 궤적, 허용 breach 등급, 좁은 척추경 기준, 포함되지 않아도 좁은 스크류를 배치할지 여부), 스크류당 한 행인 표(레벨, 좌우, 출처, 직경 x 길이, 등급, breach, 내측 breach, 궤적 HU, 경고), 구성 지도, 네 화면의 스크린샷이 들어 있습니다. 브라우저로 열 수 있으며 HTML만 지원하고 PDF 내보내기는 없습니다. 캡처하지 못한 화면에는 "image unavailable"이 표시됩니다. 보고서에는 환자 이름, ID, 날짜, series UID, 파일 경로가 들어 있지 않지만 스크린샷에는 CT와 계획이 보이므로, 이 파일도 [SECURITY.md](../SECURITY.md)에 따라 임상 관련 데이터로 취급하고 공유 전에 확인하십시오.

계획 파일, 스크린샷과 3D 메시는 DICOM 헤더가 없어도 환자와 연결될 수 있으므로 공유 전에 확인하십시오.

## 10. 문제 해결

### CT가 너무 작게 보임

`+`를 사용하거나 `Pan`을 활성화해 이동한 후 `Fit`을 누릅니다. 전체 MPR은 **Fit MPR**로 초기화합니다.

### TotalSegmentator가 느리거나 메모리가 부족함

- 가능한 경우 CUDA GPU를 사용합니다.
- 메모리를 많이 사용하는 다른 프로그램을 종료합니다.
- Total task나 Fast 품질을 처음 쓸 때는 모델 다운로드가 끝날 때까지 기다립니다. 이후에는 캐시된 모델을 재사용합니다.
- 저해상도 segmentation은 경계 정확도를 낮출 수 있습니다.

### 3D 화면이 느리거나 끊김

사용 가능한 GPU 컨텍스트가 없으면 — 원격 데스크톱, 가상 머신, 소프트웨어 OpenGL 환경 — 볼륨 렌더링이 CPU 레이캐스팅으로 전환됩니다. 프로그램은 이를 감지해 볼륨을 자동으로 다시 다운샘플링하므로 화면은 세부 묘사를 줄인 채 반응성을 유지합니다. 이때 로그에 `render mode=cpu-raycast`가 기록됩니다. 완전한 화질로 보려면 GPU 드라이버가 정상인 컴퓨터에서 직접 실행하십시오. `Vertebra Transparency`를 낮추거나 `Planes Off`로 두어도 부하가 줄어듭니다.

### 특정 스크류가 생성되지 않음

받아들일 수 있는 궤적을 찾지 못하면 플래너는 해당 side를 건너뜁니다. 가장 흔한 이유는 **Accepted breach** 등급(기본 설정에서는 천공 없음) 안의 궤적이 없는 경우입니다. narrow 척추경에서는 스크류가 medial 또는 craniocaudal 방향으로 천공하는 경우에도 건너뜁니다(5.6절). auto-screw 상태 줄의 "No screw planned:" 뒤에 건너뛴 side가 모두 표시되고, 로그에 이유가 기록됩니다. Segmentation을 확인한 뒤 스크류를 수동으로 추가하거나 수정하십시오. **Accepted breach**를 완화하거나 **Place narrow screws even if not contained**(5.5절)를 켜는 것은 해결책이 아니라 의도적인 안전성 절충입니다.

### 골절된 종판과 스크류가 평행하지 않음

어떤 레벨의 상연(上緣)이 압박골절이나 Schmorl node로 손상되어 있으면, 플래너가 그 레벨의 스크류를 자체 종판이 아니라 이웃 레벨의 종판을 따라 정렬할 수 있습니다 — 5.5절 "종판(endplate) 상태가 나쁠 때의 기준(reference)" 참고. Review 페이지의 경고 줄(예: "⚠ 1 safety · 2 image", 5.9절)을 펼쳐 **Image** 아래에 "Endplate reference: …" 경고나 "Upper endplate unavailable; …" 경고(Legacy 플래너는 "used horizontal sagittal trajectory", Optimizer는 "sagittal angle searched around the pedicle axis")가 있는지 확인하십시오. Details 섹션의 Endplate 행 자체에는 `own`/`neighbours`/`none`이라는 글자가 그대로 나오지 않습니다 — `own`이면 그냥 각도("+2.3°")만 표시되고, `neighbours`이면 각도 뒤에 빌려온 레벨이 붙어("+2.3° vs T12, L3") tooltip에도 표시되며, `none`이면 비교할 기준 자체가 없어 "--"로 표시됩니다. 기준값 자체(`own`/`neighbours`/`none`)는 CSV 내보내기의 `endplate_reference` 열에서만 문자 그대로 확인할 수 있습니다(9절 참고). 이는 자체 적합을 신뢰할 수 없는 레벨에서 나타나는 정상적인 동작이며 버그가 아닙니다 — 어느 경우든 sagittal 화면에서 궤적을 직접 확인하십시오.

### 실행 문제

```bash
./scripts/run_app.sh --check
```

로그 위치는 실행 방식에 따라 다릅니다.

- **소스 빌드(`python main.py` 또는 `run_app.sh`로 실행)**: 프로젝트 디렉터리 안의 `logs/app.log`.
- **macOS 패키지 빌드**: `~/Library/Logs/PedicleScrewSimulator/app.log`.
- **Windows 패키지 빌드**: `%LOCALAPPDATA%\PedicleScrewSimulator\logs\app.log`.

해당 파일의 마지막 부분을 확인하십시오. 예시:

```bash
tail -100 logs/app.log
```

```powershell
Get-Content "$env:LOCALAPPDATA\PedicleScrewSimulator\logs\app.log" -Tail 100
```

문제를 보고할 때 운영체제, Python 버전, 재현 과정 및 비식별화한 로그를 포함하십시오. 임상 데이터를 첨부하지 마십시오.

## 11. 버전, 제작자 및 학술 인용

**Help → About Pedicle Screw Simulator**에서 설치된 버전, 제작자, 소속, 이메일, 홈페이지, 소스 저장소, MIT License와 연구용 안내를 확인할 수 있습니다.

- 제작자: Sang-Min Park, MD, Ph.D.
- 조직: 분당서울대학교병원
- 학술 소속: 서울대학교 의과대학
- 홈페이지: [https://sangmin.me](https://sangmin.me)
- 학술 인용: [`CITATION.cff`](../CITATION.cff) 참고
- 변경 이력: [`CHANGELOG.ko.md`](../CHANGELOG.ko.md) 참고

## 12. 계획 검증

`scripts/validate_plans.py`는 예측 계획(자동 플래너 결과 또는 수련의 계획 등)을 기준 계획(전문가 계획, ground truth)과 비교하여, 척추경 나사못 계획 문헌에서 사용하는 편차 지표를 산출합니다: 진입점·팁점 평균절대편차(MAD), 두 나사못 축 사이의 3차원 각도, 수렴각(convergence)과 두미측각(craniocaudal) 차이, 직경·길이 일치도(Bland-Altman 편향 및 95% 일치한계), 척추경 중심 오프셋, 나사못 부피 Dice 중첩도입니다.

저장소 루트에서, 데스크톱 앱 밖에서 저장된 두 계획 JSON 파일로 실행합니다.

```bash
python scripts/validate_plans.py --pred pred_plan.json --ref ref_plan.json --out report
```

콘솔에 전체 코호트 요약(`key: value` 형식)을 출력하고 다음 파일을 생성합니다.

- `report.csv` — 매칭된 나사못마다 한 행씩, `level, side, head_mad_mm, tip_mad_mm, axis_angle_deg, convergence_delta_deg, craniocaudal_delta_deg, diameter_delta_mm, length_delta_mm, pedicle_center_offset_mm, dice` 열을 포함합니다.
- `report.json` — 코호트 요약(매칭/비매칭 개수, MAD 및 축 각도 평균·표준편차, 직경·길이 편향과 95% 일치한계, 평균 Dice)입니다.

두 계획의 나사못은 척추 레벨과 방향(side)으로 매칭됩니다. Dice 계산에 사용하는 래스터화 격자 크기는 `--voxel-mm`으로 조절할 수 있으며(기본값 `0.5` mm), 격자를 성기게 하면 계산은 빨라지지만 길거나 가는 나사못에서는 중첩도가 약간 과소평가될 수 있습니다.

**수치 해석.** 절대적인 합격/불합격 기준은 없으며, 사람 평가자들 사이의 편차 범위와 비교해 판단해야 합니다. 평가자 간 일치도 문헌(Scherer 2022)에 따르면, 동일 증례를 독립적으로 계획한 전문가들 사이에서도 진입점은 평균 약 4.9 mm, 팁점은 평균 약 4.4 mm 차이가 나며, 축 각도 차이는 평균 약 5.3°입니다. 예측 계획이 기준 계획과 대략 이 범위 내에서 차이 난다면 평가자 간 변동성과 부합하는 수준이며, 이를 크게 벗어나는 편차는 플래너 결과나 기준 계획 자체를 다시 검토할 필요가 있음을 시사합니다.

### 12.1 계획 기본값 비교

`scripts/compare_planning_defaults.py`는 0.2.4의 계획 기본값이 본인의 증례에서 무엇을 바꾸는지 보여 줍니다. 척추경 분석을 한 번 하고, 같은 분석 결과로 자동 플래너를 두 번 실행합니다. **previous**(B등급 및 좁은 척추경 배치 옵션 활성화)와 **current**(배포 기본값)를 비교합니다. 두 실행 모두 현재 플래너의 등급과 내측 벽 제한을 적용합니다. 검증이 아니라 보고서이므로 결과와 상관없이 종료 코드 0을 반환하며, 척추 레벨과 숫자만 출력합니다(경로·DICOM 메타데이터 없음).

```bash
python scripts/compare_planning_defaults.py --ct <ct> --mask <vertebra mask> [--pedicle-mask <pedicle mask>] [--levels L3,L4] [--csv out.csv]
```

한 행은 한 레벨의 한쪽입니다. `PREVIOUS`와 `CURRENT`는 `placed <직경>x<길이> <등급> med <mm> lat <mm>`(내측·외측 천공) 또는 `skipped: <사유>`로 표시됩니다. `CHANGE`는 `same`, `smaller screw`, `now skipped`, `now placed`, `different trajectory` 중 하나입니다. 요약에는 각 설정에서 배치된 나사못 수와, 새로 건너뛴 쪽을 사유별로 묶은 결과가 나옵니다.

"previous"는 근사입니다. 0.2.3은 레거시 플래너가 배치한 정상 폭 나사못에서 척추관 쪽(내측) 천공도 허용했는데, 이는 더 이상 켤 수 없으므로 그런 쪽은 건너뜀 또는 위치 이동으로 나타날 수 있습니다.

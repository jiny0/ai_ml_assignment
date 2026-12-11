# 수어 영상 후보 목록 (YouTube)

검색일: 2026-12-11 · 검색어: 수어/수화 + 안녕하세요, 만나서 반갑습니다, 잘 부탁드립니다, 인사말, 자기소개
✔ = 직접 확인 후 선택한 영상 (2026-12-11). 구간·거울모드는 scripts/p1_create_raw_keypoints.py 의 SIGN_SOURCES / MULTI_SOURCES 와 같습니다.
처음 목록은 제목과 채널만 보고 고른 후보입니다. **사용 전 직접 재생해서** 아래 항목을 확인하세요.

- [ ] 실제로 해당 문장을 한국수어로 하는가 (ASL·태국 수어 등 제외)
- [ ] 상반신과 두 손이 화면 안에 다 나오는가
- [ ] 거울모드(좌우 반전) 영상인가 → 반전 영상이면 표시해 두기
- [ ] 같은 사람이 여러 영상에 나오지 않는가 (클래스당 서로 다른 사람 5명 이상 목표)

사용(✔) 여부와 자를 구간(시작~끝 초)을 채워 두면 보고서 출처 표와 데이터셋 설명에 그대로 쓸 수 있습니다.

## hello — 안녕하세요
| 사용 | 영상 | 채널 | 구간 | 메모 |
|---|---|---|---|---|
| ✔ | https://youtube.com/shorts/pLxvxWVDM4I | 유손생 | 28~34초 | 거울모드(추출 시 좌우 반전) |
| ✔ | https://youtube.com/shorts/yiRfYfW71W8 | 주넌쌤의 수어놀이터 | 10~12초 | |
| ✔ | https://youtube.com/shorts/DNJkQaRTuwA | 대전광역시립손소리복지관 | 25~29초 | |
| | https://youtube.com/shorts/YeAmMBrN1c4 | KSL DEAF 글로벌 수화 | | |
| ✔ | https://www.youtube.com/watch?v=6J5oNZ131ds | 수야호 | 4~9초 | 0:17 |
| ✔ | https://www.youtube.com/watch?v=LgJSXsn-agI | 장애학생지원센터 | 27~30초 | 0:49 |
| | https://youtube.com/shorts/vLQyCf-kL4M | MONU.C 모누씨 | | |
| ✔ | https://youtube.com/shorts/cEw1osyQ-Ek | 큰손요정 | 4~8초 | 거울모드(추출 시 좌우 반전) |
| | https://youtube.com/shorts/pAVLJh-V3EI | 조현근 | | |

## nice_to_meet_you — 만나서 반갑습니다
| 사용 | 영상 | 채널 | 구간 | 메모 |
|---|---|---|---|---|
| ✔ | https://youtube.com/shorts/dEIVBu6DxCg | 유손생 | 0~2초 | 거울모드(추출 시 좌우 반전) |
| ✔ | https://youtube.com/shorts/NF3lDJnONTs | 다정다감 서귀포 | 6~9초 | |
| ✔ | https://youtube.com/shorts/LVJnz2YPhp8 | 링키지랩 | 3~7초 | |
| | https://youtube.com/shorts/hORQszetTP4 | 특수교육전도사 | | |
| ✔ | https://youtube.com/shorts/8V8QfK9R8Lo | 느루로그 | 3~6초 | |
| | https://youtube.com/shorts/1Z04aLfWeYA | 루시아910 | | 학습 중인 일반인 |
| ✔ | https://youtube.com/shorts/CaBt4EoDFAQ | 표지네 | 32~35초 | 인사말 3개 포함, 구간 자르기 |
| ✔ | https://youtube.com/shorts/0I1M-_U3vXo | 주넌쌤의 수어놀이터 | 0~5초 | 안녕하세요+반갑습니다 연속 → 분할해 hello·nice 둘 다 사용 |
| ✔ | https://youtube.com/shorts/9Y4g6gCG-pQ | 큰손요정 | 0~7초 | 거울모드(추출 시 좌우 반전), 안녕하세요+반갑습니다 연속 → 분할해 hello·nice 둘 다 사용 |

## please_regards — 잘 부탁드립니다
| 사용 | 영상 | 채널 | 구간 | 메모 |
|---|---|---|---|---|
| ✔ | https://youtube.com/shorts/cquUC-P1QGw | 유손생 | 0~2초 | 제목에 "거울모드" → 좌우 반전 |
| ✔ | https://youtube.com/shorts/GcUPuwVRdFw | 큰손요정 | 0~4초 | 거울모드(추출 시 좌우 반전) |
| ✔ | https://www.youtube.com/watch?v=XqKKCc5dAwU | 제주시 (수어지교 5화) | 68~72초 (1:08~1:12) | 1:31, 구간 자르기 |
| ✔ | https://www.youtube.com/watch?v=RTeFbt5GSUE | SignWiki | 전체 | 0:06 |
| ✔ | https://youtube.com/shorts/O05D174FUjw | 링키지랩 | 0~3초 | |
| | https://youtube.com/shorts/XgzRB8oQZHs | 영원ON LIVE튜브 | | 첫 수어 인사 |
| | https://www.youtube.com/watch?v=lWNBDEWqD5Y | 망고의뼈 | | 0:09, 안녕하세요 포함 |
| | https://youtube.com/shorts/ecNrwbfWG3c | 큰손요정 | | 잘+부탁 단어 설명 |

## 여러 문장이 들어 있는 영상 (구간을 잘라 여러 클래스에 사용)
같은 사람이 여러 클래스에 나오는 건 괜찮지만, 학습·검증 분할은 영상 단위로 해야 합니다.

| 영상 | 채널 | 길이 | 들어 있는 표현 |
|---|---|---|---|
| https://youtube.com/shorts/dFrvMZudEfU | 수어로 보는 대한민국정부 | shorts | 안녕하세요, 만나서, 반갑습니다 |
| https://youtube.com/shorts/5CCkuZlG94Q | 수어로 보는 대한민국정부 | shorts | 잘하다, 부탁하다, 파이팅 |
| https://youtube.com/shorts/3uub0dQQAoE | 수화통역사조상욱 | shorts | 기본 인사 표현 |
| https://youtube.com/shorts/S5P5uimhzPg | 수화통역사조상욱 | shorts | 기초 인사 4가지 |
| https://www.youtube.com/watch?v=SMpGh7cdGo4 | 수화통역사조상욱 | 5:21 | 기본 인사 |
| https://www.youtube.com/watch?v=M5gP78jcD1Y | 차곡차곡TV | 6:09 | 안녕하세요 / 만나서 반갑습니다 |
| https://www.youtube.com/watch?v=2hOp1eaWxE4 | 손사탕 | 11:33 | 안녕하세요 만나서 반갑습니다 |
| https://www.youtube.com/watch?v=ITbOJatdPqk | 수어 구쌤 | 3:22 | 안녕하세요 만나서 반갑습니다 |
| https://www.youtube.com/watch?v=28kn2IQEWRk | 유손생 | 14:48 | 첫만남 & 소개 |
| https://www.youtube.com/watch?v=HRWakz9pnnY | 안성시수어통역센터 | 1:47 | 기초 인사 |
| https://youtube.com/shorts/YblV6vFZzF0 | 한지민 팬채널 | shorts | 기초 수어 (내용 확인 필요) |

## 이어지는 영상 분할 (2026-12-11)
경계 근거: 손목 속도가 가장 느려지고 손이 내려가는 지점 + 0.5초 간격 캡처 (data/output/multi_split/)

| 영상 | hello 구간 | nice_to_meet_you 구간 | 메모 |
|---|---|---|---|
| https://youtube.com/shorts/0I1M-_U3vXo | 0.8~2.4초 | 2.4~5.0초 | 자막 구성: 안녕(잘+존재) + 만나다 + 반갑다 |
| https://youtube.com/shorts/9Y4g6gCG-pQ | 1.0~3.8초 | 3.8~7.0초 | 거울모드, 얼굴 잘림 → pose 미검출 25/84, 39/96 프레임 |

같은 사람이 두 클래스에 모두 나오므로, 영상 단위 분할 시 한 클래스는 학습·다른 클래스는 검증에 들어갈 수 있음 (보고서에 명시).

## 테스트 영상 (직접 촬영)
| 클래스 | 파일 | 촬영일 | 장소 | 메모 |
|---|---|---|---|---|
| hello | | | | |
| nice_to_meet_you | | | | |
| please_regards | | | | |

## 2차 추가 후보 (2026-12-11 검색, 아직 사용 안 함)
목표: 클래스마다 3~5개 추가, 특히 please_regards. 이미 쓴 채널과 **다른 사람**을 우선.
제목·채널만 보고 고른 후보입니다. 1차 때처럼 직접 보고 ✔, 구간, 거울모드를 채워 주세요.
머리부터 허리까지, 두 손이 화면 안에 나오는 영상이 좋습니다 (얼굴 잘린 영상은 인식이 망가짐).

### please_regards — 잘 부탁드립니다 (우선)
| 사용 | 영상 | 채널 | 길이 | 메모 |
|---|---|---|---|---|
| | https://www.youtube.com/watch?v=CpdYvp5UOac | 딥러닝수어 | 3:42 | 안녕하세요·만나서 반가워·잘부탁해 **세 문장 모두** |
| | https://youtube.com/shorts/XgzRB8oQZHs | 영원ON LIVE튜브 | shorts | 첫 수어 인사, #잘부탁함 |
| | https://youtube.com/shorts/B8k-XS668fA | 낙타 젠틀맨 언어 | shorts | 인사말, "잘 부탁드립니다" |
| | https://youtube.com/shorts/akT0GNMQbBc | 랑랑보파 | shorts | 첫인사 자기소개 (포함 여부 확인) |
| | https://www.youtube.com/watch?v=1ob-4Y0kDiU | 지혜로운 | 0:53 | 수어 자기소개 (포함 여부 확인) |
| | https://www.youtube.com/watch?v=lWNBDEWqD5Y | 망고의뼈 | 0:09 | 안녕하세요 + 잘 부탁드립니다 |
| | https://www.youtube.com/watch?v=28kn2IQEWRk | 유손생 | 14:48 | 첫만남&소개 강의 (유손생은 이미 사용, 다른 사람이 나오면 사용) |

### hello — 안녕하세요
| 사용 | 영상 | 채널 | 길이 | 메모 |
|---|---|---|---|---|
| | https://www.youtube.com/watch?v=y-67IHh-hbo | 국립국어원 | 1:01 | [60초 수어] "안녕하세요?" |
| | https://www.youtube.com/watch?v=RTBvWTdJSZs | 기쁜쌤의 특수교육 | 0:59 | 안녕/안녕하세요 |
| | https://youtube.com/shorts/pgFO_fSxqjw | 원핸드모어 | shorts | |
| | https://youtube.com/shorts/rWksumeT0mU | 웅쌤 | shorts | |
| | https://youtube.com/shorts/1rLg6t6C2mY | 수화통역사조상욱 | shorts | 안녕하세요 + 다른 문장 |
| | https://www.youtube.com/watch?v=H161FAa7N-k | 더드림수화 | 0:41 | |
| | https://youtube.com/shorts/HNBnbtGoFpM | 특수교육전도사 | shorts | |

### nice_to_meet_you — 만나서 반갑습니다
| 사용 | 영상 | 채널 | 길이 | 메모 |
|---|---|---|---|---|
| | https://www.youtube.com/watch?v=nPsvVnSWOdI | 국립국어원 | 1:01 | [60초 수어] "만나서 반갑습니다." |
| | https://youtube.com/shorts/hORQszetTP4 | 특수교육전도사 | shorts | |
| | https://youtube.com/shorts/_lusXpYTOm8 | 영월군 | shorts | |
| | https://www.youtube.com/watch?v=GeRy9FmoLlg | 박영훈 | 0:07 | 처음뵙겠습니다 + 만나서 반갑습니다 |
| | https://youtube.com/shorts/WUAYU4la_cE | E♡culture | shorts | |

### 두 문장이 이어지는 영상 (hello + nice 구간을 나눠 사용)
| 사용 | 영상 | 채널 | 길이 |
|---|---|---|---|
| | https://www.youtube.com/watch?v=UbK4eWqLYi4 | 보건복지부TV | 0:09 |
| | https://www.youtube.com/watch?v=OWn-HowWwoo | studio0303 | 0:29 |
| | https://www.youtube.com/watch?v=yLHo_n5Kc4k | 손민정 | 0:14 |
| | https://www.youtube.com/watch?v=nWfGjv5hVm8 | 스마트강사수현 | 0:17 |
| | https://youtube.com/shorts/l1C4fLZ5LSk | LSL 수어를 배우자 | shorts (+ 감사합니다) |
| | https://www.youtube.com/watch?v=lWpRXIJYtUM | 수어 구쌤 | 5:44 (구쌤은 이미 1차 후보, 미사용) |

### 2차 선택 결과 (2026-12-12, Exp 11)
| 클래스 | 영상 | 구간 | 사용 |
|---|---|---|---|
| hello | https://youtu.be/jPhoodbbESA | 23–26초 | ✔ 학습 |
| hello | https://www.youtube.com/watch?v=y-67IHh-hbo (국립국어원) | 3–6초 | ✔ 학습 |
| nice_to_meet_you | https://www.youtube.com/watch?v=nPsvVnSWOdI (국립국어원) | 4–8초 | ✔ 학습 |
| please_regards | 5CCkuZlG94Q '잘' 12–14초 + '부탁' 21–23초 | 이어 붙임 | ✘ Exp 11a 기록용 |
| please_regards | wxstzneKCqU '잘' 7–8초 + xKEq3Z0nsvU '부탁' 7–9초 | 이어 붙임 | ✘ Exp 11a 기록용 |
| please_regards | jPhoodbbESA '부탁' 1:49–1:51 (거울모드) | 단어만 | ✘ Exp 11a 기록용 |

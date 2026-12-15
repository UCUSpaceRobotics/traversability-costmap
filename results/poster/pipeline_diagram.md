# Pipeline diagram — box labels and arrows (text only, for the poster tool)

Legend for the poster: **НАШЕ** = our work (draw in the faculty dark red, or with a red outline);
**WayFASTER** = taken from WayFASTER (Gasparino et al., ICRA 2024) with its pretrained weights (draw in grey).
Sources: `preprocessing/preprocess_wayfaster.py`, `wayfaster/wayfaster/models/traversability_net.py`,
`scripts/geometry_layer.py`, `config/vibration_cost.yaml`, `results/geometry/REPORT.md`.

## Boxes (Ukrainian label, small subtitle, owner)

| id | box label | subtitle (small text) | owner |
|---|---|---|---|
| A | Записи ровера (ROS 2 bag) | RGB-D камера ZED 2i, IMU, одометрія; 19 записів, 2 локації | НАШЕ (дані) |
| B1 | Синхронізація | пари RGB + глибина за часовими мітками (≤ 30 мс) | НАШЕ |
| B2 | Калібрування камери | висота й нахил із площини підлоги (0,50 м, 17°) | НАШЕ |
| B3 | Нарізка на кліпи | розрізи лише на збоях одометрії | НАШЕ |
| B4 | Мітка вібрації | потужність вертикального прискорення 1–30 Гц, вікно 1 с → 0…1 | НАШЕ |
| C1 | Кодувальник зображення | ResNet-34, 6 кадрів | WayFASTER |
| C2 | Глибина | прогноз глибини + виміряна глибина камери | WayFASTER |
| C3 | Вид згори (BEV) | ознаки, спроєктовані на сітку 10 × 10 см, 10 × 10 м | WayFASTER |
| C4 | Часове злиття | 6 кадрів, вирівняні за одометрією | WayFASTER |
| C5 | Голова вартості зі швидкістю | ознаки клітинки + швидкість і поворот (ознаки Фур'є) → вартість 0…1 | НАШЕ |
| D1 | Карта висот | глибина кількох кадрів, клітинка 10 см; «немає даних» явно | НАШЕ |
| D2 | Сходинка / нахил / шорсткість | на клітинку; вартість: сходинка 8 → 20 см, нахил 20 → 40°; лише до 3 м | НАШЕ |
| E | max | гірше з двох; де немає глибини — лише навчена вартість | НАШЕ |
| F | Карта вартості | 0 — гладко, 1 — непрохідно, для обраної швидкості | НАШЕ (вихід) |

Group frames (draw as large rounded boxes around the children):
- **Попередня обробка** (НАШЕ) around B1–B4.
- **WayFASTER + наша голова** around C1–C5 (C1–C4 grey, C5 red).
- **Шар геометрії** (НАШЕ) around D1–D2.

## Arrows

```
A  → Попередня обробка
B1 → B2 → B3            (кадри RGB-D у кліпах)
A  → B4                 (IMU)
B3 → C1                 (RGB, 6 кадрів)
B3 → C2                 (глибина)
C1 → C2 → C3 → C4 → C5
B4 ⇢ C5                 dashed, label: «мітка для навчання (лише під час навчання)»
B3 → D1                 (глибина + одометрія)
D1 → D2
C5 → E                  label: «навчена вартість»
D2 → E                  label: «вартість геометрії, ≤ 3 м»
E  → F
```

One-line version (for a narrow column):
`Записи → Попередня обробка (синхронізація · калібрування · кліпи · мітка вібрації) → WayFASTER (кодувальник → глибина → BEV → часове злиття → наша голова вартості зі швидкістю) ∥ Шар геометрії (карта висот → сходинка / нахил / шорсткість) → max → Карта вартості`

## Notes for drawing

- Only C1–C4 are WayFASTER (weights pretrained by its authors, fine-tuned by us). WayFASTER's original two
  slip outputs (μ, ν) are replaced by C5; we did not use them.
- The label (B4) is needed only for training; at run time the path is A → B1/B2 → C → E → F and D.
- Geometry has no learning; it fills in only within 3 m, where depth is reliable (see figure 13).

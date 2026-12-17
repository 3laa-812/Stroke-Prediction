# الدليل التفصيلي لشرح عمل العضو الثالث (Member 3) — بناء وتقييم خط أنابيب التعلم الآلي

يشرح هذا المستند بالتفصيل باللغة العربية ما تم تنفيذه في مهمة **العضو الثالث (Machine Learning Implementation)**، وكيف يعمل كل ملف برمجي، ولماذا اتُّخذت القرارات الهندسية والإحصائية لمنع **تسرب البيانات (Data Leakage)** والتعامل مع **عدم توازن الفئات (4.87% حالات إيجابية)**.

---

## 1. البنية البرمجية المُنشأة (Repository Architecture)

بدلًا من حصر التدريب داخل Notebook فقط، تم بناء حزمة برمجية قابلة لإعادة التشغيل والاختبار في مجلد `src/`، مع دفتر تجارب، ونموذج محفوظ، واختبارات آلية:

```text
src/
├── __init__.py
├── data_loader.py       # تحميل البيانات الخام والتحقق من الأعمدة والهدف
├── preprocessing.py     # خط المعالجة المسبقة (Imputation + Scaling + Encoding)
├── train.py             # التدريب، التحقق المتقاطع، الضبط، اختيار العتبة، وحفظ النموذج
├── evaluate.py          # حساب المقاييس، تحليل العتبات، ورسم منحنيات ROC/PR والمصفوفة
└── predict.py           # دالة التنبؤ الجاهزة لتطبيق Streamlit (العضو الخامس)

models/
├── best_model.joblib    # خط الأنابيب الكامل (المعالجة + المصنّف) بعد تدريبه
└── model_metadata.json  # العتبة المختارة، المعاملات، قائمة الميزات، والتنبيه الأكاديمي

notebooks/
└── 03_model_experimentation.ipynb  # دفتر التجارب والنتائج القابل لإعادة التشغيل

reports/
├── experiment_results.json         # مخرجات التجارب الرقمية الدقيقة
├── model_comparison.md             # التقرير المقارن الكامل (16 قسمًا)
└── figures/
    ├── test_roc_pr_curves.png      # منحنيات ROC و Precision-Recall على الاختبار
    └── test_confusion_matrix.png   # مصفوفة الارتباك على الاختبار

tests/
├── test_preprocessing.py           # اختبارات المعالجة المسبقة ومنع التسرب
├── test_training.py                # اختبارات التدريب والحفظ وإعادة التحميل
└── test_prediction.py              # اختبارات دالة التنبؤ والتحقق من المدخلات
```

---

## 2. كيف يعمل كل مكون وكيف تم تنفيذه؟

### أ. تحميل البيانات وفصل الميزات (`src/data_loader.py`)
- **`load_dataset()`:** يقرأ الملف الأصلي مباشرة من `data/raw/healthcare-dataset-stroke-data.csv`، ويتحقق من وجود الأعمدة الـ 12 المطلوبة وأن قيم `stroke` محصورة في `{0, 1}` دون تعديل الملف الخام.
- **`split_features_target(df)`:** يفصل `y = df["stroke"]` ويحذف `["stroke", "id"]` لتكوين مصفوفة الميزات `X` (10 ميزات فقط).

### ب. التقسيم الطبقي قبل أي معالجة (`src/train.py`)
- يتم تقسيم البيانات إلى **80% تدريب (`4,088` سجلًا، `199` سكتة)** و**20% اختبار (`1,022` سجلًا، `50` سكتة)** باستخدام `train_test_split(..., stratify=y, random_state=42)`.
- **القاعدة الذهبية:** لا تُستخدم مجموعة الاختبار نهائيًا أثناء المعالجة أو ضبط المعاملات أو اختيار العتبة.

### ج. خط المعالجة المسبقة الخالي من التسرب (`src/preprocessing.py`)
تم بناء `ColumnTransformer` عبر `build_preprocessor()` بحيث يتعلم معاملاته من بيانات التدريب فقط:
1. **الميزات العددية (`age`, `avg_glucose_level`, `bmi`):**
   - `SimpleImputer(strategy="median")` لتعويض القيم المفقودة في `bmi` بالوسيط المحسوب من التدريب فقط.
   - `StandardScaler()` لتوحيد المقاييس (مهم لـ Logistic Regression و SVM).
2. **الميزات الفئوية (`gender`, `ever_married`, `work_type`, `Residence_type`, `smoking_status`):**
   - `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` للتعامل الآمن مع الفئات النادرة مثل `gender = Other`.
3. **الميزات الثنائية (`hypertension`, `heart_disease`):** تمرير مباشر (`passthrough`).

### د. خط الأساس ومقارنة النماذج واستراتيجيات عدم التوازن (`src/train.py`)
تم استخدام **التحقق المتقاطع الطبقي الخماسي (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`)** على مجموعة التدريب:

1. **خط الأساس (`DummyClassifier(strategy="most_frequent")`):**
   - يحقق دقة **95.13%** لكنه يفشل تمامًا في اكتشاف أي حالة سكتة (`Recall = 0.0000`, `F1 = 0.0000`, `PR-AUC = 0.0487`).
2. **مقارنة استراتيجيات عدم التوازن على الانحدار اللوجستي:**
   - **بدون معالجة:** `Recall = 0.0000` (يتنبأ دائمًا بعدم وجود سكتة).
   - **أوزان الفئات (`class_weight="balanced"`):** `Recall = 0.7890`, `F1 = 0.2274`, `PR-AUC = 0.1933`.
   - **SMOTE داخل طيات التدريب فقط (`imblearn.pipeline.Pipeline`):** `Recall = 0.7540`, `F1 = 0.2231`, `PR-AUC = 0.1917`.
   - **الخلاصة:** `class_weight="balanced"` تفوق على SMOTE بدون توليد عينات اصطناعية كسرية للمتغيرات الفئوية.
3. **ضبط المعاملات (`GridSearchCV` مع تحسين `PR-AUC`):**
   - تم ضبط `Logistic Regression`, `Random Forest`, `SVM`, و`HistGradientBoosting`.
   - تفوق **`HistGradientBoosting`** (`learning_rate=0.05, max_depth=4, class_weight="balanced"`) بأعلى متوسط `PR-AUC = 0.2116` وأعلى `F1 = 0.2478`.

### هـ. اختيار العتبة بدون تسرب من مجموعة الاختبار (`src/evaluate.py` + `src/train.py`)
- تم توليد احتمالات **خارج الطية (Out-of-Fold)** على بيانات التدريب فقط باستخدام `cross_val_predict(..., method="predict_proba")`.
- تم اختبار العتبات من `0.10` إلى `0.80` بخطوة `0.05`.
- العتبة التي حققت أعلى `F1` على بيانات التدريب (`0.2737`) هي **`0.65`**، فتم تجميدها قبل لمس مجموعة الاختبار.

### و. التقييم النهائي لمرة واحدة على مجموعة الاختبار (`N = 1,022`, `50` حالة سكتة)

| النموذج / العتبة | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| `DummyClassifier` (`0.50`) | 0.9511 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0489 |
| `HistGradientBoosting` (`0.50`) | 0.8131 | 0.1690 | **0.7200** | 0.2738 | 0.8427 | 0.2572 |
| **`HistGradientBoosting` (`0.65` المُجمّدة)** | **0.8982** | **0.2453** | 0.5200 | **0.3333** | **0.8427** | **0.2572** |

- **مصفوفة الارتباك عند `0.65`:** `TN = 892`, `FP = 80`, `FN = 24`, `TP = 26`.
- يُلاحظ المقايضة الواضحة: العتبة `0.65` ترفع الدقة (`Precision = 24.53%`) و`F1 = 0.3333` وتقلل الإنذارات الكاذبة، بينما خفض العتبة إلى `0.50` يرفع الحساسية (`Recall = 72%`) على حساب زيادة الإنذارات الكاذبة (`FP = 177`).

### ز. دالة التنبؤ والاختبارات الآلية (`src/predict.py` + `tests/`)
- توفر دالة `predict_stroke(data)` واجهة موحدة تقبل قاموسًا لمريض واحد أو `DataFrame`، وتتحقق من وجود الميزات العشر المطلوبة، وتُرجع `stroke_probability` و`predicted_class` و`threshold` باستخدام `models/best_model.joblib` و`models/model_metadata.json`.
- اجتازت جميع الاختبارات الآلية الـ 5 عبر `pytest -v` بنجاح (`5 passed`).

---

## 3. كيفية التشغيل والتسليم للعضوين الرابع والخامس

- **إعادة تدريب النموذج وتوليد كل التقارير:**
  ```bash
  .venv/bin/python -m src.train
  ```
- **تشغيل الاختبارات الآلية:**
  ```bash
  .venv/bin/pytest -v
  ```
- **تسليم العضو الرابع (التقييم المستقل):** يستلم `src/evaluate.py` و`reports/model_comparison.md` و`reports/experiment_results.json` والرسوم في `reports/figures/`.
- **تسليم العضو الخامس (تطبيق Streamlit):** يستدعي `predict_stroke()` مباشرة من `src/predict.py` دون إعادة كتابة أي معالجة مسبقة، مع إظهار تنبيه أن النتائج أكاديمية وليست تشخيصًا طبيًا.

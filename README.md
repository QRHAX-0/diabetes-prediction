# Diabetes Prediction

بنتوقع هل المريض عنده سكر ولا لأ (binary classification) باستخدام `diabetes.csv` (768 مريض، 8 features)، بنفس خطوات السكاشن من 1 لـ 5.

## التشغيل

محتاج [uv](https://docs.astral.sh/uv/) و Docker Desktop (لازم يكون مفتوح).
شغّل الأوامر من فولدر المشروع، بالترتيب:

```bash
uv sync                # تسطيب المكتبات
uv run train           # تدريب 9 موديلات وتسجيلها في MLflow
uv run register        # أحسن موديل ياخد الـ alias: champion
uv run export          # نسخ الـ champion في فولدر model/
uv run predict         # تجربة على مريض واحد
```

MLflow UI (في terminal تاني): `uv run mlflow ui` وبعدين http://127.0.0.1:5000

### الـ API

```bash
uv run fastapi dev src/diabetes_prediction/api.py
```

الـ docs على http://127.0.0.1:8000/docs ، أو من terminal تاني: `uv run python client.py`

### Docker

```bash
docker build -t diabetes-api .
docker run -d --rm --name diabetes -p 8000:8000 diabetes-api
docker logs diabetes
docker stop diabetes
```

لازم `uv run export` قبل الـ build عشان فولدر `model/` يبقى موجود.

### الـ Notebook

```bash
uv run --group notebook jupyter lab
```

وافتح `notebooks/eda_and_models.ipynb`.

## مثال request

```json
{"pregnancies": 6, "glucose": 148, "bloodpressure": 72, "skinthickness": 35,
 "insulin": null, "bmi": 33.6, "diabetespedigreefunction": 0.627, "age": 50}
```

الرد: `{"diabetes_probability": 0.6948, "diabetes": true}`

لو قيمة مش متقاسة ابعتها `null`. لو بعتها `0` هيرجع `422`.

## هيكل المشروع

```
data/                      diabetes.csv
notebooks/                 EDA + feature importance + confusion matrix
src/diabetes_prediction/
  config.py                كل المسارات والإعدادات
  logger.py                structlog
  data.py                  تحميل وتنضيف الداتا
  schemas.py               Pydantic: Patient و Prediction
  train.py                 التدريب + MLflow tracking
  register.py              model registry
  export.py                تصدير الـ champion
  predict.py               تحميل الموديل والتوقع
  api.py                   FastAPI: /health و /predict
Dockerfile, .dockerignore
```

## النتائج (validation = 154 مريض)

| Model | Setting | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | C=1.0 | 0.779 | 0.733 | 0.600 | 0.660 |
| Random Forest | max_depth=3 | 0.779 | 0.744 | 0.582 | 0.653 |
| Logistic Regression | C=0.1 | 0.760 | 0.725 | 0.527 | 0.611 |
| Decision Tree | max_depth=3 | 0.760 | 0.680 | 0.618 | 0.648 |
| Random Forest | no limit | 0.760 | 0.645 | 0.727 | 0.684 |
| Random Forest | max_depth=6 | 0.740 | 0.636 | 0.636 | 0.636 |
| Decision Tree | max_depth=6 | 0.734 | 0.597 | 0.782 | 0.677 |
| Logistic Regression | C=0.01 | 0.714 | 0.649 | 0.436 | 0.522 |
| Decision Tree | no limit | 0.708 | 0.586 | 0.618 | 0.602 |

الـ champion هو Logistic Regression (C=1.0): اختيار بالـ accuracy، ولو اتساوى موديلين بالـ F1.

## قرارات مختلفة عن مشروع الـ churn

- الـ 0 في `glucose, bloodpressure, skinthickness, insulin, bmi` معناه قيمة ناقصة، فبنملاه بالـ median بتاع الـ training data بس (`SimpleImputer` جوه الـ pipeline).
- مفيش أعمدة نصية، فالـ `DictVectorizer` مش بيعمل one-hot لحاجة.
- `scikit-learn` متثبت على 1.9 لأن 1.10 عمل deprecation لـ `C` و `liblinear` اللي في السكاشن.

## حدود المشروع

- الـ Recall للـ champion حوالي 0.60، يعني بيفوّت 4 من كل 10 مرضى. ده مشروع تعليمي ومش أداة تشخيص.
- الـ validation set صغير، فالفروق الصغيرة بين الموديلات مش مؤكدة.

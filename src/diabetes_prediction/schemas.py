from pydantic import BaseModel, Field


class Patient(BaseModel):
    pregnancies: int = Field(ge=0, le=20)
    # These five may be null (not measured), but never 0
    glucose: float | None = Field(gt=0, le=300)
    bloodpressure: float | None = Field(gt=0, le=200)
    skinthickness: float | None = Field(gt=0, le=100)
    insulin: float | None = Field(gt=0, le=1000)
    bmi: float | None = Field(gt=0, le=80)
    diabetespedigreefunction: float = Field(ge=0, le=3)
    age: int = Field(ge=21, le=120)  # the data only has patients aged 21+


class Prediction(BaseModel):
    diabetes_probability: float
    diabetes: bool

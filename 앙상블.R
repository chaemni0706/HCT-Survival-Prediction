# 필요한 패키지 설치 및 불러오기
library(xgboost)
library(caret)
library(caretEnsemble)
library(dplyr)
library(data.table)
library(pROC)

# 데이터 로드
data <- fread("train.csv") # 데이터 로드
data$efs <- factor(data$efs, levels = c(0, 1), labels = c("Class0", "Class1")) # 클래스 레벨 수정

# 특성과 타겟 분리
X <- as.matrix(data[, -"efs", with = FALSE])  # 특성 데이터
y <- data$efs                                # 타겟 변수

# 데이터 분할
set.seed(42)
trainIndex <- createDataPartition(y, p = 0.8, list = FALSE)
X_train <- X[trainIndex, ]
y_train <- y[trainIndex]
X_test <- X[-trainIndex, ]
y_test <- y[-trainIndex]

# ------------------------------------------------------------
# 1. XGBoost 파라미터 설정 및 모델 훈련
# ------------------------------------------------------------
params <- list(
  objective = "binary:logistic",  # 이진 분류
  eval_metric = "error",          # 에러율 기반 평가
  eta = 0.3,                      # 학습률
  max_depth = 3,                  # 트리 깊이
  subsample = 0.8,                # 데이터 샘플링 비율
  colsample_bytree = 0.8          # 열 샘플링 비율
)

# DMatrix 생성
dtrain <- xgb.DMatrix(data = X_train, label = as.numeric(y_train) - 1)
dtest <- xgb.DMatrix(data = X_test)

# XGBoost 3-Fold 교차 검증 실행
set.seed(42)
xgb_cv <- xgb.cv(
  params = params,
  data = dtrain,
  nrounds = 50,
  nfold = 3,
  verbose = 1,
  early_stopping_rounds = 10,
  maximize = FALSE
)

# 최적의 라운드 확인
best_nrounds <- xgb_cv$best_iteration
cat("최적 라운드 수: ", best_nrounds, "\n")

# XGBoost 모델 학습
xgb_model <- xgb.train(
  params = params,
  data = dtrain,
  nrounds = best_nrounds,
  verbose = 0
)

# 예측 및 정확도 평가
y_pred_xgb <- predict(xgb_model, dtest)
y_pred_xgb_class <- ifelse(y_pred_xgb > 0.5, "Class1", "Class0")
accuracy_xgb <- mean(y_pred_xgb_class == y_test)
cat("XGBoost 정확도: ", accuracy_xgb, "\n")

# ------------------------------------------------------------
# 2. 랜덤 포레스트 분류 모델 훈련
# ------------------------------------------------------------
# trainControl 설정
control_rf <- trainControl(
  method = "cv",
  number = 3,
  classProbs = TRUE,       # 확률 예측 활성화
  summaryFunction = twoClassSummary
)

# 랜덤 포레스트 모델 학습
set.seed(42)
rf_model <- train(
  X_train, y_train,
  method = "ranger",
  trControl = control_rf,
  tuneGrid = expand.grid(
    mtry = 2,
    splitrule = "gini",
    min.node.size = 20
  ),
  num.trees = 700,
  metric = "ROC"
)

# 랜덤 포레스트 정확도 평가
y_pred_rf <- predict(rf_model, X_test)
accuracy_rf <- mean(y_pred_rf == y_test)
cat("랜덤 포레스트 정확도: ", accuracy_rf, "\n")

# 랜덤 포레스트 확률 예측
y_pred_rf_prob <- predict(rf_model, X_test, type = "prob")[, "Class1"]

# ------------------------------------------------------------
# 3. 앙상블 모델 (XGBoost + 랜덤 포레스트)
# ------------------------------------------------------------
set.seed(42)
ensemble_model <- caretList(
  X_train, y_train,
  trControl = control_rf,
  methodList = c("xgbTree", "rf")
)

# 앙상블 예측: 평균 확률 기반
ensemble_preds <- lapply(ensemble_model, function(model) {
  as.numeric(predict(model, X_test, type = "prob")[, "Class1"])
})

ensemble_preds_prob <- rowMeans(as.data.frame(ensemble_preds))
y_pred_ensemble <- ifelse(ensemble_preds_prob > 0.5, "Class1", "Class0")
accuracy_ensemble <- mean(y_pred_ensemble == y_test)
cat("앙상블 모델 정확도: ", accuracy_ensemble, "\n")

# ------------------------------------------------------------
# 4. ROC 커브 및 AUC 시각화
# ------------------------------------------------------------
# XGBoost ROC 커브
roc_xgb <- roc(y_test, y_pred_xgb)
auc_xgb <- auc(roc_xgb)
cat("XGBoost AUC: ", auc_xgb, "\n")

# 랜덤 포레스트 ROC 커브
roc_rf <- roc(y_test, y_pred_rf_prob)
auc_rf <- auc(roc_rf)
cat("랜덤 포레스트 AUC: ", auc_rf, "\n")

# 앙상블 모델 ROC 커브
roc_ensemble <- roc(y_test, ensemble_preds_prob)
auc_ensemble <- auc(roc_ensemble)
cat("앙상블 모델 AUC: ", auc_ensemble, "\n")

# ROC 커브 시각화
plot(roc_xgb, col = "blue", main = "ROC 커브 비교", lwd = 2)
plot(roc_rf, col = "green", lwd = 2, add = TRUE)
plot(roc_ensemble, col = "red", lwd = 2, add = TRUE)
legend("bottomright", legend = c("XGBoost", "Random Forest", "Ensemble"),
       col = c("blue", "green", "red"), lwd = 2)

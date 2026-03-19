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
S
# 예측 및 정확도 평가
y_pred_xgb <- predict(xgb_model, dtest)
y_pred_xgb_class <- ifelse(y_pred_xgb > 0.5, "Class1", "Class0")
accuracy_xgb <- mean(y_pred_xgb_class == y_test)
cat("XGBoost 정확도: ", accuracy_xgb, "\n")

# ------------------------------------------------------------
# 2. K-최근접 이웃 (KNN) 모델 훈련 및 최적화
# ------------------------------------------------------------
# trainControl 설정
control_knn <- trainControl(
  method = "cv",
  number = 3,
  classProbs = TRUE,       # 확률 예측 활성화
  summaryFunction = twoClassSummary
)

# KNN 모델 최적화 및 학습
set.seed(42)
knn_model <- train(
  X_train, y_train,
  method = "knn",
  trControl = control_knn,
  tuneGrid = expand.grid(k = seq(1, 200, by = 2)),
  metric = "ROC"
)

# KNN 모델 최적의 k 확인
best_k <- knn_model$bestTune$k
cat("최적의 K: ", best_k, "\n")

# KNN 정확도 평가
y_pred_knn <- predict(knn_model, X_test)
accuracy_knn <- mean(y_pred_knn == y_test)
cat("KNN 정확도: ", accuracy_knn, "\n")

# KNN 확률 예측
y_pred_knn_prob <- predict(knn_model, X_test, type = "prob")[, "Class1"]

# ------------------------------------------------------------
# 3. 앙상블 모델 (XGBoost + KNN)
# ------------------------------------------------------------
set.seed(42)
ensemble_model <- caretList(
  X_train, y_train,
  trControl = control_knn,
  methodList = c("xgbTree", "knn")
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

# KNN ROC 커브
roc_knn <- roc(y_test, y_pred_knn_prob)
auc_knn <- auc(roc_knn)
cat("KNN AUC: ", auc_knn, "\n")

# 앙상블 모델 ROC 커브
roc_ensemble <- roc(y_test, ensemble_preds_prob)
auc_ensemble <- auc(roc_ensemble)
cat("앙상블 모델 AUC: ", auc_ensemble, "\n")

# ROC 커브 시각화
plot(roc_xgb, col = "blue", main = "ROC 커브 비교", lwd = 2)
plot(roc_knn, col = "green", lwd = 2, add = TRUE)
plot(roc_ensemble, col = "red", lwd = 2, add = TRUE)
legend("bottomright", legend = c("XGBoost", "KNN", "Ensemble"),
       col = c("blue", "green", "red"), lwd = 2)







# ------------------------------------------------------------
# 3. 소프트 보팅 앙상블 모델 (XGBoost + KNN)
# ------------------------------------------------------------

# XGBoost 확률 예측
y_pred_xgb_prob <- predict(xgb_model, dtest)

# KNN 확률 예측
y_pred_knn_prob <- predict(knn_model, X_test, type = "prob")[, "Class1"]

# 소프트 보팅: 확률 평균 계산
ensemble_soft_prob <- (y_pred_xgb_prob + y_pred_knn_prob) / 2

# 최종 예측: 평균 확률이 0.5를 넘으면 Class1로 예측
y_pred_soft <- ifelse(ensemble_soft_prob > 0.5, "Class1", "Class0")

# 소프트 보팅 정확도 평가
accuracy_soft <- mean(y_pred_soft == y_test)
cat("소프트 보팅 앙상블 모델 정확도: ", accuracy_soft, "\n")

# ------------------------------------------------------------
# 4. ROC 커브 및 AUC 시각화 (소프트 보팅 추가)
# ------------------------------------------------------------

# 소프트 보팅 ROC 커브
roc_soft <- roc(y_test, ensemble_soft_prob)
auc_soft <- auc(roc_soft)
cat("소프트 보팅 앙상블 모델 AUC: ", auc_soft, "\n")

# ROC 커브 시각화
plot(roc_xgb, col = "blue", main = "ROC 커브 비교", lwd = 2)
plot(roc_knn, col = "green", lwd = 2, add = TRUE)
plot(roc_soft, col = "red", lwd = 2, add = TRUE)
legend("bottomright", legend = c("XGBoost", "KNN", "Soft Voting Ensemble"),
       col = c("blue", "green", "red"), lwd = 2)





# ------------------------------------------------------------
# 3. 가중치 기반 소프트 보팅 앙상블 모델 (XGBoost + KNN)
# ------------------------------------------------------------

# XGBoost 확률 예측
y_pred_xgb_prob <- predict(xgb_model, dtest)

# KNN 확률 예측
y_pred_knn_prob <- predict(knn_model, X_test, type = "prob")[, "Class1"]

# 가중치 설정
weight_xgb <- 0.8  # XGBoost 가중치
weight_knn <- 0.2  # KNN 가중치

# 가중치 기반 소프트 보팅: 확률 가중 평균 계산
ensemble_weighted_prob <- (weight_xgb * y_pred_xgb_prob) + (weight_knn * y_pred_knn_prob)

# 최종 예측: 가중 평균 확률이 0.5를 넘으면 Class1로 예측
y_pred_weighted <- ifelse(ensemble_weighted_prob > 0.5, "Class1", "Class0")

# 가중치 기반 소프트 보팅 정확도 평가
accuracy_weighted <- mean(y_pred_weighted == y_test)
cat("가중치 기반 소프트 보팅 앙상블 모델 정확도: ", accuracy_weighted, "\n")

# ------------------------------------------------------------
# 4. ROC 커브 및 AUC 시각화 (가중치 기반 소프트 보팅 추가)
# ------------------------------------------------------------

# 가중치 기반 소프트 보팅 ROC 커브
roc_weighted <- roc(y_test, ensemble_weighted_prob)
auc_weighted <- auc(roc_weighted)
cat("가중치 기반 소프트 보팅 앙상블 모델 AUC: ", auc_weighted, "\n")

# ROC 커브 시각화
plot(roc_xgb, col = "blue", main = "ROC 커브 비교", lwd = 2)
plot(roc_knn, col = "green", lwd = 2, add = TRUE)
plot(roc_soft, col = "red", lwd = 2, add = TRUE)
plot(roc_weighted, col = "purple", lwd = 2, add = TRUE)

legend("bottomright", 
       legend = c("XGBoost", "KNN", "Soft Voting Ensemble", "Weighted Soft Voting Ensemble"),
       col = c("blue", "green", "red", "purple"), 
       lwd = 2)



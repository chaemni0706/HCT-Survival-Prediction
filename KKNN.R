# 필요한 라이브러리 로드
library(caret)
library(dplyr)
library(MLmetrics) # 추가 메트릭 계산을 위해 필요
library(kknn)      # Weighted KNN (kknn 사용을 위해 필요)

# 데이터 로드
data <- read.csv("train.csv")

# 데이터 확인
str(data)
summary(data)

# 타겟 변수(factor로 변환)
data$efs <- as.factor(data$efs)

# 데이터 분할: 80% 학습 데이터, 20% 테스트 데이터
set.seed(123)
train_index <- createDataPartition(data$efs, p = 0.8, list = FALSE)
train_data <- data[train_index, ]
test_data <- data[-train_index, ]

# 데이터 정규화 (KNN을 위해 필요)
preproc <- preProcess(train_data[, -ncol(train_data)], method = c("center", "scale"))
train_data_normalized <- predict(preproc, train_data)
test_data_normalized <- predict(preproc, test_data)

# Weighted KNN 모델 학습을 위한 튜닝 그리드
knn_grid <- expand.grid(
  kmax = seq(1, 50, by = 2),        # k 값을 1에서 50까지 홀수로 설정
  distance = c(1, 2),               # 거리 계산 방식 (1: 맨해튼, 2: 유클리디안)
  kernel = c("rectangular", "triangular", "epanechnikov", "gaussian") # 가중치 커널
)

# 교차 검증 설정
control_knn <- trainControl(
  method = "cv",        # 5-fold 교차 검증
  number = 5, 
  verboseIter = TRUE    # 학습 진행 상황 출력
)

# Weighted KNN 모델 학습
set.seed(123)
knn_tuned <- train(
  efs ~ ., 
  data = train_data_normalized, 
  method = "kknn", 
  tuneGrid = knn_grid,
  trControl = control_knn
)

# 최적 하이퍼파라미터 확인
print(knn_tuned$bestTune)

# 테스트 데이터에서 KNN 모델 평가
test_pred_knn <- predict(knn_tuned, test_data_normalized)
confusion_knn <- confusionMatrix(test_pred_knn, test_data_normalized$efs)

# 결과 출력
print(confusion_knn)

# 추가 메트릭 계산 (Precision, Recall, F1-Score)
f1_score <- F1_Score(y_true = test_data_normalized$efs, y_pred = test_pred_knn, positive = "1")
precision <- Precision(y_true = test_data_normalized$efs, y_pred = test_pred_knn, positive = "1")
recall <- Recall(y_true = test_data_normalized$efs, y_pred = test_pred_knn, positive = "1")

cat("\nF1-Score:", f1_score)
cat("\nPrecision:", precision)
cat("\nRecall:", recall)

# KNN 튜닝 결과 시각화
plot(knn_tuned)

# 학습 데이터와 테스트 데이터 성능 비교
train_pred_knn <- predict(knn_tuned, train_data_normalized)
train_confusion_knn <- confusionMatrix(train_pred_knn, train_data_normalized$efs)

cat("\nTrain Data Accuracy (KKNN):", train_confusion_knn$overall['Accuracy'])
cat("\nTest Data Accuracy (KKNN):", confusion_knn$overall['Accuracy'])

# 과적합 여부 확인 (KNN)
if ((train_confusion_knn$overall['Accuracy'] - confusion_knn$overall['Accuracy']) > 0.1) {
  cat("\nPotential Overfitting Detected in KNN: Train accuracy is significantly higher than test accuracy.")
} else {
  cat("\nNo significant overfitting detected in KNN.")
}

# 성능 시각화: Train vs Test 정확도
accuracy_data <- data.frame(
  Dataset = c("Train", "Test"),
  Accuracy = c(train_confusion_knn$overall['Accuracy'], confusion_knn$overall['Accuracy'])
)

library(ggplot2)
ggplot(accuracy_data, aes(x = Dataset, y = Accuracy)) +
  geom_bar(stat = "identity", fill = c("steelblue", "orange")) +
  geom_text(aes(label = round(Accuracy, 4)), vjust = -0.5) +
  ylim(0, 1) +
  ggtitle("KNN Accuracy Comparison: Train vs Test") +
  theme_minimal()

# 클래스별 Precision, Reca  jll, F1-Score 출력
classwise_metrics <- data.frame(
  Metric = c("Precision", "Recall", "F1-Score"),
  Value = c(precision, recall, f1_score)
)

print(classwise_metrics)

# 최종 메시지
cat("\nKNN 모델 튜닝 및 평가 완료.")
